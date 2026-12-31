"""Protocollo di valutazione senza ground truth (3 pilastri + metrica composita OCS).

Implementa integralmente il protocollo definito in ``docs/problem_framing.md §8``:
- **Fase 3a (sola Validation):** ablation strutturata e calibrazione/congelamento delle soglie
  del sistema integrato ``IntegratedTrafficAnomalySystem`` prima di qualsiasi contatto col Test.
- **Fase 3b (apertura controllata del Test sigillato 2025-07-01..2025-09-30):**
  1. **Pilastro 1 — Anomalie sintetiche non banali:** 4 categorie realistiche iniettate sul Test
     con ricalcolo causale dei lag (warm-up sulla coda di Validation, scala MAD da solo Training).
  2. **Pilastro 2 — Eventi cittadini reali documentati:** catalogo esterno indipendente
     (``docs/real_events_catalog_test_2025.csv``, 17 eventi lug–set 2025) + controllo negativo
     su Ferragosto (15 agosto 2025) e regime estivo ``agosto_feriale``.
  3. **Pilastro 3 — Stabilità, sensibilità e audit operativo:** overlap di Jaccard al variare di
     soglie (``±10%``, ``±20%``), ``delta_half`` e finestra collettiva ``W``, Gini di
     concentrazione spaziale sulle 20 spire, budget giornaliero Tier 1 e canale ``sensor_health``.
  4. **Metrica composita custom ``OCS`` (Operational Composite Score in [0, 1]):** combina
     ``F0.5@Tier1`` (35%), ``Tier2Rank`` (25%), ``RealEventRecall`` (25%) e ``OpStability`` (15%)
     con gate binario ``HealthGate`` (0 se esiste anche un solo leak su guasti sensore).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DOCS_DIR, RANDOM_SEED, RESULTS_DIR
from src.ensemble import (
    IntegratedSystemConfig,
    IntegratedTrafficAnomalySystem,
    extract_sensor_health_incidents,
    extract_tier2_event_digest,
)
from src.models import (
    ForecastResidualDetector,
    IsolationForestDetector,
    LocalOutlierFactorDetector,
    RobustSeasonalMADDetector,
    compute_forecast_metrics,
    compute_operational_diagnostics,
    evaluate_detector_on_synthetic,
    inject_synthetic_anomalies,
)


def compute_gini(counts: np.ndarray) -> float:
    """Calcola il coefficiente di Gini in [0, 1] sulla distribuzione di alert per spira."""
    arr = np.asarray(counts, dtype="float64")
    if len(arr) == 0 or np.all(arr == 0.0):
        return 0.0
    arr = np.sort(np.clip(arr, 0.0, None))
    n = len(arr)
    idx = np.arange(1, n + 1, dtype="float64")
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def compute_operational_composite_score(
    *,
    f05_tier1: float,
    pr_auc: float,
    mean_event_recall_tier2: float,
    real_event_recall_tier2: float,
    jaccard_stability: float,
    station_gini: float,
    sensor_health_leaked: int,
    ferragosto_alert_ratio: float = 1.0,
) -> dict[str, float]:
    """Calcola la metrica composita custom OCS (Operational Composite Score) coerente col Framing.

    Pesi derivati direttamente da ``docs/problem_framing.md``:
    - 35% qualità Tier 1 (``F0.5`` a budget giornaliero basso, anti alert-fatigue);
    - 25% capacità di ranking e copertura eventi Tier 2 (``0.5 * PR-AUC + 0.5 * EventRecall``);
    - 25% validazione esterna su eventi reali documentati (penalizzata se Ferragosto > 3x);
    - 15% stabilità & equità operativa (``0.5 * Jaccard + 0.5 * (1 - Gini)``);
    - Hard gate ``sensor_health_leaked == 0`` (moltiplicatore 0.0 in caso di violazione).
    """
    tier1_term = float(np.clip(f05_tier1, 0.0, 1.0))
    tier2_term = float(np.clip(0.5 * pr_auc + 0.5 * mean_event_recall_tier2, 0.0, 1.0))

    # Penalità morbida se il controllo negativo di Ferragosto supera 3x il tasso ordinario
    ferr_penalty = 1.0 if ferragosto_alert_ratio <= 3.0 else max(0.5, 3.0 / ferragosto_alert_ratio)
    real_term = float(np.clip(real_event_recall_tier2 * ferr_penalty, 0.0, 1.0))

    stab_raw = 0.5 * np.clip(jaccard_stability, 0.0, 1.0) + 0.5 * (
        1.0 - np.clip(station_gini, 0.0, 1.0)
    )
    stab_term = float(np.clip(stab_raw, 0.0, 1.0))
    health_gate = 1.0 if int(sensor_health_leaked) == 0 else 0.0

    ocs = health_gate * (
        0.35 * tier1_term + 0.25 * tier2_term + 0.25 * real_term + 0.15 * stab_term
    )
    return {
        "ocs": round(float(ocs), 4),
        "tier1_component": round(tier1_term, 4),
        "tier2_component": round(tier2_term, 4),
        "real_events_component": round(real_term, 4),
        "stability_component": round(stab_term, 4),
        "health_gate": health_gate,
    }


def _parse_station_filter(spec: str, all_stations: list[int]) -> set[int]:
    if str(spec).strip().upper() == "ALL":
        return set(all_stations)
    return {int(x.strip()) for x in str(spec).split("|") if x.strip()}


def evaluate_real_events_catalog(
    df: pd.DataFrame,
    scores_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    *,
    tier1_flag_col: str | None = None,
    tier2_flag_col: str | None = None,
    score_col: str = "anomaly_score",
    tier1_daily_budget: float = 2.0,
    tier2_daily_budget: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Valuta la capacità di un modello di rilevare i 17 eventi reali indipendenti del Test.

    Se ``tier1_flag_col`` / ``tier2_flag_col`` non sono forniti (es. per le singole baseline),
    usa soglie equivalenti a parità di budget giornaliero Tier 1 / Tier 2 sul pannello.
    """
    work = df[
        [
            "id_uni",
            "nome_via",
            "stratum",
            "timestamp",
            "date",
            "day_regime",
            "is_valid_tier1",
            "is_valid_tier2",
            "flow_clean",
        ]
    ].copy()
    sc = scores_df.reindex(df.index)
    work["_score"] = sc[score_col].to_numpy(dtype="float64")
    work["_signed_z"] = (
        sc["signed_z"].to_numpy(dtype="float64") if "signed_z" in sc.columns else np.nan
    )
    work["_expected"] = (
        sc["expected_flow"].to_numpy(dtype="float64") if "expected_flow" in sc.columns else np.nan
    )

    n_days = max(1.0, float(work["date"].nunique()))
    if tier1_flag_col and tier1_flag_col in sc.columns:
        work["_t1"] = sc[tier1_flag_col].astype(bool).to_numpy()
    else:
        valid_t1 = work["is_valid_tier1"].astype(bool) & work["_score"].notna()
        k1 = max(1, int(round(tier1_daily_budget * n_days)))
        t1_flags = np.zeros(len(work), dtype=bool)
        v_idx = np.flatnonzero(valid_t1.to_numpy())
        if len(v_idx) > 0:
            top1 = v_idx[np.argsort(-work["_score"].to_numpy()[v_idx])[: min(k1, len(v_idx))]]
            t1_flags[top1] = True
        work["_t1"] = t1_flags

    if tier2_flag_col and tier2_flag_col in sc.columns:
        work["_t2"] = sc[tier2_flag_col].astype(bool).to_numpy()
    else:
        valid_t2 = work["is_valid_tier2"].astype(bool) & work["_score"].notna()
        k2 = max(1, int(round(tier2_daily_budget * n_days)))
        t2_flags = np.zeros(len(work), dtype=bool)
        v_idx = np.flatnonzero(valid_t2.to_numpy())
        if len(v_idx) > 0:
            top2 = v_idx[np.argsort(-work["_score"].to_numpy()[v_idx])[: min(k2, len(v_idx))]]
            t2_flags[top2] = True
        work["_t2"] = t2_flags

    all_stations = sorted(int(s) for s in work["id_uni"].unique())
    rows: list[dict[str, Any]] = []

    for ev in catalog_df.itertuples(index=False):
        t_start = pd.Timestamp(ev.start_timestamp)
        t_end = pd.Timestamp(ev.end_timestamp)
        target_set = _parse_station_filter(ev.target_stations, all_stations)

        sub = work[
            (work["timestamp"] >= t_start)
            & (work["timestamp"] <= t_end)
            & (work["id_uni"].isin(target_set))
            & work["is_valid_tier2"]
            & work["_score"].notna()
        ]
        if sub.empty:
            rows.append(
                {
                    "event_id": ev.event_id,
                    "event_name": ev.event_name,
                    "category": ev.category,
                    "expected_direction": str(getattr(ev, "expected_direction", "any")),
                    "n_scorable_hours": 0,
                    "detected_tier1": False,
                    "detected_tier2": False,
                    "detected_tier2_dir": False,
                    "n_t1_alerts": 0,
                    "n_t2_alerts": 0,
                    "n_t2_alerts_dir": 0,
                    "n_stations_flagged_t2": 0,
                    "max_score": float("nan"),
                    "peak_timestamp": None,
                    "peak_station": None,
                    "peak_flow": float("nan"),
                    "peak_expected": float("nan"),
                }
            )
            continue

        peak_row = sub.loc[sub["_score"].idxmax()]
        t1_sub = sub[sub["_t1"]]
        t2_sub = sub[sub["_t2"]]
        exp_dir = str(getattr(ev, "expected_direction", "any")).strip().lower()
        if exp_dir == "spike":
            dir_ok = (t2_sub["_signed_z"] > 0.0) | (
                t2_sub["_signed_z"].isna() & (t2_sub["flow_clean"] > t2_sub["_expected"])
            )
            t2_dir_sub = t2_sub[dir_ok]
        elif exp_dir == "drop":
            dir_ok = (t2_sub["_signed_z"] < 0.0) | (
                t2_sub["_signed_z"].isna() & (t2_sub["flow_clean"] < t2_sub["_expected"])
            )
            t2_dir_sub = t2_sub[dir_ok]
        else:
            t2_dir_sub = t2_sub
        rows.append(
            {
                "event_id": ev.event_id,
                "event_name": ev.event_name,
                "category": ev.category,
                "expected_direction": exp_dir,
                "n_scorable_hours": int(len(sub)),
                "detected_tier1": bool(len(t1_sub) > 0),
                "detected_tier2": bool(len(t2_sub) > 0),
                "detected_tier2_dir": bool(len(t2_dir_sub) > 0),
                "n_t1_alerts": int(len(t1_sub)),
                "n_t2_alerts": int(len(t2_sub)),
                "n_t2_alerts_dir": int(len(t2_dir_sub)),
                "n_stations_flagged_t2": int(t2_sub["id_uni"].nunique()),
                "max_score": round(float(peak_row["_score"]), 3),
                "peak_timestamp": str(peak_row["timestamp"]),
                "peak_station": f"#{int(peak_row['id_uni'])} {peak_row['nome_via']}",
                "peak_flow": round(float(peak_row["flow_clean"]), 1),
                "peak_expected": (
                    round(float(peak_row["_expected"]), 1)
                    if np.isfinite(peak_row["_expected"])
                    else float("nan")
                ),
            }
        )

    ev_table = pd.DataFrame(rows)

    # Controllo negativo: Ferragosto (2025-08-15) e regime agosto_feriale vs feriale normale
    t2_rate_all = float(work.loc[work["is_valid_tier2"], "_t2"].mean())
    ferr_sub = work[(work["date"] == "2025-08-15") & work["is_valid_tier2"]]
    ferr_t1_cnt = int(ferr_sub["_t1"].sum()) if len(ferr_sub) else 0
    ferr_t2_cnt = int(ferr_sub["_t2"].sum()) if len(ferr_sub) else 0
    ferr_t2_rate = float(ferr_sub["_t2"].mean()) if len(ferr_sub) else 0.0
    ferr_ratio = float(ferr_t2_rate / max(1e-9, t2_rate_all))

    aug_sub = work[(work["day_regime"] == "agosto_feriale") & work["is_valid_tier2"]]
    ord_sub = work[(work["day_regime"] == "feriale") & work["is_valid_tier2"]]
    aug_ratio = (
        float(aug_sub["_t2"].mean() / max(1e-9, float(ord_sub["_t2"].mean())))
        if len(aug_sub) and len(ord_sub)
        else float("nan")
    )

    summary = {
        "n_events_total": int(len(ev_table)),
        "n_detected_tier1": int(ev_table["detected_tier1"].sum()),
        "n_detected_tier2": int(ev_table["detected_tier2"].sum()),
        "n_detected_tier2_dir": int(ev_table["detected_tier2_dir"].sum()),
        "event_recall_tier1": round(float(ev_table["detected_tier1"].mean()), 4),
        "event_recall_tier2": round(float(ev_table["detected_tier2"].mean()), 4),
        "event_recall_tier2_dir": round(float(ev_table["detected_tier2_dir"].mean()), 4),
        "ferragosto_t1_alerts": ferr_t1_cnt,
        "ferragosto_t2_alerts": ferr_t2_cnt,
        "ferragosto_t2_rate_vs_mean": round(ferr_ratio, 3),
        "august_feriale_vs_ordinary_t2_ratio": (
            round(aug_ratio, 3) if np.isfinite(aug_ratio) else None
        ),
    }
    return ev_table, summary


def evaluate_real_events_random_baseline(
    df: pd.DataFrame,
    t1_flags: np.ndarray,
    t2_flags: np.ndarray,
    catalog_df: pd.DataFrame,
    *,
    n_permutations: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Stima il livello casuale (circular time-shift) di rilevamento sul catalogo eventi reali.

    Trasla circolarmente nel tempo tutti i timestamp degli alert mantenendo invariata la
    struttura spaziale e l'autocorrelazione oraria degli alert stessi.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.Index(sorted(df["timestamp"].unique()))
    n_ts = len(timestamps)
    stations = sorted(int(s) for s in df["id_uni"].unique())
    st_to_idx = {s: i for i, s in enumerate(stations)}
    ts_to_idx = {t: i for i, t in enumerate(timestamps)}

    n_st = len(stations)
    t1_mat = np.zeros((n_st, n_ts), dtype=bool)
    t2_mat = np.zeros((n_st, n_ts), dtype=bool)
    valid_t2 = df["is_valid_tier2"].astype(bool).to_numpy()
    t1_arr = np.asarray(t1_flags, dtype=bool) & valid_t2
    t2_arr = np.asarray(t2_flags, dtype=bool) & valid_t2

    st_idx = df["id_uni"].map(st_to_idx).to_numpy(dtype=np.int64)
    ts_idx = df["timestamp"].map(ts_to_idx).to_numpy(dtype=np.int64)
    t1_mat[st_idx[t1_arr], ts_idx[t1_arr]] = True
    t2_mat[st_idx[t2_arr], ts_idx[t2_arr]] = True

    ev_masks: list[tuple[np.ndarray, np.ndarray]] = []
    for ev in catalog_df.itertuples(index=False):
        t_start = pd.Timestamp(ev.start_timestamp)
        t_end = pd.Timestamp(ev.end_timestamp)
        t_sel = np.flatnonzero((timestamps >= t_start) & (timestamps <= t_end))
        target_set = _parse_station_filter(ev.target_stations, stations)
        s_sel = np.array([st_to_idx[s] for s in sorted(target_set)], dtype=np.int64)
        ev_masks.append((s_sel, t_sel))

    obs_t1 = sum(
        int(t1_mat[np.ix_(s_sel, t_sel)].any()) for s_sel, t_sel in ev_masks if len(t_sel) > 0
    )
    obs_t2 = sum(
        int(t2_mat[np.ix_(s_sel, t_sel)].any()) for s_sel, t_sel in ev_masks if len(t_sel) > 0
    )

    shifts = rng.integers(1, max(2, n_ts), size=n_permutations)
    rand_t1 = np.empty(n_permutations, dtype=np.int64)
    rand_t2 = np.empty(n_permutations, dtype=np.int64)

    for k, sh in enumerate(shifts):
        hit1 = 0
        hit2 = 0
        for s_sel, t_sel in ev_masks:
            if len(t_sel) == 0:
                continue
            shifted_t = (t_sel - sh) % n_ts
            if t1_mat[np.ix_(s_sel, shifted_t)].any():
                hit1 += 1
            if t2_mat[np.ix_(s_sel, shifted_t)].any():
                hit2 += 1
        rand_t1[k] = hit1
        rand_t2[k] = hit2

    return {
        "n_permutations": int(n_permutations),
        "observed_t1_hits": int(obs_t1),
        "random_t1_mean": round(float(rand_t1.mean()), 2),
        "random_t1_p05": round(float(np.percentile(rand_t1, 5)), 2),
        "random_t1_p95": round(float(np.percentile(rand_t1, 95)), 2),
        "p_value_t1": round(float((np.sum(rand_t1 >= obs_t1) + 1) / (n_permutations + 1)), 4),
        "observed_t2_hits": int(obs_t2),
        "random_t2_mean": round(float(rand_t2.mean()), 2),
        "random_t2_p05": round(float(np.percentile(rand_t2, 5)), 2),
        "random_t2_p95": round(float(np.percentile(rand_t2, 95)), 2),
        "p_value_t2": round(float((np.sum(rand_t2 >= obs_t2) + 1) / (n_permutations + 1)), 4),
    }


def run_sensitivity_analysis(
    df: pd.DataFrame,
    seas_scores: pd.DataFrame,
    lgb_scores: pd.DataFrame,
    frozen_config: IntegratedSystemConfig,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Valuta la stabilità del nucleo di alert (Jaccard) perturbando soglie, delta_half e W."""
    base_sys = IntegratedTrafficAnomalySystem(config=replace(frozen_config))
    base_sc = base_sys.score_from_base_scores(df, seas_scores, lgb_scores)
    base_t1 = set(np.flatnonzero(base_sc["is_tier1_alert"].to_numpy()).tolist())
    base_t2 = set(np.flatnonzero(base_sc["is_tier2_alert"].to_numpy()).tolist())

    assert frozen_config.tau_tier1 is not None
    assert frozen_config.tau_tier2 is not None
    assert frozen_config.tau_collective is not None

    perturbations: list[tuple[str, IntegratedSystemConfig]] = [
        (
            "tau_-20%",
            replace(
                frozen_config,
                tau_tier1=frozen_config.tau_tier1 * 0.80,
                tau_tier1_escalation=(frozen_config.tau_tier1 * 0.80)
                * frozen_config.escalation_ratio,
                tau_tier2=frozen_config.tau_tier2 * 0.80,
                tau_collective=frozen_config.tau_collective * 0.80,
            ),
        ),
        (
            "tau_-10%",
            replace(
                frozen_config,
                tau_tier1=frozen_config.tau_tier1 * 0.90,
                tau_tier1_escalation=(frozen_config.tau_tier1 * 0.90)
                * frozen_config.escalation_ratio,
                tau_tier2=frozen_config.tau_tier2 * 0.90,
                tau_collective=frozen_config.tau_collective * 0.90,
            ),
        ),
        (
            "tau_+10%",
            replace(
                frozen_config,
                tau_tier1=frozen_config.tau_tier1 * 1.10,
                tau_tier1_escalation=(frozen_config.tau_tier1 * 1.10)
                * frozen_config.escalation_ratio,
                tau_tier2=frozen_config.tau_tier2 * 1.10,
                tau_collective=frozen_config.tau_collective * 1.10,
            ),
        ),
        (
            "tau_+20%",
            replace(
                frozen_config,
                tau_tier1=frozen_config.tau_tier1 * 1.20,
                tau_tier1_escalation=(frozen_config.tau_tier1 * 1.20)
                * frozen_config.escalation_ratio,
                tau_tier2=frozen_config.tau_tier2 * 1.20,
                tau_collective=frozen_config.tau_collective * 1.20,
            ),
        ),
        ("delta_half_80", replace(frozen_config, delta_half=80.0)),
        ("delta_half_120", replace(frozen_config, delta_half=120.0)),
        ("collective_W3", replace(frozen_config, collective_window=3, collective_min_periods=3)),
        ("collective_W5", replace(frozen_config, collective_window=5, collective_min_periods=4)),
        ("fusion_geometric", replace(frozen_config, fusion_mode="geometric")),
    ]

    rows = []
    for label, cfg in perturbations:
        sc = IntegratedTrafficAnomalySystem(config=cfg).score_from_base_scores(
            df, seas_scores, lgb_scores
        )
        set_t1 = set(np.flatnonzero(sc["is_tier1_alert"].to_numpy()).tolist())
        set_t2 = set(np.flatnonzero(sc["is_tier2_alert"].to_numpy()).tolist())
        j_t1 = len(base_t1 & set_t1) / max(1, len(base_t1 | set_t1))
        j_t2 = len(base_t2 & set_t2) / max(1, len(base_t2 | set_t2))
        rows.append(
            {
                "perturbation": label,
                "n_tier1_alerts": int(len(set_t1)),
                "n_tier2_alerts": int(len(set_t2)),
                "jaccard_tier1": round(float(j_t1), 4),
                "jaccard_tier2": round(float(j_t2), 4),
            }
        )

    sens_df = pd.DataFrame(rows)
    tau10_rows = sens_df[sens_df["perturbation"].isin(["tau_-10%", "tau_+10%"])]
    core_rows = sens_df[
        sens_df["perturbation"].isin(["tau_-10%", "tau_+10%", "delta_half_80", "delta_half_120"])
    ]
    summary = {
        "mean_jaccard_tier1_tau10": round(float(tau10_rows["jaccard_tier1"].mean()), 4),
        "mean_jaccard_tier2_tau10": round(float(tau10_rows["jaccard_tier2"].mean()), 4),
        "mean_jaccard_tier1_local": round(float(core_rows["jaccard_tier1"].mean()), 4),
        "mean_jaccard_tier2_local": round(float(core_rows["jaccard_tier2"].mean()), 4),
        "mean_jaccard_all_tier1": round(float(sens_df["jaccard_tier1"].mean()), 4),
        "mean_jaccard_all_tier2": round(float(sens_df["jaccard_tier2"].mean()), 4),
    }
    return sens_df, summary


def _calibrate_scalar_thresholds_on_val(
    val_df: pd.DataFrame,
    val_scores: pd.DataFrame,
    *,
    tier1_daily_budget: float = 1.8,
    tier2_daily_budget: float = 9.0,
) -> tuple[float, float]:
    """Calibra soglie fisse (tau_t1, tau_t2) per una singola baseline SOLO su Validation."""
    n_days = max(1.0, float(val_df["date"].nunique()))
    t1_vals = val_scores.loc[
        val_df["is_valid_tier1"].astype(bool) & val_scores["anomaly_score"].notna(),
        "anomaly_score",
    ].to_numpy(dtype="float64")
    t2_vals = val_scores.loc[
        val_df["is_valid_tier2"].astype(bool) & val_scores["anomaly_score"].notna(),
        "anomaly_score",
    ].to_numpy(dtype="float64")

    k1 = max(1, int(round(tier1_daily_budget * n_days)))
    k2 = max(1, int(round(tier2_daily_budget * n_days)))
    tau_t1 = (
        float(np.partition(t1_vals, len(t1_vals) - k1)[len(t1_vals) - k1])
        if len(t1_vals) > k1
        else float(np.nanpercentile(t1_vals, 99.5))
    )
    tau_t2 = (
        float(np.partition(t2_vals, len(t2_vals) - k2)[len(t2_vals) - k2])
        if len(t2_vals) > k2
        else float(np.nanpercentile(t2_vals, 98.0))
    )
    return tau_t1, tau_t2


def _compute_baseline_sensitivity(
    df: pd.DataFrame,
    scores_df: pd.DataFrame,
    *,
    tau_t1: float,
) -> float:
    """Stabilità Jaccard locale (±10% soglia congelata) per una singola baseline."""
    valid = (df["is_valid_tier1"].astype(bool) & scores_df["anomaly_score"].notna()).to_numpy()
    vals = scores_df["anomaly_score"].to_numpy(dtype="float64")
    base_set = set(np.flatnonzero(valid & (vals >= tau_t1)).tolist())

    j_list = []
    for mult in (0.90, 1.10):
        s_m = set(np.flatnonzero(valid & (vals >= tau_t1 * mult)).tolist())
        j_list.append(len(base_set & s_m) / max(1, len(base_set | s_m)))
    return float(np.mean(j_list))


def run_validation_ablation_and_freeze(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    b1: RobustSeasonalMADDetector,
    b3: ForecastResidualDetector,
    output_dir: Path,
    *,
    random_state: int = RANDOM_SEED,
) -> tuple[IntegratedTrafficAnomalySystem, pd.DataFrame]:
    """Fase 3a: ablation completa su sola Validation e congelamento della configurazione finale."""
    output_dir.mkdir(parents=True, exist_ok=True)
    val_b1 = b1.score(val_df)
    val_b3 = b3.score(val_df)

    val_pert, syn_labels = inject_synthetic_anomalies(val_df, train_df, seed=random_state)
    pert_b1 = b1.score(val_pert)
    pert_b3 = b3.score(val_pert)

    ablation_specs: list[tuple[str, IntegratedSystemConfig | None]] = [
        ("B1: Seasonal MAD", None),
        ("B3: LightGBM", None),
        (
            "Step1: Anti-echo only (dh=0, c=0)",
            IntegratedSystemConfig(
                fusion_mode="anchored_blend", delta_half=0.0, collective_weight_in_tier2=0.0
            ),
        ),
        (
            "Step2: + Effect-size (dh=100, c=0)",
            IntegratedSystemConfig(
                fusion_mode="anchored_blend", delta_half=100.0, collective_weight_in_tier2=0.0
            ),
        ),
        (
            "Step3: + Collective (geom, dh=100, c=0.50)",
            IntegratedSystemConfig(
                fusion_mode="geometric", delta_half=100.0, collective_weight_in_tier2=0.50
            ),
        ),
        (
            "Step3 (Selected): + Collective (blend, dh=100, c=0.50)",
            IntegratedSystemConfig(
                fusion_mode="anchored_blend", delta_half=100.0, collective_weight_in_tier2=0.50
            ),
        ),
    ]

    rows = []
    for label, cfg in ablation_specs:
        if cfg is None:
            sc_v = val_b1 if "Seasonal" in label else val_b3
            sc_p = pert_b1 if "Seasonal" in label else pert_b3
            m_t2 = evaluate_detector_on_synthetic(val_pert, sc_p, syn_labels)
            m_t1 = m_t2
            op = compute_operational_diagnostics(val_df, {label: sc_v})["per_model"][label]
        else:
            sys_m = IntegratedTrafficAnomalySystem(cfg, seasonal_detector=b1, forecast_detector=b3)
            sc_v = sys_m.score_from_base_scores(val_df, val_b1, val_b3)
            sc_p = sys_m.score_from_base_scores(val_pert, pert_b1, pert_b3)
            m_t2 = evaluate_detector_on_synthetic(val_pert, sc_p, syn_labels)
            sc_p_t1 = sc_p.copy()
            sc_p_t1["anomaly_score"] = sc_p_t1["tier1_score"]
            m_t1 = evaluate_detector_on_synthetic(val_pert, sc_p_t1, syn_labels)
            sc_v_t1 = sc_v.copy()
            sc_v_t1["anomaly_score"] = sc_v_t1["tier1_score"]
            op = compute_operational_diagnostics(val_df, {label: sc_v_t1})["per_model"][label]

        rows.append(
            {
                "configuration": label,
                "val_pr_auc": round(m_t2["pr_auc"], 4),
                "val_f05_tier1": round(m_t1["f05_tier1"], 4),
                "val_precision_tier1": round(m_t1["precision_tier1"], 4),
                "val_f1_tier2": round(m_t2["f1_tier2"], 4),
                "val_recall_tier2": round(m_t2["recall_tier2"], 4),
                "val_t1_partial_drop": round(m_t1["recall_by_type_t1"]["partial_drop"], 4),
                "val_t1_collective_plateau": round(
                    m_t1["recall_by_type_t1"]["collective_plateau"], 4
                ),
                "val_ev_t2_collective": round(
                    m_t2["event_recall_by_type_t2"]["collective_plateau"], 4
                ),
                "val_ev_t2_swap": round(m_t2["event_recall_by_type_t2"]["contextual_swap"], 4),
                "val_night_share_t1": op["night_hours_share_top_k"],
                "val_max_station_share": op["max_station_share_top_k"],
                "val_holiday_ratio": op["holiday_vs_weekday_alert_ratio"],
                "val_sensor_leak": op["sensor_health_leaked_scores"],
            }
        )

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(output_dir / "validation_ablation.csv", index=False)

    # Configurazione vincente calibrata esclusivamente su Validation e congelata
    final_cfg = IntegratedSystemConfig(
        fusion_mode="anchored_blend",
        delta_half=100.0,
        collective_weight_in_tier2=0.50,
        tier1_daily_budget=1.8,
        tier2_daily_budget=9.0,
        collective_daily_budget=2.5,
        random_state=random_state,
    )
    final_sys = IntegratedTrafficAnomalySystem(
        config=final_cfg, seasonal_detector=b1, forecast_detector=b3
    )
    final_sys._is_fitted = True
    thresholds = final_sys.calibrate_thresholds_from_base_scores(val_df, val_b1, val_b3)

    # Salva score Validation e digest Validation del sistema congelato
    val_scored = final_sys.score_from_base_scores(val_df, val_b1, val_b3)
    val_digest = extract_tier2_event_digest(val_df, val_scored)
    val_incidents = extract_sensor_health_incidents(val_df)
    val_digest.to_csv(output_dir / "val_tier2_event_digest.csv", index=False)
    val_incidents.to_csv(output_dir / "val_sensor_health_incidents.csv", index=False)
    (output_dir / "frozen_config.json").write_text(
        json.dumps(
            {
                "config": final_sys.to_config_dict(),
                "calibrated_thresholds_on_val": thresholds,
                "val_tier1_alerts_total": int(val_scored["is_tier1_alert"].sum()),
                "val_tier1_alerts_per_day": round(
                    float(val_scored["is_tier1_alert"].sum() / max(1, val_df["date"].nunique())), 3
                ),
                "val_tier2_events_total": int(len(val_digest)),
                "val_sensor_health_incidents": int(len(val_incidents)),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return final_sys, ablation_df


def run_full_phase3_evaluation(
    panel_path: Path | None = None,
    catalog_path: Path | None = None,
    system_dir: Path | None = None,
    eval_dir: Path | None = None,
    *,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Esegue Fase 3a (calibrazione su Validation) e Fase 3b (valutazione 3 pilastri su Test)."""
    panel_path = panel_path or (DATA_PROCESSED_DIR / "traffic_panel_20_stations.parquet")
    catalog_path = catalog_path or (DOCS_DIR / "real_events_catalog_test_2025.csv")
    system_dir = system_dir or (RESULTS_DIR / "system_final")
    eval_dir = eval_dir or (RESULTS_DIR / "evaluation")
    system_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(panel_path)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)
    test_df = panel[panel["split"] == "test"].copy().reset_index(drop=True)
    catalog_df = pd.read_csv(catalog_path)

    # 1. Fit di tutte le baseline esclusivamente su Training
    b1 = RobustSeasonalMADDetector().fit(train_df)
    b2_if = IsolationForestDetector(random_state=random_state).fit(train_df)
    b2_lof = LocalOutlierFactorDetector(random_state=random_state).fit(train_df)
    b3_lgb = ForecastResidualDetector(backend="lightgbm", random_state=random_state).fit(train_df)
    b3_hgb = ForecastResidualDetector(backend="hist_gbm", random_state=random_state).fit(train_df)

    # 2. Fase 3a: Ablation e calibrazione/congelamento su SOLA Validation
    final_sys, _ = run_validation_ablation_and_freeze(
        train_df, val_df, b1, b3_lgb, system_dir, random_state=random_state
    )

    # Calibra le soglie congelate su Validation in modo simmetrico anche per le 5 baseline
    # (zero oracle peeking sui quantili del Test per nessun modello!)
    val_taus: dict[str, tuple[float, float]] = {}
    for b_name, b_det in [
        ("baseline1_seasonal_mad", b1),
        ("baseline2_isolation_forest", b2_if),
        ("baseline2_lof", b2_lof),
        ("baseline3_lightgbm", b3_lgb),
        ("baseline3_hist_gbm", b3_hgb),
    ]:
        val_taus[b_name] = _calibrate_scalar_thresholds_on_val(
            val_df,
            b_det.score(val_df),
            tier1_daily_budget=final_sys.config.tier1_daily_budget,
            tier2_daily_budget=final_sys.config.tier2_daily_budget,
        )

    # 3. Fase 3b: Apertura controllata del Test sigillato (2025-07-01..2025-09-30)
    test_scores_b1 = b1.score(test_df)
    test_scores_if = b2_if.score(test_df)
    test_scores_lof = b2_lof.score(test_df)
    test_scores_lgb = b3_lgb.score(test_df)
    test_scores_hgb = b3_hgb.score(test_df)
    test_scores_sys = final_sys.score_from_base_scores(test_df, test_scores_b1, test_scores_lgb)

    # Pilastro 1: Anomalie sintetiche sul Test (scala MAD solo Training, lag warm-up da Val)
    # La scala MAD è calcolata rigorosamente su train_df (zero leakage).
    test_pert, test_syn_labels = inject_synthetic_anomalies(
        test_df,
        train_df,
        seed=random_state + 100,
    )
    # Aggiorna il warm-up dei primi 35 giorni di test usando val_df (coda strettamente passata)
    # così che lag_1h / lag_24h / lag_168h dell'inizio luglio siano esatti!
    from src.preprocessing import add_causal_features

    warmup_cutoff = test_df["timestamp"].min() - pd.Timedelta(days=35)
    warmup_tail = val_df[val_df["timestamp"] >= warmup_cutoff].copy()
    warmup_tail["_is_t"] = False
    test_pert_w = test_pert.copy()
    test_pert_w["_is_t"] = True
    lag_cols = [
        "flow_lag_1h",
        "flow_lag_2h",
        "flow_lag_24h",
        "flow_lag_168h",
        "flow_roll_mean_24h",
        "flow_roll_std_24h",
        "flow_same_hour_4w_median",
        "flow_diff_1h_lag",
    ]
    comb_w = pd.concat([warmup_tail, test_pert_w], ignore_index=True).drop(
        columns=[c for c in lag_cols if c in warmup_tail.columns]
    )
    comb_w = add_causal_features(comb_w)
    test_pert = (
        comb_w[comb_w["_is_t"]]
        .drop(columns=["_is_t"])
        .sort_values(["id_uni", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )

    pert_b1 = b1.score(test_pert)
    pert_if = b2_if.score(test_pert)
    pert_lof = b2_lof.score(test_pert)
    pert_lgb = b3_lgb.score(test_pert)
    pert_hgb = b3_hgb.score(test_pert)
    pert_sys = final_sys.score_from_base_scores(test_pert, pert_b1, pert_lgb)

    # Pilastro 3: Stabilità & sensitivity analysis del sistema integrato sul Test
    sens_df, sens_summary = run_sensitivity_analysis(
        test_df, test_scores_b1, test_scores_lgb, final_sys.config
    )
    sens_df.to_csv(eval_dir / "test_sensitivity_analysis.csv", index=False)

    # Confronto unificato su tutti e 3 i pilastri + OCS
    models_bundle: list[tuple[str, pd.DataFrame, pd.DataFrame, bool]] = [
        ("baseline1_seasonal_mad", test_scores_b1, pert_b1, False),
        ("baseline2_isolation_forest", test_scores_if, pert_if, False),
        ("baseline2_lof", test_scores_lof, pert_lof, False),
        ("baseline3_lightgbm", test_scores_lgb, pert_lgb, False),
        ("baseline3_hist_gbm", test_scores_hgb, pert_hgb, False),
        ("integrated_tier1_tier2", test_scores_sys, pert_sys, True),
    ]

    all_stations = sorted(int(s) for s in test_df["id_uni"].unique())
    n_test_days = max(1.0, float(test_df["date"].nunique()))
    comp_rows = []
    recall_rows = []
    ev_tables: dict[str, pd.DataFrame] = {}
    ev_summaries: dict[str, dict[str, Any]] = {}
    random_baselines: dict[str, dict[str, Any]] = {}

    for name, sc_test, sc_pert, is_integrated in models_bundle:
        # Pilastro 1 — Lettura Top-K (budget pareggiato) + Soglie congelate su Val + Diurna 06-22
        m_t2 = evaluate_detector_on_synthetic(test_pert, sc_pert, test_syn_labels)
        if is_integrated:
            sc_pert_t1 = sc_pert.copy()
            sc_pert_t1["anomaly_score"] = sc_pert_t1["tier1_score"]
            m_t1 = evaluate_detector_on_synthetic(test_pert, sc_pert_t1, test_syn_labels)
            pert_t1_frozen = sc_pert["is_tier1_alert"].to_numpy(dtype=bool)
            pert_t2_frozen = sc_pert["is_tier2_alert"].to_numpy(dtype=bool)
        else:
            sc_pert_t1 = sc_pert
            m_t1 = m_t2
            tau1_b, tau2_b = val_taus[name]
            pert_t1_frozen = (
                test_pert["is_valid_tier1"].astype(bool)
                & sc_pert["anomaly_score"].notna()
                & (sc_pert["anomaly_score"] >= tau1_b)
            ).to_numpy(dtype=bool)
            pert_t2_frozen = (
                test_pert["is_valid_tier2"].astype(bool)
                & sc_pert["anomaly_score"].notna()
                & (sc_pert["anomaly_score"] >= tau2_b)
            ).to_numpy(dtype=bool)

        m_t1_frozen = evaluate_detector_on_synthetic(
            test_pert,
            sc_pert_t1,
            test_syn_labels,
            pred_t1_override=pert_t1_frozen,
            pred_t2_override=pert_t2_frozen,
        )
        m_t2_frozen = evaluate_detector_on_synthetic(
            test_pert,
            sc_pert,
            test_syn_labels,
            pred_t1_override=pert_t1_frozen,
            pred_t2_override=pert_t2_frozen,
        )
        m_t1_day = evaluate_detector_on_synthetic(
            test_pert, sc_pert_t1, test_syn_labels, hour_range=(6, 22)
        )
        m_t2_day = evaluate_detector_on_synthetic(
            test_pert, sc_pert, test_syn_labels, hour_range=(6, 22)
        )
        m_t1_day_frozen = evaluate_detector_on_synthetic(
            test_pert,
            sc_pert_t1,
            test_syn_labels,
            pred_t1_override=pert_t1_frozen,
            pred_t2_override=pert_t2_frozen,
            hour_range=(6, 22),
        )

        # Pilastro 2 (protocollo simmetrico: soglie congelate da Validation per tutti i modelli,
        # più controllo parallelo a parità di budget sul Test per separare ranking vs drift soglie)
        if is_integrated:
            sc_for_ev = sc_test
        else:
            tau1_b, tau2_b = val_taus[name]
            sc_for_ev = sc_test.copy()
            sc_for_ev["is_tier1_alert"] = (
                test_df["is_valid_tier1"].astype(bool)
                & sc_for_ev["anomaly_score"].notna()
                & (sc_for_ev["anomaly_score"] >= tau1_b)
            )
            sc_for_ev["is_tier2_alert"] = (
                test_df["is_valid_tier2"].astype(bool)
                & sc_for_ev["anomaly_score"].notna()
                & (sc_for_ev["anomaly_score"] >= tau2_b)
            )

        ev_tbl, ev_sum = evaluate_real_events_catalog(
            test_df,
            sc_for_ev,
            catalog_df,
            tier1_flag_col="is_tier1_alert",
            tier2_flag_col="is_tier2_alert",
            score_col="anomaly_score",
        )
        _, ev_sum_matched = evaluate_real_events_catalog(
            test_df,
            sc_test,
            catalog_df,
            tier1_flag_col=None,
            tier2_flag_col=None,
            score_col="anomaly_score",
            tier1_daily_budget=2.0,
            tier2_daily_budget=10.0,
        )
        rand_base = evaluate_real_events_random_baseline(
            test_df,
            sc_for_ev["is_tier1_alert"].to_numpy(dtype=bool),
            sc_for_ev["is_tier2_alert"].to_numpy(dtype=bool),
            catalog_df,
            n_permutations=1000,
            seed=random_state,
        )
        random_baselines[name] = rand_base
        ev_tables[name] = ev_tbl
        ev_summaries[name] = {
            **ev_sum,
            "matched_budget_t2_recall": ev_sum_matched["event_recall_tier2"],
            "matched_budget_t2_hits": (
                f"{ev_sum_matched['n_detected_tier2']}/{ev_sum_matched['n_events_total']}"
            ),
            "random_baseline": rand_base,
        }

        # Pilastro 3: operatività e Gini sulle soglie congelate (+ lettura Top-K separata)
        sc_for_op = sc_test.copy()
        if is_integrated:
            sc_for_op["anomaly_score"] = sc_for_op["tier1_score"]
        op = compute_operational_diagnostics(test_df, {name: sc_for_op})["per_model"][name]
        fc = compute_forecast_metrics(test_df, sc_test)

        t1_mask = sc_for_ev["is_tier1_alert"].to_numpy(dtype=bool)
        t1_per_day = float(t1_mask.sum() / n_test_days)
        st_counts = (
            test_df.loc[t1_mask, "id_uni"].value_counts().reindex(all_stations, fill_value=0)
        )
        station_gini = compute_gini(st_counts.to_numpy())
        night_share_frozen = (
            float(test_df.loc[t1_mask, "hour"].isin([0, 1, 2, 3, 4, 5]).mean())
            if t1_mask.any()
            else 0.0
        )
        max_station_share_frozen = (
            float(st_counts.max() / max(1, int(t1_mask.sum()))) if t1_mask.any() else 0.0
        )

        # Definizione omogenea Jaccard (±10% soglia Tier 1) per tutti i 6 modelli (incluso sistema)
        if is_integrated:
            jaccard_stab = sens_summary["mean_jaccard_tier1_tau10"]
        else:
            jaccard_stab = _compute_baseline_sensitivity(test_df, sc_test, tau_t1=val_taus[name][0])

        mean_ev_rec_t2 = float(np.nanmean(list(m_t2["event_recall_by_type_t2"].values())))
        ocs_dict = compute_operational_composite_score(
            f05_tier1=m_t1["f05_tier1"],
            pr_auc=m_t2["pr_auc"],
            mean_event_recall_tier2=mean_ev_rec_t2,
            real_event_recall_tier2=ev_sum["event_recall_tier2"],
            jaccard_stability=jaccard_stab,
            station_gini=station_gini,
            sensor_health_leaked=op["sensor_health_leaked_scores"],
            ferragosto_alert_ratio=ev_sum["ferragosto_t2_rate_vs_mean"],
        )
        ocs_no_pen = compute_operational_composite_score(
            f05_tier1=m_t1["f05_tier1"],
            pr_auc=m_t2["pr_auc"],
            mean_event_recall_tier2=mean_ev_rec_t2,
            real_event_recall_tier2=ev_sum["event_recall_tier2"],
            jaccard_stability=jaccard_stab,
            station_gini=station_gini,
            sensor_health_leaked=op["sensor_health_leaked_scores"],
            ferragosto_alert_ratio=1.0,
        )

        comp_rows.append(
            {
                "model": name,
                "ocs_composite": ocs_dict["ocs"],
                "ocs_no_ferragosto_penalty": ocs_no_pen["ocs"],
                "test_mae": round(fc["mae"], 2) if np.isfinite(fc["mae"]) else None,
                "test_wape_pct": round(fc["wape_pct"], 2) if np.isfinite(fc["wape_pct"]) else None,
                "test_r2": round(fc["r2"], 4) if np.isfinite(fc["r2"]) else None,
                "syn_pr_auc": round(m_t2["pr_auc"], 4),
                "syn_pr_auc_daytime": round(m_t2_day["pr_auc"], 4),
                "syn_f05_tier1": round(m_t1["f05_tier1"], 4),
                "syn_f05_tier1_frozen": round(m_t1_frozen["f05_tier1"], 4),
                "syn_f05_tier1_daytime": round(m_t1_day["f05_tier1"], 4),
                "syn_f05_tier1_daytime_frozen": round(m_t1_day_frozen["f05_tier1"], 4),
                "syn_precision_tier1": round(m_t1["precision_tier1"], 4),
                "syn_precision_tier1_frozen": round(m_t1_frozen["precision_tier1"], 4),
                "syn_f1_tier2": round(m_t2["f1_tier2"], 4),
                "syn_f1_tier2_frozen": round(m_t2_frozen["f1_tier2"], 4),
                "syn_mean_ev_recall_t2": round(mean_ev_rec_t2, 4),
                "collective_delay_h": (
                    round(m_t2["collective_mean_delay_hours"], 2)
                    if np.isfinite(m_t2["collective_mean_delay_hours"])
                    else None
                ),
                "real_events_t1_recall": ev_sum["event_recall_tier1"],
                "real_events_t1_hits": f"{ev_sum['n_detected_tier1']}/{ev_sum['n_events_total']}",
                "real_events_t2_recall": ev_sum["event_recall_tier2"],
                "real_events_t2_hits": f"{ev_sum['n_detected_tier2']}/{ev_sum['n_events_total']}",
                "real_events_t2_dir_hits": (
                    f"{ev_sum['n_detected_tier2_dir']}/{ev_sum['n_events_total']}"
                ),
                "real_events_t2_matched": ev_summaries[name]["matched_budget_t2_hits"],
                "real_events_t2_random_mean": rand_base["random_t2_mean"],
                "ferragosto_t1_alerts": ev_sum["ferragosto_t1_alerts"],
                "ferragosto_t2_alerts": ev_sum["ferragosto_t2_alerts"],
                "ferragosto_t2_rate_vs_mean": ev_sum["ferragosto_t2_rate_vs_mean"],
                "august_vs_ord_t2_ratio": ev_sum["august_feriale_vs_ordinary_t2_ratio"],
                "tier1_alerts_per_day": round(t1_per_day, 2),
                "night_share_t1": op["night_hours_share_top_k"],
                "night_share_t1_frozen": round(night_share_frozen, 4),
                "max_station_share_t1": op["max_station_share_top_k"],
                "max_station_share_t1_frozen": round(max_station_share_frozen, 4),
                "station_gini_t1": round(station_gini, 4),
                "jaccard_stability": round(jaccard_stab, 4),
                "sensor_health_leaked": op["sensor_health_leaked_scores"],
            }
        )
        recall_rows.append(
            {
                "model": name,
                **{f"t1_{k}": round(v, 4) for k, v in m_t1["recall_by_type_t1"].items()},
                **{f"t2_{k}": round(v, 4) for k, v in m_t2["recall_by_type_t2"].items()},
                **{f"ev_t2_{k}": round(v, 4) for k, v in m_t2["event_recall_by_type_t2"].items()},
            }
        )

    pd.DataFrame(comp_rows).to_csv(eval_dir / "test_final_comparison.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(eval_dir / "test_synthetic_recall_by_type.csv", index=False)
    ev_tables["integrated_tier1_tier2"].to_csv(
        eval_dir / "test_real_events_integrated.csv", index=False
    )

    # Export operativi del sistema integrato sul Test sigillato
    test_t1_alerts = test_df[
        [
            "id_uni",
            "nome_via",
            "stratum",
            "sub_zone",
            "timestamp",
            "date",
            "hour",
            "day_regime",
            "flow_clean",
            "accuracy_pct",
            "precipitation",
        ]
    ].join(
        test_scores_sys[
            [
                "tier1_score",
                "point_score",
                "signed_z",
                "expected_flow",
                "abs_delta",
                "z_lgb",
                "z_seas",
                "network_same_sign_stations",
                "is_multi_station_event",
                "anomaly_direction",
                "is_tier1_alert",
            ]
        ]
    )
    test_t1_alerts = (
        test_t1_alerts[test_t1_alerts["is_tier1_alert"]]
        .drop(columns=["is_tier1_alert"])
        .sort_values("tier1_score", ascending=False)
        .reset_index(drop=True)
    )
    test_t1_alerts.to_csv(eval_dir / "test_tier1_alerts.csv", index=False)

    test_digest = extract_tier2_event_digest(test_df, test_scores_sys)
    test_digest.to_csv(eval_dir / "test_tier2_event_digest.csv", index=False)

    test_sensor_incidents = extract_sensor_health_incidents(test_df)
    test_sensor_incidents.to_csv(eval_dir / "test_sensor_health_incidents.csv", index=False)

    # Salva parquet intermedio (in .gitignore) per i notebook 03 e 04
    test_out = test_df[
        [
            "id_uni",
            "nome_via",
            "stratum",
            "sub_zone",
            "selection_role",
            "timestamp",
            "date",
            "hour",
            "day_of_week",
            "day_regime",
            "is_holiday",
            "quality_status",
            "is_valid_tier1",
            "is_valid_tier2",
            "is_sensor_health_issue",
            "flow",
            "flow_clean",
            "accuracy_pct",
            "precipitation",
            "temperature_2m",
        ]
    ].join(test_scores_sys)
    test_out["b1_score"] = test_scores_b1["anomaly_score"].to_numpy()
    test_out["b2_if_score"] = test_scores_if["anomaly_score"].to_numpy()
    test_out["b3_lgb_score"] = test_scores_lgb["anomaly_score"].to_numpy()
    test_out.to_parquet(eval_dir / "test_integrated_scores.parquet", index=False)

    t2_alert_mask = test_scores_sys["is_tier2_alert"].astype(bool)
    t1_alert_mask = test_scores_sys["is_tier1_alert"].astype(bool)
    degraded_mask = test_df["quality_status"] == "degraded"
    deg_by_station = {
        f"#{int(id_u)} {via}": int(cnt)
        for (id_u, via), cnt in (
            test_df.loc[t2_alert_mask & degraded_mask, ["id_uni", "nome_via"]]
            .value_counts()
            .items()
        )
    }

    full_summary = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "test_date_range": [str(test_df["timestamp"].min()), str(test_df["timestamp"].max())],
        "frozen_config": final_sys.to_config_dict(),
        "test_synthetic_injection_counts": test_syn_labels["anomaly_type"].value_counts().to_dict(),
        "sensitivity_summary": sens_summary,
        "real_events_summary_by_model": ev_summaries,
        "real_events_random_baseline": random_baselines,
        "test_operational_outputs": {
            "tier1_alerts_count": int(len(test_t1_alerts)),
            "tier1_alerts_per_day": round(float(len(test_t1_alerts) / n_test_days), 2),
            "tier1_alerts_on_degraded": int((t1_alert_mask & degraded_mask).sum()),
            "tier2_alert_hours_total": int(t2_alert_mask.sum()),
            "tier2_alert_hours_on_degraded": int((t2_alert_mask & degraded_mask).sum()),
            "tier2_alert_hours_on_degraded_by_station": deg_by_station,
            "tier2_events_count": int(len(test_digest)),
            "tier2_events_with_degraded": int(test_digest["has_degraded_hours"].sum())
            if len(test_digest) and "has_degraded_hours" in test_digest.columns
            else 0,
            "sensor_health_incidents_count": int(len(test_sensor_incidents)),
            "sensor_health_total_hours": int(test_sensor_incidents["duration_hours"].sum())
            if len(test_sensor_incidents)
            else 0,
            "sensor_health_fault_unmeasured_hours": int(
                test_df["is_sensor_health_issue"].astype(bool).sum()
            ),
            "sensor_health_degraded_hours": int(degraded_mask.sum()),
        },
        "final_comparison": comp_rows,
    }
    (eval_dir / "test_evaluation_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrazione Fase 3a su Validation e valutazione 3 pilastri su Test sigillato."
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=DATA_PROCESSED_DIR / "traffic_panel_20_stations.parquet",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DOCS_DIR / "real_events_catalog_test_2025.csv",
    )
    args = parser.parse_args()
    summary = run_full_phase3_evaluation(panel_path=args.panel, catalog_path=args.catalog)
    print(json.dumps(summary["test_operational_outputs"], indent=2))
    print(pd.DataFrame(summary["final_comparison"]).to_string(index=False))


if __name__ == "__main__":
    main()
