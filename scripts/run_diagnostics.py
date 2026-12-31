"""Diagnostiche riproducibili complementari a supporto della discussione critica del report.

Calcola e salva in ``results/evaluation/diagnostics_summary.json`` quattro verifiche citate
nel report tecnico e nel README, senza alterare alcun modello, soglia o artefatto principale:
1. Permutazione circolare a giorni interi esatti (91 shift da 24h, che preservano l'ora del
   giorno) sul catalogo dei 17 eventi reali per tutti e 6 i modelli.
2. Ablazione controfattuale sul Test (spegnendo damping, modulo collettivo o entrambi, con
   soglie ricalibrate solo su Validation) per isolare le cause della minore recall Tier 2.
3. Sensibilità della classifica OCS LightGBM vs HistGBM alla singola ora doppia autunnale
   ``2024-10-27 02:00`` nel Training.
4. Variazioni di volume medio orario valido rispetto a Validation (appaiato per spira, giorno
   della settimana e ora) e composizione qualitativa delle 40 ore-alert Tier 2 a Ferragosto.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DOCS_DIR, RANDOM_SEED, RESULTS_DIR
from src.ensemble import IntegratedSystemConfig, IntegratedTrafficAnomalySystem
from src.evaluation import (
    _calibrate_scalar_thresholds_on_val,
    _compute_baseline_sensitivity,
    _parse_station_filter,
    compute_gini,
    compute_operational_composite_score,
    evaluate_real_events_catalog,
)
from src.models import (
    ForecastResidualDetector,
    IsolationForestDetector,
    LocalOutlierFactorDetector,
    RobustSeasonalMADDetector,
    evaluate_detector_on_synthetic,
    inject_synthetic_anomalies,
)
from src.preprocessing import add_causal_features

AUTUMN_DST_HOUR = pd.Timestamp("2024-10-27 02:00:00")
# Le due ore UTC (00:00 e 01:00) che ricadono sull'ora civile doppia, dall'archivio Open-Meteo.
# Il dataset grezzo conserva solo la loro aggregazione (media, somma, massimo del codice WMO).
AUTUMN_DST_UTC_HOURS = pd.DataFrame(
    {
        "temperature_2m": [15.2, 16.4],
        "wind_speed_10m": [5.3, 4.2],
        "precipitation": [0.0, 0.1],
        "rain": [0.0, 0.1],
        "snowfall": [0.0, 0.0],
        "weather_code": [2, 51],
    }
)


def compute_exact_day_shift_baseline(
    df: pd.DataFrame,
    t1_flags: np.ndarray,
    t2_flags: np.ndarray,
    catalog_df: pd.DataFrame,
) -> dict[str, Any]:
    """Calcola la permutazione esatta su tutti gli N_days - 1 shift circolari di multipli di 24h."""
    timestamps = pd.Index(sorted(df["timestamp"].unique()))
    n_ts = len(timestamps)
    n_days = int(df["date"].nunique())
    stations = sorted(int(s) for s in df["id_uni"].unique())
    st_to_idx = {s: i for i, s in enumerate(stations)}
    ts_to_idx = {t: i for i, t in enumerate(timestamps)}

    st_idx = df["id_uni"].map(st_to_idx).to_numpy(dtype=np.int64)
    ts_idx = df["timestamp"].map(ts_to_idx).to_numpy(dtype=np.int64)
    valid_t2 = df["is_valid_tier2"].astype(bool).to_numpy()

    t1_mat = np.zeros((len(stations), n_ts), dtype=bool)
    t2_mat = np.zeros((len(stations), n_ts), dtype=bool)
    t1_arr = np.asarray(t1_flags, dtype=bool) & valid_t2
    t2_arr = np.asarray(t2_flags, dtype=bool) & valid_t2
    t1_mat[st_idx[t1_arr], ts_idx[t1_arr]] = True
    t2_mat[st_idx[t2_arr], ts_idx[t2_arr]] = True

    ev_masks: list[tuple[np.ndarray, np.ndarray]] = []
    for ev in catalog_df.itertuples(index=False):
        t_sel = np.flatnonzero(
            (timestamps >= pd.Timestamp(ev.start_timestamp))
            & (timestamps <= pd.Timestamp(ev.end_timestamp))
        )
        tset = _parse_station_filter(ev.target_stations, stations)
        s_sel = np.array([st_to_idx[s] for s in sorted(tset)], dtype=np.int64)
        ev_masks.append((s_sel, t_sel))

    obs_t1 = sum(int(t1_mat[np.ix_(s, t)].any()) for s, t in ev_masks if len(t) > 0)
    obs_t2 = sum(int(t2_mat[np.ix_(s, t)].any()) for s, t in ev_masks if len(t) > 0)

    n_shifts = max(1, n_days - 1)
    hits_t1 = np.empty(n_shifts, dtype=np.int64)
    hits_t2 = np.empty(n_shifts, dtype=np.int64)
    for k, d_shift in enumerate(range(1, n_shifts + 1)):
        sh = d_shift * 24
        hits_t1[k] = sum(
            int(t1_mat[np.ix_(s, (t - sh) % n_ts)].any()) for s, t in ev_masks if len(t) > 0
        )
        hits_t2[k] = sum(
            int(t2_mat[np.ix_(s, (t - sh) % n_ts)].any()) for s, t in ev_masks if len(t) > 0
        )

    return {
        "n_day_shifts": int(n_shifts),
        "observed_t1_hits": int(obs_t1),
        "day_shift_t1_mean": round(float(hits_t1.mean()), 2),
        "day_shift_t1_p95": round(float(np.percentile(hits_t1, 95)), 2),
        "day_shift_p_value_t1": round(float((np.sum(hits_t1 >= obs_t1) + 1) / (n_shifts + 1)), 4),
        "observed_t2_hits": int(obs_t2),
        "day_shift_t2_mean": round(float(hits_t2.mean()), 2),
        "day_shift_t2_p95": round(float(np.percentile(hits_t2, 95)), 2),
        "day_shift_p_value_t2": round(float((np.sum(hits_t2 >= obs_t2) + 1) / (n_shifts + 1)), 4),
    }


def compute_volume_drift_and_ferragosto(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_scores_sys: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, int]]:
    """Calcola variazioni volume medio valido (spira/giorno/ora) e qualità Ferragosto."""
    val_v = val_df[val_df["is_valid_tier1"].astype(bool)]
    test_v = test_df[test_df["is_valid_tier1"].astype(bool)]
    val_grp = val_v.groupby(["id_uni", "day_of_week", "hour"])["flow_clean"].mean()

    drift: dict[str, float] = {}
    for label, months in [
        ("jul_pct", [7]),
        ("aug_pct", [8]),
        ("jul_aug_pct", [7, 8]),
        ("sep_pct", [9]),
        ("test_all_pct", [7, 8, 9]),
    ]:
        sub_v = test_v[test_v["timestamp"].dt.month.isin(months)]
        t_grp = sub_v.groupby(["id_uni", "day_of_week", "hour"])["flow_clean"].mean()
        joined = pd.concat([val_grp.rename("val"), t_grp.rename("test")], axis=1).dropna()
        drift[label] = round(float((joined["test"].sum() / joined["val"].sum() - 1.0) * 100.0), 1)

    ferr_mask = (test_df["date"] == "2025-08-15") & test_scores_sys["is_tier2_alert"].astype(bool)
    ferr_q = {
        str(k): int(v) for k, v in test_df.loc[ferr_mask, "quality_status"].value_counts().items()
    }
    return drift, ferr_q


def use_first_utc_hour_weather(train_df: pd.DataFrame) -> pd.DataFrame:
    """Sostituisce il meteo aggregato dell'ora doppia con quello della sola prima ora UTC."""
    hours = AUTUMN_DST_UTC_HOURS
    aggregated = hours.agg(
        {
            "temperature_2m": "mean",
            "wind_speed_10m": "mean",
            "precipitation": "sum",
            "rain": "sum",
            "snowfall": "sum",
            "weather_code": "max",
        }
    )
    out = train_df.copy()
    mask = out["timestamp"] == AUTUMN_DST_HOUR
    if not mask.any():
        raise ValueError(f"Ora {AUTUMN_DST_HOUR} assente nel Training.")
    for col in hours.columns:
        if not np.allclose(out.loc[mask, col].astype(float), float(aggregated[col])):
            raise ValueError(
                f"{col} alle {AUTUMN_DST_HOUR} non coincide con l'aggregazione delle due ore UTC: "
                "i dati meteo sono cambiati, aggiornare AUTUMN_DST_UTC_HOURS."
            )
        out.loc[mask, col] = hours[col].iloc[0]
    # Stesse soglie di src/preprocessing.py
    out.loc[mask, "is_rain"] = bool(hours["precipitation"].iloc[0] >= 0.2)
    out.loc[mask, "is_heavy_rain"] = bool(hours["precipitation"].iloc[0] >= 2.0)
    return out


def compute_autumn_dst_sensitivity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    *,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Verifica la sensibilità di OCS LightGBM vs HistGBM sulla sola ora 2024-10-27 02:00."""
    # Costruisce test perturbato sintetico (identico a run_full_phase3_evaluation)
    test_pert, syn_labels = inject_synthetic_anomalies(test_df, train_df, seed=random_state + 100)
    warmup_cutoff = test_df["timestamp"].min() - pd.Timedelta(days=35)
    warmup_tail = val_df[val_df["timestamp"] >= warmup_cutoff].copy()
    warmup_tail["_is_t"] = False
    tp = test_pert.copy()
    tp["_is_t"] = True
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
    comb = pd.concat([warmup_tail, tp], ignore_index=True).drop(
        columns=[c for c in lag_cols if c in warmup_tail.columns]
    )
    comb = add_causal_features(comb)
    test_pert = (
        comb[comb["_is_t"]]
        .drop(columns=["_is_t"])
        .sort_values(["id_uni", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )

    train_alt = use_first_utc_hour_weather(train_df)

    all_stations = sorted(int(s) for s in test_df["id_uni"].unique())
    out: dict[str, Any] = {}
    for label, tr in [
        ("published_mean_sum", train_df),
        ("alt_single_utc_hour_2024_10_27_02", train_alt),
    ]:
        res_pair: dict[str, Any] = {}
        for backend in ("lightgbm", "hist_gbm"):
            det = ForecastResidualDetector(backend=backend, random_state=random_state).fit(tr)
            tau1, tau2 = _calibrate_scalar_thresholds_on_val(val_df, det.score(val_df))
            sc_t = det.score(test_df)
            sc_p = det.score(test_pert)
            m_syn = evaluate_detector_on_synthetic(test_pert, sc_p, syn_labels)
            sc_ev = sc_t.copy()
            sc_ev["is_tier1_alert"] = (
                test_df["is_valid_tier1"].astype(bool)
                & sc_ev["anomaly_score"].notna()
                & (sc_ev["anomaly_score"] >= tau1)
            )
            sc_ev["is_tier2_alert"] = (
                test_df["is_valid_tier2"].astype(bool)
                & sc_ev["anomaly_score"].notna()
                & (sc_ev["anomaly_score"] >= tau2)
            )
            _, ev_sum = evaluate_real_events_catalog(
                test_df,
                sc_ev,
                catalog_df,
                tier1_flag_col="is_tier1_alert",
                tier2_flag_col="is_tier2_alert",
            )
            t1_m = sc_ev["is_tier1_alert"].to_numpy(dtype=bool)
            st_cnt = test_df.loc[t1_m, "id_uni"].value_counts().reindex(all_stations, fill_value=0)
            gini = compute_gini(st_cnt.to_numpy())
            jacc = _compute_baseline_sensitivity(test_df, sc_t, tau_t1=tau1)
            mean_ev_rec = float(np.nanmean(list(m_syn["event_recall_by_type_t2"].values())))
            ocs = compute_operational_composite_score(
                f05_tier1=m_syn["f05_tier1"],
                pr_auc=m_syn["pr_auc"],
                mean_event_recall_tier2=mean_ev_rec,
                real_event_recall_tier2=ev_sum["event_recall_tier2"],
                jaccard_stability=jacc,
                station_gini=gini,
                sensor_health_leaked=0,
                ferragosto_alert_ratio=ev_sum["ferragosto_t2_rate_vs_mean"],
            )["ocs"]
            res_pair[backend] = {
                "ocs": ocs,
                "real_events_t2_hits": f"{ev_sum['n_detected_tier2']}/{ev_sum['n_events_total']}",
            }
        out[label] = res_pair
    return out


def run_all_diagnostics(
    panel_path: Path | None = None,
    catalog_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    panel_path = panel_path or (DATA_PROCESSED_DIR / "traffic_panel_20_stations.parquet")
    catalog_path = catalog_path or (DOCS_DIR / "real_events_catalog_test_2025.csv")
    output_path = output_path or (RESULTS_DIR / "evaluation" / "diagnostics_summary.json")

    panel = pd.read_parquet(panel_path)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)
    test_df = panel[panel["split"] == "test"].copy().reset_index(drop=True)
    catalog_df = pd.read_csv(catalog_path)

    # Fit modelli esclusivamente su Training (identico a src/evaluation.py)
    b1 = RobustSeasonalMADDetector().fit(train_df)
    b2_if = IsolationForestDetector(random_state=RANDOM_SEED).fit(train_df)
    b2_lof = LocalOutlierFactorDetector(random_state=RANDOM_SEED).fit(train_df)
    b3_lgb = ForecastResidualDetector(backend="lightgbm", random_state=RANDOM_SEED).fit(train_df)
    b3_hgb = ForecastResidualDetector(backend="hist_gbm", random_state=RANDOM_SEED).fit(train_df)

    val_b1 = b1.score(val_df)
    val_lgb = b3_lgb.score(val_df)
    test_b1 = b1.score(test_df)
    test_if = b2_if.score(test_df)
    test_lof = b2_lof.score(test_df)
    test_lgb = b3_lgb.score(test_df)
    test_hgb = b3_hgb.score(test_df)

    base_cfg = IntegratedSystemConfig(
        fusion_mode="anchored_blend",
        delta_half=100.0,
        collective_weight_in_tier2=0.50,
        tier1_daily_budget=1.8,
        tier2_daily_budget=9.0,
        collective_daily_budget=2.5,
        random_state=RANDOM_SEED,
    )
    sys_pub = IntegratedTrafficAnomalySystem(
        base_cfg, seasonal_detector=b1, forecast_detector=b3_lgb
    )
    sys_pub._is_fitted = True
    sys_pub.calibrate_thresholds_from_base_scores(val_df, val_b1, val_lgb)
    test_sys = sys_pub.score_from_base_scores(test_df, test_b1, test_lgb)

    # 1) Day-shift esatto per tutti i 6 modelli
    day_shift_by_model: dict[str, Any] = {}
    for m_name, det, sc_t in [
        ("baseline1_seasonal_mad", b1, test_b1),
        ("baseline2_isolation_forest", b2_if, test_if),
        ("baseline2_lof", b2_lof, test_lof),
        ("baseline3_lightgbm", b3_lgb, test_lgb),
        ("baseline3_hist_gbm", b3_hgb, test_hgb),
    ]:
        tau1, tau2 = _calibrate_scalar_thresholds_on_val(val_df, det.score(val_df))
        t1_f = (
            test_df["is_valid_tier1"].astype(bool)
            & sc_t["anomaly_score"].notna()
            & (sc_t["anomaly_score"] >= tau1)
        ).to_numpy()
        t2_f = (
            test_df["is_valid_tier2"].astype(bool)
            & sc_t["anomaly_score"].notna()
            & (sc_t["anomaly_score"] >= tau2)
        ).to_numpy()
        day_shift_by_model[m_name] = compute_exact_day_shift_baseline(
            test_df, t1_f, t2_f, catalog_df
        )
    day_shift_by_model["integrated_tier1_tier2"] = compute_exact_day_shift_baseline(
        test_df,
        test_sys["is_tier1_alert"].to_numpy(dtype=bool),
        test_sys["is_tier2_alert"].to_numpy(dtype=bool),
        catalog_df,
    )

    # 2) Ablazione controfattuale sul Test (ricalibrando soglie SOLO su Validation)
    cf_specs = [
        ("published", base_cfg),
        ("no_damping", replace(base_cfg, delta_half=0.0)),
        ("no_collective", replace(base_cfg, collective_weight_in_tier2=0.0)),
        (
            "no_damping_no_collective",
            replace(base_cfg, delta_half=0.0, collective_weight_in_tier2=0.0),
        ),
    ]
    cf_rows: list[dict[str, Any]] = []
    for label, cfg in cf_specs:
        sys_c = IntegratedTrafficAnomalySystem(cfg, seasonal_detector=b1, forecast_detector=b3_lgb)
        sys_c._is_fitted = True
        sys_c.calibrate_thresholds_from_base_scores(val_df, val_b1, val_lgb)
        sc_c = sys_c.score_from_base_scores(test_df, test_b1, test_lgb)
        _, ev_f = evaluate_real_events_catalog(
            test_df,
            sc_c,
            catalog_df,
            tier1_flag_col="is_tier1_alert",
            tier2_flag_col="is_tier2_alert",
        )
        _, ev_m = evaluate_real_events_catalog(
            test_df, sc_c, catalog_df, tier1_daily_budget=2.0, tier2_daily_budget=10.0
        )
        cf_rows.append(
            {
                "variant": label,
                "real_events_t2_hits": f"{ev_f['n_detected_tier2']}/{ev_f['n_events_total']}",
                "real_events_t2_matched": f"{ev_m['n_detected_tier2']}/{ev_m['n_events_total']}",
                "ferragosto_t2_rate_vs_mean": ev_f["ferragosto_t2_rate_vs_mean"],
            }
        )
    # Riferimento LightGBM nella stessa tabella
    tau1_lgb, tau2_lgb = _calibrate_scalar_thresholds_on_val(val_df, val_lgb)
    sc_lgb_ev = test_lgb.copy()
    sc_lgb_ev["is_tier1_alert"] = (
        test_df["is_valid_tier1"].astype(bool)
        & sc_lgb_ev["anomaly_score"].notna()
        & (sc_lgb_ev["anomaly_score"] >= tau1_lgb)
    )
    sc_lgb_ev["is_tier2_alert"] = (
        test_df["is_valid_tier2"].astype(bool)
        & sc_lgb_ev["anomaly_score"].notna()
        & (sc_lgb_ev["anomaly_score"] >= tau2_lgb)
    )
    _, ev_lgb_f = evaluate_real_events_catalog(
        test_df,
        sc_lgb_ev,
        catalog_df,
        tier1_flag_col="is_tier1_alert",
        tier2_flag_col="is_tier2_alert",
    )
    _, ev_lgb_m = evaluate_real_events_catalog(
        test_df, test_lgb, catalog_df, tier1_daily_budget=2.0, tier2_daily_budget=10.0
    )
    cf_rows.append(
        {
            "variant": "baseline3_lightgbm",
            "real_events_t2_hits": f"{ev_lgb_f['n_detected_tier2']}/{ev_lgb_f['n_events_total']}",
            "real_events_t2_matched": (
                f"{ev_lgb_m['n_detected_tier2']}/{ev_lgb_m['n_events_total']}"
            ),
            "ferragosto_t2_rate_vs_mean": ev_lgb_f["ferragosto_t2_rate_vs_mean"],
        }
    )

    # 3) Drift volumetrico e Ferragosto quality breakdown
    volume_drift, ferr_q = compute_volume_drift_and_ferragosto(val_df, test_df, test_sys)

    # 4) Sensibilità 1 ora DST autunnale 2024-10-27 02:00
    dst_sens = compute_autumn_dst_sensitivity(train_df, val_df, test_df, catalog_df)

    summary = {
        "day_shift_random_baseline": day_shift_by_model,
        "counterfactual_tier2_ablation": cf_rows,
        "volume_drift_vs_validation_matched_mean_pct": volume_drift,
        "ferragosto_t2_quality_breakdown": ferr_q,
        "autumn_dst_hour_ocs_sensitivity": dst_sens,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = run_all_diagnostics()
    print(json.dumps(res, indent=2, ensure_ascii=False))
