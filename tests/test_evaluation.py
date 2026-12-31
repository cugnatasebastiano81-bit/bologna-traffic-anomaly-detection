"""Test unitari offline per il protocollo di valutazione e la metrica OCS (src.evaluation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ensemble import IntegratedSystemConfig, IntegratedTrafficAnomalySystem
from src.evaluation import (
    _compute_baseline_sensitivity,
    compute_gini,
    compute_operational_composite_score,
    evaluate_real_events_catalog,
    evaluate_real_events_random_baseline,
    run_sensitivity_analysis,
)
from src.models import evaluate_detector_on_synthetic, inject_synthetic_anomalies
from src.preprocessing import add_causal_features


def test_gini_bounds_uniform_vs_concentrated() -> None:
    """Gini = 0 per distribuzione uniforme e vicino a 1 per concentrazione su una sola spira."""
    uniform = np.full(20, 10.0)
    concentrated = np.array([0.0] * 19 + [200.0])
    assert np.isclose(compute_gini(uniform), 0.0)
    assert compute_gini(concentrated) > 0.90


def test_operational_composite_score_health_gate_and_monotonicity() -> None:
    """OCS è 0 se sensor_health_leaked > 0 e penalizza esplosioni su Ferragosto."""
    good = compute_operational_composite_score(
        f05_tier1=0.35,
        pr_auc=0.25,
        mean_event_recall_tier2=0.80,
        real_event_recall_tier2=0.75,
        jaccard_stability=0.80,
        station_gini=0.25,
        sensor_health_leaked=0,
        ferragosto_alert_ratio=1.2,
    )
    leaked = compute_operational_composite_score(
        f05_tier1=0.35,
        pr_auc=0.25,
        mean_event_recall_tier2=0.80,
        real_event_recall_tier2=0.75,
        jaccard_stability=0.80,
        station_gini=0.25,
        sensor_health_leaked=1,
        ferragosto_alert_ratio=1.2,
    )
    ferr_bad = compute_operational_composite_score(
        f05_tier1=0.35,
        pr_auc=0.25,
        mean_event_recall_tier2=0.80,
        real_event_recall_tier2=0.75,
        jaccard_stability=0.80,
        station_gini=0.25,
        sensor_health_leaked=0,
        ferragosto_alert_ratio=9.0,
    )
    assert 0.0 < good["ocs"] <= 1.0
    assert leaked["ocs"] == 0.0
    assert ferr_bad["ocs"] < good["ocs"]


def test_real_events_catalog_matching_and_sensitivity_analysis() -> None:
    """Verifica il matching spazio-temporale sugli eventi reali e la sensitivity Jaccard."""
    ts = pd.date_range("2025-08-14 00:00:00", periods=48, freq="h")
    rows = []
    for st in (91, 332):
        for t in ts:
            rows.append(
                {
                    "id_uni": st,
                    "nome_via": f"VIA {st}",
                    "stratum": "eventi",
                    "timestamp": t,
                    "date": t.strftime("%Y-%m-%d"),
                    "day_regime": "festivo" if t.day == 15 else "agosto_feriale",
                    "is_valid_tier1": True,
                    "is_valid_tier2": True,
                    "is_sensor_health_issue": False,
                    "flow_clean": 500.0,
                }
            )
    df = pd.DataFrame(rows)

    seas_sc = pd.DataFrame(
        {"signed_z": np.zeros(len(df)), "expected_flow": np.full(len(df), 500.0)}
    )
    lgb_sc = pd.DataFrame({"signed_z": np.zeros(len(df)), "expected_flow": np.full(len(df), 500.0)})
    # Inietta un forte evento su spira 91 il 2025-08-14 21:00
    hit_idx = df[(df["id_uni"] == 91) & (df["timestamp"] == "2025-08-14 21:00:00")].index[0]
    df.loc[hit_idx, "flow_clean"] = 1800.0
    seas_sc.loc[hit_idx, "signed_z"] = 12.0
    lgb_sc.loc[hit_idx, "signed_z"] = 14.0

    cfg = IntegratedSystemConfig(
        tau_tier1=5.0,
        tau_tier1_escalation=3.5,
        tau_tier2=3.0,
        tau_collective=3.5,
    )
    sys_m = IntegratedTrafficAnomalySystem(cfg)
    scored = sys_m.score_from_base_scores(df, seas_sc, lgb_sc)

    catalog = pd.DataFrame(
        [
            {
                "event_id": "E1",
                "event_name": "Concerto test",
                "category": "concert",
                "start_timestamp": "2025-08-14 20:00:00",
                "end_timestamp": "2025-08-14 23:00:00",
                "expected_direction": "spike",
                "target_stations": "91",
                "target_strata": "eventi",
                "source_note": "test",
            },
            {
                "event_id": "E2",
                "event_name": "Evento non rilevato",
                "category": "trade_fair",
                "start_timestamp": "2025-08-15 10:00:00",
                "end_timestamp": "2025-08-15 14:00:00",
                "expected_direction": "any",
                "target_stations": "332",
                "target_strata": "eventi",
                "source_note": "test",
            },
        ]
    )

    ev_tbl, ev_sum = evaluate_real_events_catalog(
        df,
        scored,
        catalog,
        tier1_flag_col="is_tier1_alert",
        tier2_flag_col="is_tier2_alert",
    )
    assert ev_sum["n_detected_tier1"] == 1
    assert ev_sum["n_detected_tier2"] == 1
    assert bool(ev_tbl.loc[ev_tbl["event_id"] == "E1", "detected_tier1"].iloc[0])
    assert not bool(ev_tbl.loc[ev_tbl["event_id"] == "E2", "detected_tier2"].iloc[0])

    sens_df, sens_sum = run_sensitivity_analysis(df, seas_sc, lgb_sc, cfg)
    assert len(sens_df) == 9
    assert sens_sum["mean_jaccard_tier1_local"] == 1.0
    assert sens_sum["mean_jaccard_tier1_tau10"] == 1.0


def test_ocs_exact_value_and_ferragosto_penalty_branch() -> None:
    """Verifica il valore numerico esatto dell'OCS con e senza penalità Ferragosto (> 3x)."""
    # Senza penalità (ferr <= 3.0)
    res_no_pen = compute_operational_composite_score(
        f05_tier1=0.40,
        pr_auc=0.30,
        mean_event_recall_tier2=0.80,
        real_event_recall_tier2=0.60,
        jaccard_stability=0.80,
        station_gini=0.40,
        sensor_health_leaked=0,
        ferragosto_alert_ratio=2.0,
    )
    # 0.35*0.40 + 0.25*(0.5*0.30 + 0.5*0.80) + 0.25*0.60 + 0.15*(0.5*0.80 + 0.5*0.60)
    # = 0.14 + 0.1375 + 0.15 + 0.105 = 0.5325
    assert res_no_pen["ocs"] == 0.5325

    # Con penalità Ferragosto 6.2x -> max(0.5, 3.0 / 6.2) = 0.5 -> real_term = 0.30
    res_pen = compute_operational_composite_score(
        f05_tier1=0.40,
        pr_auc=0.30,
        mean_event_recall_tier2=0.80,
        real_event_recall_tier2=0.60,
        jaccard_stability=0.80,
        station_gini=0.40,
        sensor_health_leaked=0,
        ferragosto_alert_ratio=6.2,
    )
    # 0.14 + 0.1375 + 0.075 + 0.105 = 0.4575
    assert res_pen["real_events_component"] == 0.3
    assert res_pen["ocs"] == 0.4575


def test_jaccard_tau10_symmetry_between_integrated_and_baseline() -> None:
    """Verifica che Jaccard ±10% sia calcolato con definizione identica per sistema e baseline."""
    ts = pd.date_range("2025-07-01 00:00:00", periods=40, freq="h")
    df = pd.DataFrame(
        {
            "id_uni": [13] * 40,
            "timestamp": ts,
            "date": ts.strftime("%Y-%m-%d"),
            "flow_clean": [500.0] * 40,
            "is_valid_tier1": [True] * 40,
            "is_valid_tier2": [True] * 40,
            "is_sensor_health_issue": [False] * 40,
        }
    )
    z_vals = np.linspace(0.0, 10.0, 40)
    seas_sc = pd.DataFrame({"signed_z": z_vals, "expected_flow": np.zeros(40)})
    lgb_sc = pd.DataFrame({"signed_z": z_vals, "expected_flow": np.zeros(40)})

    cfg = IntegratedSystemConfig(
        delta_half=0.0,
        network_min_stations=99,  # disattiva escalation multi-spira per confronto 1:1
        tau_tier1=5.0,
        tau_tier1_escalation=5.0,
        tau_tier2=3.0,
        tau_collective=5.0,
    )
    sys_m = IntegratedTrafficAnomalySystem(cfg)
    scored_sys = sys_m.score_from_base_scores(df, seas_sc, lgb_sc)

    _, sens_sum = run_sensitivity_analysis(df, seas_sc, lgb_sc, cfg)
    base_like = pd.DataFrame({"anomaly_score": scored_sys["tier1_score"]})
    j_base = round(_compute_baseline_sensitivity(df, base_like, tau_t1=5.0), 4)
    assert sens_sum["mean_jaccard_tier1_tau10"] == j_base


def test_real_events_expected_direction_and_random_baseline() -> None:
    """Verifica filtro expected_direction e baseline casuale a shift circolari."""
    ts = pd.date_range("2025-08-01 00:00:00", periods=240, freq="h")
    df = pd.DataFrame(
        {
            "id_uni": [91] * len(ts),
            "nome_via": ["VIALE TOGLIATTI"] * len(ts),
            "stratum": ["tangenziale"] * len(ts),
            "timestamp": ts,
            "date": ts.strftime("%Y-%m-%d"),
            "day_regime": ["agosto_feriale"] * len(ts),
            "is_valid_tier1": [True] * len(ts),
            "is_valid_tier2": [True] * len(ts),
            "flow_clean": [500.0] * len(ts),
        }
    )
    sc = pd.DataFrame(
        {
            "anomaly_score": np.zeros(len(ts)),
            "signed_z": np.zeros(len(ts)),
            "expected_flow": np.full(len(ts), 500.0),
            "is_tier1_alert": np.zeros(len(ts), dtype=bool),
            "is_tier2_alert": np.zeros(len(ts), dtype=bool),
        }
    )
    # Alert con segno negativo durante evento atteso "spike": match non direzionale ma non dir!
    sc.loc[20, ["anomaly_score", "signed_z", "is_tier2_alert"]] = [6.0, -6.0, True]
    catalog = pd.DataFrame(
        [
            {
                "event_id": "E_SPIKE",
                "event_name": "Concerto",
                "category": "concert",
                "start_timestamp": str(ts[19]),
                "end_timestamp": str(ts[22]),
                "expected_direction": "spike",
                "target_stations": "91",
                "target_strata": "tangenziale",
                "source_note": "test",
            }
        ]
    )
    ev_tbl, ev_sum = evaluate_real_events_catalog(
        df, sc, catalog, tier1_flag_col="is_tier1_alert", tier2_flag_col="is_tier2_alert"
    )
    assert ev_sum["n_detected_tier2"] == 1
    assert ev_sum["n_detected_tier2_dir"] == 0
    assert bool(ev_tbl.loc[0, "detected_tier2_dir"]) is False

    rb = evaluate_real_events_random_baseline(
        df,
        sc["is_tier1_alert"].to_numpy(),
        sc["is_tier2_alert"].to_numpy(),
        catalog,
        n_permutations=200,
        seed=42,
    )
    assert rb["observed_t2_hits"] == 1
    assert 0.0 <= rb["random_t2_mean"] <= 1.0
    assert 0.0 < rb["p_value_t2"] <= 1.0


def test_synthetic_frozen_override_daytime_filter_and_val_warmup() -> None:
    """Verifica valutazione sintetica con soglie congelate, filtro 06-22 e warm-up da Validation."""
    ts_all = pd.date_range("2025-05-01 00:00:00", periods=24 * 60, freq="h")
    df_all = pd.DataFrame(
        {
            "id_uni": 13,
            "timestamp": ts_all,
            "date": ts_all.strftime("%Y-%m-%d"),
            "hour": ts_all.hour,
            "day_of_week": ts_all.day_of_week,
            "is_weekend": ts_all.day_of_week >= 5,
            "day_regime": np.where(ts_all.day_of_week >= 5, "weekend", "feriale"),
            "is_valid_tier1": True,
            "is_valid_tier2": True,
            "flow_clean": 300.0 + 100.0 * np.sin(2.0 * np.pi * ts_all.hour / 24.0),
        }
    )
    df_all = add_causal_features(df_all)
    val_tail = df_all.iloc[: 24 * 40].copy().reset_index(drop=True)
    test_part = df_all.iloc[24 * 40 :].copy().reset_index(drop=True)

    pert, labels = inject_synthetic_anomalies(
        test_part,
        val_tail,
        n_partial_drops=2,
        n_moderate_spikes=2,
        n_collective_plateaus=1,
        n_contextual_swaps=1,
        seed=42,
    )
    # Warm-up dalla coda di val_tail: la prima ora del test ha flow_lag_1h non NaN!
    assert pd.notna(pert.loc[0, "flow_lag_1h"])
    assert pert.loc[0, "flow_lag_1h"] == val_tail.iloc[-1]["flow_clean"]

    # Score perfetti sulle ore iniettate + un falso picco notturno alle 03:00
    scores = pd.DataFrame({"anomaly_score": np.where(labels["is_injected"], 8.0, 0.5)})
    night_idx = pert[pert["hour"] == 3].index[0]
    scores.loc[night_idx, "anomaly_score"] = 10.0

    m_all = evaluate_detector_on_synthetic(pert, scores, labels)
    m_day = evaluate_detector_on_synthetic(pert, scores, labels, hour_range=(6, 22))
    frozen_mask = (scores["anomaly_score"] >= 7.0).to_numpy()
    m_frz = evaluate_detector_on_synthetic(
        pert, scores, labels, pred_t1_override=frozen_mask, pred_t2_override=frozen_mask
    )
    # Eliminando la fascia 00-05 il falso picco alle 03:00 scompare -> PR-AUC diurno = 1.0
    assert m_day["pr_auc"] > m_all["pr_auc"]
    assert m_day["pr_auc"] == 1.0
    assert m_frz["precision_tier1"] > m_all["precision_tier1"]


def test_phase3_evaluation_uses_homogeneous_tau10_jaccard_not_local_in_ocs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verifica che run_full_phase3_evaluation usi Jaccard tau10 omogeneo nell'OCS, non local."""
    import src.evaluation as ev_mod
    from tests.test_models import _make_synthetic_panel

    panel = _make_synthetic_panel(n_train_days=25, n_val_days=36, n_stations=2)
    # Crea anche uno split test sintetico di 6 giorni contiguo a val (val > 35g come nel reale)
    val_part = panel[panel["split"] == "val"].copy()
    val_tail6 = val_part[
        val_part["timestamp"]
        >= val_part["timestamp"].max() - pd.Timedelta(days=6) + pd.Timedelta(hours=1)
    ].copy()
    test_part = val_tail6.copy()
    test_part["timestamp"] = test_part["timestamp"] + pd.Timedelta(days=6)
    test_part["date"] = test_part["timestamp"].dt.strftime("%Y-%m-%d")
    test_part["split"] = "test"
    full_panel = pd.concat([panel, test_part], ignore_index=True)

    panel_path = tmp_path / "mini_panel.parquet"
    full_panel.to_parquet(panel_path, index=False)

    t0 = test_part["timestamp"].min()
    cat_path = tmp_path / "mini_catalog.csv"
    pd.DataFrame(
        [
            {
                "event_id": "EV1",
                "event_name": "Evento test",
                "category": "concert",
                "start_timestamp": str(t0 + pd.Timedelta(hours=10)),
                "end_timestamp": str(t0 + pd.Timedelta(hours=16)),
                "expected_direction": "any",
                "target_stations": "ALL",
                "target_strata": "ALL",
                "source_note": "test",
            }
        ]
    ).to_csv(cat_path, index=False)

    # Forza valori chiaramente distinti fra tau10 (0.50) e local (0.95) in run_sensitivity_analysis
    orig_sens = ev_mod.run_sensitivity_analysis

    def _patched_sens(*args, **kwargs):
        sens_df, sens_sum = orig_sens(*args, **kwargs)
        sens_sum = dict(sens_sum)
        sens_sum["mean_jaccard_tier1_tau10"] = 0.50
        sens_sum["mean_jaccard_tier1_local"] = 0.95
        return sens_df, sens_sum

    # Velocizza i regressori solo per il test unitario
    orig_fc = ev_mod.ForecastResidualDetector

    def _fast_fc(*args, **kwargs):
        kwargs.setdefault("n_cv_folds", 2)
        kwargs.setdefault(
            "model_params",
            {"n_estimators": 10, "num_leaves": 7, "min_child_samples": 5, "n_jobs": 1}
            if kwargs.get("backend", "lightgbm") == "lightgbm"
            else {"max_iter": 10, "max_leaf_nodes": 7},
        )
        return orig_fc(*args, **kwargs)

    monkeypatch.setattr(ev_mod, "run_sensitivity_analysis", _patched_sens)
    monkeypatch.setattr(ev_mod, "ForecastResidualDetector", _fast_fc)

    summary = ev_mod.run_full_phase3_evaluation(
        panel_path=panel_path,
        catalog_path=cat_path,
        system_dir=tmp_path / "sys",
        eval_dir=tmp_path / "eval",
    )
    sys_row = next(r for r in summary["final_comparison"] if r["model"] == "integrated_tier1_tier2")
    # Se qualcuno rimettesse mean_jaccard_tier1_local (0.95), questo assert fallirebbe subito!
    assert sys_row["jaccard_stability"] == 0.50
    expected_ocs = compute_operational_composite_score(
        f05_tier1=sys_row["syn_f05_tier1"],
        pr_auc=sys_row["syn_pr_auc"],
        mean_event_recall_tier2=sys_row["syn_mean_ev_recall_t2"],
        real_event_recall_tier2=sys_row["real_events_t2_recall"],
        jaccard_stability=0.50,
        station_gini=sys_row["station_gini_t1"],
        sensor_health_leaked=sys_row["sensor_health_leaked"],
        ferragosto_alert_ratio=sys_row["ferragosto_t2_rate_vs_mean"],
    )["ocs"]
    assert sys_row["ocs_composite"] == expected_ocs
