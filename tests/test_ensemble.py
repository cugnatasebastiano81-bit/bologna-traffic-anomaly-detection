"""Test unitari offline, anti-eco, causalità e anti-leakage per src.ensemble (Fase 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ensemble import (
    IntegratedSystemConfig,
    IntegratedTrafficAnomalySystem,
    extract_sensor_health_incidents,
    extract_tier2_event_digest,
)
from src.models import ForecastResidualDetector, RobustSeasonalMADDetector
from tests.test_models import _make_synthetic_panel


def _build_fast_integrated_system(
    config: IntegratedSystemConfig | None = None,
) -> IntegratedTrafficAnomalySystem:
    cfg = config or IntegratedSystemConfig(random_state=42)
    lgb_fast = ForecastResidualDetector(
        backend="lightgbm",
        n_cv_folds=2,
        random_state=42,
        model_params={
            "n_estimators": 30,
            "num_leaves": 15,
            "min_child_samples": 10,
            "n_jobs": 1,
        },
    )
    return IntegratedTrafficAnomalySystem(
        config=cfg,
        seasonal_detector=RobustSeasonalMADDetector(),
        forecast_detector=lgb_fast,
    )


def test_integrated_system_rejects_leakage_in_fit_and_calibration() -> None:
    """fit() rifiuta val/test e calibrate_thresholds() rifiuta test."""
    panel = _make_synthetic_panel(n_train_days=25, n_val_days=6, n_stations=2)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)

    sys_model = _build_fast_integrated_system()
    with pytest.raises(ValueError, match="Leakage"):
        sys_model.fit(panel)

    sys_model.fit(train_df)
    fake_test = val_df.copy()
    fake_test["split"] = "test"
    with pytest.raises(ValueError, match="Leakage"):
        sys_model.calibrate_thresholds(fake_test)


def test_anti_echo_suppression_kills_rebound_false_alarm() -> None:
    """Un falso eco LightGBM (z_lgb=-35, z_seas=+0.5) viene azzerato dalla fusione anti-eco."""
    ts = pd.date_range("2025-05-01 00:00:00", periods=6, freq="h")
    df = pd.DataFrame(
        {
            "id_uni": [658] * 6,
            "timestamp": ts,
            "date": ts.strftime("%Y-%m-%d"),
            "flow_clean": [30.0, 243.0, 32.0, 35.0, 800.0, 200.0],
            "is_valid_tier1": [True] * 6,
            "is_valid_tier2": [True] * 6,
            "is_sensor_health_issue": [False] * 6,
        }
    )
    seas_sc = pd.DataFrame(
        {
            "signed_z": [0.2, 35.0, 0.5, 0.1, 0.0, -8.0],
            "expected_flow": [28.0, 24.0, 29.0, 34.0, 800.0, 900.0],
        }
    )
    lgb_sc = pd.DataFrame(
        {
            "signed_z": [0.1, 40.0, -35.0, 0.2, 0.0, -8.5],
            "expected_flow": [29.0, 24.0, 260.0, 33.0, 800.0, 920.0],
        }
    )

    sys_model = IntegratedTrafficAnomalySystem(IntegratedSystemConfig(delta_half=80.0))
    scored = sys_model.score_from_base_scores(df, seas_sc, lgb_sc)

    # Ora 1 (picco vero concordante): score molto alto
    assert float(scored.loc[1, "point_score"]) > 20.0
    # Ora 2 (eco falso: z_lgb=-35, z_seas=+0.5): score quasi nullo!
    assert float(scored.loc[2, "point_score"]) < 0.2
    # Ora 5 (crollo diurno reale concordante -700 veicoli): score molto alto!
    assert float(scored.loc[5, "point_score"]) > 6.5


def test_collective_module_detects_sustained_plateau_causally() -> None:
    """Il modulo collettivo cattura un plateau persistente di 4h senza guardare il futuro."""
    ts = pd.date_range("2025-05-02 06:00:00", periods=10, freq="h")
    df = pd.DataFrame(
        {
            "id_uni": [13] * 10,
            "timestamp": ts,
            "date": ts.strftime("%Y-%m-%d"),
            "flow_clean": [900.0, 900.0, 500.0, 480.0, 490.0, 510.0, 900.0, 900.0, 900.0, 900.0],
            "is_valid_tier1": [True] * 10,
            "is_valid_tier2": [True] * 10,
            "is_sensor_health_issue": [False] * 10,
        }
    )
    # Plateau moderato su ore 2..5: ogni singola ora è moderata ma persistente (z_seas ~ -3.2)
    seas_sc = pd.DataFrame(
        {
            "signed_z": [0.1, -0.2, -3.2, -3.4, -3.1, -3.0, 0.2, 0.0, 0.1, -0.1],
            "expected_flow": [900.0] * 10,
        }
    )
    # LightGBM si adatta leggermente sulle ore 3..5 tramite flow_lag_1h
    lgb_sc = pd.DataFrame(
        {
            "signed_z": [0.0, -0.1, -3.5, -1.8, -1.5, -1.4, 1.5, 0.1, 0.0, 0.0],
            "expected_flow": [900.0, 900.0, 900.0, 660.0, 640.0, 650.0, 760.0, 900.0, 900.0, 900.0],
        }
    )

    sys_model = IntegratedTrafficAnomalySystem(IntegratedSystemConfig(delta_half=80.0))
    sc_base = sys_model.score_from_base_scores(df, seas_sc, lgb_sc)

    # Al termine del plateau (ora 5), collective_score supera nettamente le ore normali
    assert float(sc_base.loc[5, "collective_score"]) > 3.5
    assert float(sc_base.loc[1, "collective_score"]) == 0.0

    # Verifica stretta causalità: perturbare le ore future 7..9 NON modifica gli score di 0..6
    df_fut = df.copy()
    seas_fut = seas_sc.copy()
    lgb_fut = lgb_sc.copy()
    df_fut.loc[7:, "flow_clean"] = 50.0
    seas_fut.loc[7:, "signed_z"] = -15.0
    lgb_fut.loc[7:, "signed_z"] = -15.0
    sc_fut = sys_model.score_from_base_scores(df_fut, seas_fut, lgb_fut)

    pd.testing.assert_frame_equal(sc_base.iloc[:7], sc_fut.iloc[:7])


def test_end_to_end_fit_calibrate_digest_and_sensor_health_isolation() -> None:
    """Verifica end-to-end: fit -> calibrate su Val -> score -> digest Tier 2 -> sensor_health."""
    panel = _make_synthetic_panel(n_train_days=35, n_val_days=10, n_stations=3)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)

    sys_model = _build_fast_integrated_system()
    sys_model.fit(train_df)
    thresholds = sys_model.calibrate_thresholds(val_df)

    assert all(np.isfinite(v) for v in thresholds.values())
    scored = sys_model.score(val_df)

    # Zero contaminazione su sensor_health
    sensor_mask = val_df["is_sensor_health_issue"].to_numpy()
    assert sensor_mask.any()
    assert scored.loc[sensor_mask, "anomaly_score"].isna().all()
    assert not bool(scored.loc[sensor_mask, "is_tier1_alert"].any())
    assert not bool(scored.loc[sensor_mask, "is_tier2_alert"].any())

    # Tier 1 mai su righe degraded
    deg_mask = (val_df["quality_status"] == "degraded").to_numpy()
    if deg_mask.any():
        assert not bool(scored.loc[deg_mask, "is_tier1_alert"].any())

    # Report sensor_health separato e digest Tier 2 funzionanti
    incidents = extract_sensor_health_incidents(val_df)
    assert not incidents.empty
    assert set(incidents["issue_category"].unique()).issubset({"fault", "degraded", "unmeasured"})

    digest = extract_tier2_event_digest(val_df, scored)
    assert isinstance(digest, pd.DataFrame)
    assert len(digest) > 0


def test_degraded_hours_blocked_in_tier1_but_flagged_in_tier2_digest() -> None:
    """Ore degraded (50–79%) sono vietate in Tier 1 ma ammesse in Tier 2 con flag esplicito."""
    ts = pd.date_range("2025-07-10 08:00:00", periods=4, freq="h")
    df = pd.DataFrame(
        {
            "id_uni": [18] * 4,
            "nome_via": ["VIA DI CORTICELLA"] * 4,
            "stratum": ["radiali"] * 4,
            "sub_zone": ["radiali"] * 4,
            "timestamp": ts,
            "date": ts.strftime("%Y-%m-%d"),
            "hour": ts.hour,
            "day_regime": ["feriale"] * 4,
            "flow_clean": [500.0, 1200.0, 500.0, 500.0],
            "precipitation": [0.0] * 4,
            "quality_status": ["valid", "degraded", "valid", "valid"],
            "is_valid_tier1": [True, False, True, True],
            "is_valid_tier2": [True, True, True, True],
            "is_sensor_health_issue": [False, False, False, False],
        }
    )
    seas_sc = pd.DataFrame({"signed_z": [0.0, 12.0, 0.0, 0.0], "expected_flow": [500.0] * 4})
    lgb_sc = pd.DataFrame({"signed_z": [0.0, 14.0, 0.0, 0.0], "expected_flow": [500.0] * 4})

    cfg = IntegratedSystemConfig(
        tau_tier1=4.5,
        tau_tier1_escalation=3.2,
        tau_tier2=2.4,
        tau_collective=5.0,
    )
    scored = IntegratedTrafficAnomalySystem(cfg).score_from_base_scores(df, seas_sc, lgb_sc)
    assert bool(scored.loc[1, "is_tier1_alert"]) is False
    assert bool(scored.loc[1, "is_tier2_alert"]) is True

    digest = extract_tier2_event_digest(df, scored)
    assert len(digest) == 1
    assert bool(digest.loc[0, "has_degraded_hours"]) is True


def test_multi_station_escalation_requires_three_same_sign_stations() -> None:
    """Escalation Tier 1 si attiva tra tau_esc e tau_t1 solo con >= 3 spire concordi."""
    ts = pd.Timestamp("2025-08-30 21:00:00")

    def _run_with_n_stations(n_active: int) -> pd.DataFrame:
        rows = []
        seas = []
        lgb = []
        for idx, st in enumerate((95, 359, 353, 332)):
            active = idx < n_active
            rows.append(
                {
                    "id_uni": st,
                    "timestamp": ts,
                    "date": "2025-08-30",
                    "flow_clean": 1200.0 if active else 500.0,
                    "is_valid_tier1": True,
                    "is_valid_tier2": True,
                    "is_sensor_health_issue": False,
                }
            )
            seas.append({"signed_z": 4.5 if active else 0.0, "expected_flow": 500.0})
            lgb.append({"signed_z": 4.5 if active else 0.0, "expected_flow": 500.0})
        cfg = IntegratedSystemConfig(
            delta_half=100.0,
            network_station_z=2.5,
            network_min_stations=3,
            tau_tier1=4.6,
            tau_tier1_escalation=3.2,
            tau_tier2=2.4,
            tau_collective=5.2,
        )
        return IntegratedTrafficAnomalySystem(cfg).score_from_base_scores(
            pd.DataFrame(rows), pd.DataFrame(seas), pd.DataFrame(lgb)
        )

    # Con 2 spire (score ~3.94 < tau_tier1=4.6): nessuna escalation Tier 1
    sc2 = _run_with_n_stations(2)
    assert not bool(sc2["is_multi_station_event"].any())
    assert not bool(sc2["is_tier1_alert"].any())

    # Con 3 spire concordi (score ~3.94 >= tau_tier1_escalation=3.2): escalation attiva!
    sc3 = _run_with_n_stations(3)
    assert int(sc3["is_multi_station_event"].sum()) == 3
    assert int(sc3["is_tier1_alert"].sum()) == 3
