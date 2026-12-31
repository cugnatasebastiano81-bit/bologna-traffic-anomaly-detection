"""Test unitari offline, di contratto e anti-leakage per src.models (Fase 2b)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import (
    BaseAnomalyDetector,
    ForecastResidualDetector,
    IsolationForestDetector,
    LocalOutlierFactorDetector,
    RobustSeasonalMADDetector,
    compute_operational_diagnostics,
    evaluate_detector_on_synthetic,
    inject_synthetic_anomalies,
)
from src.preprocessing import add_calendar_features, add_causal_features


def _make_synthetic_panel(
    *,
    n_train_days: int = 45,
    n_val_days: int = 14,
    n_stations: int = 2,
    seed: int = 123,
) -> pd.DataFrame:
    """Genera un pannello orario sintetico realistico con eteroschedasticità e guasti sensore."""
    rng = np.random.default_rng(seed)
    total_days = n_train_days + n_val_days
    ts_range = pd.date_range("2024-03-01 00:00:00", periods=total_days * 24, freq="h")
    split_cutoff = ts_range[n_train_days * 24]

    frames = []
    strata = ["centro_ztl", "viali", "radiali", "tangenziale", "eventi"]
    for s_idx in range(n_stations):
        id_uni = 100 + s_idx
        base_scale = 250.0 + s_idx * 180.0
        hour = ts_range.hour.to_numpy()
        dow = ts_range.day_of_week.to_numpy()
        is_wknd = dow >= 5

        # Profilo diurno bimodale (punta mattina 08:00 e sera 18:00) + riduzione weekend
        diurnal = (
            0.15
            + 0.75 * np.exp(-0.5 * ((hour - 8.5) / 2.2) ** 2)
            + 0.85 * np.exp(-0.5 * ((hour - 18.0) / 2.5) ** 2)
            + 0.35 * np.exp(-0.5 * ((hour - 13.0) / 2.5) ** 2)
        )
        regime_mult = np.where(is_wknd, 0.72, 1.0)
        # Rumore eteroschedastico (proporzionale al livello orario)
        expected = base_scale * diurnal * regime_mult
        noise_std = np.maximum(6.0, 0.07 * expected)
        flow = np.clip(expected + rng.normal(0.0, noise_std), 0.0, None)

        rain = np.where(rng.random(len(ts_range)) < 0.08, rng.uniform(0.5, 4.0, len(ts_range)), 0.0)
        # Piccolo effetto pioggia realistico
        flow = np.clip(flow * (1.0 - 0.02 * (rain >= 2.0)), 0.0, None)

        acc = np.full(len(ts_range), 100.0)
        # Inserisce alcuni guasti sensore e degradazioni sia in train che in val
        fault_idx = [50, 51, n_train_days * 24 + 30, n_train_days * 24 + 31]
        for fi in fault_idx:
            if fi < len(acc):
                acc[fi] = 0.0
                flow[fi] = 0.0
        deg_idx = [100, n_train_days * 24 + 60]
        for di in deg_idx:
            if di < len(acc):
                acc[di] = 65.0

        quality = np.where(acc >= 80.0, "valid", np.where(acc >= 50.0, "degraded", "fault"))
        is_valid_t1 = quality == "valid"
        is_valid_t2 = np.isin(quality, ["valid", "degraded"])
        is_sensor_issue = quality == "fault"

        sdf = pd.DataFrame(
            {
                "id_uni": np.int64(id_uni),
                "codice_spira": f"SP_{id_uni}",
                "nome_via": f"VIA TEST {id_uni}",
                "stratum": strata[s_idx % len(strata)],
                "sub_zone": strata[s_idx % len(strata)],
                "selection_role": "core",
                "timestamp": ts_range,
                "date": ts_range.strftime("%Y-%m-%d"),
                "hour": hour.astype("int8"),
                "flow": flow,
                "accuracy_pct": acc,
                "quality_status": quality,
                "is_silent_flatline_zero": False,
                "is_valid_tier1": is_valid_t1,
                "is_valid_tier2": is_valid_t2,
                "is_sensor_health_issue": is_sensor_issue,
                "flow_clean": np.where(is_valid_t2, flow, np.nan),
                "temperature_2m": 15.0 + 5.0 * np.sin(2.0 * np.pi * hour / 24.0),
                "precipitation": rain,
                "rain": rain,
                "snowfall": 0.0,
                "wind_speed_10m": 8.0 + rng.normal(0.0, 2.0, len(ts_range)).clip(-5.0, 10.0),
                "weather_code": np.where(rain > 0.0, 61, 0).astype("int64"),
                "is_rain": rain >= 0.2,
                "is_heavy_rain": rain >= 2.0,
                "split": np.where(ts_range < split_cutoff, "train", "val"),
            }
        )
        frames.append(sdf)

    panel = pd.concat(frames, ignore_index=True)
    panel = add_calendar_features(panel)
    panel = add_causal_features(panel)
    return panel


def _all_fast_detectors() -> list[BaseAnomalyDetector]:
    """Istanze leggere di tutti e 5 i detector per test unitari veloci."""
    return [
        RobustSeasonalMADDetector(),
        IsolationForestDetector(n_estimators=40, max_samples=128, random_state=42, n_jobs=1),
        LocalOutlierFactorDetector(n_neighbors=15, n_jobs=1),
        ForecastResidualDetector(
            backend="lightgbm",
            n_cv_folds=2,
            random_state=42,
            model_params={
                "n_estimators": 30,
                "num_leaves": 15,
                "min_child_samples": 10,
                "n_jobs": 1,
            },
        ),
        ForecastResidualDetector(
            backend="hist_gbm",
            n_cv_folds=2,
            random_state=42,
            model_params={"max_iter": 30, "max_leaf_nodes": 15, "min_samples_leaf": 10},
        ),
    ]


@pytest.mark.parametrize("det_idx", [0, 1, 2, 3, 4])
def test_fit_rejects_val_or_test_split_leakage(det_idx: int) -> None:
    """Anti-leakage: nessun detector può essere fittato se nel DataFrame ci sono righe val/test."""
    panel = _make_synthetic_panel(n_train_days=20, n_val_days=5, n_stations=1)
    det = _all_fast_detectors()[det_idx]

    with pytest.raises(ValueError, match="Leakage"):
        det.fit(panel)

    panel_test = panel[panel["split"] == "train"].copy()
    panel_test.loc[panel_test.index[-1], "split"] = "test"
    with pytest.raises(ValueError, match="Leakage"):
        det.fit(panel_test)


def test_all_detectors_contract_sensor_masking_and_anomaly_separation() -> None:
    """Verifica contratto output, masking sensor_health e separazione anomalie sui 5 modelli."""
    panel = _make_synthetic_panel(n_train_days=45, n_val_days=10, n_stations=2)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)

    # Inietta un crollo severo diurno (valido) e un picco forte su val_df
    daytime_valid = val_df[
        (val_df["id_uni"] == 100) & (val_df["hour"] == 10) & val_df["is_valid_tier1"]
    ].index
    drop_idx = int(daytime_valid[2])
    spike_idx = int(daytime_valid[5])

    val_mod = val_df.copy()
    val_mod.loc[drop_idx, "flow_clean"] = 5.0
    val_mod.loc[spike_idx, "flow_clean"] = float(val_mod.loc[spike_idx, "flow_clean"]) * 3.0

    for det in _all_fast_detectors():
        det.fit(train_df)
        scores = det.score(val_mod)

        assert list(scores.columns) == ["anomaly_score", "signed_z", "expected_flow", "score_pct"]
        assert scores.index.equals(val_mod.index)

        # 1. Zero falsi alert su sensor_health (NaN obbligatorio)
        sensor_mask = val_mod["is_sensor_health_issue"].to_numpy()
        assert sensor_mask.any()
        assert scores.loc[sensor_mask, "anomaly_score"].isna().all()
        assert scores.loc[sensor_mask, "score_pct"].isna().all()

        # 2. Tutti i punti scorable hanno score finito e score_pct in [0, 1]
        valid_mask = val_mod["is_valid_tier1"].to_numpy()
        valid_scores = scores.loc[valid_mask, "anomaly_score"]
        valid_pcts = scores.loc[valid_mask, "score_pct"]
        assert np.isfinite(valid_scores).all()
        assert ((valid_pcts >= 0.0) & (valid_pcts <= 1.0)).all()

        # 3. Orientamento coerente: le anomalie iniettate superano chiaramente la mediana normale
        med_score = float(valid_scores.median())
        assert float(scores.loc[drop_idx, "anomaly_score"]) > med_score
        assert float(scores.loc[spike_idx, "anomaly_score"]) > med_score


def test_forecast_detector_oos_calibration_and_determinism() -> None:
    """Verifica CV OOS interna su Training e riproducibilità esatta a parità di seed."""
    panel = _make_synthetic_panel(n_train_days=35, n_val_days=7, n_stations=2)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)

    d1 = ForecastResidualDetector(
        backend="lightgbm",
        n_cv_folds=2,
        random_state=42,
        model_params={"n_estimators": 25, "num_leaves": 15, "min_child_samples": 10, "n_jobs": 1},
    ).fit(train_df)
    d2 = ForecastResidualDetector(
        backend="lightgbm",
        n_cv_folds=2,
        random_state=42,
        model_params={"n_estimators": 25, "num_leaves": 15, "min_child_samples": 10, "n_jobs": 1},
    ).fit(train_df)

    assert d1.oos_metrics["oos_rows"] > 0
    assert d1.oos_metrics["oos_mae"] > 0
    s1 = d1.score(val_df)
    s2 = d2.score(val_df)
    pd.testing.assert_frame_equal(s1, s2)


def test_heteroscedastic_scale_avoids_night_overflagging() -> None:
    """Una variazione moderata di punta (08:00) deve avere z-score minore di uno shock notturno."""
    panel = _make_synthetic_panel(n_train_days=45, n_val_days=7, n_stations=1)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)

    det = RobustSeasonalMADDetector().fit(train_df)
    base_scores = det.score(val_df)

    # Prende una riga notturna (03:00) e una di punta (08:00) valide
    night_idx = int(val_df[(val_df["hour"] == 3) & val_df["is_valid_tier1"]].index[0])
    rush_idx = int(val_df[(val_df["hour"] == 8) & val_df["is_valid_tier1"]].index[0])

    probe = val_df.copy()
    # Aggiunge lo stesso delta assoluto (+60 veicoli) all'atteso di entrambe le ore
    probe.loc[night_idx, "flow_clean"] = float(base_scores.loc[night_idx, "expected_flow"]) + 60.0
    probe.loc[rush_idx, "flow_clean"] = float(base_scores.loc[rush_idx, "expected_flow"]) + 60.0

    sc = det.score(probe)
    # +60 veicoli alle 03:00 è molto più anomalo di +60 veicoli alle 08:00!
    assert float(sc.loc[night_idx, "anomaly_score"]) > float(sc.loc[rush_idx, "anomaly_score"])


def test_synthetic_injection_causal_lags_and_evaluation() -> None:
    """L'iniezione sintetica rispetta i 4 tipi, non tocca guasti e ricalcola i lag causalmente."""
    panel = _make_synthetic_panel(n_train_days=45, n_val_days=14, n_stations=2)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)

    perturbed, labels = inject_synthetic_anomalies(
        val_df,
        train_df,
        n_moderate_spikes=6,
        n_partial_drops=6,
        n_collective_plateaus=2,
        n_contextual_swaps=2,
        plateau_hours=4,
        swap_hours=3,
        seed=42,
    )

    assert len(perturbed) == len(val_df) == len(labels)
    # Mai iniettato su righe guaste o degradate
    assert not bool((labels["is_injected"] & (~val_df["is_valid_tier1"])).any())

    present_types = set(labels["anomaly_type"].unique())
    assert {"moderate_spike", "partial_drop", "collective_plateau", "contextual_swap"}.issubset(
        present_types
    )

    # Verifica causalità lag_1h dopo un'iniezione puntuale
    spike_rows = labels.index[labels["anomaly_type"] == "moderate_spike"].tolist()
    idx = spike_rows[0]
    if idx + 1 < len(perturbed) and (
        perturbed.loc[idx, "id_uni"] == perturbed.loc[idx + 1, "id_uni"]
    ):
        if perturbed.loc[idx + 1, "is_valid_tier2"]:
            assert np.isclose(
                perturbed.loc[idx + 1, "flow_lag_1h"], perturbed.loc[idx, "flow_clean"]
            )
    if idx - 1 >= 0 and perturbed.loc[idx, "id_uni"] == perturbed.loc[idx - 1, "id_uni"]:
        # Il lag dell'ora precedente NON deve dipendere dall'iniezione all'ora idx
        if pd.notna(val_df.loc[idx - 1, "flow_lag_1h"]):
            assert np.isclose(
                perturbed.loc[idx - 1, "flow_lag_1h"], val_df.loc[idx - 1, "flow_lag_1h"]
            )

    # Verifica end-to-end metriche e diagnostica operativa
    det = RobustSeasonalMADDetector().fit(train_df)
    sc_pert = det.score(perturbed)
    metrics = evaluate_detector_on_synthetic(perturbed, sc_pert, labels)
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["pr_auc"] > 0.30  # Molto sopra il random baseline (~0.04)

    diag = compute_operational_diagnostics(val_df, {det.name: det.score(val_df)})
    assert diag["per_model"][det.name]["sensor_health_leaked_scores"] == 0
