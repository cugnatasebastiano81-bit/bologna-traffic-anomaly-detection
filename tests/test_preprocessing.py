"""Test unitari offline e test anti-leakage per src.preprocessing (Fase 2a)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ACCURACY_DATE_FIELD, FLOW_DATE_FIELD, TIMEZONE
from src.preprocessing import (
    ACCURACY_HOUR_COLS,
    FLOW_HOUR_COLS,
    add_calendar_features,
    add_causal_features,
    assign_chronological_split,
    build_clean_panel,
    classify_measurement_quality,
    deduplicate_accuracy_wide,
    parse_accuracy_series,
    select_stratified_stations,
)


def _make_wide_station_rows(
    dates: list[str],
    station_specs: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera dataset sintetici wide (flussi e accuratezza) realistici per test offline."""
    flow_rows = []
    acc_rows = []
    for spec in station_specs:
        base_hourly = spec.get("base_hourly", 200.0)
        acc_str = spec.get("acc_str", "100%")
        for d in dates:
            f_row = {
                FLOW_DATE_FIELD: d,
                "id_uni": spec["id_uni"],
                "codice_spira": spec["codice_spira"],
                "nome_via": spec["nome_via"],
                "livello": 1,
                "tipologia": spec.get("tipologia", "spira"),
                "stato": spec.get("stato", "A"),
                "direzione": "N",
                "latitudine": spec["lat"],
                "longitudine": spec["lon"],
            }
            a_row = {
                ACCURACY_DATE_FIELD: d,
                "codice_spira_2": spec["codice_spira"],
                "chiave": f"{d}_{spec['codice_spira']}",
            }
            for h, f_col in enumerate(FLOW_HOUR_COLS):
                f_row[f_col] = float(base_hourly + h * 5)
            for a_col in ACCURACY_HOUR_COLS:
                a_row[a_col] = acc_str
            flow_rows.append(f_row)
            acc_rows.append(a_row)
    return pd.DataFrame(flow_rows), pd.DataFrame(acc_rows)


def test_parse_accuracy_series_handles_percent_sentinel_and_missing() -> None:
    raw = pd.Series(["100%", "83%", "0%", "-1%", None, "  50% "])
    parsed = parse_accuracy_series(raw)
    assert parsed.iloc[0] == 100.0
    assert parsed.iloc[1] == 83.0
    assert parsed.iloc[2] == 0.0
    assert parsed.iloc[3] == -1.0
    assert pd.isna(parsed.iloc[4])
    assert parsed.iloc[5] == 50.0


def test_deduplicate_accuracy_prefers_non_null_chiave() -> None:
    df = pd.DataFrame(
        [
            {
                ACCURACY_DATE_FIELD: "2024-05-01",
                "codice_spira_2": "SP_1",
                "chiave": None,
                "00_00_01": "100%",
            },
            {
                ACCURACY_DATE_FIELD: "2024-05-01",
                "codice_spira_2": "SP_1",
                "chiave": "KEY_OK",
                "00_00_01": "100%",
            },
        ]
    )
    dedup = deduplicate_accuracy_wide(df)
    assert len(dedup) == 1
    assert dedup.loc[0, "chiave"] == "KEY_OK"


def test_select_stratified_stations_zero_future_leakage() -> None:
    """Anti-leakage: alterare o rimuovere Validation/Test NON deve cambiare le spire scelte."""
    train_dates = ["2024-01-10", "2024-06-15", "2025-03-31"]
    future_dates = ["2025-04-01", "2025-07-15", "2025-09-30"]
    all_dates = train_dates + future_dates

    # 2 candidati per ciascuno dei 5 strati (selezioniamo n_per_stratum=1)
    specs = [
        # centro_ztl
        {
            "id_uni": 1,
            "codice_spira": "C1",
            "nome_via": "VIA IRNERIO",
            "lat": 44.499,
            "lon": 11.345,
            "base_hourly": 300,
        },
        {
            "id_uni": 2,
            "codice_spira": "C2",
            "nome_via": "VIA RIZZOLI",
            "lat": 44.494,
            "lon": 11.344,
            "base_hourly": 200,
        },
        # viali
        {
            "id_uni": 3,
            "codice_spira": "V1",
            "nome_via": "VIALE ANGELO MASINI",
            "lat": 44.504,
            "lon": 11.347,
            "base_hourly": 500,
        },
        {
            "id_uni": 4,
            "codice_spira": "V2",
            "nome_via": "VIALE ENRICO PANZACCHI",
            "lat": 44.486,
            "lon": 11.341,
            "base_hourly": 400,
        },
        # radiali
        {
            "id_uni": 5,
            "codice_spira": "R1",
            "nome_via": "VIA AUGUSTO MURRI",
            "lat": 44.480,
            "lon": 11.358,
            "base_hourly": 450,
        },
        {
            "id_uni": 6,
            "codice_spira": "R2",
            "nome_via": "VIA TOSCANA",
            "lat": 44.462,
            "lon": 11.367,
            "base_hourly": 350,
        },
        # tangenziale
        {
            "id_uni": 7,
            "codice_spira": "T1",
            "nome_via": "TANGENZIALE SAN LAZZARO-CASALECCHIO",
            "lat": 44.515,
            "lon": 11.380,
            "base_hourly": 420,
        },
        {
            "id_uni": 8,
            "codice_spira": "T2",
            "nome_via": "VIALE PALMIRO TOGLIATTI",
            "lat": 44.500,
            "lon": 11.290,
            "base_hourly": 380,
        },
        # eventi (stadio / fiera)
        {
            "id_uni": 9,
            "codice_spira": "E1",
            "nome_via": "VIA ANDREA COSTA",
            "lat": 44.493,
            "lon": 11.312,
            "base_hourly": 410,
        },
        {
            "id_uni": 10,
            "codice_spira": "E2",
            "nome_via": "VIA STALINGRADO",
            "lat": 44.512,
            "lon": 11.362,
            "base_hourly": 390,
        },
    ]

    flows_all, acc_all = _make_wide_station_rows(all_dates, specs)
    flows_train_only, acc_train_only = _make_wide_station_rows(train_dates, specs)

    # Corruzione estrema su validation + test (spinge i secondi classificati a volumi enormi)
    flows_corrupted = flows_all.copy()
    acc_corrupted = acc_all.copy()
    future_mask_f = flows_corrupted[FLOW_DATE_FIELD] > "2025-03-31"
    for col in FLOW_HOUR_COLS:
        flows_corrupted.loc[
            future_mask_f & flows_corrupted["id_uni"].isin([2, 4, 6, 8, 10]), col
        ] = 99999.0
        flows_corrupted.loc[
            future_mask_f & flows_corrupted["id_uni"].isin([1, 3, 5, 7, 9]), col
        ] = 0.0
    future_mask_a = acc_corrupted[ACCURACY_DATE_FIELD] > "2025-03-31"
    for col in ACCURACY_HOUR_COLS:
        acc_corrupted.loc[
            future_mask_a & acc_corrupted["codice_spira_2"].isin(["C1", "V1", "R1", "T1", "E1"]),
            col,
        ] = "0%"

    sel_all = select_stratified_stations(
        flows_all, acc_all, n_per_stratum=1, min_train_days=3, min_daily_flow=1000.0
    )
    sel_train = select_stratified_stations(
        flows_train_only, acc_train_only, n_per_stratum=1, min_train_days=3, min_daily_flow=1000.0
    )
    sel_corrupted = select_stratified_stations(
        flows_corrupted, acc_corrupted, n_per_stratum=1, min_train_days=3, min_daily_flow=1000.0
    )

    pd.testing.assert_frame_equal(sel_all, sel_train)
    pd.testing.assert_frame_equal(sel_all, sel_corrupted)


def test_select_stratified_stations_excludes_non_one_to_one_and_telecamera() -> None:
    dates = ["2024-02-01", "2024-02-02", "2024-02-03"]
    specs = [
        # Stazione ambigua (stesso id_uni con due codici diversi) -> deve essere esclusa
        {
            "id_uni": 296,
            "codice_spira": "DUP_A",
            "nome_via": "VIA IRNERIO",
            "lat": 44.499,
            "lon": 11.345,
            "base_hourly": 900,
        },
        {
            "id_uni": 296,
            "codice_spira": "DUP_B",
            "nome_via": "VIA IRNERIO",
            "lat": 44.499,
            "lon": 11.345,
            "base_hourly": 900,
        },
        # Telecamera -> deve essere esclusa
        {
            "id_uni": 406,
            "codice_spira": "CAM_1",
            "nome_via": "VIA RIZZOLI",
            "lat": 44.494,
            "lon": 11.344,
            "base_hourly": 800,
            "tipologia": "telecamera",
        },
        # Stazioni valide (1 per strato)
        {
            "id_uni": 11,
            "codice_spira": "OK_C",
            "nome_via": "VIA S.STEFANO",
            "lat": 44.490,
            "lon": 11.349,
            "base_hourly": 200,
        },
        {
            "id_uni": 12,
            "codice_spira": "OK_V",
            "nome_via": "VIALE MASINI",
            "lat": 44.504,
            "lon": 11.347,
            "base_hourly": 250,
        },
        {
            "id_uni": 13,
            "codice_spira": "OK_R",
            "nome_via": "VIA MURRI",
            "lat": 44.480,
            "lon": 11.358,
            "base_hourly": 260,
        },
        {
            "id_uni": 14,
            "codice_spira": "OK_T",
            "nome_via": "VIALE TOGLIATTI",
            "lat": 44.500,
            "lon": 11.290,
            "base_hourly": 270,
        },
        {
            "id_uni": 15,
            "codice_spira": "OK_E",
            "nome_via": "VIA STALINGRADO",
            "lat": 44.512,
            "lon": 11.362,
            "base_hourly": 280,
        },
    ]
    flows, acc = _make_wide_station_rows(dates, specs)
    sel = select_stratified_stations(
        flows, acc, n_per_stratum=1, min_train_days=3, min_daily_flow=1000.0
    )
    selected_ids = set(sel["id_uni"].tolist())
    assert 296 not in selected_ids
    assert 406 not in selected_ids
    assert selected_ids == {11, 12, 13, 14, 15}


def test_quality_policy_and_dst_handling() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-03-31 02:00:00",  # DST spring missing
                    "2024-10-27 02:00:00",  # DST autumn ambiguous
                    "2024-05-15 17:00:00",  # Real block candidate (0 flow, 100% acc)
                    "2024-05-15 18:00:00",  # Sensor fault (0 flow, 0% acc)
                    "2024-05-15 19:00:00",  # Degraded (65% acc)
                    "2024-05-15 20:00:00",  # Unmeasured sentinel (-1% non-DST)
                ]
            ),
            "hour": [2, 2, 17, 18, 19, 20],
            "flow": [0.0, 35.0, 0.0, 0.0, 420.0, 0.0],
            "accuracy_pct": [-1.0, 100.0, 100.0, 0.0, 65.0, -1.0],
        }
    )
    out = classify_measurement_quality(df)

    # 1) DST spring missing
    assert out.loc[0, "quality_status"] == "dst_missing"
    assert bool(out.loc[0, "is_dst_spring_missing"]) is True
    assert bool(out.loc[0, "is_valid_tier1"]) is False
    assert bool(out.loc[0, "is_valid_tier2"]) is False
    assert pd.isna(out.loc[0, "flow_clean"])

    # 2) DST autumn ambiguous
    assert out.loc[1, "quality_status"] == "valid"
    assert bool(out.loc[1, "is_dst_autumn_ambiguous"]) is True
    assert out.loc[1, "flow_clean"] == 35.0

    # 3) Real zero flow with 100% accuracy -> valid Tier 1 candidate
    assert out.loc[2, "quality_status"] == "valid"
    assert bool(out.loc[2, "is_valid_tier1"]) is True
    assert bool(out.loc[2, "is_sensor_health_issue"]) is False
    assert out.loc[2, "flow_clean"] == 0.0

    # 4) Sensor fault -> sensor_health channel, flow_clean=NaN
    assert out.loc[3, "quality_status"] == "fault"
    assert bool(out.loc[3, "is_valid_tier1"]) is False
    assert bool(out.loc[3, "is_valid_tier2"]) is False
    assert bool(out.loc[3, "is_sensor_health_issue"]) is True
    assert pd.isna(out.loc[3, "flow_clean"])

    # 5) Degraded -> excluded from Tier 1, admitted to Tier 2
    assert out.loc[4, "quality_status"] == "degraded"
    assert bool(out.loc[4, "is_valid_tier1"]) is False
    assert bool(out.loc[4, "is_valid_tier2"]) is True
    assert out.loc[4, "flow_clean"] == 420.0

    # 6) Unmeasured sentinel outside DST
    assert out.loc[5, "quality_status"] == "unmeasured"
    assert bool(out.loc[5, "is_sensor_health_issue"]) is True
    assert pd.isna(out.loc[5, "flow_clean"])


def test_silent_flatline_zero_detection_is_strictly_causal() -> None:
    """24h consecutive a 0 con acc=100% attivano is_silent_flatline_zero solo dalla 24a ora."""
    ts = pd.date_range("2024-08-10 00:00:00", periods=30, freq="h")
    flows = [100.0, 80.0] + [0.0] * 26 + [90.0, 110.0]
    df = pd.DataFrame(
        {
            "id_uni": 95,
            "timestamp": ts,
            "hour": ts.hour,
            "flow": flows,
            "accuracy_pct": [100.0] * 30,
        }
    )
    out = classify_measurement_quality(df)

    # Le prime 23 ore di zero (indici 2..24) NON sono ancora flatline (strettamente causale)
    assert not out.loc[:24, "is_silent_flatline_zero"].any()
    assert out.loc[2:24, "is_valid_tier1"].all()

    # Dalla 24a ora consecutiva di zero (indici 25..27) scatta il flag sensor_health
    assert out.loc[25:27, "is_silent_flatline_zero"].all()
    assert not out.loc[25:27, "is_valid_tier1"].any()
    assert out.loc[25:27, "is_sensor_health_issue"].all()
    assert out.loc[25:27, "flow_clean"].isna().all()

    # Alla ripresa del flusso (indici 28..29) il flag rientra immediatamente
    assert not out.loc[28:29, "is_silent_flatline_zero"].any()
    assert out.loc[28:29, "is_valid_tier1"].all()


def test_calendar_features_cover_italy_san_petronio_and_regimes() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-10-04 09:00:00",  # San Petronio (Venerdi, Bologna)
                    "2024-08-15 12:00:00",  # Ferragosto (Giovedi)
                    "2024-08-16 12:00:00",  # Venerdi ponte post-Ferragosto in Agosto
                    "2024-12-25 10:00:00",  # Natale
                    "2024-12-27 10:00:00",  # Feriale natalizio + ponte post Santo Stefano
                    "2024-05-15 08:00:00",  # Mercoledi feriale ordinario
                ]
            ),
            "hour": [9, 12, 12, 10, 10, 8],
        }
    )
    cal = add_calendar_features(df)

    assert bool(cal.loc[0, "is_san_petronio"]) is True
    assert bool(cal.loc[0, "is_holiday"]) is True
    assert cal.loc[0, "day_regime"] == "festivo"

    assert bool(cal.loc[1, "is_national_holiday"]) is True
    assert bool(cal.loc[1, "is_ferragosto_week"]) is True
    assert cal.loc[1, "day_regime"] == "festivo"

    assert bool(cal.loc[2, "is_bridge_day"]) is True
    assert bool(cal.loc[2, "is_august"]) is True
    assert cal.loc[2, "day_regime"] == "agosto_feriale"

    assert bool(cal.loc[3, "is_national_holiday"]) is True
    assert cal.loc[3, "day_regime"] == "festivo"

    assert bool(cal.loc[4, "is_christmas_period"]) is True
    assert bool(cal.loc[4, "is_bridge_day"]) is True
    assert cal.loc[4, "day_regime"] == "natale_feriale"

    assert cal.loc[5, "day_regime"] == "feriale"


def test_causal_features_zero_future_and_cross_station_leakage() -> None:
    """Anti-leakage forte: perturbare valori >= t0 su spira A o tutta la spira B
    non deve alterare nessuna feature causale della spira A per ogni t <= t0.
    """
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=24 * 35, freq="h")

    base = pd.concat(
        [
            pd.DataFrame(
                {
                    "id_uni": 101,
                    "timestamp": timestamps,
                    "flow_clean": rng.uniform(50.0, 500.0, size=len(timestamps)),
                }
            ),
            pd.DataFrame(
                {
                    "id_uni": 202,
                    "timestamp": timestamps,
                    "flow_clean": rng.uniform(100.0, 800.0, size=len(timestamps)),
                }
            ),
        ],
        ignore_index=True,
    )
    # Inserisci anche un NaN da guasto sensore per verificare che non diventi 0.0 nei lag
    fault_ts = pd.Timestamp("2024-01-20 10:00:00")
    base.loc[(base["id_uni"] == 101) & (base["timestamp"] == fault_ts), "flow_clean"] = np.nan

    feat_base = add_causal_features(base)

    # Perturbazione futura su spira 101 da t0 in poi + perturbazione totale su spira 202
    t0 = pd.Timestamp("2024-01-30 15:00:00")
    perturbed = base.copy()
    perturbed.loc[(perturbed["id_uni"] == 101) & (perturbed["timestamp"] >= t0), "flow_clean"] = (
        999999.0
    )
    perturbed.loc[perturbed["id_uni"] == 202, "flow_clean"] = -5000.0

    feat_perturbed = add_causal_features(perturbed)

    causal_cols = [
        "flow_lag_1h",
        "flow_lag_2h",
        "flow_lag_24h",
        "flow_lag_168h",
        "flow_roll_mean_24h",
        "flow_roll_std_24h",
        "flow_same_hour_4w_median",
        "flow_diff_1h_lag",
    ]
    mask = (feat_base["id_uni"] == 101) & (feat_base["timestamp"] <= t0)
    pd.testing.assert_frame_equal(
        feat_base.loc[mask, causal_cols].reset_index(drop=True),
        feat_perturbed.loc[mask, causal_cols].reset_index(drop=True),
    )

    # L'ora successiva al guasto sensore deve avere flow_lag_1h = NaN (mai 0.0 fittizio)
    after_fault = feat_base[
        (feat_base["id_uni"] == 101) & (feat_base["timestamp"] == fault_ts + pd.Timedelta(hours=1))
    ]
    assert pd.isna(after_fault["flow_lag_1h"].iloc[0])


def test_chronological_splits_strictly_ordered_and_disjoint() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2025-03-31 23:00:00",
                    "2025-04-01 00:00:00",
                    "2025-06-30 23:00:00",
                    "2025-07-01 00:00:00",
                    "2025-09-30 23:00:00",
                ]
            )
        }
    )
    out = assign_chronological_split(df)
    assert out["split"].tolist() == ["train", "train", "val", "val", "test", "test"]
    assert (
        out.loc[out["split"] == "train", "timestamp"].max()
        < out.loc[out["split"] == "val", "timestamp"].min()
    )
    assert (
        out.loc[out["split"] == "val", "timestamp"].max()
        < out.loc[out["split"] == "test", "timestamp"].min()
    )

    bad = pd.DataFrame({"timestamp": pd.to_datetime(["2025-10-01 00:00:00"])})
    with pytest.raises(ValueError, match="fuori dagli split"):
        assign_chronological_split(bad)


def test_build_clean_panel_rejects_wrong_weather_timezone() -> None:
    dates = ["2024-05-01"]
    specs = [
        {
            "id_uni": 11,
            "codice_spira": "OK_C",
            "nome_via": "VIA S.STEFANO",
            "lat": 44.490,
            "lon": 11.349,
            "base_hourly": 200,
        },
    ]
    flows, acc = _make_wide_station_rows(dates, specs)
    selected = pd.DataFrame(
        [
            {
                "id_uni": 11,
                "codice_spira": "OK_C",
                "nome_via": "VIA S.STEFANO",
                "direzione": "N",
                "stratum": "centro_ztl",
                "sub_zone": "centro_ztl",
                "selection_role": "core",
                "latitudine": 44.490,
                "longitudine": 11.349,
            }
        ]
    )
    weather_utc = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-05-01 00:00:00", periods=24, freq="h"),
            "temperature_2m": 15.0,
            "precipitation": 0.0,
            "rain": 0.0,
            "snowfall": 0.0,
            "wind_speed_10m": 5.0,
            "weather_code": 0,
            "source_timezone": "UTC",
        }
    )

    with pytest.raises(ValueError, match="Timezone meteo non coerente"):
        build_clean_panel(flows, acc, weather_utc, selected)

    # Con Europe/Rome invece deve costruire esattamente 24 righe valide senza duplicati
    weather_rome = weather_utc.assign(source_timezone=TIMEZONE)
    panel = build_clean_panel(flows, acc, weather_rome, selected)
    assert len(panel) == 24
    assert not panel.duplicated(["id_uni", "timestamp"]).any()
    assert (panel["quality_status"] == "valid").all()


def test_build_clean_panel_dst_spring_day_weather_alignment() -> None:
    """Nel giorno di cambio ora primaverile (2024-03-31), 02:00 è dst_missing con meteo NaN."""
    dates = ["2024-03-31"]
    specs = [
        {
            "id_uni": 11,
            "codice_spira": "OK_C",
            "nome_via": "VIA S.STEFANO",
            "lat": 44.490,
            "lon": 11.349,
            "base_hourly": 200,
        },
    ]
    flows, acc = _make_wide_station_rows(dates, specs)
    flows["02_00_03_00"] = 0.0
    acc["02_00_03"] = "-1%"
    selected = pd.DataFrame(
        [
            {
                "id_uni": 11,
                "codice_spira": "OK_C",
                "nome_via": "VIA S.STEFANO",
                "direzione": "N",
                "stratum": "centro_ztl",
                "sub_zone": "centro_ztl",
                "selection_role": "core",
                "latitudine": 44.490,
                "longitudine": 11.349,
            }
        ]
    )
    # Meteo DST-corretto: 23 ore (02:00 non esiste)
    ts_23 = [t for t in pd.date_range("2024-03-31 00:00:00", periods=24, freq="h") if t.hour != 2]
    weather_dst = pd.DataFrame(
        {
            "timestamp": ts_23,
            "temperature_2m": 12.0,
            "precipitation": 0.0,
            "rain": 0.0,
            "snowfall": 0.0,
            "wind_speed_10m": 4.0,
            "weather_code": 1,
            "source_timezone": TIMEZONE,
        }
    )
    panel = build_clean_panel(flows, acc, weather_dst, selected)
    assert len(panel) == 24
    dst_row = panel[panel["hour"] == 2].iloc[0]
    assert dst_row["quality_status"] == "dst_missing"
    assert pd.isna(dst_row["temperature_2m"])
    assert panel.loc[panel["hour"] != 2, "temperature_2m"].notna().all()
