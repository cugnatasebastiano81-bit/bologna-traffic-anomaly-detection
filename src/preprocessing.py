"""Preprocessing, selezione stratificata anti-leakage delle 20 spire e feature engineering causale.

Responsabilità del modulo (Fase 2a):
1. Normalizzazione schema e melt wide -> long per flussi orari e accuratezza delle spire.
2. Gestione esplicita dei duplicati in accuratezza, della mappatura 1-a-1 (id_uni <-> codice_spira)
   e degli artefatti del cambio d'ora legale (DST Europe/Rome).
3. Selezione stratificata di 20 spire (4 per ciascuna delle 5 tipologie stradali) calcolata
   ESCLUSIVAMENTE sulla finestra di Training (<= TRAIN_END), includendo intenzionalmente
   3 stazioni con episodi di accuratezza degradata/guasta per testare il canale sensor_health.
4. Join con meteo Open-Meteo (Europe/Rome), festività italiane e San Petronio (4 ottobre),
   split cronologici fissi e feature lag/rolling strettamente causali per singola spira.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import holidays
import numpy as np
import pandas as pd

from src.config import (
    ACCURACY_DATE_FIELD,
    ACCURACY_DEGRADED_MIN_PCT,
    ACCURACY_SENTINEL_UNMEASURED,
    ACCURACY_VALID_MIN_PCT,
    BOLOGNA_FIERE_COORDS,
    CORE_STATION_MIN_VALID_PCT,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DST_AUTUMN_DATES,
    DST_SPRING_DATES,
    DST_TRANSITION_HOUR,
    END_DATE,
    FLATLINE_ZERO_HOURS,
    FLOW_DATE_FIELD,
    MIN_TRAIN_DAYS_COVERAGE,
    MIN_TRAIN_MEAN_DAILY_FLOW,
    N_STATIONS_PER_STRATUM,
    PIAZZA_MAGGIORE_COORDS,
    SAN_PETRONIO_DAY,
    SAN_PETRONIO_MONTH,
    STADIO_DALLARA_COORDS,
    START_DATE,
    STRESS_STATION_MIN_ISSUE_PCT,
    STRESS_STATION_VALID_PCT_RANGE,
    TARGET_STRATA,
    TEST_END,
    TEST_START,
    TIMEZONE,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
)

FLOW_HOUR_COLS: tuple[str, ...] = tuple(f"{h:02d}_00_{h + 1:02d}_00" for h in range(24))
ACCURACY_HOUR_COLS: tuple[str, ...] = tuple(f"{h:02d}_00_{h + 1:02d}" for h in range(24))
FLOW_HOUR_MAP: dict[str, int] = {col: h for h, col in enumerate(FLOW_HOUR_COLS)}
ACCURACY_HOUR_MAP: dict[str, int] = {col: h for h, col in enumerate(ACCURACY_HOUR_COLS)}

VIALI_REGEX = re.compile(
    r"MASINI|BERTI PICHAT|VICINI|SILVANI|ALDINI|PANZACCHI|FILOPANTI|"
    r"ERCOLANI|GOZZADINI|PEPOLI|ORIANI|CARDUCCI|PIETRAMELLARA|"
    r"PORTA |XX SETTEMBRE",
    flags=re.IGNORECASE,
)
TANGENZIALE_REGEX = re.compile(
    r"TANGENZIALE|TOGLIATTI|CRISTOFORO COLOMBO|DE GASPERI|"
    r"LENIN|VIALE EUROPA|MARCO POLO|GIUSEPPE DOZZA",
    flags=re.IGNORECASE,
)
RADIALI_REGEX = re.compile(
    r"EMILIA|MURRI|ZANARDI|MASSARENTI|CORTICELLA|TOSCANA|"
    r"MAZZINI|FERRARESE|S\.?\s*DONATO|SAN DONATO|SAFFI|PERSICETANA|DUE MADONNE",
    flags=re.IGNORECASE,
)

# Strati in cui includere 1 spira con episodi reali di degrado/guasto per testare sensor_health
STRESS_TARGET_STRATA: tuple[str, ...] = ("viali", "radiali", "tangenziale")


def parse_accuracy_series(series: pd.Series) -> pd.Series:
    """Converte i valori di accuratezza (es. '100%', '83%', '-1%', numerici o NaN) in float."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    cleaned = series.astype("string").str.strip().str.rstrip("%")
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def deduplicate_accuracy_wide(accuracy_df: pd.DataFrame) -> pd.DataFrame:
    """Rimuove duplicati su (data_2, codice_spira_2) privilegiando 'chiave' valorizzata.

    Nel dataset reale 2024-2025 esistono 41 coppie duplicate in cui una riga ha 'chiave' nulla
    e l'altra valorizzata a parità di misure orarie.
    """
    required = {ACCURACY_DATE_FIELD, "codice_spira_2"}
    missing = required - set(accuracy_df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti nel dataset accuratezza: {sorted(missing)}")

    df = accuracy_df.copy()
    if "chiave" in df.columns:
        df["_has_chiave"] = df["chiave"].notna().astype("int8")
    else:
        df["_has_chiave"] = 0

    df = (
        df.sort_values(
            [ACCURACY_DATE_FIELD, "codice_spira_2", "_has_chiave"],
            ascending=[True, True, False],
            kind="mergesort",
        )
        .drop_duplicates(subset=[ACCURACY_DATE_FIELD, "codice_spira_2"], keep="first")
        .drop(columns=["_has_chiave"])
        .reset_index(drop=True)
    )
    return df


def _distance_km(lat: pd.Series, lon: pd.Series, ref_coords: tuple[float, float]) -> pd.Series:
    """Distanza piana approssimata in km alla latitudine di Bologna (44.5° N)."""
    ref_lat, ref_lon = ref_coords
    d_lat = (lat.astype(float) - ref_lat) * 111.0
    d_lon = (lon.astype(float) - ref_lon) * (111.0 * np.cos(np.deg2rad(ref_lat)))
    return np.sqrt(d_lat**2 + d_lon**2)


def classify_station_stratum(
    nome_via: str | None,
    dist_centro_km: float,
    dist_stadio_km: float,
    dist_fiera_km: float,
) -> tuple[str, str]:
    """Classifica una spira in uno dei 5 strati urbani usando SOLO metadati statici.

    Restituisce (stratum, sub_zone), dove sub_zone distingue 'stadio' vs 'fiera' nello strato eventi
    e 'tangenziale_diretta' vs 'asse_scorrimento' nello strato tangenziale.
    """
    via = str(nome_via or "").strip().upper()

    # 1) Aree sensibili a eventi (Stadio Dall'Ara e BolognaFiere entro 0.90 km)
    if dist_stadio_km <= 0.90:
        return "eventi", "stadio_dallara"
    if dist_fiera_km <= 0.90 and not VIALI_REGEX.search(via):
        return "eventi", "bolognafiere"

    # 2) Viali di circonvallazione (anello dei viali e porte)
    if VIALI_REGEX.search(via) and dist_centro_km <= 1.60:
        return "viali", "circonvallazione"

    # 3) Centro storico / accessi ZTL (interno all'anello dei viali)
    if dist_centro_km <= 0.95 and "VIALE" not in via and "PORTA" not in via:
        return "centro_ztl", "centro_ztl"

    # 4) Tangenziale e assi urbani ad alto scorrimento
    if TANGENZIALE_REGEX.search(via):
        sub = "tangenziale_diretta" if "TANGENZIALE" in via else "asse_scorrimento"
        return "tangenziale", sub

    # 5) Radiali principali di ingresso/uscita
    if RADIALI_REGEX.search(via) and dist_centro_km > 1.25:
        return "radiali", "radiale"

    return "other", "other"


def _normalize_street_key(nome_via: str | None) -> str:
    """Normalizza il nome via per garantire diversità stradale dentro ciascuno strato."""
    raw = str(nome_via or "").strip().upper()
    raw = re.sub(r"\bS\.\s*", "SAN ", raw)
    raw = re.sub(r"\bVLADIMIR\s+ILIC\s+ULJANOV\b", "ILIC ULJANOV", raw)
    raw = re.sub(r"\s+", " ", raw)
    return raw


def compute_training_station_stats(
    flows_wide: pd.DataFrame,
    accuracy_wide: pd.DataFrame,
    *,
    train_start: str = TRAIN_START,
    train_end: str = TRAIN_END,
) -> pd.DataFrame:
    """Calcola statistiche per spira solo sulla finestra di Training [train_start, train_end].

    Invariante anti-leakage: qualsiasi record fuori [train_start, train_end] viene scartato
    prima di qualsiasi aggregazione o verifica di mappatura 1-a-1.
    """
    f_tr = flows_wide[
        (flows_wide[FLOW_DATE_FIELD] >= train_start) & (flows_wide[FLOW_DATE_FIELD] <= train_end)
    ].copy()
    a_tr = accuracy_wide[
        (accuracy_wide[ACCURACY_DATE_FIELD] >= train_start)
        & (accuracy_wide[ACCURACY_DATE_FIELD] <= train_end)
    ].copy()

    if f_tr.empty:
        raise ValueError("Nessun dato di flusso nella finestra di training.")

    a_tr = deduplicate_accuracy_wide(a_tr)

    # Verifica corrispondenza 1-a-1 tra id_uni e codice_spira sul Training
    id_to_cod = f_tr.groupby("id_uni")["codice_spira"].nunique()
    cod_to_id = f_tr.groupby("codice_spira")["id_uni"].nunique()
    one_to_one_ids = set(id_to_cod[id_to_cod == 1].index)
    one_to_one_cods = set(cod_to_id[cod_to_id == 1].index)

    f_tr = f_tr[
        f_tr["id_uni"].isin(one_to_one_ids) & f_tr["codice_spira"].isin(one_to_one_cods)
    ].copy()
    # Eventuali duplicati residui sullo stesso (data, id_uni)
    f_tr = f_tr.drop_duplicates(subset=[FLOW_DATE_FIELD, "id_uni"], keep="first")

    merged = f_tr.merge(
        a_tr[[ACCURACY_DATE_FIELD, "codice_spira_2", *ACCURACY_HOUR_COLS]],
        left_on=[FLOW_DATE_FIELD, "codice_spira"],
        right_on=[ACCURACY_DATE_FIELD, "codice_spira_2"],
        how="left",
    )

    acc_matrix = merged[list(ACCURACY_HOUR_COLS)].apply(parse_accuracy_series)
    flow_matrix = merged[list(FLOW_HOUR_COLS)].apply(pd.to_numeric, errors="coerce")

    merged["_valid_h"] = (acc_matrix >= ACCURACY_VALID_MIN_PCT).sum(axis=1)
    merged["_degraded_h"] = (
        (acc_matrix >= ACCURACY_DEGRADED_MIN_PCT) & (acc_matrix < ACCURACY_VALID_MIN_PCT)
    ).sum(axis=1)
    merged["_fault_h"] = ((acc_matrix >= 0.0) & (acc_matrix < ACCURACY_DEGRADED_MIN_PCT)).sum(
        axis=1
    )
    merged["_sentinel_h"] = (acc_matrix == ACCURACY_SENTINEL_UNMEASURED).sum(axis=1)
    merged["_missing_h"] = acc_matrix.isna().sum(axis=1)
    merged["_day_flow"] = flow_matrix.sum(axis=1, min_count=1)

    stats = merged.groupby("id_uni", as_index=False).agg(
        codice_spira=("codice_spira", "first"),
        nome_via=("nome_via", "first"),
        livello=("livello", "first"),
        tipologia=("tipologia", "first"),
        stato=("stato", "first"),
        direzione=("direzione", "first"),
        latitudine=("latitudine", "first"),
        longitudine=("longitudine", "first"),
        train_days=(FLOW_DATE_FIELD, "nunique"),
        _valid_h=("_valid_h", "sum"),
        _degraded_h=("_degraded_h", "sum"),
        _fault_h=("_fault_h", "sum"),
        _sentinel_h=("_sentinel_h", "sum"),
        _missing_h=("_missing_h", "sum"),
        train_mean_daily_flow=("_day_flow", "mean"),
    )

    total_hours = stats["train_days"] * 24.0
    stats["train_valid_pct"] = (stats["_valid_h"] / total_hours * 100.0).round(2)
    stats["train_degraded_pct"] = (stats["_degraded_h"] / total_hours * 100.0).round(2)
    stats["train_fault_pct"] = (stats["_fault_h"] / total_hours * 100.0).round(2)
    stats["train_sentinel_pct"] = (stats["_sentinel_h"] / total_hours * 100.0).round(2)
    stats["train_missing_pct"] = (stats["_missing_h"] / total_hours * 100.0).round(2)
    stats["train_mean_daily_flow"] = stats["train_mean_daily_flow"].round(1)
    stats = stats.drop(columns=["_valid_h", "_degraded_h", "_fault_h", "_sentinel_h", "_missing_h"])

    stats["dist_centro_km"] = _distance_km(
        stats["latitudine"], stats["longitudine"], PIAZZA_MAGGIORE_COORDS
    ).round(2)
    stats["dist_stadio_km"] = _distance_km(
        stats["latitudine"], stats["longitudine"], STADIO_DALLARA_COORDS
    ).round(2)
    stats["dist_fiera_km"] = _distance_km(
        stats["latitudine"], stats["longitudine"], BOLOGNA_FIERE_COORDS
    ).round(2)

    classified = [
        classify_station_stratum(via, dc, ds, df_)
        for via, dc, ds, df_ in zip(
            stats["nome_via"],
            stats["dist_centro_km"],
            stats["dist_stadio_km"],
            stats["dist_fiera_km"],
            strict=True,
        )
    ]
    stats["stratum"] = [c[0] for c in classified]
    stats["sub_zone"] = [c[1] for c in classified]
    stats["street_key"] = stats["nome_via"].map(_normalize_street_key)
    return stats


def _pick_top_distinct_streets(
    candidates: pd.DataFrame,
    n: int,
    used_ids: set[int],
    used_streets: set[str],
) -> list[dict[str, Any]]:
    """Seleziona fino a n stazioni per flusso giornaliero evitando duplicati di via."""
    picked: list[dict[str, Any]] = []
    ordered = candidates.sort_values(
        ["train_mean_daily_flow", "train_valid_pct", "id_uni"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    for row in ordered.to_dict(orient="records"):
        if len(picked) >= n:
            break
        if row["id_uni"] in used_ids or row["street_key"] in used_streets:
            continue
        picked.append(row)
        used_ids.add(int(row["id_uni"]))
        used_streets.add(str(row["street_key"]))
    return picked


def select_stratified_stations(
    flows_wide: pd.DataFrame,
    accuracy_wide: pd.DataFrame,
    *,
    train_start: str = TRAIN_START,
    train_end: str = TRAIN_END,
    n_per_stratum: int = N_STATIONS_PER_STRATUM,
    min_train_days: int = MIN_TRAIN_DAYS_COVERAGE,
    min_daily_flow: float = MIN_TRAIN_MEAN_DAILY_FLOW,
) -> pd.DataFrame:
    """Seleziona in modo deterministico 20 spire stratificate (4 x 5 strati) su solo Training.

    Regole:
    - Solo stazioni 1-a-1 (id_uni <-> codice_spira), tipologia 'spira', stato 'A',
      copertura >= min_train_days nel training e flusso medio >= min_daily_flow.
    - Diversità stradale: al più una spira per via normalizzata nello stesso strato.
    - Nello strato 'eventi': 2 spire zona Stadio Dall'Ara + 2 spire zona BolognaFiere.
    - Nello strato 'tangenziale': almeno 1 spira su Tangenziale + assi ad alto scorrimento.
    - Inclusione intenzionale di 3 spire 'sensor_health_stress' (1 in viali, 1 in radiali,
      1 in tangenziale) con episodi reali di accuratezza degradata/guasta nel Training.
    """
    stats = compute_training_station_stats(
        flows_wide, accuracy_wide, train_start=train_start, train_end=train_end
    )

    eligible = stats[
        (stats["tipologia"].astype("string").str.lower() == "spira")
        & (stats["stato"].astype("string").str.upper() == "A")
        & (stats["train_days"] >= min_train_days)
        & (stats["train_mean_daily_flow"] >= min_daily_flow)
        & (stats["stratum"].isin(TARGET_STRATA))
    ].copy()

    selected_records: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    stress_low, stress_high = STRESS_STATION_VALID_PCT_RANGE

    for stratum in TARGET_STRATA:
        pool = eligible[eligible["stratum"] == stratum].copy()
        used_streets: set[str] = set()
        stratum_picks: list[dict[str, Any]] = []

        # Eventuale stazione intenzionale per testare il canale sensor_health
        want_stress = stratum in STRESS_TARGET_STRATA and n_per_stratum >= 2
        if want_stress:
            stress_pool = pool[
                (pool["train_valid_pct"] >= stress_low)
                & (pool["train_valid_pct"] <= stress_high)
                & (
                    (pool["train_degraded_pct"] + pool["train_fault_pct"])
                    >= STRESS_STATION_MIN_ISSUE_PCT
                )
            ]
            stress_pick = _pick_top_distinct_streets(stress_pool, 1, used_ids, used_streets)
            for rec in stress_pick:
                rec["selection_role"] = "sensor_health_stress"
                stratum_picks.append(rec)

        remaining = n_per_stratum - len(stratum_picks)
        core_pool = pool[pool["train_valid_pct"] >= CORE_STATION_MIN_VALID_PCT]

        if stratum == "eventi":
            # Bilanciamento esplicito tra Stadio Dall'Ara e BolognaFiere
            n_stadio = remaining // 2
            n_fiera = remaining - n_stadio
            stadio_picks = _pick_top_distinct_streets(
                core_pool[core_pool["sub_zone"] == "stadio_dallara"],
                n_stadio,
                used_ids,
                used_streets,
            )
            fiera_picks = _pick_top_distinct_streets(
                core_pool[core_pool["sub_zone"] == "bolognafiere"],
                n_fiera,
                used_ids,
                used_streets,
            )
            for rec in stadio_picks + fiera_picks:
                rec["selection_role"] = "core"
                stratum_picks.append(rec)
        elif stratum == "tangenziale":
            # Includi almeno 1 spira direttamente sulla Tangenziale se disponibile
            direct_picks = _pick_top_distinct_streets(
                core_pool[core_pool["sub_zone"] == "tangenziale_diretta"],
                min(1, remaining),
                used_ids,
                used_streets,
            )
            for rec in direct_picks:
                rec["selection_role"] = "core"
                stratum_picks.append(rec)
            still_needed = n_per_stratum - len(stratum_picks)
            other_picks = _pick_top_distinct_streets(
                core_pool, still_needed, used_ids, used_streets
            )
            for rec in other_picks:
                rec["selection_role"] = "core"
                stratum_picks.append(rec)
        else:
            core_picks = _pick_top_distinct_streets(core_pool, remaining, used_ids, used_streets)
            for rec in core_picks:
                rec["selection_role"] = "core"
                stratum_picks.append(rec)

        if len(stratum_picks) < n_per_stratum:
            # Fallback controllato sullo stesso strato se restano posti liberi
            fallback_picks = _pick_top_distinct_streets(
                pool, n_per_stratum - len(stratum_picks), used_ids, used_streets
            )
            for rec in fallback_picks:
                rec["selection_role"] = "core_fallback"
                stratum_picks.append(rec)

        if len(stratum_picks) != n_per_stratum:
            raise ValueError(
                f"Strato '{stratum}': attese {n_per_stratum} spire, trovate {len(stratum_picks)}."
            )

        selected_records.extend(stratum_picks)

    selected_df = pd.DataFrame(selected_records)
    selected_df["id_uni"] = selected_df["id_uni"].astype("int64")
    selected_df = selected_df.sort_values(
        ["stratum", "selection_role", "train_mean_daily_flow", "id_uni"],
        ascending=[True, True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return selected_df


def melt_flows_wide_to_long(flows_wide: pd.DataFrame) -> pd.DataFrame:
    """Trasforma i flussi da wide (24 colonne orarie) a long (1 riga per spira-ora)."""
    missing_cols = [
        c
        for c in (FLOW_DATE_FIELD, "id_uni", "codice_spira", *FLOW_HOUR_COLS)
        if c not in flows_wide.columns
    ]
    if missing_cols:
        raise ValueError(f"Colonne mancanti nei flussi wide: {missing_cols[:8]}")

    id_vars = [FLOW_DATE_FIELD, "id_uni", "codice_spira"]
    long_df = flows_wide[id_vars + list(FLOW_HOUR_COLS)].melt(
        id_vars=id_vars,
        value_vars=list(FLOW_HOUR_COLS),
        var_name="_hour_slot",
        value_name="flow",
    )
    long_df["hour"] = long_df["_hour_slot"].map(FLOW_HOUR_MAP).astype("int8")
    long_df["date"] = long_df[FLOW_DATE_FIELD].astype("string")
    long_df["timestamp"] = pd.to_datetime(long_df["date"], format="%Y-%m-%d") + pd.to_timedelta(
        long_df["hour"], unit="h"
    )
    long_df["flow"] = pd.to_numeric(long_df["flow"], errors="coerce").astype("float64")
    long_df["id_uni"] = long_df["id_uni"].astype("int64")
    long_df = long_df.drop(columns=["_hour_slot", FLOW_DATE_FIELD])
    return long_df


def melt_accuracy_wide_to_long(accuracy_wide: pd.DataFrame) -> pd.DataFrame:
    """Deduplica e trasforma l'accuratezza da wide (24 colonne orarie) a long."""
    dedup = deduplicate_accuracy_wide(accuracy_wide)
    missing_cols = [c for c in ACCURACY_HOUR_COLS if c not in dedup.columns]
    if missing_cols:
        raise ValueError(f"Colonne orarie mancanti in accuratezza: {missing_cols[:8]}")

    long_df = dedup[[ACCURACY_DATE_FIELD, "codice_spira_2", *ACCURACY_HOUR_COLS]].melt(
        id_vars=[ACCURACY_DATE_FIELD, "codice_spira_2"],
        value_vars=list(ACCURACY_HOUR_COLS),
        var_name="_hour_slot",
        value_name="accuracy_raw",
    )
    long_df["hour"] = long_df["_hour_slot"].map(ACCURACY_HOUR_MAP).astype("int8")
    long_df["date"] = long_df[ACCURACY_DATE_FIELD].astype("string")
    long_df["accuracy_pct"] = parse_accuracy_series(long_df["accuracy_raw"])
    long_df = long_df.rename(columns={"codice_spira_2": "codice_spira"})
    long_df = long_df[["date", "codice_spira", "hour", "accuracy_pct"]]
    return long_df


def classify_measurement_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Applica la policy di qualità e DST del Problem Framing, creando 'flow_clean'."""
    out = df.copy()
    date_str = out["timestamp"].dt.strftime("%Y-%m-%d")

    out["is_dst_spring_missing"] = date_str.isin(DST_SPRING_DATES) & (
        out["hour"] == DST_TRANSITION_HOUR
    )
    out["is_dst_autumn_ambiguous"] = date_str.isin(DST_AUTUMN_DATES) & (
        out["hour"] == DST_TRANSITION_HOUR
    )

    acc = out["accuracy_pct"]
    conditions = [
        out["is_dst_spring_missing"],
        acc.isna(),
        acc == ACCURACY_SENTINEL_UNMEASURED,
        (acc >= 0.0) & (acc < ACCURACY_DEGRADED_MIN_PCT),
        (acc >= ACCURACY_DEGRADED_MIN_PCT) & (acc < ACCURACY_VALID_MIN_PCT),
        acc >= ACCURACY_VALID_MIN_PCT,
    ]
    choices = [
        "dst_missing",
        "missing_accuracy",
        "unmeasured",
        "fault",
        "degraded",
        "valid",
    ]
    out["quality_status"] = np.select(conditions, choices, default="missing_accuracy")

    # Rilevamento strettamente causale di "silent flatline zero" (>= 24h consecutive a 0 veicoli
    # nonostante accuratezza nominale alta: guasto silente o chiusura prolungata).
    if "id_uni" in out.columns:
        out = out.sort_values(["id_uni", "timestamp"], kind="mergesort").reset_index(drop=True)
        is_zero = (out["flow"] == 0.0).astype("int8")
        consec_zeros = is_zero.groupby(out["id_uni"], sort=False).transform(
            lambda s: s.rolling(window=FLATLINE_ZERO_HOURS, min_periods=FLATLINE_ZERO_HOURS).sum()
        )
        out["is_silent_flatline_zero"] = (consec_zeros == FLATLINE_ZERO_HOURS) & (
            out["quality_status"] == "valid"
        )
    else:
        is_zero = (out["flow"] == 0.0).astype("int8")
        consec_zeros = is_zero.rolling(
            window=FLATLINE_ZERO_HOURS, min_periods=FLATLINE_ZERO_HOURS
        ).sum()
        out["is_silent_flatline_zero"] = (consec_zeros == FLATLINE_ZERO_HOURS) & (
            out["quality_status"] == "valid"
        )

    out["is_valid_tier1"] = (out["quality_status"] == "valid") & (~out["is_silent_flatline_zero"])
    out["is_valid_tier2"] = out["quality_status"].isin(["valid", "degraded"]) & (
        ~out["is_silent_flatline_zero"]
    )
    out["is_sensor_health_issue"] = (
        out["quality_status"].isin(["fault", "unmeasured", "missing_accuracy"])
        | out["is_silent_flatline_zero"]
    )

    # flow_clean mantiene i flussi solo per misure utilizzabili (valid/degraded non flatline);
    # azzera a NaN guasti, sentinella -1%, DST e flatline silenti per evitare fake-zero nei lag.
    out["flow_clean"] = out["flow"].where(out["is_valid_tier2"], np.nan)
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge feature temporali, festività italiane, San Petronio (4 ottobre) e regimi noti."""
    out = df.copy()
    ts = out["timestamp"]

    out["day_of_week"] = ts.dt.day_of_week.astype("int8")  # 0=Lun .. 6=Dom
    out["is_weekend"] = out["day_of_week"] >= 5
    out["month"] = ts.dt.month.astype("int8")
    out["day"] = ts.dt.day.astype("int8")
    out["day_of_year"] = ts.dt.day_of_year.astype("int16")
    out["week_of_year"] = ts.dt.isocalendar().week.astype("int16")

    # Codifiche cicliche
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.25)

    # Festività nazionali italiane + San Petronio (patrono di Bologna, 4 ottobre)
    years = sorted(ts.dt.year.unique().tolist())
    it_holidays = holidays.country_holidays("IT", years=years)
    dates_obj = ts.dt.date
    out["is_national_holiday"] = dates_obj.isin(it_holidays)
    out["is_san_petronio"] = (out["month"] == SAN_PETRONIO_MONTH) & (out["day"] == SAN_PETRONIO_DAY)
    out["is_holiday"] = out["is_national_holiday"] | out["is_san_petronio"]

    # Prefestivo e ponte (feriale singolo tra festivo e weekend)
    next_day = (ts + pd.Timedelta(days=1)).dt.date
    prev_day = (ts - pd.Timedelta(days=1)).dt.date
    holiday_set = set(it_holidays.keys()) | {
        pd.Timestamp(year=y, month=SAN_PETRONIO_MONTH, day=SAN_PETRONIO_DAY).date() for y in years
    }
    out["is_holiday_eve"] = (~out["is_holiday"]) & next_day.isin(holiday_set)
    out["is_bridge_day"] = (
        (~out["is_holiday"])
        & (~out["is_weekend"])
        & (
            ((out["day_of_week"] == 4) & prev_day.isin(holiday_set))
            | ((out["day_of_week"] == 0) & next_day.isin(holiday_set))
        )
    )

    # Regimi stagionali bolognesi noti (Problem Framing §4)
    out["is_august"] = out["month"] == 8
    out["is_ferragosto_week"] = (out["month"] == 8) & (out["day"] >= 10) & (out["day"] <= 20)
    out["is_christmas_period"] = ((out["month"] == 12) & (out["day"] >= 23)) | (
        (out["month"] == 1) & (out["day"] <= 6)
    )

    regime_conds = [
        out["is_holiday"],
        out["is_weekend"],
        out["is_christmas_period"],
        out["is_august"],
        out["is_bridge_day"],
    ]
    regime_labels = [
        "festivo",
        "weekend",
        "natale_feriale",
        "agosto_feriale",
        "ponte_feriale",
    ]
    out["day_regime"] = np.select(regime_conds, regime_labels, default="feriale")
    return out


def assign_chronological_split(
    df: pd.DataFrame,
    *,
    train_start: str = TRAIN_START,
    train_end: str = TRAIN_END,
    val_start: str = VAL_START,
    val_end: str = VAL_END,
    test_start: str = TEST_START,
    test_end: str = TEST_END,
) -> pd.DataFrame:
    """Assegna lo split temporale fisso (train / val / test) verificando assenza di overlap."""
    out = df.copy()
    date_str = out["timestamp"].dt.strftime("%Y-%m-%d")

    conds = [
        (date_str >= train_start) & (date_str <= train_end),
        (date_str >= val_start) & (date_str <= val_end),
        (date_str >= test_start) & (date_str <= test_end),
    ]
    out["split"] = np.select(conds, ["train", "val", "test"], default="out_of_range")

    if (out["split"] == "out_of_range").any():
        bad_dates = date_str[out["split"] == "out_of_range"].unique()[:5].tolist()
        raise ValueError(f"Rilevate date fuori dagli split configurati: {bad_dates}")
    return out


def add_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcola feature lag e rolling STRETTAMENTE CAUSALI per singola spira su flow_clean.

    Garanzie anti-leakage:
    - Ordinamento esplicito per (id_uni, timestamp).
    - Calcolo isolato per singola spira (groupby('id_uni')).
    - Ogni rolling usa shift(1): nessun valore al tempo t o t+k entra nelle feature.
    - I lag operano su flow_clean (NaN nei guasti/DST) per non iniettare zeri fittizi.
    """
    out = df.sort_values(["id_uni", "timestamp"], kind="mergesort").reset_index(drop=True)

    # Verifica regolarità della griglia oraria per singola spira (shift(k) == k ore esatte)
    ts_diffs = out.groupby("id_uni", sort=False)["timestamp"].diff().dropna()
    if not ts_diffs.empty and (ts_diffs != pd.Timedelta(hours=1)).any():
        bad_diffs = ts_diffs[ts_diffs != pd.Timedelta(hours=1)].unique()[:5].tolist()
        raise ValueError(
            f"Griglia oraria non regolare per singola spira prima del calcolo dei lag: {bad_diffs}"
        )

    grp = out.groupby("id_uni", sort=False)["flow_clean"]

    out["flow_lag_1h"] = grp.shift(1)
    out["flow_lag_2h"] = grp.shift(2)
    out["flow_lag_24h"] = grp.shift(24)
    out["flow_lag_168h"] = grp.shift(168)

    # Finestre mobili strettamente passate (escludono sempre t tramite shift(1))
    out["flow_roll_mean_24h"] = grp.transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=12).mean()
    )
    out["flow_roll_std_24h"] = grp.transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=12).std()
    )

    # Mediana causale delle 4 settimane precedenti nella stessa ora e stesso giorno della settimana
    lag_w1 = grp.shift(168)
    lag_w2 = grp.shift(336)
    lag_w3 = grp.shift(504)
    lag_w4 = grp.shift(672)
    out["flow_same_hour_4w_median"] = pd.concat([lag_w1, lag_w2, lag_w3, lag_w4], axis=1).median(
        axis=1, skipna=True
    )

    # Flag di disponibilità del dato alla stessa ora del giorno prima / settimana prima
    out["flow_diff_1h_lag"] = out["flow_lag_1h"] - out["flow_lag_2h"]
    return out


def build_clean_panel(
    flows_wide: pd.DataFrame,
    accuracy_wide: pd.DataFrame,
    weather_df: pd.DataFrame,
    selected_stations: pd.DataFrame,
) -> pd.DataFrame:
    """Costruisce il pannello orario unificato (flussi + accuratezza + meteo + feature)."""
    selected_ids = set(selected_stations["id_uni"].astype("int64").tolist())
    expected_code_map = dict(
        zip(
            selected_stations["id_uni"].astype("int64"),
            selected_stations["codice_spira"].astype("string"),
            strict=True,
        )
    )

    # Filtra i flussi alle sole spire selezionate e controlla coerenza codice_spira
    f_sel = flows_wide[flows_wide["id_uni"].isin(selected_ids)].copy()
    f_sel["codice_spira"] = f_sel["codice_spira"].astype("string")
    f_sel = f_sel.drop_duplicates(subset=[FLOW_DATE_FIELD, "id_uni"], keep="first")

    # Verifica che il codice_spira non cambi nel tempo per le spire selezionate
    mismatched = f_sel["id_uni"].map(expected_code_map) != f_sel["codice_spira"]
    if mismatched.any():
        bad_ids = f_sel.loc[mismatched, "id_uni"].unique().tolist()
        raise ValueError(f"Rilevato cambio di codice_spira nel periodo per id_uni={bad_ids}.")

    flows_long = melt_flows_wide_to_long(f_sel)

    # Filtra accuratezza ai codici selezionati prima del melt (più veloce e leggero)
    selected_codes = set(expected_code_map.values())
    a_sel = accuracy_wide[
        accuracy_wide["codice_spira_2"].astype("string").isin(selected_codes)
    ].copy()
    acc_long = melt_accuracy_wide_to_long(a_sel)

    # Join esatto su (date, codice_spira, hour)
    panel = flows_long.merge(
        acc_long,
        on=["date", "codice_spira", "hour"],
        how="left",
        validate="one_to_one",
    )

    # Controllo univocità assoluta su (id_uni, timestamp)
    if panel.duplicated(subset=["id_uni", "timestamp"]).any():
        n_dup = int(panel.duplicated(subset=["id_uni", "timestamp"]).sum())
        raise ValueError(f"Rilevate {n_dup} righe duplicate su (id_uni, timestamp) dopo il join.")

    # Join metadati statici delle stazioni
    meta_cols = [
        "id_uni",
        "nome_via",
        "direzione",
        "stratum",
        "sub_zone",
        "selection_role",
        "latitudine",
        "longitudine",
    ]
    panel = panel.merge(
        selected_stations[meta_cols], on="id_uni", how="left", validate="many_to_one"
    )

    # Controllo fuso orario meteo e join su timestamp locale Europe/Rome
    if "source_timezone" in weather_df.columns:
        tz_values = set(weather_df["source_timezone"].dropna().astype(str).unique())
        if tz_values != {TIMEZONE}:
            raise ValueError(
                f"Timezone meteo non coerente: attesa {{{TIMEZONE}}}, trovata {tz_values}."
            )

    weather_clean = weather_df.copy()
    weather_clean["timestamp"] = pd.to_datetime(weather_clean["timestamp"])
    weather_clean = weather_clean.drop_duplicates(subset=["timestamp"], keep="first")
    weather_cols = [
        c
        for c in (
            "timestamp",
            "temperature_2m",
            "precipitation",
            "rain",
            "snowfall",
            "wind_speed_10m",
            "weather_code",
        )
        if c in weather_clean.columns
    ]
    panel = panel.merge(
        weather_clean[weather_cols],
        on="timestamp",
        how="left",
        validate="many_to_one",
    )
    if "precipitation" in panel.columns:
        panel["is_rain"] = panel["precipitation"] >= 0.2
        panel["is_heavy_rain"] = panel["precipitation"] >= 2.0

    # Qualità misura, DST, calendario, split cronologico e feature causali
    panel = classify_measurement_quality(panel)
    panel = add_calendar_features(panel)
    panel = assign_chronological_split(panel)
    panel = add_causal_features(panel)

    return panel


def load_raw_datasets(
    raw_dir: Path = DATA_RAW_DIR,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    *,
    allow_upstream_drift: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carica i file Parquet grezzi da data/raw/ usando il manifest se presente."""
    raw_dir = Path(raw_dir)
    manifest_path = raw_dir / "download_manifest.json"

    if manifest_path.exists():
        from src.data_loading import _load_expected_checksums, verify_file_sha256

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        arts = manifest["artifacts"]
        expected_checksums, ref_files = _load_expected_checksums(
            raw_dir, allow_upstream_drift=allow_upstream_drift
        )
        for info in arts.values():
            fname = str(info["file"])
            art_path = raw_dir / fname
            expected = expected_checksums.get(fname) or info.get("sha256")
            if expected:
                verify_file_sha256(art_path, expected, is_reference=fname in ref_files)
        flow_frames = [
            pd.read_parquet(raw_dir / info["file"])
            for key, info in sorted(arts.items())
            if key.startswith("flows_")
        ]
        acc_frames = [
            pd.read_parquet(raw_dir / info["file"])
            for key, info in sorted(arts.items())
            if key.startswith("accuracy_")
        ]
        weather_df = pd.read_parquet(raw_dir / arts["weather_bologna"]["file"])
    else:
        flow_frames = [pd.read_parquet(p) for p in sorted(raw_dir.glob("flows_*.parquet"))]
        acc_frames = [pd.read_parquet(p) for p in sorted(raw_dir.glob("accuracy_*.parquet"))]
        weather_df = pd.read_parquet(raw_dir / f"weather_bologna_{start_date}_{end_date}.parquet")

    flows_wide = pd.concat(flow_frames, ignore_index=True)
    accuracy_wide = pd.concat(acc_frames, ignore_index=True)
    return flows_wide, accuracy_wide, weather_df


def run_preprocessing_pipeline(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    *,
    allow_upstream_drift: bool = False,
) -> dict[str, Any]:
    """Esegue la pipeline completa di Fase 2a e salva gli artefatti in data/processed/."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    flows_wide, accuracy_wide, weather_df = load_raw_datasets(
        raw_dir=raw_dir, allow_upstream_drift=allow_upstream_drift
    )

    # 1) Selezione stratificata rigorosamente su solo Training
    selected_stations = select_stratified_stations(
        flows_wide=flows_wide,
        accuracy_wide=accuracy_wide,
        train_start=TRAIN_START,
        train_end=TRAIN_END,
    )

    # 2) Costruzione pannello orario pulito + feature causali
    panel = build_clean_panel(
        flows_wide=flows_wide,
        accuracy_wide=accuracy_wide,
        weather_df=weather_df,
        selected_stations=selected_stations,
    )

    # 3) Salvataggio artefatti
    stations_parquet = processed_dir / "selected_stations.parquet"
    stations_csv = processed_dir / "selected_stations.csv"
    panel_parquet = processed_dir / "traffic_panel_20_stations.parquet"
    summary_json = processed_dir / "preprocessing_summary.json"

    selected_stations.to_parquet(stations_parquet, index=False)
    selected_stations.to_csv(stations_csv, index=False)
    panel.to_parquet(panel_parquet, index=False)

    split_counts = {str(k): int(v) for k, v in panel["split"].value_counts().items()}
    quality_counts = {str(k): int(v) for k, v in panel["quality_status"].value_counts().items()}
    quality_by_split = {
        str(sp): {
            str(q): round(float(pct), 2)
            for q, pct in (grp["quality_status"].value_counts(normalize=True) * 100.0).items()
        }
        for sp, grp in panel.groupby("split")
    }

    non_dst_weather_missing = int(
        (panel["temperature_2m"].isna() & ~panel["is_dst_spring_missing"]).sum()
    )
    if non_dst_weather_missing > 0:
        raise ValueError(
            f"Rilevate {non_dst_weather_missing} righe non-DST prive di dato meteo dopo il join."
        )

    summary = {
        "n_selected_stations": int(len(selected_stations)),
        "strata_counts": {
            str(k): int(v) for k, v in selected_stations["stratum"].value_counts().items()
        },
        "selection_roles": {
            str(k): int(v) for k, v in selected_stations["selection_role"].value_counts().items()
        },
        "panel_rows": int(len(panel)),
        "panel_columns": int(panel.shape[1]),
        "date_min": str(panel["timestamp"].min()),
        "date_max": str(panel["timestamp"].max()),
        "split_row_counts": split_counts,
        "quality_row_counts": quality_counts,
        "quality_pct_by_split": quality_by_split,
        "weather_missing_rows": int(panel["temperature_2m"].isna().sum()),
        "weather_missing_non_dst_rows": non_dst_weather_missing,
        "dst_spring_missing_rows": int(panel["is_dst_spring_missing"].sum()),
        "dst_autumn_ambiguous_rows": int(panel["is_dst_autumn_ambiguous"].sum()),
        "silent_flatline_zero_rows": int(panel["is_silent_flatline_zero"].sum()),
        "duplicate_station_timestamp_rows": int(panel.duplicated(["id_uni", "timestamp"]).sum()),
    }
    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Esegue preprocessing, selezione stratificata su Training e feature causali."
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument(
        "--allow-upstream-drift",
        action="store_true",
        help="Accetta dati a monte diversi dallo snapshot di riferimento data/raw_checksums.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_preprocessing_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        allow_upstream_drift=args.allow_upstream_drift,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
