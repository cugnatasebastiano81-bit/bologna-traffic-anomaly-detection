"""Download riproducibile con cache locale Parquet per i dati di traffico e meteo di Bologna.

Fonti gestite:
- Flussi orari delle spire induttive (Open Data Comune di Bologna, API OpenDataSoft v2.1).
- Accuratezza percentuale oraria delle spire (Open Data Comune di Bologna).
- Serie meteo storiche orarie di Bologna (Open-Meteo Archive API, timezone Europe/Rome).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import (
    ACCURACY_DATASET_TEMPLATE,
    ACCURACY_DATE_FIELD,
    BOLOGNA_LAT,
    BOLOGNA_LON,
    BOLOGNA_OPENDATA_BASE_URL,
    DATA_RAW_DIR,
    END_DATE,
    FLOW_DATASET_TEMPLATE,
    FLOW_DATE_FIELD,
    OPEN_METEO_ARCHIVE_URL,
    START_DATE,
    TIMEZONE,
    WEATHER_HOURLY_VARS,
)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def validate_date_range(start_date: str, end_date: str) -> tuple[date, date]:
    """Valida formato ISO (YYYY-MM-DD) e ordine cronologico degli estremi."""
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError(
            f"Intervallo date non valido: start_date ({start_date}) > end_date ({end_date})."
        )
    return start, end


def years_in_range(start_date: str, end_date: str) -> list[int]:
    """Restituisce la lista ordinata degli anni coperti dall'intervallo inclusivo."""
    start, end = validate_date_range(start_date, end_date)
    return list(range(start.year, end.year + 1))


def clip_year_range(year: int, start_date: str, end_date: str) -> tuple[str, str]:
    """Calcola il sotto-intervallo [inizio, fine] relativo a un singolo anno."""
    start, end = validate_date_range(start_date, end_date)
    year_start = max(start, date(year, 1, 1))
    year_end = min(end, date(year, 12, 31))
    if year_start > year_end:
        raise ValueError(f"L'anno {year} non interseca l'intervallo [{start_date}, {end_date}].")
    return year_start.isoformat(), year_end.isoformat()


def _get_json_with_retry(
    url: str,
    params: dict[str, Any],
    *,
    session: requests.Session | None = None,
    timeout: int = 180,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> Any:
    """Esegue una GET HTTP con retry esponenziale su errori transitori o JSON troncati."""
    client = session or requests.Session()
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.get(url, params=params, timeout=timeout)
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                time.sleep(backoff_seconds * (2 ** (attempt - 1)))
                continue
            response.raise_for_status()
            return response.json()
        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ContentDecodingError,
            ValueError,
        ) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(backoff_seconds * (2 ** (attempt - 1)))
                continue
            raise
        except requests.HTTPError:
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Download fallito senza risposta valida per {url}")


def build_bologna_export_url(dataset_id: str) -> str:
    """Costruisce l'URL di esportazione JSON senza limite di paginazione."""
    return f"{BOLOGNA_OPENDATA_BASE_URL}/{dataset_id}/exports/json"


def fetch_bologna_dataset(
    dataset_id: str,
    date_field: str,
    start_date: str,
    end_date: str,
    *,
    session: requests.Session | None = None,
    timeout: int = 180,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> pd.DataFrame:
    """Scarica un dataset annuale dal portale Open Data del Comune di Bologna."""
    validate_date_range(start_date, end_date)
    url = build_bologna_export_url(dataset_id)
    params = {"where": f"{date_field} >= '{start_date}' AND {date_field} <= '{end_date}'"}
    payload = _get_json_with_retry(
        url,
        params,
        session=session,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )
    if not isinstance(payload, list) or len(payload) == 0:
        raise ValueError(
            f"Payload vuoto o non valido ricevuto per {dataset_id} "
            f"nell'intervallo [{start_date}, {end_date}]."
        )
    df = pd.DataFrame(payload)
    if date_field not in df.columns:
        raise ValueError(
            f"Colonna data attesa '{date_field}' assente in {dataset_id}. "
            f"Colonne presenti: {list(df.columns)[:10]}"
        )
    return df


def fetch_bologna_flows(
    year: int,
    start_date: str,
    end_date: str,
    *,
    session: requests.Session | None = None,
    timeout: int = 180,
) -> pd.DataFrame:
    """Scarica i flussi veicolari orari delle spire per un singolo anno."""
    sub_start, sub_end = clip_year_range(year, start_date, end_date)
    dataset_id = FLOW_DATASET_TEMPLATE.format(year=year)
    return fetch_bologna_dataset(
        dataset_id=dataset_id,
        date_field=FLOW_DATE_FIELD,
        start_date=sub_start,
        end_date=sub_end,
        session=session,
        timeout=timeout,
    )


def fetch_bologna_accuracy(
    year: int,
    start_date: str,
    end_date: str,
    *,
    session: requests.Session | None = None,
    timeout: int = 180,
) -> pd.DataFrame:
    """Scarica l'accuratezza oraria percentuale delle spire per un singolo anno."""
    sub_start, sub_end = clip_year_range(year, start_date, end_date)
    dataset_id = ACCURACY_DATASET_TEMPLATE.format(year=year)
    return fetch_bologna_dataset(
        dataset_id=dataset_id,
        date_field=ACCURACY_DATE_FIELD,
        start_date=sub_start,
        end_date=sub_end,
        session=session,
        timeout=timeout,
    )


def fetch_weather_hourly(
    start_date: str,
    end_date: str,
    *,
    lat: float = BOLOGNA_LAT,
    lon: float = BOLOGNA_LON,
    hourly_vars: tuple[str, ...] = WEATHER_HOURLY_VARS,
    tz: str = TIMEZONE,
    session: requests.Session | None = None,
    timeout: int = 60,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> pd.DataFrame:
    """Scarica le serie meteo storiche orarie da Open-Meteo in GMT e converte in ora civile DST.

    Note metodologiche:
    - Open-Meteo Archive con ``timezone=Europe/Rome`` restituisce un offset fisso (+1/+2 in base
      alla stagione della chiamata) invece delle transizioni DST reali. Per garantire allineamento
      esatto con l'ora civile delle spire di Bologna si richiede ``timezone=GMT`` su una finestra
      estesa di ±1 giorno e si converte localmente via ``tz_convert(tz)``.
    - Sul cambio d'ora primaverile l'ora inesistente (02:00) non compare nella serie meteo
      (coerente con ``dst_missing`` delle spire). Sul cambio d'ora autunnale le due ore UTC che
      ricadono sull'ora civile 02:00 vengono aggregate in modo deterministico (media per variabili
      istantanee, somma per precipitazioni, massimo per codice WMO).
    - In Open-Meteo ``precipitation``/``rain``/``snowfall`` al timestamp ``t`` rappresentano la
      cumulata sull'ora precedente ``[t-1, t]``: l'allineamento diretto su ``hour=t`` (flusso
      su ``[t, t+1)``) mantiene la feature strettamente causale per il forecasting 1-step-ahead.
    """
    start, end = validate_date_range(start_date, end_date)
    fetch_start = (start - timedelta(days=1)).isoformat()
    fetch_end = (end + timedelta(days=1)).isoformat()
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": fetch_start,
        "end_date": fetch_end,
        "hourly": ",".join(hourly_vars),
        "timezone": "GMT",
    }
    payload = _get_json_with_retry(
        OPEN_METEO_ARCHIVE_URL,
        params,
        session=session,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )
    if not isinstance(payload, dict) or "hourly" not in payload:
        raise ValueError("Risposta Open-Meteo priva della chiave 'hourly'.")

    hourly = payload["hourly"]
    if "time" not in hourly or len(hourly["time"]) == 0:
        raise ValueError("Risposta Open-Meteo priva della serie 'hourly.time'.")

    missing_vars = [var for var in hourly_vars if var not in hourly]
    if missing_vars:
        raise ValueError(f"Variabili meteo mancanti nella risposta Open-Meteo: {missing_vars}")

    df = pd.DataFrame(hourly)
    ts_utc = pd.to_datetime(df["time"], format="%Y-%m-%dT%H:%M", errors="raise", utc=True)
    if ts_utc.isna().any():
        raise ValueError("Rilevati timestamp NaT nei dati meteo Open-Meteo.")

    ts_local = ts_utc.dt.tz_convert(tz)
    df["utc_offset_hours"] = ts_local.map(lambda t: float(t.utcoffset().total_seconds() / 3600.0))
    df["timestamp"] = ts_local.dt.tz_localize(None)
    df = df.drop(columns=["time"])

    # Filtra esattamente alla finestra civile locale richiesta [start_date 00:00, end_date 23:00]
    win_start = pd.Timestamp(start_date)
    win_end = pd.Timestamp(end_date) + pd.Timedelta(hours=23)
    df = df[(df["timestamp"] >= win_start) & (df["timestamp"] <= win_end)].copy()
    if df.empty:
        raise ValueError(
            f"Nessun timestamp meteo nella finestra locale [{start_date}, {end_date}] ({tz})."
        )

    # Aggregazione deterministica sull'eventuale ora ripetuta del cambio d'ora autunnale (02:00)
    if df["timestamp"].duplicated().any():
        agg_spec: dict[str, str] = {}
        for col in df.columns:
            if col == "timestamp":
                continue
            if col in ("precipitation", "rain", "snowfall"):
                agg_spec[col] = "sum"
            elif col == "weather_code":
                agg_spec[col] = "max"
            else:
                agg_spec[col] = "mean"
        df = df.groupby("timestamp", as_index=False, sort=True).agg(agg_spec)
    else:
        df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # Metadati espliciti di provenienza per tracciabilità e controlli DST in preprocessing
    df["source_timezone"] = str(tz)
    df["source_utc_converted"] = True
    return df


def sha256_file(path: Path) -> str:
    """Calcola l'impronta SHA-256 esadecimale di un file locale."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_file_sha256(
    path: Path,
    expected_sha256: str,
    *,
    is_reference: bool = False,
) -> None:
    """Verifica l'integrità SHA-256 di un file in cache sollevando ValueError se alterato."""
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        if is_reference:
            raise ValueError(
                f"Checksum SHA-256 non valido per {path.name} rispetto al riferimento del report "
                f"(data/raw_checksums.json): atteso {expected_sha256}, trovato {actual}. "
                "I dati a monte potrebbero essere cambiati rispetto allo snapshot del report: "
                "se intendi accettare i nuovi dati (i risultati possono differire), "
                "usa --allow-upstream-drift."
            )
        raise ValueError(
            f"Checksum SHA-256 non valido per {path.name}: "
            f"atteso {expected_sha256}, trovato {actual}. "
            "Usa --force (o --force-weather) per riscaricare il file integro."
        )


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Scrive un file Parquet in modo atomico via file temporaneo + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(content: str, path: Path) -> None:
    """Scrive un file di testo UTF-8 in modo atomico via file temporaneo + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_expected_checksums(
    output_dir: Path,
    *,
    allow_upstream_drift: bool = False,
) -> tuple[dict[str, str], set[str]]:
    """Carica gli SHA-256 attesi e l'insieme dei file vincolati al riferimento del report.

    Se ``allow_upstream_drift`` è attivo (o registrato nel manifest locale), i checksum del
    manifest locale sostituiscono il riferimento ``data/raw_checksums.json`` così da
    permettere l'uso consapevole di dati a monte aggiornati mantenendo il controllo contro
    corruzioni locali su disco.
    """
    manifest_hashes: dict[str, str] = {}
    manifest_allows_drift = False
    manifest_path = output_dir / "download_manifest.json"
    if manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_allows_drift = bool(manifest_data.get("allow_upstream_drift", False))
        for info in manifest_data.get("artifacts", {}).values():
            if "file" in info and "sha256" in info:
                manifest_hashes[str(info["file"])] = str(info["sha256"])

    effective_drift = allow_upstream_drift or manifest_allows_drift
    expected = dict(manifest_hashes)
    ref_files: set[str] = set()
    if not effective_drift:
        for fname, digest in _load_reference_checksums(output_dir).items():
            expected[fname] = digest
            ref_files.add(fname)
    return expected, ref_files


def _load_reference_checksums(output_dir: Path) -> dict[str, str]:
    """Carica gli SHA-256 di riferimento dal file versionato ``data/raw_checksums.json``."""
    ref_path = output_dir.parent / "raw_checksums.json"
    if not ref_path.exists():
        return {}
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    return {str(fname): str(digest) for fname, digest in ref_data.get("files", {}).items()}


def _normalize_object_columns_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Converte eventuali campi nidificati (dict/list, es. geo_point_2d) in JSON stringa.

    Evita errori di serializzazione PyArrow su colonne eterogenee mantenendo intatto il dato grezzo.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            has_nested = out[col].map(lambda v: isinstance(v, (dict, list))).any()
            if has_nested:
                out[col] = out[col].map(
                    lambda v: (
                        json.dumps(v, sort_keys=True, ensure_ascii=False)
                        if isinstance(v, (dict, list))
                        else v
                    )
                )
    return out


def _record_artifact(
    path: Path,
    df: pd.DataFrame,
    source_url: str,
    date_range: tuple[str, str],
    from_cache: bool,
) -> dict[str, Any]:
    """Costruisce i metadati tracciabili per il manifest di download."""
    return {
        "file": path.name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "start_date": date_range[0],
        "end_date": date_range[1],
        "source_url": source_url,
        "from_cache": from_cache,
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def download_all_raw(
    output_dir: Path = DATA_RAW_DIR,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    *,
    force: bool = False,
    force_weather: bool = False,
    verify_cache: bool = True,
    allow_upstream_drift: bool = False,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Scarica o legge da cache (verificando SHA-256) i dataset grezzi e aggiorna il manifest."""
    validate_date_range(start_date, end_date)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if verify_cache:
        expected_checksums, ref_files = _load_expected_checksums(
            output_dir, allow_upstream_drift=allow_upstream_drift
        )
        reference_checksums = _load_reference_checksums(output_dir)
    else:
        expected_checksums, ref_files, reference_checksums = {}, set(), {}

    upstream_drift_detected = False
    manifest_path = output_dir / "download_manifest.json"
    if manifest_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev_manifest.get("allow_upstream_drift", False):
            allow_upstream_drift = True

    def _check_fresh_against_ref(path: Path) -> None:
        nonlocal upstream_drift_detected
        if not verify_cache or path.name not in reference_checksums:
            return
        expected = reference_checksums[path.name]
        actual = sha256_file(path)
        if actual.lower() != expected.lower():
            if allow_upstream_drift:
                upstream_drift_detected = True
                print(
                    f"[WARN] {path.name}: i dati a monte differiscono dallo SHA-256 del report "
                    "(accettati con --allow-upstream-drift; i risultati potrebbero variare)."
                )
            else:
                verify_file_sha256(path, expected, is_reference=True)

    artifacts: dict[str, Any] = {}
    years = years_in_range(start_date, end_date)

    for year in years:
        sub_start, sub_end = clip_year_range(year, start_date, end_date)

        # 1) Flussi veicolari annuali
        flow_path = output_dir / f"flows_{year}_{sub_start}_{sub_end}.parquet"
        flow_dataset_id = FLOW_DATASET_TEMPLATE.format(year=year)
        flow_url = build_bologna_export_url(flow_dataset_id)
        if flow_path.exists() and not force:
            if flow_path.name in expected_checksums:
                verify_file_sha256(
                    flow_path,
                    expected_checksums[flow_path.name],
                    is_reference=flow_path.name in ref_files,
                )
            df_flows = pd.read_parquet(flow_path)
            from_cache = True
        else:
            df_flows = fetch_bologna_flows(year, start_date, end_date, session=session)
            df_flows = _normalize_object_columns_for_parquet(df_flows)
            _atomic_write_parquet(df_flows, flow_path)
            _check_fresh_against_ref(flow_path)
            from_cache = False
        artifacts[f"flows_{year}"] = _record_artifact(
            flow_path, df_flows, flow_url, (sub_start, sub_end), from_cache
        )

        # 2) Accuratezza spire annuale
        acc_path = output_dir / f"accuracy_{year}_{sub_start}_{sub_end}.parquet"
        acc_dataset_id = ACCURACY_DATASET_TEMPLATE.format(year=year)
        acc_url = build_bologna_export_url(acc_dataset_id)
        if acc_path.exists() and not force:
            if acc_path.name in expected_checksums:
                verify_file_sha256(
                    acc_path,
                    expected_checksums[acc_path.name],
                    is_reference=acc_path.name in ref_files,
                )
            df_acc = pd.read_parquet(acc_path)
            from_cache = True
        else:
            df_acc = fetch_bologna_accuracy(year, start_date, end_date, session=session)
            df_acc = _normalize_object_columns_for_parquet(df_acc)
            _atomic_write_parquet(df_acc, acc_path)
            _check_fresh_against_ref(acc_path)
            from_cache = False
        artifacts[f"accuracy_{year}"] = _record_artifact(
            acc_path, df_acc, acc_url, (sub_start, sub_end), from_cache
        )

    # 3) Meteo storico orario Open-Meteo (GMT -> Europe/Rome con DST reale)
    weather_path = output_dir / f"weather_bologna_{start_date}_{end_date}.parquet"
    if weather_path.exists() and not force and not force_weather:
        if weather_path.name in expected_checksums:
            verify_file_sha256(
                weather_path,
                expected_checksums[weather_path.name],
                is_reference=weather_path.name in ref_files,
            )
        df_weather = pd.read_parquet(weather_path)
        from_cache = True
    else:
        df_weather = fetch_weather_hourly(start_date, end_date, session=session)
        _atomic_write_parquet(df_weather, weather_path)
        _check_fresh_against_ref(weather_path)
        from_cache = False
    artifacts["weather_bologna"] = _record_artifact(
        weather_path, df_weather, OPEN_METEO_ARCHIVE_URL, (start_date, end_date), from_cache
    )

    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": TIMEZONE,
        "weather_timezone_mode": "GMT_to_local_DST",
        "allow_upstream_drift": bool(allow_upstream_drift),
        "upstream_drift_detected": bool(upstream_drift_detected),
        "coordinates": {"latitude": BOLOGNA_LAT, "longitude": BOLOGNA_LON},
        "artifacts": artifacts,
    }
    _atomic_write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        manifest_path,
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scarica in cache locale Parquet i dataset di traffico e meteo di Bologna."
    )
    parser.add_argument("--start-date", default=START_DATE, help="Data inizio (YYYY-MM-DD).")
    parser.add_argument("--end-date", default=END_DATE, help="Data fine (YYYY-MM-DD).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="Cartella di destinazione dei file Parquet grezzi.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignora la cache locale e riscarica tutti i file dalle API.",
    )
    parser.add_argument(
        "--force-weather",
        action="store_true",
        help="Riscarica dalla sola API Open-Meteo mantenendo in cache i flussi/accuratezza.",
    )
    parser.add_argument(
        "--allow-upstream-drift",
        action="store_true",
        help=(
            "Accetta esplicitamente dati a monte diversi dagli SHA-256 del report "
            "(avvisa che i risultati possono differire e verifica il manifest locale)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = download_all_raw(
        output_dir=args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        force=args.force,
        force_weather=args.force_weather,
        allow_upstream_drift=args.allow_upstream_drift,
    )
    for key, info in manifest["artifacts"].items():
        status = "CACHE" if info["from_cache"] else "DOWNLOAD"
        print(
            f"[{status}] {key}: {info['file']} | "
            f"righe={info['rows']:,} | col={info['columns']} | "
            f"size={info['size_bytes'] / (1024 * 1024):.2f} MB"
        )


if __name__ == "__main__":
    main()
