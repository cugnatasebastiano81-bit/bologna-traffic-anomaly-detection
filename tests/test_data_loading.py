"""Test unitari offline per il modulo src.data_loading (zero chiamate di rete reali)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from src.config import ACCURACY_DATE_FIELD, FLOW_DATE_FIELD, TIMEZONE
from src.data_loading import (
    clip_year_range,
    download_all_raw,
    fetch_bologna_accuracy,
    fetch_bologna_flows,
    fetch_weather_hourly,
    years_in_range,
)


class _FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._payload


class _FakeSession:
    """Mock deterministico di requests.Session che registra le chiamate HTTP."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: int = 60) -> _FakeResponse:
        self.calls.append((url, dict(params)))
        return self._handler(url, params)


def _sample_flow_rows(date_str: str) -> list[dict[str, Any]]:
    return [
        {
            FLOW_DATE_FIELD: date_str,
            "id_univoco_stazione_spira": "SPIRA_001",
            "00_00_01_00": 120,
            "08_00_09_00": 890,
            "geo_point_2d": {"lon": 11.34, "lat": 44.49},
        }
    ]


def _sample_accuracy_rows(date_str: str) -> list[dict[str, Any]]:
    return [
        {
            ACCURACY_DATE_FIELD: date_str,
            "id_univoco_stazione_spira": "SPIRA_001",
            "00_00_01_00": 100.0,
            "08_00_09_00": 95.0,
        }
    ]


def _sample_weather_payload() -> dict[str, Any]:
    return {
        "timezone": "GMT",
        "hourly": {
            "time": ["2023-12-31T23:00", "2024-01-01T00:00", "2024-01-01T01:00"],
            "temperature_2m": [4.5, 4.2, 3.8],
            "precipitation": [0.0, 0.0, 0.4],
            "rain": [0.0, 0.0, 0.4],
            "snowfall": [0.0, 0.0, 0.0],
            "wind_speed_10m": [6.0, 6.5, 7.1],
            "weather_code": [1, 1, 61],
        },
    }


def test_years_and_clip_year_range() -> None:
    assert years_in_range("2024-01-01", "2025-09-30") == [2024, 2025]
    assert clip_year_range(2024, "2024-01-01", "2025-09-30") == ("2024-01-01", "2024-12-31")
    assert clip_year_range(2025, "2024-01-01", "2025-09-30") == ("2025-01-01", "2025-09-30")

    with pytest.raises(ValueError):
        clip_year_range(2023, "2024-01-01", "2025-09-30")

    with pytest.raises(ValueError):
        years_in_range("2025-10-01", "2025-01-01")


def test_fetch_bologna_uses_distinct_date_fields_for_flows_and_accuracy() -> None:
    def handler(url: str, params: dict[str, Any]) -> _FakeResponse:
        if "accuratezza-spire" in url:
            return _FakeResponse(_sample_accuracy_rows("2024-05-01"))
        return _FakeResponse(_sample_flow_rows("2024-05-01"))

    session = _FakeSession(handler)
    df_flows = fetch_bologna_flows(2024, "2024-01-01", "2025-09-30", session=session)
    df_acc = fetch_bologna_accuracy(2024, "2024-01-01", "2025-09-30", session=session)

    assert len(df_flows) == 1
    assert len(df_acc) == 1
    assert "data >= '2024-01-01' AND data <= '2024-12-31'" == session.calls[0][1]["where"]
    assert "data_2 >= '2024-01-01' AND data_2 <= '2024-12-31'" == session.calls[1][1]["where"]


def test_fetch_weather_enforces_europe_rome_timezone_and_parses_timestamps() -> None:
    session = _FakeSession(lambda url, params: _FakeResponse(_sample_weather_payload()))
    df = fetch_weather_hourly("2024-01-01", "2024-01-01", session=session)

    # Richiede GMT su finestra ±1 giorno per conversione locale DST senza perdere 00:00
    assert session.calls[0][1]["timezone"] == "GMT"
    assert session.calls[0][1]["start_date"] == "2023-12-31"
    assert session.calls[0][1]["end_date"] == "2024-01-02"
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert (df["source_timezone"] == TIMEZONE).all()
    assert bool(df["source_utc_converted"].all())
    assert (df["utc_offset_hours"] == 1.0).all()
    assert "time" not in df.columns


def test_fetch_weather_dst_spring_forward_and_autumn_fallback() -> None:
    """Verifica transizioni DST Europe/Rome: salto 02:00 primaverile e doppia 02:00 autunnale."""
    # Primaverile 2024-03-31: 00:00Z -> 01:00 CET (+1), 01:00Z -> 03:00 CEST (+2)
    spring_payload = {
        "timezone": "GMT",
        "hourly": {
            "time": ["2024-03-31T00:00", "2024-03-31T01:00", "2024-03-31T02:00"],
            "temperature_2m": [10.0, 11.0, 12.0],
            "precipitation": [0.0, 0.2, 0.0],
            "rain": [0.0, 0.2, 0.0],
            "snowfall": [0.0, 0.0, 0.0],
            "wind_speed_10m": [5.0, 6.0, 7.0],
            "weather_code": [1, 61, 1],
        },
    }
    df_spring = fetch_weather_hourly(
        "2024-03-31",
        "2024-03-31",
        session=_FakeSession(lambda u, p: _FakeResponse(spring_payload)),
    )
    assert df_spring["timestamp"].tolist() == [
        pd.Timestamp("2024-03-31 01:00:00"),
        pd.Timestamp("2024-03-31 03:00:00"),
        pd.Timestamp("2024-03-31 04:00:00"),
    ]
    assert df_spring["utc_offset_hours"].tolist() == [1.0, 2.0, 2.0]

    # Autunnale 2024-10-27: 00:00Z (CEST) e 01:00Z (CET) mappano entrambe su 02:00 locale
    autumn_payload = {
        "timezone": "GMT",
        "hourly": {
            "time": ["2024-10-26T23:00", "2024-10-27T00:00", "2024-10-27T01:00"],
            "temperature_2m": [14.0, 12.0, 10.0],
            "precipitation": [0.0, 1.2, 0.8],
            "rain": [0.0, 1.2, 0.8],
            "snowfall": [0.0, 0.0, 0.0],
            "wind_speed_10m": [4.0, 6.0, 8.0],
            "weather_code": [3, 61, 63],
        },
    }
    df_autumn = fetch_weather_hourly(
        "2024-10-27",
        "2024-10-27",
        session=_FakeSession(lambda u, p: _FakeResponse(autumn_payload)),
    )
    assert df_autumn["timestamp"].tolist() == [
        pd.Timestamp("2024-10-27 01:00:00"),
        pd.Timestamp("2024-10-27 02:00:00"),
    ]
    row_02 = df_autumn[df_autumn["timestamp"] == pd.Timestamp("2024-10-27 02:00:00")].iloc[0]
    assert row_02["temperature_2m"] == pytest.approx(11.0)  # media (12 + 10) / 2
    assert row_02["precipitation"] == pytest.approx(2.0)  # somma 1.2 + 0.8
    assert row_02["weather_code"] == 63  # max(61, 63)


def test_get_json_with_retry_handles_transient_503_timeout_and_bad_json() -> None:
    """Verifica retry automatico su HTTP 503, Timeout e JSON troncato/malformato."""
    attempts = {"count": 0}

    class _BadJsonResponse(_FakeResponse):
        def json(self) -> Any:
            raise ValueError("JSON troncato")

    def handler(url: str, params: dict[str, Any]) -> _FakeResponse:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return _FakeResponse({}, status_code=503)
        if attempts["count"] == 2:
            raise requests.Timeout("timeout simulato")
        if attempts["count"] == 3:
            return _BadJsonResponse(None, status_code=200)
        return _FakeResponse(_sample_weather_payload(), status_code=200)

    session = _FakeSession(handler)
    df = fetch_weather_hourly(
        "2024-01-01",
        "2024-01-01",
        session=session,
        max_retries=4,
        backoff_seconds=0.0,
    )
    assert attempts["count"] == 4
    assert len(df) == 3


def test_download_all_raw_detects_corrupted_cache_sha256(tmp_path: Path) -> None:
    """Alterare un file in cache deve fallire sulla verifica SHA-256 salvo --force."""

    def handler(url: str, params: dict[str, Any]) -> _FakeResponse:
        if "open-meteo" in url:
            return _FakeResponse(_sample_weather_payload())
        if "accuratezza-spire-anno-2024" in url:
            return _FakeResponse(_sample_accuracy_rows("2024-06-15"))
        if "accuratezza-spire-anno-2025" in url:
            return _FakeResponse(_sample_accuracy_rows("2025-06-15"))
        if "anno-2024" in url:
            return _FakeResponse(_sample_flow_rows("2024-06-15"))
        return _FakeResponse(_sample_flow_rows("2025-06-15"))

    manifest = download_all_raw(
        output_dir=tmp_path,
        start_date="2024-01-01",
        end_date="2025-09-30",
        session=_FakeSession(handler),
    )
    weather_file = tmp_path / manifest["artifacts"]["weather_bologna"]["file"]
    # Corrompe il file in cache
    weather_file.write_bytes(b"corrupted-parquet-bytes")

    with pytest.raises(ValueError, match="Checksum SHA-256 non valido"):
        download_all_raw(
            output_dir=tmp_path,
            start_date="2024-01-01",
            end_date="2025-09-30",
            force=False,
            session=_FakeSession(handler),
        )

    # Con force_weather=True riscarica il solo meteo e ripristina la cache valida
    session_recover = _FakeSession(handler)
    recovered = download_all_raw(
        output_dir=tmp_path,
        start_date="2024-01-01",
        end_date="2025-09-30",
        force_weather=True,
        session=session_recover,
    )
    assert len(session_recover.calls) == 1
    assert recovered["artifacts"]["weather_bologna"]["from_cache"] is False
    assert recovered["artifacts"]["flows_2024"]["from_cache"] is True


def test_reference_checksums_cannot_be_bypassed_by_manifest_or_fresh_download(
    tmp_path: Path,
) -> None:
    """data/raw_checksums.json prevale sul manifest locale e verifica anche nuovi download."""
    raw_dir = tmp_path / "raw"

    def handler(url: str, params: dict[str, Any]) -> _FakeResponse:
        if "open-meteo" in url:
            return _FakeResponse(_sample_weather_payload())
        if "accuratezza-spire-anno-2024" in url:
            return _FakeResponse(_sample_accuracy_rows("2024-06-15"))
        if "accuratezza-spire-anno-2025" in url:
            return _FakeResponse(_sample_accuracy_rows("2025-06-15"))
        if "anno-2024" in url:
            return _FakeResponse(_sample_flow_rows("2024-06-15"))
        return _FakeResponse(_sample_flow_rows("2025-06-15"))

    manifest = download_all_raw(
        output_dir=raw_dir,
        start_date="2024-01-01",
        end_date="2025-09-30",
        session=_FakeSession(handler),
    )
    # Scrive il file di riferimento versionato (data/raw_checksums.json) con gli hash buoni
    ref_path = tmp_path / "raw_checksums.json"
    ref_path.write_text(
        json.dumps(
            {"files": {info["file"]: info["sha256"] for info in manifest["artifacts"].values()}}
        ),
        encoding="utf-8",
    )

    # Caso 1: altera il file meteo E aggiorna download_manifest.json per renderlo coerente ->
    # deve comunque fallire contro raw_checksums.json!
    from src.data_loading import sha256_file
    from src.preprocessing import load_raw_datasets

    weather_file = raw_dir / manifest["artifacts"]["weather_bologna"]["file"]
    weather_file.write_bytes(b"tampered-weather-file")
    tampered_manifest = json.loads((raw_dir / "download_manifest.json").read_text(encoding="utf-8"))
    tampered_manifest["artifacts"]["weather_bologna"]["sha256"] = sha256_file(weather_file)
    (raw_dir / "download_manifest.json").write_text(json.dumps(tampered_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Checksum SHA-256 non valido"):
        download_all_raw(
            output_dir=raw_dir,
            start_date="2024-01-01",
            end_date="2025-09-30",
            session=_FakeSession(handler),
        )
    with pytest.raises(ValueError, match="Checksum SHA-256 non valido"):
        load_raw_datasets(raw_dir=raw_dir)

    # Caso 2: nuovo download che restituisce dati diversi dal riferimento -> fallisce senza --force
    weather_file.unlink()
    alt_weather = _sample_weather_payload()
    alt_weather["hourly"]["temperature_2m"] = [99.0, 99.0, 99.0]

    def alt_handler(url: str, params: dict[str, Any]) -> _FakeResponse:
        if "open-meteo" in url:
            return _FakeResponse(alt_weather)
        return handler(url, params)

    with pytest.raises(ValueError, match="allow-upstream-drift"):
        download_all_raw(
            output_dir=raw_dir,
            start_date="2024-01-01",
            end_date="2025-09-30",
            session=_FakeSession(alt_handler),
        )

    # Caso 3 (R1): accettazione esplicita con allow_upstream_drift=True sblocca il flusso
    # successivo (sia data_loading da cache sia load_raw_datasets), ma continua a rilevare
    # corruzioni locali rispetto al nuovo manifest.
    manifest_drift = download_all_raw(
        output_dir=raw_dir,
        start_date="2024-01-01",
        end_date="2025-09-30",
        force_weather=True,
        allow_upstream_drift=True,
        session=_FakeSession(alt_handler),
    )
    assert manifest_drift["allow_upstream_drift"] is True
    assert manifest_drift["upstream_drift_detected"] is True

    # Le chiamate successive in cache e load_raw_datasets passano senza vicolo cieco
    manifest_cached = download_all_raw(
        output_dir=raw_dir,
        start_date="2024-01-01",
        end_date="2025-09-30",
        session=_FakeSession(alt_handler),
    )
    assert all(info["from_cache"] for info in manifest_cached["artifacts"].values())
    _, _, w_df = load_raw_datasets(raw_dir=raw_dir)
    assert float(w_df["temperature_2m"].iloc[0]) == pytest.approx(99.0)

    # Ma una corruzione locale successiva su disco viene comunque bloccata!
    weather_file.write_bytes(b"disk-corruption-after-drift")
    with pytest.raises(ValueError, match="Checksum SHA-256 non valido"):
        load_raw_datasets(raw_dir=raw_dir)


def test_fetch_weather_raises_on_missing_variable() -> None:
    bad_payload = _sample_weather_payload()
    del bad_payload["hourly"]["rain"]
    session = _FakeSession(lambda url, params: _FakeResponse(bad_payload))

    with pytest.raises(ValueError, match="Variabili meteo mancanti"):
        fetch_weather_hourly("2024-01-01", "2024-01-01", session=session)


def test_download_all_raw_writes_parquet_manifest_and_reuses_cache(tmp_path: Path) -> None:
    def handler(url: str, params: dict[str, Any]) -> _FakeResponse:
        if "open-meteo" in url:
            return _FakeResponse(_sample_weather_payload())
        if "accuratezza-spire-anno-2024" in url:
            return _FakeResponse(_sample_accuracy_rows("2024-06-15"))
        if "accuratezza-spire-anno-2025" in url:
            return _FakeResponse(_sample_accuracy_rows("2025-06-15"))
        if "anno-2024" in url:
            return _FakeResponse(_sample_flow_rows("2024-06-15"))
        return _FakeResponse(_sample_flow_rows("2025-06-15"))

    session = _FakeSession(handler)
    manifest_first = download_all_raw(
        output_dir=tmp_path,
        start_date="2024-01-01",
        end_date="2025-09-30",
        force=False,
        session=session,
    )

    # 2 anni flussi + 2 anni accuratezza + 1 meteo = 5 chiamate HTTP
    assert len(session.calls) == 5
    assert all(not info["from_cache"] for info in manifest_first["artifacts"].values())

    manifest_file = tmp_path / "download_manifest.json"
    assert manifest_file.exists()
    parsed_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert parsed_manifest["timezone"] == "Europe/Rome"
    assert set(parsed_manifest["artifacts"].keys()) == {
        "flows_2024",
        "accuracy_2024",
        "flows_2025",
        "accuracy_2025",
        "weather_bologna",
    }

    # Verifica che il campo nidificato geo_point_2d sia stato serializzato in Parquet senza errori
    flow_2024_file = tmp_path / parsed_manifest["artifacts"]["flows_2024"]["file"]
    df_loaded = pd.read_parquet(flow_2024_file)
    assert isinstance(df_loaded.loc[0, "geo_point_2d"], str)

    # Seconda chiamata: deve usare interamente la cache senza alcuna richiesta HTTP
    session_second = _FakeSession(handler)
    manifest_second = download_all_raw(
        output_dir=tmp_path,
        start_date="2024-01-01",
        end_date="2025-09-30",
        force=False,
        session=session_second,
    )
    assert len(session_second.calls) == 0
    assert all(info["from_cache"] for info in manifest_second["artifacts"].values())
