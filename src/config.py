"""Configurazione centralizzata del progetto di anomaly detection sul traffico di Bologna."""

from __future__ import annotations

from pathlib import Path

RANDOM_SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Finestra temporale di progetto (21 mesi, due stagioni estive e due regimi annuali)
START_DATE: str = "2024-01-01"
END_DATE: str = "2025-09-30"
TIMEZONE: str = "Europe/Rome"

# Split cronologici fissi (nessun overlap, ordine strettamente crescente)
TRAIN_START: str = "2024-01-01"
TRAIN_END: str = "2025-03-31"
VAL_START: str = "2025-04-01"
VAL_END: str = "2025-06-30"
TEST_START: str = "2025-07-01"
TEST_END: str = "2025-09-30"

# Coordinate di Bologna per Open-Meteo Historical Weather API
BOLOGNA_LAT: float = 44.49
BOLOGNA_LON: float = 11.34

# Endpoint pubblici (Open Data Comune di Bologna + Open-Meteo)
BOLOGNA_OPENDATA_BASE_URL: str = (
    "https://opendata.comune.bologna.it/api/explore/v2.1/catalog/datasets"
)
FLOW_DATASET_TEMPLATE: str = "rilevazione-flusso-veicoli-tramite-spire-anno-{year}"
ACCURACY_DATASET_TEMPLATE: str = "accuratezza-spire-anno-{year}"

# Campi data esposti dall'API OpenDataSoft (differiscono tra flussi e accuratezza)
FLOW_DATE_FIELD: str = "data"
ACCURACY_DATE_FIELD: str = "data_2"

OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_HOURLY_VARS: tuple[str, ...] = (
    "temperature_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "weather_code",
)

# Policy operativa sulla qualità della misura (accuratezza 0-100%)
ACCURACY_VALID_MIN_PCT: float = 80.0
ACCURACY_DEGRADED_MIN_PCT: float = 50.0
ACCURACY_SENTINEL_UNMEASURED: float = -1.0
FLATLINE_ZERO_HOURS: int = 24

# Date cambio ora legale (DST) in Europe/Rome nella finestra 2024-01-01 -> 2025-09-30
DST_SPRING_DATES: tuple[str, ...] = ("2024-03-31", "2025-03-30")
DST_AUTUMN_DATES: tuple[str, ...] = ("2024-10-27",)
DST_TRANSITION_HOUR: int = 2

# Festività locale di Bologna (San Petronio, 4 ottobre)
SAN_PETRONIO_MONTH: int = 10
SAN_PETRONIO_DAY: int = 4

# Parametri selezione stratificata delle 20 spire (calcolati esclusivamente sul Training)
N_STATIONS_PER_STRATUM: int = 4
TARGET_STRATA: tuple[str, ...] = (
    "centro_ztl",
    "viali",
    "radiali",
    "tangenziale",
    "eventi",
)
MIN_TRAIN_DAYS_COVERAGE: int = 450
MIN_TRAIN_MEAN_DAILY_FLOW: float = 1500.0
CORE_STATION_MIN_VALID_PCT: float = 92.0
STRESS_STATION_VALID_PCT_RANGE: tuple[float, float] = (65.0, 88.0)
STRESS_STATION_MIN_ISSUE_PCT: float = 10.0

# Coordinate di riferimento per classificazione geografica statica delle spire
PIAZZA_MAGGIORE_COORDS: tuple[float, float] = (44.4938, 11.3426)
STADIO_DALLARA_COORDS: tuple[float, float] = (44.4923, 11.3098)
BOLOGNA_FIERE_COORDS: tuple[float, float] = (44.5117, 11.3635)
