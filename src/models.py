"""Tre baseline eterogenee di anomaly detection sul traffico di Bologna (Fase 2b).

Paradigmi implementati (con varianti di confronto esplicite):
1. Baseline 1 — ``RobustSeasonalMADDetector``:
   Decomposizione stagionale multipla robusta (profilo gerarchico per spira, regime calendariale,
   giorno della settimana e ora + fattore mensile stagionale su feriali/weekend) con scala d'errore
   eteroschedastica via MAD su ``(id_uni, is_weekend, hour)``.
2. Baseline 2 — ``IsolationForestDetector`` (con confronto ``LocalOutlierFactorDetector``):
   Modelli density/isolation-based per singola spira su spazio di feature causali (lag, scarti
   relativi, calendario ciclico e meteo) con imputazione e ``RobustScaler`` solo su Training.
3. Baseline 3 — ``ForecastResidualDetector`` (``lightgbm`` primario + ``hist_gbm`` confronto):
   Modello di forecasting causale 1-step-ahead condizionato a lag, calendario, spira e meteo.
   La scala eteroschedastica dei residui è calibrata esclusivamente su residui **out-of-sample**
   da cross-validation temporale espansiva interna al Training (zero leakage da Val/Test).

Contratti vincolanti rispettati da ogni detector:
- ``fit(train_df)`` rifiuta esplicitamente DataFrame contenenti righe ``val`` o ``test``.
- Il fit usa esclusivamente misure integre (``is_valid_tier1 == True`` e ``flow_clean`` non nullo).
- ``score(df)`` restituisce ``NaN`` su righe ``sensor_health`` o ``dst_missing``
  (``~is_valid_tier2``), garantendo 0 falsi alert di traffico sui guasti sensore.
- Orientamento uniforme: ``anomaly_score`` più alto = osservazione più anomala.
"""

from __future__ import annotations

import argparse
import json
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import average_precision_score, fbeta_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from src.config import DATA_PROCESSED_DIR, RANDOM_SEED, RESULTS_DIR
from src.preprocessing import add_causal_features

MAD_SCALE_FACTOR: float = 1.4826

# Feature strettamente causali usate dai modelli ML (Baseline 2 e Baseline 3)
DENSITY_BASE_FEATURES: tuple[str, ...] = (
    "flow_clean",
    "flow_lag_1h",
    "flow_lag_24h",
    "flow_lag_168h",
    "flow_roll_mean_24h",
    "flow_roll_std_24h",
    "flow_same_hour_4w_median",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_holiday",
    "is_august",
    "is_christmas_period",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "is_rain",
    "is_heavy_rain",
)

FORECAST_NUMERIC_FEATURES: tuple[str, ...] = (
    "hour",
    "day_of_week",
    "month",
    "day_of_year",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_holiday",
    "is_national_holiday",
    "is_san_petronio",
    "is_holiday_eve",
    "is_bridge_day",
    "is_august",
    "is_ferragosto_week",
    "is_christmas_period",
    "flow_lag_1h",
    "flow_lag_2h",
    "flow_lag_24h",
    "flow_lag_168h",
    "flow_roll_mean_24h",
    "flow_roll_std_24h",
    "flow_same_hour_4w_median",
    "flow_diff_1h_lag",
    "temperature_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "weather_code",
    "is_rain",
    "is_heavy_rain",
)

FORECAST_CATEGORICAL_FEATURES: tuple[str, ...] = ("id_uni", "stratum", "day_regime")


def _validate_train_only(train_df: pd.DataFrame) -> None:
    """Impedisce qualsiasi leakage accidentale di Validation o Test in fase di fit."""
    if train_df.empty:
        raise ValueError("train_df non può essere vuoto.")
    if "split" in train_df.columns:
        forbidden = set(train_df["split"].dropna().unique()) - {"train"}
        if forbidden:
            raise ValueError(
                f"Leakage rilevato: fit() accetta solo split='train', trovati: {sorted(forbidden)}"
            )


def _clean_training_subset(train_df: pd.DataFrame) -> pd.DataFrame:
    """Filtra il Training alle sole ore valide Tier 1 con flow_clean valorizzato."""
    _validate_train_only(train_df)
    mask = train_df["flow_clean"].notna()
    if "is_valid_tier1" in train_df.columns:
        mask = mask & train_df["is_valid_tier1"].astype(bool)
    clean = train_df.loc[mask].copy()
    if clean.empty:
        raise ValueError("Nessuna osservazione valida disponibile per il training.")
    return clean


def _scorable_mask(df: pd.DataFrame) -> pd.Series:
    """Restituisce la maschera booleana delle righe valutabili come anomalie di traffico."""
    mask = df["flow_clean"].notna()
    if "is_valid_tier2" in df.columns:
        mask = mask & df["is_valid_tier2"].astype(bool)
    if "is_sensor_health_issue" in df.columns:
        mask = mask & (~df["is_sensor_health_issue"].astype(bool))
    return mask


def _compute_empirical_percentile(
    values: np.ndarray,
    ref_sorted: np.ndarray,
) -> np.ndarray:
    """Calcola il percentile empirico in [0, 1] rispetto alla distribuzione di Training."""
    out = np.full(len(values), np.nan, dtype="float64")
    if len(ref_sorted) == 0:
        return out
    finite = np.isfinite(values)
    if not np.any(finite):
        return out
    ranks = np.searchsorted(ref_sorted, values[finite], side="right")
    out[finite] = ranks / float(len(ref_sorted))
    return out


def _fit_heteroscedastic_scale(
    df: pd.DataFrame,
    residuals: pd.Series,
    *,
    min_abs_scale: float = 5.0,
    min_rel_scale: float = 0.03,
    min_cell_samples: int = 8,
) -> dict[str, Any]:
    """Stima bias (mediana) e scala eteroschedastica (MAD) per (id_uni, is_weekend, hour)."""
    work = pd.DataFrame(
        {
            "id_uni": df["id_uni"].to_numpy(),
            "is_weekend": df["is_weekend"].astype(bool).to_numpy(),
            "hour": df["hour"].astype(int).to_numpy(),
            "flow_clean": df["flow_clean"].to_numpy(dtype="float64"),
            "residual": residuals.to_numpy(dtype="float64"),
        }
    )
    work = work[np.isfinite(work["residual"]) & np.isfinite(work["flow_clean"])]

    def _agg_robust(group_cols: list[str]) -> pd.DataFrame:
        grouped = work.groupby(group_cols, observed=True)
        med = grouped["residual"].median()
        flow_med = grouped["flow_clean"].median()
        cnt = grouped["residual"].size()
        tmp = work.join(med.rename("_med"), on=group_cols)
        tmp["_abs_dev"] = (tmp["residual"] - tmp["_med"]).abs()
        mad = tmp.groupby(group_cols, observed=True)["_abs_dev"].median() * MAD_SCALE_FACTOR
        res = pd.DataFrame({"bias": med, "mad": mad, "flow_med": flow_med, "count": cnt})
        floor = np.maximum(min_abs_scale, min_rel_scale * res["flow_med"].clip(lower=0.0))
        res["scale"] = np.maximum(res["mad"], floor)
        return res.reset_index()

    fine = _agg_robust(["id_uni", "is_weekend", "hour"])
    fine = fine[fine["count"] >= min_cell_samples].drop(columns=["flow_med", "count", "mad"])

    coarse = _agg_robust(["id_uni", "hour"]).drop(columns=["flow_med", "count", "mad"])
    station = _agg_robust(["id_uni"]).drop(columns=["flow_med", "count", "mad"])

    global_bias = float(np.median(work["residual"])) if len(work) else 0.0
    global_mad = (
        float(np.median(np.abs(work["residual"] - global_bias)) * MAD_SCALE_FACTOR)
        if len(work)
        else min_abs_scale
    )
    global_scale = max(global_mad, min_abs_scale)

    return {
        "fine": fine,
        "coarse": coarse,
        "station": station,
        "global_bias": global_bias,
        "global_scale": global_scale,
    }


def _apply_heteroscedastic_scale(
    df: pd.DataFrame,
    scale_tables: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Applica il lookup gerarchico (id_uni, is_weekend, hour) -> (id_uni, hour) -> id_uni."""
    keys = pd.DataFrame(
        {
            "id_uni": df["id_uni"].to_numpy(),
            "is_weekend": df["is_weekend"].astype(bool).to_numpy(),
            "hour": df["hour"].astype(int).to_numpy(),
        }
    )

    m_fine = keys.merge(scale_tables["fine"], on=["id_uni", "is_weekend", "hour"], how="left")
    m_coarse = keys.merge(scale_tables["coarse"], on=["id_uni", "hour"], how="left")
    m_station = keys.merge(scale_tables["station"], on=["id_uni"], how="left")

    bias = (
        m_fine["bias"]
        .combine_first(m_coarse["bias"])
        .combine_first(m_station["bias"])
        .fillna(scale_tables["global_bias"])
        .to_numpy(dtype="float64")
    )
    scale = (
        m_fine["scale"]
        .combine_first(m_coarse["scale"])
        .combine_first(m_station["scale"])
        .fillna(scale_tables["global_scale"])
        .to_numpy(dtype="float64")
    )
    return bias, scale


class BaseAnomalyDetector(ABC):
    """Interfaccia comune a tutte le baseline di anomaly detection."""

    name: str = "base"

    def __init__(self) -> None:
        self._is_fitted: bool = False
        self._train_score_ref_by_station: dict[int, np.ndarray] = {}
        self._train_score_ref_global: np.ndarray = np.array([], dtype="float64")

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> BaseAnomalyDetector:
        """Stima i parametri del detector esclusivamente su train_df."""

    @abstractmethod
    def _score_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcola colonne raw ('anomaly_score', 'signed_z', 'expected_flow') sulle righe di df."""

    def _fit_reference_distribution(self, train_clean: pd.DataFrame) -> None:
        """Memorizza la distribuzione empirica degli score sul Training per calibrazione."""
        raw = self._score_raw(train_clean)
        scores = raw["anomaly_score"].to_numpy(dtype="float64")
        finite = np.isfinite(scores)
        self._train_score_ref_global = np.sort(scores[finite])
        self._train_score_ref_by_station = {}
        for station_id, grp in train_clean.groupby("id_uni", sort=False):
            idx = grp.index
            vals = raw.loc[idx, "anomaly_score"].to_numpy(dtype="float64")
            self._train_score_ref_by_station[int(station_id)] = np.sort(vals[np.isfinite(vals)])

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Restituisce score coerenti e mascherati rispetto ai guasti sensore."""
        if not self._is_fitted:
            raise RuntimeError(f"Il detector '{self.name}' non è stato ancora addestrato.")

        out = self._score_raw(df).reindex(df.index)
        scorable = _scorable_mask(df).to_numpy()

        for col in ("anomaly_score", "signed_z"):
            arr = out[col].to_numpy(dtype="float64", copy=True)
            arr[~scorable] = np.nan
            out[col] = arr

        # Percentile empirico per singola spira (fallback globale se spira nuova)
        pct = np.full(len(df), np.nan, dtype="float64")
        station_arr = df["id_uni"].to_numpy()
        score_arr = out["anomaly_score"].to_numpy(dtype="float64")
        for station_id in pd.unique(station_arr):
            mask = (station_arr == station_id) & scorable
            if not np.any(mask):
                continue
            ref = self._train_score_ref_by_station.get(
                int(station_id), self._train_score_ref_global
            )
            pct[mask] = _compute_empirical_percentile(score_arr[mask], ref)
        out["score_pct"] = pct
        return out[["anomaly_score", "signed_z", "expected_flow", "score_pct"]]


# =============================================================================
# BASELINE 1: Statistica robusta (decomposizione stagionale multipla + MAD)
# =============================================================================


class RobustSeasonalMADDetector(BaseAnomalyDetector):
    """Baseline 1: profilo stagionale robusto gerarchico + fattore mensile + MAD eteroschedastico.

    - Profilo base gerarchico:
      (id_uni, day_regime, day_of_week, hour) -> (id_uni, day_regime, hour)
      -> (id_uni, day_of_week, hour) -> (id_uni, hour) -> id_uni.
    - Stagionalità annuale: fattore moltiplicativo robusto per (id_uni, month) stimato sui giorni
      ordinari (feriale/weekend) e applicato solo a feriale/weekend (evita doppio conteggio su
      agosto_feriale, natale_feriale e festivi).
    - Scala d'errore: MAD eteroschedastico sui residui di Training per (id_uni, is_weekend, hour).
    """

    name: str = "baseline1_seasonal_mad"

    def __init__(
        self,
        *,
        min_cell_samples: int = 6,
        min_regime_samples: int = 4,
        min_abs_scale: float = 5.0,
        min_rel_scale: float = 0.04,
        use_monthly_factor: bool = True,
        monthly_factor_clip: tuple[float, float] = (0.70, 1.30),
    ) -> None:
        super().__init__()
        self.min_cell_samples = min_cell_samples
        self.min_regime_samples = min_regime_samples
        self.min_abs_scale = min_abs_scale
        self.min_rel_scale = min_rel_scale
        self.use_monthly_factor = use_monthly_factor
        self.monthly_factor_clip = monthly_factor_clip

        self._profile_l1: pd.DataFrame = pd.DataFrame()
        self._profile_l2: pd.DataFrame = pd.DataFrame()
        self._profile_l3: pd.DataFrame = pd.DataFrame()
        self._profile_l4: pd.DataFrame = pd.DataFrame()
        self._profile_l5: pd.DataFrame = pd.DataFrame()
        self._monthly_factors: pd.DataFrame = pd.DataFrame()
        self._global_median: float = 0.0
        self._scale_tables: dict[str, Any] = {}

    def _predict_base_profile(self, df: pd.DataFrame) -> np.ndarray:
        keys = pd.DataFrame(
            {
                "id_uni": df["id_uni"].to_numpy(),
                "day_regime": df["day_regime"].astype(str).to_numpy(),
                "day_of_week": df["day_of_week"].astype(int).to_numpy(),
                "hour": df["hour"].astype(int).to_numpy(),
            }
        )
        p1 = keys.merge(
            self._profile_l1, on=["id_uni", "day_regime", "day_of_week", "hour"], how="left"
        )["med"]
        p2 = keys.merge(self._profile_l2, on=["id_uni", "day_regime", "hour"], how="left")["med"]
        p3 = keys.merge(self._profile_l3, on=["id_uni", "day_of_week", "hour"], how="left")["med"]
        p4 = keys.merge(self._profile_l4, on=["id_uni", "hour"], how="left")["med"]
        p5 = keys.merge(self._profile_l5, on=["id_uni"], how="left")["med"]

        pred = (
            p1.combine_first(p2)
            .combine_first(p3)
            .combine_first(p4)
            .combine_first(p5)
            .fillna(self._global_median)
            .to_numpy(dtype="float64")
        )
        return np.clip(pred, 0.0, None)

    def _predict_expected(self, df: pd.DataFrame) -> np.ndarray:
        base = self._predict_base_profile(df)
        if not self.use_monthly_factor or self._monthly_factors.empty:
            return base

        keys = pd.DataFrame(
            {
                "id_uni": df["id_uni"].to_numpy(),
                "month": df["month"].astype(int).to_numpy(),
            }
        )
        factors = (
            keys.merge(self._monthly_factors, on=["id_uni", "month"], how="left")["month_factor"]
            .fillna(1.0)
            .to_numpy(dtype="float64")
        )
        ordinary_mask = df["day_regime"].astype(str).isin(["feriale", "weekend"]).to_numpy()
        adjusted = np.where(ordinary_mask, base * factors, base)
        return np.clip(adjusted, 0.0, None)

    def fit(self, train_df: pd.DataFrame) -> RobustSeasonalMADDetector:
        clean = _clean_training_subset(train_df)
        clean["day_regime"] = clean["day_regime"].astype(str)
        clean["day_of_week"] = clean["day_of_week"].astype(int)
        clean["hour"] = clean["hour"].astype(int)
        clean["month"] = clean["month"].astype(int)

        def _med_table(cols: list[str], min_n: int) -> pd.DataFrame:
            g = clean.groupby(cols, observed=True)["flow_clean"].agg(["median", "count"])
            g = g[g["count"] >= min_n].rename(columns={"median": "med"}).drop(columns=["count"])
            return g.reset_index()

        self._profile_l1 = _med_table(
            ["id_uni", "day_regime", "day_of_week", "hour"], self.min_cell_samples
        )
        self._profile_l2 = _med_table(["id_uni", "day_regime", "hour"], self.min_regime_samples)
        self._profile_l3 = _med_table(["id_uni", "day_of_week", "hour"], 1)
        self._profile_l4 = _med_table(["id_uni", "hour"], 1)
        self._profile_l5 = _med_table(["id_uni"], 1)
        self._global_median = float(clean["flow_clean"].median())

        # Fattore stagionale mensile stimato sui soli giorni ordinari (feriale/weekend)
        if self.use_monthly_factor:
            base_pred = self._predict_base_profile(clean)
            ordinary = clean["day_regime"].isin(["feriale", "weekend"]) & (base_pred >= 20.0)
            if ordinary.any():
                ratios = pd.DataFrame(
                    {
                        "id_uni": clean.loc[ordinary, "id_uni"].to_numpy(),
                        "month": clean.loc[ordinary, "month"].to_numpy(),
                        "ratio": clean.loc[ordinary, "flow_clean"].to_numpy()
                        / base_pred[ordinary.to_numpy()],
                    }
                )
                mf = (
                    ratios.groupby(["id_uni", "month"], observed=True)["ratio"]
                    .agg(["median", "count"])
                    .reset_index()
                )
                mf = mf[mf["count"] >= 48].copy()
                mf["month_factor"] = mf["median"].clip(
                    lower=self.monthly_factor_clip[0], upper=self.monthly_factor_clip[1]
                )
                self._monthly_factors = mf[["id_uni", "month", "month_factor"]]
            else:
                self._monthly_factors = pd.DataFrame(columns=["id_uni", "month", "month_factor"])

        expected_train = self._predict_expected(clean)
        residuals_train = pd.Series(
            clean["flow_clean"].to_numpy(dtype="float64") - expected_train, index=clean.index
        )
        self._scale_tables = _fit_heteroscedastic_scale(
            clean,
            residuals_train,
            min_abs_scale=self.min_abs_scale,
            min_rel_scale=self.min_rel_scale,
            min_cell_samples=self.min_cell_samples,
        )
        self._is_fitted = True
        self._fit_reference_distribution(clean)
        return self

    def _score_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        expected = self._predict_expected(df)
        observed = df["flow_clean"].to_numpy(dtype="float64")
        residual = observed - expected
        bias, scale = _apply_heteroscedastic_scale(df, self._scale_tables)
        signed_z = (residual - bias) / scale
        return pd.DataFrame(
            {
                "anomaly_score": np.abs(signed_z),
                "signed_z": signed_z,
                "expected_flow": expected,
            },
            index=df.index,
        )


# =============================================================================
# BASELINE 2: Density / Isolation-based (IsolationForest + confronto LOF)
# =============================================================================


def _build_density_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Costruisce la matrice di feature causali per i detector density/isolation-based."""
    missing = [c for c in DENSITY_BASE_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne mancanti per Baseline 2: {missing}")

    feat = df.loc[:, list(DENSITY_BASE_FEATURES)].copy()
    for col in feat.columns:
        if pd.api.types.is_bool_dtype(feat[col]):
            feat[col] = feat[col].astype("float64")
        else:
            feat[col] = pd.to_numeric(feat[col], errors="coerce").astype("float64")

    # Scarti causali relativi (usano solo osservazione corrente e lag strettamente passati)
    feat["flow_minus_lag24h"] = feat["flow_clean"] - feat["flow_lag_24h"]
    feat["flow_minus_lag168h"] = feat["flow_clean"] - feat["flow_lag_168h"]
    feat["flow_minus_4w_median"] = feat["flow_clean"] - feat["flow_same_hour_4w_median"]
    feat["flow_ratio_4w"] = (feat["flow_clean"] + 10.0) / (
        feat["flow_same_hour_4w_median"].clip(lower=0.0) + 10.0
    )
    return feat


@dataclass
class _StationDensityBundle:
    medians: np.ndarray
    scaler: RobustScaler
    model: Any
    raw_median: float
    raw_mad: float


class _PerStationDensityDetector(BaseAnomalyDetector):
    """Classe base per detector density/isolation-based fittati per singola spira."""

    def __init__(self, *, random_state: int = RANDOM_SEED) -> None:
        super().__init__()
        self.random_state = random_state
        self._station_bundles: dict[int, _StationDensityBundle] = {}
        self._feature_names: list[str] = []

    @abstractmethod
    def _make_station_estimator(self, n_samples: int, station_seed: int) -> Any:
        """Istanzia lo stimatore sklearn per una singola stazione."""

    def fit(self, train_df: pd.DataFrame) -> _PerStationDensityDetector:
        clean = _clean_training_subset(train_df)
        full_x = _build_density_feature_matrix(clean)
        self._feature_names = list(full_x.columns)
        self._station_bundles = {}

        for idx_s, (station_id, grp) in enumerate(clean.groupby("id_uni", sort=True)):
            x_df = full_x.loc[grp.index]
            arr = x_df.to_numpy(dtype="float64", copy=True)
            medians = np.nanmedian(arr, axis=0)
            medians = np.where(np.isfinite(medians), medians, 0.0)

            nan_rows, nan_cols = np.where(~np.isfinite(arr))
            arr[nan_rows, nan_cols] = medians[nan_cols]

            scaler = RobustScaler()
            x_scaled = scaler.fit_transform(arr)

            estimator = self._make_station_estimator(
                n_samples=len(x_scaled),
                station_seed=self.random_state + idx_s,
            )
            estimator.fit(x_scaled)

            raw_train = -estimator.score_samples(x_scaled)
            raw_med = float(np.median(raw_train))
            raw_mad = float(np.median(np.abs(raw_train - raw_med)) * MAD_SCALE_FACTOR)
            raw_mad = max(raw_mad, 1e-6)

            self._station_bundles[int(station_id)] = _StationDensityBundle(
                medians=medians,
                scaler=scaler,
                model=estimator,
                raw_median=raw_med,
                raw_mad=raw_mad,
            )

        self._is_fitted = True
        self._fit_reference_distribution(clean)
        return self

    def _score_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        full_x = _build_density_feature_matrix(df)
        scores = np.full(len(df), np.nan, dtype="float64")
        scorable = _scorable_mask(df).to_numpy()
        station_arr = df["id_uni"].to_numpy()

        for station_id in pd.unique(station_arr):
            bundle = self._station_bundles.get(int(station_id))
            if bundle is None:
                continue
            mask = (station_arr == station_id) & scorable
            if not np.any(mask):
                continue

            arr = full_x.iloc[np.flatnonzero(mask)].to_numpy(dtype="float64", copy=True)
            nan_rows, nan_cols = np.where(~np.isfinite(arr))
            arr[nan_rows, nan_cols] = bundle.medians[nan_cols]

            x_scaled = bundle.scaler.transform(arr)
            raw_val = -bundle.model.score_samples(x_scaled)
            # Standardizzazione robusta rispetto al Training della spira (più alto = più anomalo)
            scores[mask] = (raw_val - bundle.raw_median) / bundle.raw_mad

        return pd.DataFrame(
            {
                "anomaly_score": scores,
                "signed_z": np.full(len(df), np.nan, dtype="float64"),
                "expected_flow": np.full(len(df), np.nan, dtype="float64"),
            },
            index=df.index,
        )


class IsolationForestDetector(_PerStationDensityDetector):
    """Baseline 2 (primaria): IsolationForest per spira su feature causali, calendario e meteo."""

    name: str = "baseline2_isolation_forest"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_samples: int | str = 512,
        contamination: str | float = "auto",
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
    ) -> None:
        super().__init__(random_state=random_state)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.n_jobs = n_jobs

    def _make_station_estimator(self, n_samples: int, station_seed: int) -> IsolationForest:
        eff_max_samples: int | str = (
            min(self.max_samples, n_samples)
            if isinstance(self.max_samples, int)
            else self.max_samples
        )
        return IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=eff_max_samples,
            contamination=self.contamination,
            random_state=station_seed,
            n_jobs=self.n_jobs,
        )


class LocalOutlierFactorDetector(_PerStationDensityDetector):
    """Baseline 2 (confronto): LocalOutlierFactor (novelty=True) per singola spira."""

    name: str = "baseline2_lof"

    def __init__(
        self,
        *,
        n_neighbors: int = 35,
        contamination: str | float = "auto",
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
    ) -> None:
        super().__init__(random_state=random_state)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.n_jobs = n_jobs

    def _make_station_estimator(self, n_samples: int, station_seed: int) -> LocalOutlierFactor:
        del station_seed  # LOF è deterministico
        eff_k = max(5, min(self.n_neighbors, n_samples - 1))
        return LocalOutlierFactor(
            n_neighbors=eff_k,
            novelty=True,
            contamination=self.contamination,
            n_jobs=self.n_jobs,
        )


# =============================================================================
# BASELINE 3: Forecasting-based (LightGBM + confronto HistGradientBoosting)
# =============================================================================


class ForecastResidualDetector(BaseAnomalyDetector):
    """Baseline 3: forecasting causale 1-step-ahead con residui normalizzati su CV OOS interna.

    Supporta due backend:
    - ``backend="lightgbm"`` (primario): ``LGBMRegressor`` con categoriche native.
    - ``backend="hist_gbm"`` (confronto): ``HistGradientBoostingRegressor`` con categoriche native.

    Calibrazione anti-leakage della scala d'errore:
    1. Si eseguono ``n_cv_folds`` split cronologici espansivi **strettamente dentro Training**
       (es. su 15 mesi: fit 0-6m -> OOS 7-9m, fit 0-9m -> OOS 10-12m, fit 0-12m -> OOS 13-15m).
    2. Sui residui **out-of-sample** così raccolti si stima bias e MAD eteroschedastico per
       ``(id_uni, is_weekend, hour)``.
    3. Il modello finale viene ri-addestrato su tutto il Training pulito.
    """

    def __init__(
        self,
        *,
        backend: str = "lightgbm",
        n_cv_folds: int = 3,
        min_train_fraction: float = 0.40,
        min_abs_scale: float = 5.0,
        min_rel_scale: float = 0.03,
        random_state: int = RANDOM_SEED,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if backend not in ("lightgbm", "hist_gbm"):
            raise ValueError(f"Backend non supportato: {backend!r}. Usa 'lightgbm' o 'hist_gbm'.")
        self.backend = backend
        self.name = f"baseline3_{backend}"
        self.n_cv_folds = n_cv_folds
        self.min_train_fraction = min_train_fraction
        self.min_abs_scale = min_abs_scale
        self.min_rel_scale = min_rel_scale
        self.random_state = random_state
        self.model_params = model_params or {}

        self._model: Any = None
        self._cat_categories: dict[str, list[Any]] = {}
        self._scale_tables: dict[str, Any] = {}
        self._oos_metrics: dict[str, float] = {}

    def _fit_category_vocab(self, df: pd.DataFrame) -> None:
        self._cat_categories = {}
        for col in FORECAST_CATEGORICAL_FEATURES:
            vals = sorted(df[col].dropna().astype(str).unique().tolist())
            self._cat_categories[col] = vals

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        required = list(FORECAST_NUMERIC_FEATURES) + list(FORECAST_CATEGORICAL_FEATURES)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Colonne mancanti per Baseline 3 ({self.backend}): {missing}")

        x = pd.DataFrame(index=df.index)
        for col in FORECAST_NUMERIC_FEATURES:
            if pd.api.types.is_bool_dtype(df[col]):
                x[col] = df[col].astype("float64")
            else:
                x[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        for col in FORECAST_CATEGORICAL_FEATURES:
            cats = self._cat_categories[col]
            raw_vals = df[col].astype(str)
            clean_vals = raw_vals.where(raw_vals.isin(cats), np.nan)
            x[col] = pd.Categorical(clean_vals, categories=cats)

        return x

    def _make_regressor(self) -> Any:
        if self.backend == "lightgbm":
            params: dict[str, Any] = {
                "objective": "regression_l1",
                "n_estimators": 350,
                "learning_rate": 0.05,
                "num_leaves": 63,
                "min_child_samples": 40,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbose": -1,
            }
            params.update(self.model_params)
            return lgb.LGBMRegressor(**params)

        params = {
            "loss": "absolute_error",
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_leaf_nodes": 63,
            "min_samples_leaf": 40,
            "categorical_features": "from_dtype",
            "random_state": self.random_state,
        }
        params.update(self.model_params)
        return HistGradientBoostingRegressor(**params)

    def _fit_regressor(self, x: pd.DataFrame, y: np.ndarray) -> Any:
        reg = self._make_regressor()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            reg.fit(x, y)
        return reg

    def _predict_regressor(self, reg: Any, x: pd.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pred = reg.predict(x)
        return np.clip(np.asarray(pred, dtype="float64"), 0.0, None)

    def _collect_expanding_oos_residuals(
        self,
        clean: pd.DataFrame,
        x_all: pd.DataFrame,
        y_all: np.ndarray,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Raccoglie residui out-of-sample tramite split cronologici espansivi dentro Training."""
        unique_ts = np.sort(clean["timestamp"].unique())
        n_ts = len(unique_ts)
        if n_ts < 20 or self.n_cv_folds < 1:
            reg = self._fit_regressor(x_all, y_all)
            pred = self._predict_regressor(reg, x_all)
            return clean, pd.Series(y_all - pred, index=clean.index)

        edges = np.linspace(self.min_train_fraction, 1.0, self.n_cv_folds + 1)
        oos_indices: list[pd.Index] = []
        oos_resids: list[np.ndarray] = []

        ts_col = clean["timestamp"]
        for i in range(self.n_cv_folds):
            cut_start_idx = max(1, int(np.floor(edges[i] * n_ts)))
            cut_end_idx = min(n_ts, int(np.floor(edges[i + 1] * n_ts)))
            if cut_end_idx <= cut_start_idx:
                continue

            ts_cut_start = unique_ts[cut_start_idx]
            ts_cut_end = unique_ts[cut_end_idx - 1]

            tr_mask = ts_col < ts_cut_start
            va_mask = (ts_col >= ts_cut_start) & (ts_col <= ts_cut_end)
            if int(tr_mask.sum()) < 20 or int(va_mask.sum()) < 5:
                continue

            fold_reg = self._fit_regressor(x_all.loc[tr_mask], y_all[tr_mask.to_numpy()])
            fold_pred = self._predict_regressor(fold_reg, x_all.loc[va_mask])
            oos_indices.append(clean.index[va_mask])
            oos_resids.append(y_all[va_mask.to_numpy()] - fold_pred)

        if not oos_indices:
            reg = self._fit_regressor(x_all, y_all)
            pred = self._predict_regressor(reg, x_all)
            return clean, pd.Series(y_all - pred, index=clean.index)

        combined_idx = (
            oos_indices[0].append(oos_indices[1:]) if len(oos_indices) > 1 else oos_indices[0]
        )
        combined_res = pd.Series(np.concatenate(oos_resids), index=combined_idx)
        return clean.loc[combined_idx], combined_res

    def fit(self, train_df: pd.DataFrame) -> ForecastResidualDetector:
        clean = _clean_training_subset(train_df)
        self._fit_category_vocab(clean)

        x_all = self._prepare_features(clean)
        y_all = clean["flow_clean"].to_numpy(dtype="float64")

        oos_df, oos_res = self._collect_expanding_oos_residuals(clean, x_all, y_all)
        self._oos_metrics = {
            "oos_mae": float(np.mean(np.abs(oos_res))),
            "oos_rmse": float(np.sqrt(np.mean(oos_res**2))),
            "oos_rows": float(len(oos_res)),
        }

        self._scale_tables = _fit_heteroscedastic_scale(
            oos_df,
            oos_res,
            min_abs_scale=self.min_abs_scale,
            min_rel_scale=self.min_rel_scale,
            min_cell_samples=6,
        )

        # Modello finale addestrato su 100% del Training pulito
        self._model = self._fit_regressor(x_all, y_all)
        self._is_fitted = True

        # Calibra distribuzione di riferimento sugli score OOS (evita ottimismo in-sample!)
        bias_oos, scale_oos = _apply_heteroscedastic_scale(oos_df, self._scale_tables)
        z_oos = np.abs((oos_res.to_numpy(dtype="float64") - bias_oos) / scale_oos)
        self._train_score_ref_global = np.sort(z_oos[np.isfinite(z_oos)])
        self._train_score_ref_by_station = {}
        oos_score_series = pd.Series(z_oos, index=oos_df.index)
        for station_id, grp in oos_df.groupby("id_uni", sort=False):
            vals = oos_score_series.loc[grp.index].to_numpy(dtype="float64")
            self._train_score_ref_by_station[int(station_id)] = np.sort(vals[np.isfinite(vals)])

        return self

    @property
    def oos_metrics(self) -> dict[str, float]:
        """Metriche di forecasting out-of-sample raccolte durante la CV interna al Training."""
        return dict(self._oos_metrics)

    def _score_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self._prepare_features(df)
        expected = self._predict_regressor(self._model, x)
        observed = df["flow_clean"].to_numpy(dtype="float64")
        residual = observed - expected
        bias, scale = _apply_heteroscedastic_scale(df, self._scale_tables)
        signed_z = (residual - bias) / scale
        return pd.DataFrame(
            {
                "anomaly_score": np.abs(signed_z),
                "signed_z": signed_z,
                "expected_flow": expected,
            },
            index=df.index,
        )


# =============================================================================
# Iniezione controllata di anomalie sintetiche non banali e metriche Validation
# =============================================================================


def inject_synthetic_anomalies(
    target_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    n_moderate_spikes: int = 35,
    n_partial_drops: int = 35,
    n_collective_plateaus: int = 16,
    n_contextual_swaps: int = 12,
    plateau_hours: int = 5,
    swap_hours: int = 4,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inietta anomalie sintetiche realistiche (4 categorie) ricalcolando i lag causalmente.

    Categorie (Problem Framing §8):
    1. ``moderate_spike``: picco puntuale di +2.8 .. +4.2 MAD locali (Training).
    2. ``partial_drop``: crollo puntuale -55% .. -75% in fascia diurna (07-21) su misura valida.
    3. ``collective_plateau``: sequenza di ``plateau_hours`` ore consecutive con calo -40%..-55%
       o rialzo +2.2..+3.2 MAD locali.
    4. ``contextual_swap``: blocco di ``swap_hours`` ore diurne di un feriale sostituito con il
       profilo tipico di un festivo/domenica (o viceversa), anomalia puramente contestuale.

    I lag causali vengono ricalcolati usando la coda finale di ``train_df`` come contesto caldo,
    così da rispecchiare fedelmente il comportamento operativo dei modelli autoregressivi.
    """
    _validate_train_only(train_df)
    rng = np.random.default_rng(seed)

    # Calcola scala locale (mediana e MAD) esclusivamente sul Training pulito
    train_clean = _clean_training_subset(train_df)
    grp_cols = ["id_uni", "is_weekend", "hour"]
    train_med = train_clean.groupby(grp_cols, observed=True)["flow_clean"].median()
    tmp = train_clean.join(train_med.rename("_med"), on=grp_cols)
    tmp["_abs_dev"] = (tmp["flow_clean"] - tmp["_med"]).abs()
    train_mad = (tmp.groupby(grp_cols, observed=True)["_abs_dev"].median() * MAD_SCALE_FACTOR).clip(
        lower=10.0
    )
    stats_tbl = pd.DataFrame({"tr_med": train_med, "tr_mad": train_mad}).reset_index()

    # Profili domenicali e feriali sul Training per contextual_swap
    wd_profile = (
        train_clean[train_clean["day_regime"] == "feriale"]
        .groupby(["id_uni", "hour"], observed=True)["flow_clean"]
        .median()
    )
    sun_profile = (
        train_clean[train_clean["day_of_week"] == 6]
        .groupby(["id_uni", "hour"], observed=True)["flow_clean"]
        .median()
    )

    work = target_df.sort_values(["id_uni", "timestamp"], kind="mergesort").reset_index(drop=True)
    work = work.merge(stats_tbl, on=grp_cols, how="left")
    work["tr_mad"] = work["tr_mad"].fillna(20.0)
    work["tr_med"] = work["tr_med"].fillna(work["flow_clean"].median())

    is_injected = np.zeros(len(work), dtype=bool)
    anomaly_type = np.full(len(work), "none", dtype=object)
    event_id = np.full(len(work), -1, dtype="int32")
    occupied = np.zeros(len(work), dtype=bool)
    next_event_id = 0

    flow_mod = work["flow_clean"].to_numpy(dtype="float64", copy=True)

    # Buffer di sicurezza: lascia almeno 12 ore tra eventi iniettati sulla stessa spira
    def _mark_occupied(idx_list: np.ndarray, pad: int = 12) -> None:
        st_id = work.loc[idx_list[0], "id_uni"]
        lo = max(0, int(idx_list.min()) - pad)
        hi = min(len(work) - 1, int(idx_list.max()) + pad)
        same_st = work["id_uni"].iloc[lo : hi + 1].to_numpy() == st_id
        occupied[lo : hi + 1] |= same_st

    # 1. Collective plateaus (prima degli eventi puntuali per avere blocchi puliti)
    day_mask = (
        work["is_valid_tier1"].astype(bool)
        & work["flow_clean"].notna()
        & (work["hour"] >= 7)
        & (work["hour"] <= 16)
        & (work["flow_clean"] >= 120.0)
        & (work["day_regime"] == "feriale")
    )
    cand_starts = np.flatnonzero(day_mask.to_numpy())
    rng.shuffle(cand_starts)
    placed_plateaus = 0
    for start in cand_starts:
        if placed_plateaus >= n_collective_plateaus:
            break
        end = start + plateau_hours
        if end > len(work):
            continue
        sl = np.arange(start, end)
        if np.any(occupied[sl]):
            continue
        if len(work["id_uni"].iloc[sl].unique()) != 1:
            continue
        if not bool(work["is_valid_tier1"].iloc[sl].all()):
            continue
        # Verifica ore consecutive senza buchi
        diffs = work["timestamp"].iloc[sl].diff().dropna().dt.total_seconds()
        if not bool((diffs == 3600.0).all()):
            continue

        if placed_plateaus % 2 == 0:
            # Calo persistente (-42% .. -56%)
            factor = rng.uniform(0.44, 0.58)
            flow_mod[sl] = np.clip(flow_mod[sl] * factor, 0.0, None)
        else:
            # Rialzo persistente (+2.3 .. +3.2 MAD locali)
            mult = rng.uniform(2.3, 3.2)
            flow_mod[sl] = flow_mod[sl] + mult * work["tr_mad"].iloc[sl].to_numpy()

        is_injected[sl] = True
        anomaly_type[sl] = "collective_plateau"
        event_id[sl] = next_event_id
        next_event_id += 1
        _mark_occupied(sl)
        placed_plateaus += 1

    # 2. Contextual swaps (scambio profilo feriale <-> domenica su 4h diurne)
    swap_mask = (
        work["is_valid_tier1"].astype(bool)
        & work["flow_clean"].notna()
        & (work["hour"] >= 8)
        & (work["hour"] <= 13)
        & (work["day_regime"] == "feriale")
    )
    cand_swaps = np.flatnonzero(swap_mask.to_numpy())
    rng.shuffle(cand_swaps)
    placed_swaps = 0
    for start in cand_swaps:
        if placed_swaps >= n_contextual_swaps:
            break
        end = start + swap_hours
        if end > len(work):
            continue
        sl = np.arange(start, end)
        if np.any(occupied[sl]):
            continue
        st_ids = work["id_uni"].iloc[sl].unique()
        if len(st_ids) != 1 or not bool(work["is_valid_tier1"].iloc[sl].all()):
            continue
        diffs = work["timestamp"].iloc[sl].diff().dropna().dt.total_seconds()
        if not bool((diffs == 3600.0).all()):
            continue

        st_id = int(st_ids[0])
        hours = work["hour"].iloc[sl].to_numpy()
        new_vals = []
        valid_swap = True
        for h in hours:
            sun_v = sun_profile.get((st_id, int(h)), np.nan)
            wd_v = wd_profile.get((st_id, int(h)), np.nan)
            if not (np.isfinite(sun_v) and np.isfinite(wd_v) and abs(wd_v - sun_v) >= 60.0):
                valid_swap = False
                break
            new_vals.append(float(sun_v))
        if not valid_swap:
            continue

        # Usa il profilo domenicale (con leggero rumore realistico +-5%) in un giorno feriale
        noise = rng.uniform(0.95, 1.05, size=len(sl))
        flow_mod[sl] = np.clip(np.asarray(new_vals) * noise, 0.0, None)
        is_injected[sl] = True
        anomaly_type[sl] = "contextual_swap"
        event_id[sl] = next_event_id
        next_event_id += 1
        _mark_occupied(sl)
        placed_swaps += 1

    # 3. Partial drops (-55% .. -75% diurni su misura integra)
    drop_mask = (
        work["is_valid_tier1"].astype(bool)
        & work["flow_clean"].notna()
        & (work["hour"] >= 7)
        & (work["hour"] <= 21)
        & (work["flow_clean"] >= 150.0)
    )
    cand_drops = np.flatnonzero(drop_mask.to_numpy())
    rng.shuffle(cand_drops)
    placed_drops = 0
    for idx in cand_drops:
        if placed_drops >= n_partial_drops:
            break
        if occupied[idx]:
            continue
        factor = rng.uniform(0.25, 0.45)
        flow_mod[idx] = max(0.0, flow_mod[idx] * factor)
        is_injected[idx] = True
        anomaly_type[idx] = "partial_drop"
        event_id[idx] = next_event_id
        next_event_id += 1
        _mark_occupied(np.array([idx]))
        placed_drops += 1

    # 4. Moderate spikes (+2.8 .. +4.2 MAD locali)
    spike_mask = (
        work["is_valid_tier1"].astype(bool)
        & work["flow_clean"].notna()
        & (work["hour"] >= 6)
        & (work["hour"] <= 22)
        & (work["tr_mad"] >= 15.0)
    )
    cand_spikes = np.flatnonzero(spike_mask.to_numpy())
    rng.shuffle(cand_spikes)
    placed_spikes = 0
    for idx in cand_spikes:
        if placed_spikes >= n_moderate_spikes:
            break
        if occupied[idx]:
            continue
        mult = rng.uniform(2.8, 4.2)
        flow_mod[idx] = flow_mod[idx] + mult * float(work.loc[idx, "tr_mad"])
        is_injected[idx] = True
        anomaly_type[idx] = "moderate_spike"
        event_id[idx] = next_event_id
        next_event_id += 1
        _mark_occupied(np.array([idx]))
        placed_spikes += 1

    # Ricalcola le feature lag/rolling in modo strettamente causale usando la coda del Training
    work["flow_clean"] = flow_mod
    work = work.drop(columns=["tr_med", "tr_mad"])

    target_min_ts = work["timestamp"].min()
    warmup_start = target_min_ts - pd.Timedelta(days=35)
    warmup = train_df[train_df["timestamp"] >= warmup_start].copy()
    warmup["_is_target"] = False
    work["_is_target"] = True

    combined = pd.concat([warmup, work], ignore_index=True)
    # Rimuove vecchie colonne lag prima di ricalcolarle causalmente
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
    combined = combined.drop(columns=[c for c in lag_cols if c in combined.columns])
    combined = add_causal_features(combined)

    perturbed = (
        combined[combined["_is_target"]]
        .drop(columns=["_is_target"])
        .sort_values(["id_uni", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )

    labels = pd.DataFrame(
        {
            "id_uni": perturbed["id_uni"],
            "timestamp": perturbed["timestamp"],
            "is_injected": is_injected,
            "anomaly_type": anomaly_type,
            "event_id": event_id,
        }
    )
    return perturbed, labels


def evaluate_detector_on_synthetic(
    perturbed_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    tier1_daily_budget: float = 2.0,
    tier2_daily_budget: float = 10.0,
    pred_t1_override: np.ndarray | None = None,
    pred_t2_override: np.ndarray | None = None,
    hour_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Calcola PR-AUC, ROC-AUC, F0.5@Tier1, F1@Tier2, recall per categoria e ritardo collettivo.

    Supporta opzionalmente:
    - ``pred_t1_override`` / ``pred_t2_override``: maschere booleane (es. da soglie congelate su
      Validation) al posto dei Top-K del dataset valutato;
    - ``hour_range``: intervallo orario inclusivo ``(h_min, h_max)`` (es. ``(6, 22)`` per analisi
      diurna priva delle ore notturne 00–05 non iniettate).
    """
    mask_s = perturbed_df["is_valid_tier1"].astype(bool) & scores_df["anomaly_score"].notna()
    if hour_range is not None:
        h_lo, h_hi = hour_range
        mask_s = mask_s & (perturbed_df["hour"] >= h_lo) & (perturbed_df["hour"] <= h_hi)
    mask = mask_s.to_numpy()
    y_true = labels_df["is_injected"].to_numpy(dtype=bool)[mask]
    y_score = scores_df["anomaly_score"].to_numpy(dtype="float64")[mask]

    n_days = max(1.0, float(perturbed_df["date"].nunique()))
    k_tier1 = max(1, int(round(tier1_daily_budget * n_days)))
    k_tier2 = max(1, int(round(tier2_daily_budget * n_days)))

    pr_auc = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score))

    order = np.argsort(-y_score)
    if pred_t1_override is not None:
        pred_t1 = np.asarray(pred_t1_override, dtype=bool)[mask]
    else:
        pred_t1 = np.zeros(len(y_score), dtype=bool)
        pred_t1[order[: min(k_tier1, len(y_score))]] = True

    if pred_t2_override is not None:
        pred_t2 = np.asarray(pred_t2_override, dtype=bool)[mask]
    else:
        pred_t2 = np.zeros(len(y_score), dtype=bool)
        pred_t2[order[: min(k_tier2, len(y_score))]] = True

    f05_t1 = float(fbeta_score(y_true, pred_t1, beta=0.5, zero_division=0))
    prec_t1 = float(y_true[pred_t1].mean()) if pred_t1.any() else 0.0
    rec_t1 = float(y_true[pred_t1].sum() / max(1, y_true.sum()))

    f1_t2 = float(fbeta_score(y_true, pred_t2, beta=1.0, zero_division=0))
    prec_t2 = float(y_true[pred_t2].mean()) if pred_t2.any() else 0.0
    rec_t2 = float(y_true[pred_t2].sum() / max(1, y_true.sum()))

    # Recall per categoria a budget Tier 1 e Tier 2 (a livello ora ed evento)
    eval_tbl = labels_df.loc[mask].copy().reset_index(drop=True)
    eval_tbl["pred_t1"] = pred_t1
    eval_tbl["pred_t2"] = pred_t2

    recall_by_type_t1: dict[str, float] = {}
    recall_by_type_t2: dict[str, float] = {}
    event_recall_by_type_t2: dict[str, float] = {}
    for atype in ("moderate_spike", "partial_drop", "collective_plateau", "contextual_swap"):
        sub = eval_tbl[eval_tbl["anomaly_type"] == atype]
        if len(sub) == 0:
            recall_by_type_t1[atype] = float("nan")
            recall_by_type_t2[atype] = float("nan")
            event_recall_by_type_t2[atype] = float("nan")
            continue
        recall_by_type_t1[atype] = float(sub["pred_t1"].mean())
        recall_by_type_t2[atype] = float(sub["pred_t2"].mean())
        ev_hit = sub.groupby("event_id")["pred_t2"].any()
        event_recall_by_type_t2[atype] = float(ev_hit.mean())

    # Ritardo medio (ore) al primo rilevamento sugli eventi collective_plateau in Tier 2
    coll = eval_tbl[eval_tbl["anomaly_type"] == "collective_plateau"]
    delays: list[int] = []
    for _, grp in coll.groupby("event_id"):
        grp_sorted = grp.sort_values("timestamp")
        hits = np.flatnonzero(grp_sorted["pred_t2"].to_numpy())
        if len(hits) > 0:
            delays.append(int(hits[0]))
    mean_delay = float(np.mean(delays)) if delays else float("nan")

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f05_tier1": f05_t1,
        "precision_tier1": prec_t1,
        "recall_tier1": rec_t1,
        "f1_tier2": f1_t2,
        "precision_tier2": prec_t2,
        "recall_tier2": rec_t2,
        "recall_by_type_t1": recall_by_type_t1,
        "recall_by_type_t2": recall_by_type_t2,
        "event_recall_by_type_t2": event_recall_by_type_t2,
        "collective_mean_delay_hours": mean_delay,
        "n_injected_hours": int(y_true.sum()),
        "n_eval_hours": int(len(y_true)),
    }


def compute_forecast_metrics(df: pd.DataFrame, scores_df: pd.DataFrame) -> dict[str, float]:
    """Calcola MAE, RMSE, WAPE e R² su righe valide Tier 1 per i modelli con expected_flow."""
    mask = (
        df["is_valid_tier1"].astype(bool)
        & df["flow_clean"].notna()
        & scores_df["expected_flow"].notna()
    )
    if not bool(mask.any()):
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "wape_pct": float("nan"),
            "r2": float("nan"),
        }

    y_true = df.loc[mask, "flow_clean"].to_numpy(dtype="float64")
    y_pred = scores_df.loc[mask, "expected_flow"].to_numpy(dtype="float64")
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    wape = float(100.0 * np.sum(np.abs(err)) / max(1.0, np.sum(np.abs(y_true))))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "wape_pct": wape, "r2": r2}


def compute_operational_diagnostics(
    df: pd.DataFrame,
    scores_by_model: dict[str, pd.DataFrame],
    *,
    tier1_daily_budget: float = 2.0,
) -> dict[str, Any]:
    """Valuta stabilità operativa, equilibrio tra spire/ore, festivi e concordanza tra modelli."""
    n_days = max(1.0, float(df["date"].nunique()))
    k_tier1 = max(1, int(round(tier1_daily_budget * n_days)))

    per_model: dict[str, dict[str, Any]] = {}
    top_sets: dict[str, set[int]] = {}
    tier1_valid_mask = df["is_valid_tier1"].astype(bool).to_numpy()
    sensor_issue_mask = df["is_sensor_health_issue"].astype(bool).to_numpy()

    for name, sc in scores_by_model.items():
        score_arr = sc["anomaly_score"].to_numpy(dtype="float64")
        # Controllo critico: zero score non-NaN su righe sensor_health
        leaked_sensor_scores = int(np.isfinite(score_arr[sensor_issue_mask]).sum())

        valid_idx = np.flatnonzero(tier1_valid_mask & np.isfinite(score_arr))
        valid_scores = score_arr[valid_idx]
        top_local = np.argsort(-valid_scores)[: min(k_tier1, len(valid_scores))]
        top_idx = valid_idx[top_local]
        top_sets[name] = set(top_idx.tolist())

        top_df = df.iloc[top_idx]
        station_counts = top_df["id_uni"].value_counts()
        max_station_share = float(station_counts.max() / max(1, len(top_df)))
        n_stations_flagged = int(len(station_counts))

        night_share = float(top_df["hour"].isin([0, 1, 2, 3, 4, 5]).mean())
        holiday_rate = float(
            top_df["is_holiday"].sum()
            / max(1, int((df["is_holiday"] & df["is_valid_tier1"]).sum()))
        )
        weekday_rate = float(
            (top_df["day_regime"] == "feriale").sum()
            / max(1, int(((df["day_regime"] == "feriale") & df["is_valid_tier1"]).sum()))
        )
        holiday_vs_weekday_ratio = float(holiday_rate / max(1e-9, weekday_rate))

        fc = compute_forecast_metrics(df, sc)
        per_model[name] = {
            "k_tier1": int(len(top_idx)),
            "sensor_health_leaked_scores": leaked_sensor_scores,
            "n_stations_in_top_k": n_stations_flagged,
            "max_station_share_top_k": round(max_station_share, 4),
            "night_hours_share_top_k": round(night_share, 4),
            "holiday_vs_weekday_alert_ratio": round(holiday_vs_weekday_ratio, 3),
            "score_p95": round(float(np.nanpercentile(valid_scores, 95)), 4),
            "score_p99": round(float(np.nanpercentile(valid_scores, 99)), 4),
            "score_p995": round(float(np.nanpercentile(valid_scores, 99.5)), 4),
            **{k: (round(v, 4) if np.isfinite(v) else None) for k, v in fc.items()},
        }

    # Matrici di concordanza tra modelli (Jaccard Top-K Tier 1 e Spearman sugli score validi)
    model_names = list(scores_by_model.keys())
    jaccard_matrix: dict[str, dict[str, float]] = {}
    spearman_matrix: dict[str, dict[str, float]] = {}

    score_frame = pd.DataFrame(
        {m: scores_by_model[m]["anomaly_score"].to_numpy(dtype="float64") for m in model_names}
    ).loc[tier1_valid_mask]
    corr_df = score_frame.corr(method="spearman")

    for m1 in model_names:
        jaccard_matrix[m1] = {}
        spearman_matrix[m1] = {}
        for m2 in model_names:
            inter = len(top_sets[m1] & top_sets[m2])
            union = max(1, len(top_sets[m1] | top_sets[m2]))
            jaccard_matrix[m1][m2] = round(inter / union, 4)
            spearman_matrix[m1][m2] = round(float(corr_df.loc[m1, m2]), 4)

    return {
        "per_model": per_model,
        "jaccard_top_k": jaccard_matrix,
        "spearman_corr": spearman_matrix,
    }


def build_default_baselines(random_state: int = RANDOM_SEED) -> list[BaseAnomalyDetector]:
    """Restituisce le 3 baseline primarie più le 2 varianti di confronto (LOF e HistGBM)."""
    return [
        RobustSeasonalMADDetector(),
        IsolationForestDetector(random_state=random_state),
        LocalOutlierFactorDetector(random_state=random_state),
        ForecastResidualDetector(backend="lightgbm", random_state=random_state),
        ForecastResidualDetector(backend="hist_gbm", random_state=random_state),
    ]


def run_validation_benchmark(
    panel_path: Path | None = None,
    output_dir: Path | None = None,
    *,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Addestra le baseline solo su Training e confronta su Validation (Test mai toccato)."""
    panel_path = panel_path or (DATA_PROCESSED_DIR / "traffic_panel_20_stations.parquet")
    output_dir = output_dir or (RESULTS_DIR / "baselines")
    output_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(panel_path)
    train_df = panel[panel["split"] == "train"].copy().reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].copy().reset_index(drop=True)

    detectors = build_default_baselines(random_state=random_state)
    val_scores_by_model: dict[str, pd.DataFrame] = {}

    for det in detectors:
        det.fit(train_df)
        val_scores_by_model[det.name] = det.score(val_df)

    # 1. Diagnostica operativa su Validation reale (non perturbata)
    op_diag = compute_operational_diagnostics(val_df, val_scores_by_model)

    # 2. Valutazione su anomalie sintetiche controllate iniettate su Validation
    val_perturbed, syn_labels = inject_synthetic_anomalies(val_df, train_df, seed=random_state)
    syn_metrics: dict[str, dict[str, Any]] = {}
    for det in detectors:
        sc_pert = det.score(val_perturbed)
        syn_metrics[det.name] = evaluate_detector_on_synthetic(val_perturbed, sc_pert, syn_labels)

    # Salva score su Validation in parquet per notebook ed eventuale Fase 3
    meta_cols = [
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
    val_out = val_df[meta_cols].copy()
    for name, sc in val_scores_by_model.items():
        val_out[f"{name}__score"] = sc["anomaly_score"].to_numpy()
        val_out[f"{name}__pct"] = sc["score_pct"].to_numpy()
        if sc["signed_z"].notna().any():
            val_out[f"{name}__signed_z"] = sc["signed_z"].to_numpy()
        if sc["expected_flow"].notna().any():
            val_out[f"{name}__expected"] = sc["expected_flow"].to_numpy()
    val_out.to_parquet(output_dir / "val_baseline_scores.parquet", index=False)

    # Tabella sintetica comparativa CSV
    comp_rows = []
    recall_rows = []
    for det in detectors:
        name = det.name
        op = op_diag["per_model"][name]
        sy = syn_metrics[name]
        comp_rows.append(
            {
                "model": name,
                "mae_val": op["mae"],
                "rmse_val": op["rmse"],
                "wape_pct_val": op["wape_pct"],
                "r2_val": op["r2"],
                "syn_pr_auc": round(sy["pr_auc"], 4),
                "syn_roc_auc": round(sy["roc_auc"], 4),
                "syn_f05_tier1": round(sy["f05_tier1"], 4),
                "syn_precision_tier1": round(sy["precision_tier1"], 4),
                "syn_f1_tier2": round(sy["f1_tier2"], 4),
                "syn_recall_tier2": round(sy["recall_tier2"], 4),
                "collective_delay_h": (
                    round(sy["collective_mean_delay_hours"], 2)
                    if np.isfinite(sy["collective_mean_delay_hours"])
                    else None
                ),
                "max_station_share_top_k": op["max_station_share_top_k"],
                "night_share_top_k": op["night_hours_share_top_k"],
                "holiday_vs_weekday_ratio": op["holiday_vs_weekday_alert_ratio"],
                "sensor_health_leaked": op["sensor_health_leaked_scores"],
            }
        )
        recall_rows.append(
            {
                "model": name,
                **{f"t1_{k}": round(v, 4) for k, v in sy["recall_by_type_t1"].items()},
                **{f"t2_{k}": round(v, 4) for k, v in sy["recall_by_type_t2"].items()},
                **{f"ev_t2_{k}": round(v, 4) for k, v in sy["event_recall_by_type_t2"].items()},
            }
        )

    pd.DataFrame(comp_rows).to_csv(output_dir / "baseline_comparison_table.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(output_dir / "synthetic_val_recall_by_type.csv", index=False)

    summary = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_touched": False,
        "synthetic_injection_counts": syn_labels["anomaly_type"].value_counts().to_dict(),
        "operational_diagnostics": op_diag,
        "synthetic_metrics": syn_metrics,
    }
    (output_dir / "baseline_comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Addestra le 3 baseline su Training e confronta su Validation (Test sigillato)."
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=DATA_PROCESSED_DIR / "traffic_panel_20_stations.parquet",
        help=(
            "Percorso al pannello processato "
            "(default: data/processed/traffic_panel_20_stations.parquet)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR / "baselines",
        help="Directory di output per metriche e score Validation (default: results/baselines)",
    )
    args = parser.parse_args()
    summary = run_validation_benchmark(panel_path=args.panel, output_dir=args.output_dir)
    print(json.dumps(summary["operational_diagnostics"]["per_model"], indent=2))


if __name__ == "__main__":
    main()
