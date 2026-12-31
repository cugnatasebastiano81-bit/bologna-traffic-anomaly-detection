"""Sistema integrato a due livelli (Tier 1 + Tier 2 + sensor_health) per Fase 3.

Architettura motivata dalle evidenze empiriche di Validation (Fase 2b):
1. **Fusione anti-eco (`LightGBM` + `RobustSeasonalMAD`):**
   - Richiede concordanza di segno tra il residuo di forecasting causale (`z_lgb`) e il residuo
     rispetto all'ancora stagionale robusta (`z_seas`), eliminando i falsi allarmi "eco" a `t+1`
     causati da `flow_lag_1h` dopo un picco acuto.
   - Supporta due modalità di fusione confrontabili su Validation: `"geometric"`
     (`sqrt(|z_lgb| * |z_seas|)`) e `"anchored_blend"`.
2. **Effect-size damping operativo (`delta_half`):**
   - Moltiplica lo score concordante per `abs_delta / (abs_delta + delta_half)`, riducendo
     l'inflazione da denominatore piccolo nelle ore notturne (02:00-05:00) senza penalizzare
     eventi reali ad alto impatto (blocchi diurni, deflussi da stadio/concerti).
3. **Modulo anomalie collettive multi-ora (`collective_score`, finestra causale `W` ore):**
   - Statistica di Stouffer causale sulla combinazione `0.65 * z_seas + 0.35 * z_lgb` (con
     clipping anti-outlier e controllo di persistenza di segno), che non soffre l'adattamento
     autoregressivo dei lag nei `collective_plateau`.
4. **Modulo eventi multi-spira (`network_same_sign_stations`):**
   - Rileva simultaneamente anomalie concordi su `>= network_min_stations` spire valide nello
     stesso timestamp, abilitando l'escalation a Tier 1 per eventi cittadini (partite, concerti,
     scioperi, maltempo).
5. **Canale isolato `sensor_health`:**
   - Ogni riga con `is_sensor_health_issue == True` o `dst_missing` riceve `NaN` su tutti gli
     score di traffico e viene aggregata in ticket di manutenzione separati.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED
from src.models import (
    ForecastResidualDetector,
    RobustSeasonalMADDetector,
    _scorable_mask,
    _validate_train_only,
)


@dataclass
class IntegratedSystemConfig:
    """Parametri architetturali e soglie operative (calibrati esclusivamente su Validation)."""

    fusion_mode: str = "anchored_blend"  # "anchored_blend" | "geometric"
    lgb_weight: float = 0.65
    echo_cap_mult: float = 2.0
    echo_cap_offset: float = 1.5
    discordant_damping: float = 0.10
    delta_half: float = 100.0
    collective_window: int = 4
    collective_min_periods: int = 3
    collective_sign_consistency: float = 0.75
    collective_min_current_z: float = 1.0
    collective_clip_z: float = 8.0
    collective_seas_weight: float = 0.65
    collective_weight_in_tier2: float = 0.50
    network_station_z: float = 2.5
    network_min_stations: int = 3
    tier1_daily_budget: float = 1.8
    tier2_daily_budget: float = 9.0
    collective_daily_budget: float = 2.5
    escalation_ratio: float = 0.70
    random_state: int = RANDOM_SEED

    # Soglie calibrate su Validation (congelate prima dell'apertura del Test)
    tau_tier1: float | None = None
    tau_tier1_escalation: float | None = None
    tau_tier2: float | None = None
    tau_collective: float | None = None


class IntegratedTrafficAnomalySystem:
    """Motore integrato Tier 1 (alert prioritari) + Tier 2 (digest & collettive) + sensor_health."""

    name: str = "integrated_tier1_tier2"

    def __init__(
        self,
        config: IntegratedSystemConfig | None = None,
        *,
        seasonal_detector: RobustSeasonalMADDetector | None = None,
        forecast_detector: ForecastResidualDetector | None = None,
    ) -> None:
        self.config = config or IntegratedSystemConfig()
        if self.config.fusion_mode not in ("geometric", "anchored_blend"):
            raise ValueError(f"fusion_mode non valido: {self.config.fusion_mode!r}")

        self.seasonal_detector = seasonal_detector or RobustSeasonalMADDetector()
        self.forecast_detector = forecast_detector or ForecastResidualDetector(
            backend="lightgbm",
            random_state=self.config.random_state,
        )
        self._is_fitted: bool = False
        self._is_calibrated: bool = False

    def fit(self, train_df: pd.DataFrame) -> IntegratedTrafficAnomalySystem:
        """Addestra i due motori complementari esclusivamente su Training."""
        _validate_train_only(train_df)
        self.seasonal_detector.fit(train_df)
        self.forecast_detector.fit(train_df)
        self._is_fitted = True
        return self

    def score_from_base_scores(
        self,
        df: pd.DataFrame,
        seas_scores: pd.DataFrame,
        lgb_scores: pd.DataFrame,
    ) -> pd.DataFrame:
        """Calcola tutti gli score integrati a partire dagli output pre-calcolati di B1 e B3.

        Utile sia internamente da ``score(df)`` sia per ablation/calibrazione rapida su Validation
        senza ri-addestrare i modelli base.
        """
        cfg = self.config
        work = df.copy()
        orig_index = work.index

        z_seas = seas_scores["signed_z"].reindex(orig_index).to_numpy(dtype="float64")
        exp_seas = seas_scores["expected_flow"].reindex(orig_index).to_numpy(dtype="float64")
        z_lgb = lgb_scores["signed_z"].reindex(orig_index).to_numpy(dtype="float64")
        exp_lgb = lgb_scores["expected_flow"].reindex(orig_index).to_numpy(dtype="float64")
        obs = work["flow_clean"].to_numpy(dtype="float64")
        scorable = _scorable_mask(work).to_numpy()
        valid_t1 = (
            work["is_valid_tier1"].astype(bool).to_numpy()
            if "is_valid_tier1" in work.columns
            else scorable
        )

        # 1. Fusione puntuale anti-eco (concordanza di segno tra LightGBM e Seasonal MAD)
        abs_lgb = np.abs(z_lgb)
        abs_seas = np.abs(z_seas)
        same_sign = (z_lgb * z_seas) > 0.0

        if cfg.fusion_mode == "geometric":
            concordant_raw = np.where(
                same_sign,
                np.sqrt(np.maximum(0.0, abs_lgb * abs_seas)),
                cfg.discordant_damping * abs_seas,
            )
        else:
            capped_lgb = np.minimum(abs_lgb, cfg.echo_cap_mult * abs_seas + cfg.echo_cap_offset)
            blended = cfg.lgb_weight * capped_lgb + (1.0 - cfg.lgb_weight) * abs_seas
            concordant_raw = np.where(same_sign, blended, cfg.discordant_damping * abs_seas)

        # Segno coerente (0 se i due modelli sono in disaccordo)
        signed_concordant_z = np.where(same_sign, np.sign(z_seas) * concordant_raw, 0.0)

        # 2. Effect-size damping operativo (evita saturazione notturna da MAD piccolo)
        delta_lgb = np.abs(obs - exp_lgb)
        delta_seas = np.abs(obs - exp_seas)
        abs_delta = np.where(same_sign, np.minimum(delta_lgb, delta_seas), delta_seas)
        if cfg.delta_half > 0.0:
            impact_factor = abs_delta / (abs_delta + cfg.delta_half)
        else:
            impact_factor = np.ones_like(abs_delta)

        point_score = concordant_raw * impact_factor

        # Mascheramento rigoroso su sensor_health / dst_missing
        concordant_raw = np.where(scorable, concordant_raw, np.nan)
        signed_concordant_z = np.where(scorable, signed_concordant_z, np.nan)
        point_score = np.where(scorable, point_score, np.nan)
        abs_delta = np.where(scorable, abs_delta, np.nan)

        # 3. Modulo anomalie collettive strettamente causale (Stouffer Z su finestra mobile W ore)
        # Lavoriamo su ordine (id_uni, timestamp) e poi riallineiamo all'indice originale
        calc_df = pd.DataFrame(
            {
                "_orig_pos": np.arange(len(work)),
                "id_uni": work["id_uni"].to_numpy(),
                "timestamp": work["timestamp"].to_numpy(),
                "scorable": scorable,
                "valid_t1": valid_t1,
                "z_seas": np.where(scorable, z_seas, np.nan),
                "z_lgb": np.where(scorable, z_lgb, np.nan),
                "abs_delta": abs_delta,
                "point_score": point_score,
                "signed_concordant_z": signed_concordant_z,
            }
        ).sort_values(["id_uni", "timestamp"], kind="mergesort")

        z_pers = cfg.collective_seas_weight * np.clip(
            calc_df["z_seas"].to_numpy(dtype="float64"),
            -cfg.collective_clip_z,
            cfg.collective_clip_z,
        ) + (1.0 - cfg.collective_seas_weight) * np.clip(
            calc_df["z_lgb"].to_numpy(dtype="float64"),
            -cfg.collective_clip_z,
            cfg.collective_clip_z,
        )
        calc_df["_z_pers"] = z_pers
        calc_df["_pos_flag"] = (z_pers > 0.0).astype("float64")
        calc_df["_neg_flag"] = (z_pers < 0.0).astype("float64")
        calc_df.loc[~calc_df["scorable"], ["_pos_flag", "_neg_flag"]] = np.nan

        # Verifica continuità oraria: se c'è un buco > 1h nella serie, evita di unire ore lontane
        # (nel pannello regolare 1h ogni buco sensore è già NaN in _z_pers)
        w = cfg.collective_window
        mp = cfg.collective_min_periods
        grp = calc_df.groupby("id_uni", sort=False)

        roll_sum = grp["_z_pers"].transform(lambda s: s.rolling(w, min_periods=mp).sum())
        roll_cnt = grp["_z_pers"].transform(lambda s: s.rolling(w, min_periods=mp).count())
        roll_pos = grp["_pos_flag"].transform(lambda s: s.rolling(w, min_periods=mp).sum())
        roll_neg = grp["_neg_flag"].transform(lambda s: s.rolling(w, min_periods=mp).sum())
        roll_delta = grp["abs_delta"].transform(lambda s: s.rolling(w, min_periods=mp).mean())

        stouffer = roll_sum.to_numpy(dtype="float64") / np.sqrt(
            np.maximum(1.0, roll_cnt.to_numpy(dtype="float64"))
        )
        cnt_arr = roll_cnt.to_numpy(dtype="float64")
        same_dir_cnt = np.where(
            stouffer >= 0.0,
            roll_pos.to_numpy(dtype="float64"),
            roll_neg.to_numpy(dtype="float64"),
        )
        sign_frac = same_dir_cnt / np.maximum(1.0, cnt_arr)
        curr_same_sign = (z_pers * stouffer) > 0.0
        curr_above_min = np.abs(z_pers) >= cfg.collective_min_current_z

        roll_delta_arr = roll_delta.to_numpy(dtype="float64")
        if cfg.delta_half > 0.0:
            roll_impact = roll_delta_arr / (roll_delta_arr + cfg.delta_half)
        else:
            roll_impact = np.ones_like(roll_delta_arr)

        is_persistent = (
            calc_df["scorable"].to_numpy()
            & (cnt_arr >= mp)
            & (sign_frac >= cfg.collective_sign_consistency)
            & curr_same_sign
            & curr_above_min
        )
        coll_score_sorted = np.where(is_persistent, np.abs(stouffer) * roll_impact, 0.0)
        coll_score_sorted = np.where(calc_df["scorable"].to_numpy(), coll_score_sorted, np.nan)
        coll_signed_sorted = np.where(is_persistent, stouffer * roll_impact, 0.0)
        coll_signed_sorted = np.where(calc_df["scorable"].to_numpy(), coll_signed_sorted, np.nan)

        # 4. Aggregazione spaziale istantanea multi-spira (stesso timestamp, zero lookahead)
        calc_df["_net_pos"] = (
            calc_df["valid_t1"]
            & (calc_df["point_score"] >= cfg.network_station_z)
            & (calc_df["signed_concordant_z"] > 0.0)
        ).astype("int32")
        calc_df["_net_neg"] = (
            calc_df["valid_t1"]
            & (calc_df["point_score"] >= cfg.network_station_z)
            & (calc_df["signed_concordant_z"] < 0.0)
        ).astype("int32")

        net_pos = calc_df.groupby("timestamp", sort=False)["_net_pos"].transform("sum").to_numpy()
        net_neg = calc_df.groupby("timestamp", sort=False)["_net_neg"].transform("sum").to_numpy()
        net_same_sign = np.where(calc_df["signed_concordant_z"].to_numpy() >= 0.0, net_pos, net_neg)
        is_multi_station_sorted = (
            calc_df["valid_t1"].to_numpy()
            & (calc_df["point_score"].to_numpy() >= cfg.network_station_z)
            & (net_same_sign >= cfg.network_min_stations)
        )

        # Riallinea all'ordine originale di df
        inv_order = np.argsort(calc_df["_orig_pos"].to_numpy())
        collective_score = coll_score_sorted[inv_order]
        collective_signed_z = coll_signed_sorted[inv_order]
        network_n_stations = net_same_sign[inv_order].astype("int32")
        is_multi_station = is_multi_station_sorted[inv_order]

        # 5. Score combinati Tier 1 e Tier 2
        tier1_score = np.where(valid_t1, point_score, np.nan)
        tier2_score = np.where(
            scorable,
            np.fmax(point_score, cfg.collective_weight_in_tier2 * collective_score),
            np.nan,
        )

        # Decisioni binarie se le soglie sono state calibrate
        if cfg.tau_tier1 is not None:
            tau_esc = (
                cfg.tau_tier1_escalation
                if cfg.tau_tier1_escalation is not None
                else cfg.tau_tier1 * cfg.escalation_ratio
            )
            is_tier1_alert = valid_t1 & (
                (point_score >= cfg.tau_tier1) | (is_multi_station & (point_score >= tau_esc))
            )
        else:
            is_tier1_alert = np.zeros(len(work), dtype=bool)

        if cfg.tau_collective is not None:
            is_collective_alert = scorable & (collective_score >= cfg.tau_collective)
        else:
            is_collective_alert = np.zeros(len(work), dtype=bool)

        if cfg.tau_tier2 is not None:
            is_tier2_alert = scorable & (
                (tier2_score >= cfg.tau_tier2) | is_collective_alert | is_tier1_alert
            )
        else:
            is_tier2_alert = np.zeros(len(work), dtype=bool)

        # Etichetta diagnostica di direzione/tipo anomalia
        direction = np.where(
            ~scorable,
            "sensor_health",
            np.where(
                is_collective_alert & (collective_signed_z < 0.0) & (~is_tier1_alert),
                "collective_drop",
                np.where(
                    is_collective_alert & (collective_signed_z > 0.0) & (~is_tier1_alert),
                    "collective_spike",
                    np.where(
                        signed_concordant_z < 0.0,
                        "drop",
                        np.where(signed_concordant_z > 0.0, "spike", "neutral"),
                    ),
                ),
            ),
        )

        out = pd.DataFrame(
            {
                "anomaly_score": tier2_score,
                "tier1_score": tier1_score,
                "point_score": point_score,
                "concordant_z": concordant_raw,
                "signed_z": signed_concordant_z,
                "collective_score": collective_score,
                "collective_signed_z": collective_signed_z,
                "expected_flow": exp_lgb,
                "seasonal_expected_flow": exp_seas,
                "abs_delta": abs_delta,
                "z_lgb": np.where(scorable, z_lgb, np.nan),
                "z_seas": np.where(scorable, z_seas, np.nan),
                "network_same_sign_stations": network_n_stations,
                "is_multi_station_event": is_multi_station,
                "is_tier1_alert": is_tier1_alert,
                "is_collective_alert": is_collective_alert,
                "is_tier2_alert": is_tier2_alert,
                "anomaly_direction": direction,
            },
            index=orig_index,
        )
        return out

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcola score Tier 1, Tier 2, collettivi e multi-spira su df."""
        if not self._is_fitted:
            raise RuntimeError("Il sistema integrato non è ancora stato addestrato con fit().")
        seas_sc = self.seasonal_detector.score(df)
        lgb_sc = self.forecast_detector.score(df)
        return self.score_from_base_scores(df, seas_sc, lgb_sc)

    def calibrate_thresholds_from_base_scores(
        self,
        val_df: pd.DataFrame,
        seas_scores: pd.DataFrame,
        lgb_scores: pd.DataFrame,
    ) -> dict[str, float]:
        """Calibra soglie Tier 1, Tier 2 e Collective esclusivamente su Validation."""
        if "split" in val_df.columns:
            splits = set(val_df["split"].dropna().unique())
            if "test" in splits:
                raise ValueError(
                    "Leakage rilevato: la calibrazione soglie non può usare dati split='test'!"
                )

        # Azzera soglie correnti per calcolare gli score continui puri
        self.config.tau_tier1 = None
        self.config.tau_tier1_escalation = None
        self.config.tau_tier2 = None
        self.config.tau_collective = None

        scored = self.score_from_base_scores(val_df, seas_scores, lgb_scores)
        n_days = max(1.0, float(val_df["date"].nunique()))

        # 1. Soglia Tier 1 (budget giornaliero basso su ore valide Tier 1)
        t1_vals = scored["tier1_score"].dropna().to_numpy(dtype="float64")
        k_t1 = max(1, int(round(self.config.tier1_daily_budget * n_days)))
        if len(t1_vals) > k_t1:
            tau_t1 = float(np.partition(t1_vals, len(t1_vals) - k_t1)[len(t1_vals) - k_t1])
        else:
            tau_t1 = float(np.nanpercentile(t1_vals, 99.5)) if len(t1_vals) else 4.0

        # 2. Soglia Collective (budget dedicato per anomalie persistenti multi-ora)
        coll_vals = scored["collective_score"].dropna().to_numpy(dtype="float64")
        coll_pos = coll_vals[coll_vals > 0.0]
        k_coll = max(1, int(round(self.config.collective_daily_budget * n_days)))
        if len(coll_pos) > k_coll:
            tau_coll = float(np.partition(coll_pos, len(coll_pos) - k_coll)[len(coll_pos) - k_coll])
        else:
            tau_coll = float(np.nanpercentile(coll_vals, 99.5)) if len(coll_vals) else 3.5

        # 3. Soglia Tier 2 (digest analitico)
        t2_vals = scored["anomaly_score"].dropna().to_numpy(dtype="float64")
        k_t2 = max(1, int(round(self.config.tier2_daily_budget * n_days)))
        if len(t2_vals) > k_t2:
            tau_t2 = float(np.partition(t2_vals, len(t2_vals) - k_t2)[len(t2_vals) - k_t2])
        else:
            tau_t2 = float(np.nanpercentile(t2_vals, 98.0)) if len(t2_vals) else 2.5

        self.config.tau_tier1 = round(tau_t1, 4)
        self.config.tau_tier1_escalation = round(tau_t1 * self.config.escalation_ratio, 4)
        self.config.tau_collective = round(tau_coll, 4)
        self.config.tau_tier2 = round(tau_t2, 4)
        self._is_calibrated = True

        return {
            "tau_tier1": self.config.tau_tier1,
            "tau_tier1_escalation": self.config.tau_tier1_escalation,
            "tau_collective": self.config.tau_collective,
            "tau_tier2": self.config.tau_tier2,
        }

    def calibrate_thresholds(self, val_df: pd.DataFrame) -> dict[str, float]:
        """Calibra le soglie operative usando Validation (mai Test)."""
        if not self._is_fitted:
            raise RuntimeError("Chiama fit(train_df) prima di calibrate_thresholds(val_df).")
        seas_sc = self.seasonal_detector.score(val_df)
        lgb_sc = self.forecast_detector.score(val_df)
        return self.calibrate_thresholds_from_base_scores(val_df, seas_sc, lgb_sc)

    def to_config_dict(self) -> dict[str, Any]:
        """Serializza la configurazione congelata per riproducibilità."""
        return asdict(self.config)


def extract_sensor_health_incidents(df: pd.DataFrame) -> pd.DataFrame:
    """Aggrega episodi contigui di guasto, dato mancante, flatline silente o degrado sensore.

    Canale completamente separato dagli alert di traffico (Problem Framing §4).
    """
    issue_mask = df["is_sensor_health_issue"].astype(bool) | (df["quality_status"] == "degraded")
    sub = df.loc[issue_mask].copy()
    if sub.empty:
        return pd.DataFrame(
            columns=[
                "id_uni",
                "nome_via",
                "stratum",
                "selection_role",
                "issue_category",
                "start_timestamp",
                "end_timestamp",
                "duration_hours",
                "mean_accuracy_pct",
            ]
        )

    sub["issue_category"] = np.where(
        sub["is_silent_flatline_zero"].astype(bool),
        "silent_flatline_zero",
        sub["quality_status"].astype(str),
    )
    sub = sub.sort_values(["id_uni", "issue_category", "timestamp"], kind="mergesort")

    # Identifica blocchi contigui (gap <= 1h sulla stessa spira e stessa categoria)
    dt_h = (
        sub.groupby(["id_uni", "issue_category"], sort=False)["timestamp"].diff().dt.total_seconds()
    )
    new_block = dt_h.isna() | (dt_h > 3600.0)
    sub["_block_id"] = new_block.cumsum()

    incidents = (
        sub.groupby("_block_id", sort=True)
        .agg(
            id_uni=("id_uni", "first"),
            nome_via=("nome_via", "first"),
            stratum=("stratum", "first"),
            selection_role=("selection_role", "first"),
            issue_category=("issue_category", "first"),
            start_timestamp=("timestamp", "min"),
            end_timestamp=("timestamp", "max"),
            duration_hours=("timestamp", "size"),
            mean_accuracy_pct=("accuracy_pct", "mean"),
        )
        .reset_index(drop=True)
        .sort_values(["duration_hours", "start_timestamp"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return incidents


def extract_tier2_event_digest(df: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Raggruppa ore Tier 2 contigue per spira in un digest leggibile per gli analisti mobilità."""
    merged = df[
        [
            "id_uni",
            "nome_via",
            "stratum",
            "sub_zone",
            "timestamp",
            "date",
            "hour",
            "day_regime",
            "quality_status",
            "flow_clean",
            "precipitation",
        ]
    ].join(scored)

    sub = merged[merged["is_tier2_alert"].astype(bool)].copy()
    if sub.empty:
        return pd.DataFrame(
            columns=[
                "id_uni",
                "nome_via",
                "stratum",
                "start_timestamp",
                "end_timestamp",
                "duration_hours",
                "max_tier2_score",
                "max_point_score",
                "max_collective_score",
                "has_tier1_alert",
                "has_collective_alert",
                "has_multi_station_event",
                "has_degraded_hours",
                "mean_observed_flow",
                "mean_expected_flow",
                "primary_direction",
            ]
        )

    sub = sub.sort_values(["id_uni", "timestamp"], kind="mergesort")
    dt_h = sub.groupby("id_uni", sort=False)["timestamp"].diff().dt.total_seconds()
    # Unisce alert separati da al massimo 1 ora (<= 2h tra timestamp consecutivi)
    sub["_event_block"] = (dt_h.isna() | (dt_h > 7200.0)).cumsum()
    sub["_is_degraded"] = sub["quality_status"] == "degraded"

    digest = (
        sub.groupby("_event_block", sort=True)
        .agg(
            id_uni=("id_uni", "first"),
            nome_via=("nome_via", "first"),
            stratum=("stratum", "first"),
            start_timestamp=("timestamp", "min"),
            end_timestamp=("timestamp", "max"),
            duration_hours=("timestamp", "size"),
            max_tier2_score=("anomaly_score", "max"),
            max_point_score=("point_score", "max"),
            max_collective_score=("collective_score", "max"),
            has_tier1_alert=("is_tier1_alert", "any"),
            has_collective_alert=("is_collective_alert", "any"),
            has_multi_station_event=("is_multi_station_event", "any"),
            has_degraded_hours=("_is_degraded", "any"),
            mean_observed_flow=("flow_clean", "mean"),
            mean_expected_flow=("expected_flow", "mean"),
            primary_direction=(
                "anomaly_direction",
                lambda s: s.value_counts().index[0] if len(s) else "neutral",
            ),
        )
        .reset_index(drop=True)
        .sort_values(["has_tier1_alert", "max_tier2_score"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return digest
