"""
===============================================================================
Volatility Features
===============================================================================

This module constructs volatility-based features for machine learning models.

Design Goals
------------
1. Fully vectorized implementation
2. Production quality
3. No data leakage
4. Compatible with FeaturePipeline
5. Cross-stock comparable features
6. Normalized volatility measures

Iterations
----------
1. Infrastructure
2. ATR Features
3. Historical Volatility
4. Volatility Regime
5. Volatility Intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta as ta

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_positive_integer,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-12

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class VolatilityConfig:
    """Configuration of the volatility feature engine."""

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "VOLA"

    atr_length: int = 14
    realized_window: int = 20
    short_window: int = 5
    medium_window: int = 20
    long_window: int = 60

    annualize: bool = False
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        validate_common_config(self)

        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")
        if not isinstance(self.annualize, bool):
            raise TypeError("annualize must be boolean.")

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        for name in (
            "atr_length",
            "realized_window",
            "short_window",
            "medium_window",
            "long_window",
            "periods_per_year",
        ):
            object.__setattr__(
                self,
                name,
                validate_positive_integer(name, getattr(self, name)),
            )

        if self.realized_window < 2:
            raise ValueError("realized_window must be at least 2.")
        if self.short_window < 2:
            raise ValueError("short_window must be at least 2.")
        if not self.short_window < self.medium_window <= self.long_window:
            raise ValueError(
                "Volatility windows must satisfy "
                "short_window < medium_window <= long_window."
            )

        try:
            float_dtype = np.dtype(self.float_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError("float_dtype must identify a NumPy dtype.") from cause
        if float_dtype.name not in {"float32", "float64"}:
            raise ValueError("float_dtype must be either 'float32' or 'float64'.")
        object.__setattr__(self, "float_dtype", float_dtype.name)

        try:
            int_dtype = np.dtype(self.int_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError("int_dtype must identify a NumPy dtype.") from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        object.__setattr__(self, "int_dtype", int_dtype.name)

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class VolatilityCache:
    """
    Frequently used cached series.
    """

    log_hl: pd.Series
    log_co: pd.Series
    log_ho: pd.Series
    log_lo: pd.Series

    intraday_range: pd.Series
    relative_range: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class VolatilityFeatures(BaseFeatureGenerator):
    """
    Production-quality volatility feature generator.
    """

    def __init__(
        self,
        config: VolatilityConfig | None = None,
    ) -> None:

        self._config = resolve_feature_config(config, VolatilityConfig)

        feature_metadata = FeatureMetadata(
            name="VolatilityFeatures",
            category="volatility",
            description="Volatility and volatility-regime feature generator.",
            feature_prefix=self._config.feature_prefix,
        )

        super().__init__(
            metadata=feature_metadata,
            configuration=self._config,
        )

    ###########################################################################
    # Public API
    ###########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """Generate all volatility features."""

        if not self._config.enabled:
            return df

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        external_cache = get_shared_feature_cache(data, context)

        internal_cache = self._build_cache(data, external_cache)

        ###################################################################
        # Feature generation
        ###################################################################

        data = self._core_volatility_estimators(data, external_cache, internal_cache)

        data = self._volatility_regime_features(data, external_cache, internal_cache)

        data = self._volatility_dynamics(data, external_cache)

        data = self._volatility_intelligence(data)

        return self.finalize_frame(data, source_columns)

    #####################################################
    # Cache Builder
    ###########################################################################

    @staticmethod
    def _build_cache(
        df: pd.DataFrame,
        external_cache: SharedFeatureCache
    ) -> VolatilityCache:
        """
        Build reusable intermediate volatility series.
        """
        
        open_ = external_cache.open
        high = external_cache.high
        low = external_cache.low
        close = external_cache.close

        # ---------------------------------------------------------------------
        # OHLC logarithmic components
        #
        # These will be reused by Parkinson, Garman-Klass,
        # Rogers-Satchell and related estimators in Iteration 2.
        # ---------------------------------------------------------------------

        log_hl = pd.Series(np.log(
            high / low
        ))

        log_co = pd.Series(np.log(
            close / open_
        ))

        log_ho = pd.Series(np.log(
            high / open_
        ))

        log_lo = pd.Series(np.log(
            low / open_
        ))

        # ---------------------------------------------------------------------
        # True range
        # ---------------------------------------------------------------------

        intraday_range = high - low

        relative_range = (
            intraday_range
            / (close.abs() + EPS)
        )


        return VolatilityCache(
            log_hl=log_hl,
            log_co=log_co,
            log_ho=log_ho,
            log_lo=log_lo,
            intraday_range=intraday_range,
            relative_range=relative_range,
        )

    ###########################################################################
    # Utilities
    ###########################################################################


    # =========================================================================
    # Mathematical utilities
    # =========================================================================

    @staticmethod
    def _annualization_factor(
        config: VolatilityConfig,
    ) -> float:
        """
        Return the appropriate volatility scaling factor.
        """

        if not config.annualize:
            return 1.0

        return float(
            np.sqrt(
                config.periods_per_year
            )
        )

    # =============================================================================
    # Iteration 2
    # Core Volatility Estimators
    # =============================================================================

    def _core_volatility_estimators(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: VolatilityCache,
    ) -> pd.DataFrame:
        """
        Generate the core volatility estimators.

        Generated features
        ------------------
        VOLA_ATR14
            Raw Average True Range.

        VOLA_ATRRatio14
            ATR normalized by closing price.

        VOLA_TrueRangeRatio
            Current True Range normalized by closing price.

        VOLA_RealizedVol20
            Rolling close-to-close log-return volatility.

        VOLA_Parkinson20
            Parkinson high-low volatility estimator.

        VOLA_GarmanKlass20
            Garman-Klass OHLC volatility estimator.

        VOLA_RogersSatchell20
            Rogers-Satchell OHLC volatility estimator.

        Notes
        -----
        All calculations are causal. Only current and historical
        observations are used.

        Raw ATR is retained because subsequent volatility feature groups
        will reuse it through ``get_feature()``.
        """

        atr_length = self._config.atr_length
        window = self._config.realized_window

        annualization = self._annualization_factor(self._config)

        # -------------------------------------------------------------------------
        # 1. Average True Range
        # -------------------------------------------------------------------------

        atr = ta.atr(
            high=external_cache.high,
            low=external_cache.low,
            close=external_cache.close,
            length=atr_length,
        )

        if atr is None:
            raise RuntimeError("pandas-ta returned None while computing ATR.")

        self._add_feature(
            df,
            "ATR",
            atr,
            postfix=str(atr_length),
            valid_range=(0.0, None),
        )

        # -------------------------------------------------------------------------
        # 2. ATR / Close
        #
        # Scale-independent ATR measure.
        # -------------------------------------------------------------------------

        atr_ratio = atr / (external_cache.close.abs() + EPS)

        self._add_feature(
            df,
            "ATRRatio",
            atr_ratio,
            postfix=str(atr_length),
            valid_range=(0.0, None),
        )

        # -------------------------------------------------------------------------
        # 3. Current True Range / Close
        #
        # Unlike ATRRatio this represents only the current bar's volatility.
        # -------------------------------------------------------------------------

        true_range_ratio = external_cache.true_range / (external_cache.close.abs() + EPS)

        self._add_feature(
            df,
            "TrueRangeRatio",
            true_range_ratio,
            valid_range=(0.0, None),
        )

        # -------------------------------------------------------------------------
        # 4. Close-to-Close Realized Volatility
        #
        # Standard deviation of trailing log returns.
        # -------------------------------------------------------------------------

        realized_vol = (
            external_cache.log_returns.rolling(
                window=window,
                min_periods=window,
            ).std(ddof=1)
            * annualization
        )

        self._add_feature(
            df,
            "RealizedVol",
            realized_vol,
            postfix=str(window),
            valid_range=(0.0, None),
        )

        # -------------------------------------------------------------------------
        # 5. Parkinson Volatility
        #
        # Uses only High and Low.
        #
        # Variance estimator:
        #
        # mean(log(H/L)^2) / (4 * log(2))
        # -------------------------------------------------------------------------

        parkinson_variance = internal_cache.log_hl.pow(2).rolling(
            window=window,
            min_periods=window,
        ).mean() / (4.0 * np.log(2.0))

        parkinson_variance = parkinson_variance.clip(lower=0.0)

        parkinson_vol = np.sqrt(parkinson_variance) * annualization

        self._add_feature(
            df,
            "Parkinson",
            parkinson_vol,
            postfix=str(window),
            valid_range=(0.0, None),
        )

        # -------------------------------------------------------------------------
        # 6. Garman-Klass Volatility
        #
        # Uses Open, High, Low and Close.
        #
        # Per-bar variance:
        #
        # 0.5 * log(H/L)^2
        # - (2*log(2)-1) * log(C/O)^2
        # -------------------------------------------------------------------------

        gk_bar_variance = 0.5 * internal_cache.log_hl.pow(2) - (
            2.0 * np.log(2.0) - 1.0
        ) * internal_cache.log_co.pow(2)

        gk_variance = (
            gk_bar_variance.rolling(
                window=window,
                min_periods=window,
            )
            .mean()
            .clip(lower=0.0)
        )

        garman_klass_vol = np.sqrt(gk_variance) * annualization

        self._add_feature(
            df,
            "GarmanKlass",
            garman_klass_vol,
            postfix=str(window),
            valid_range=(0.0, None),
        )

        # -------------------------------------------------------------------------
        # 7. Rogers-Satchell Volatility
        #
        # Particularly useful when there is non-zero price drift.
        #
        # Using cached logarithmic components:
        #
        # log(H/C) = log(H/O) - log(C/O)
        # log(L/C) = log(L/O) - log(C/O)
        #
        # RS variance =
        # log(H/O)*log(H/C) + log(L/O)*log(L/C)
        # -------------------------------------------------------------------------

        log_hc = internal_cache.log_ho - internal_cache.log_co

        log_lc = internal_cache.log_lo - internal_cache.log_co

        rs_bar_variance = internal_cache.log_ho * log_hc + internal_cache.log_lo * log_lc

        rs_variance = (
            rs_bar_variance.rolling(
                window=window,
                min_periods=window,
            )
            .mean()
            .clip(lower=0.0)
        )

        rogers_satchell_vol = np.sqrt(rs_variance) * annualization

        self._add_feature(
            df,
            "RogersSatchell",
            rogers_satchell_vol,
            postfix=str(window),
            valid_range=(0.0, None),
        )

        return df

    # =============================================================================
    # Iteration 3
    # Relative Volatility and Regime Features
    # =============================================================================

    def _volatility_regime_features(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: VolatilityCache,
    ) -> pd.DataFrame:
        """
        Generate relative-volatility and volatility-regime features.

        Generated features
        ------------------
        VOLA_RelativeATR14_20
            ATR14 divided by its trailing medium-window average.

        VOLA_VolatilityZScore20_20
            Rolling z-score of realized volatility.

        VOLA_VolatilityPercentile20_60
            Percentile rank of current realized volatility within
            its trailing long-window history.

        VOLA_VolatilityExpansion5_20
            Signed short-versus-medium volatility expansion score.

        VOLA_VolatilityCompression5_20
            Degree of volatility contraction relative to recent history.

        VOLA_EstimatorConsensus20_20
            Average normalized level across realized, Parkinson,
            Garman-Klass, and Rogers-Satchell volatility.

        VOLA_EstimatorDispersion20_20
            Cross-estimator disagreement at each timestamp.

        Notes
        -----
        All calculations are causal and use only current/past observations.
        """

        atr_length = self._config.atr_length
        realized_window = self._config.realized_window

        short_window = self._config.short_window
        medium_window = self._config.medium_window
        long_window = self._config.long_window
        relative_atr_postfix = f"{atr_length}_{medium_window}"
        realized_regime_postfix = f"{realized_window}_{medium_window}"
        percentile_postfix = f"{realized_window}_{long_window}"
        expansion_postfix = f"{short_window}_{medium_window}"

        # -------------------------------------------------------------------------
        # Retrieve Iteration 2 outputs through BaseFeatureGenerator
        # -------------------------------------------------------------------------

        atr = self._get_feature(
            df,
            "ATR",
            postfix=str(atr_length),
        )

        realized = self._get_feature(
            df,
            "RealizedVol",
            postfix=str(realized_window),
        )

        parkinson = self._get_feature(
            df,
            "Parkinson",
            postfix=str(realized_window),
        )

        garman_klass = self._get_feature(
            df,
            "GarmanKlass",
            postfix=str(realized_window),
        )

        rogers_satchell = self._get_feature(
            df,
            "RogersSatchell",
            postfix=str(realized_window),
        )

        # =========================================================================
        # 1. Relative ATR
        # =========================================================================

        atr_mean = atr.rolling(
            window=medium_window,
            min_periods=medium_window,
        ).mean()

        relative_atr = atr / (atr_mean + EPS)

        self._add_feature(
            df,
            "RelativeATR",
            relative_atr,
            postfix=relative_atr_postfix,
            valid_range=(0.0, None),
        )

        # =========================================================================
        # 2. Realized-volatility z-score
        # =========================================================================

        vol_zscore = utils.rolling_zscore(
            realized,
            window=medium_window,
        )

        self._add_feature(
            df,
            "VolatilityZScore",
            vol_zscore,
            postfix=realized_regime_postfix,
        )

        # =========================================================================
        # 3. Volatility percentile
        # =========================================================================

        vol_percentile = utils.rolling_percentile(
            realized,
            window=long_window,
        )

        self._add_feature(
            df,
            "VolatilityPercentile",
            vol_percentile,
            postfix=percentile_postfix,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # 4. Volatility expansion
        #
        # Compare short-term realized volatility with medium-term realized
        # volatility. tanh produces a stable bounded score in [-1, +1].
        # =========================================================================

        short_vol = external_cache.log_returns.rolling(
            window=short_window,
            min_periods=short_window,
        ).std(ddof=1)

        medium_vol = external_cache.log_returns.rolling(
            window=medium_window,
            min_periods=medium_window,
        ).std(ddof=1)

        raw_expansion = (short_vol - medium_vol) / (medium_vol + EPS)

        expansion = pd.Series(
            np.tanh(raw_expansion),
            index=df.index,
        )

        self._add_feature(
            df,
            "VolatilityExpansion",
            expansion,
            postfix=expansion_postfix,
            valid_range=(-1.0, 1.0),
        )

        # =========================================================================
        # 5. Volatility compression
        #
        # Maps contraction into [0,1]:
        #
        # 0 -> no contraction / volatility at or above medium regime
        # 1 -> very strong contraction
        # =========================================================================

        compression_raw = 1.0 - short_vol / (medium_vol + EPS)

        compression = compression_raw.clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "VolatilityCompression",
            compression,
            postfix=expansion_postfix,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # 6. Estimator consensus
        #
        # Each estimator is normalized relative to its own trailing median.
        # This avoids comparing raw estimator magnitudes directly.
        # =========================================================================

        estimator_frame = pd.DataFrame(
            {
                "realized": realized,
                "parkinson": parkinson,
                "garman_klass": garman_klass,
                "rogers_satchell": rogers_satchell,
            },
            index=df.index,
        )

        normalized_estimators = pd.DataFrame(
            index=df.index,
        )

        for column in estimator_frame.columns:
            series = estimator_frame[column]

            rolling_median = series.rolling(
                window=medium_window,
                min_periods=medium_window,
            ).median()

            relative = series / (rolling_median + EPS)

            # Smoothly normalize around 1.
            normalized_estimators[column] = np.tanh(relative - 1.0)

        estimator_consensus = normalized_estimators.mean(axis=1)

        self._add_feature(
            df,
            "EstimatorConsensus",
            estimator_consensus,
            postfix=realized_regime_postfix,
            valid_range=(-1.0, 1.0),
        )

        # =========================================================================
        # 7. Estimator dispersion
        #
        # High values indicate substantial disagreement among volatility
        # estimators, which can itself describe a distinct market state.
        # =========================================================================

        estimator_dispersion = normalized_estimators.std(
            axis=1,
            ddof=0,
        )

        self._add_feature(
            df,
            "EstimatorDispersion",
            estimator_dispersion,
            postfix=realized_regime_postfix,
            valid_range=(0.0, None),
        )

        return df

    # =============================================================================
    # Iteration 4
    # Volatility Dynamics
    # =============================================================================

    def _volatility_dynamics(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate volatility-dynamics features.

        Generated features
        ------------------
        VOLA_RealizedVolSlope20_5_20
            Normalized linear-regression slope of realized volatility.

        VOLA_RealizedVolAcceleration20_5_20
            Change in normalized realized-volatility slope.

        VOLA_VolatilityOfVolatility20_20
            Rolling variability of realized volatility itself.

        VOLA_VolatilityPersistence20_20
            Fraction of recent bars where realized volatility moved
            in the same direction as on the current bar.

        VOLA_DownsideVolatility20
            Realized volatility using only negative log returns.

        VOLA_UpsideVolatility20
            Realized volatility using only positive log returns.

        VOLA_DownsideUpsideRatio20
            Relative dominance of downside versus upside volatility.

        Notes
        -----
        All calculations are causal.

        Scale-sensitive dynamics are normalized before being exposed
        as model features.
        """

        realized_window = self._config.realized_window
        short_window = self._config.short_window
        medium_window = self._config.medium_window
        slope_postfix = f"{realized_window}_{short_window}_{medium_window}"
        realized_regime_postfix = f"{realized_window}_{medium_window}"

        annualization = self._annualization_factor(self._config)

        # =========================================================================
        # Retrieve Iteration 2 feature
        # =========================================================================

        realized_vol = self._get_feature(
            df,
            "RealizedVol",
            postfix=str(realized_window),
        )

        # =========================================================================
        # 1. Realized volatility slope
        #
        # Raw slope depends on the level of volatility.
        # Normalize by trailing volatility mean to improve cross-stock
        # comparability.
        # =========================================================================

        raw_slope = utils.rolling_slope(
            realized_vol,
            window=short_window,
        )

        rolling_vol_mean = realized_vol.rolling(
            window=medium_window,
            min_periods=medium_window,
        ).mean()

        normalized_slope = raw_slope / (rolling_vol_mean.abs() + EPS)

        # Bound extreme observations without removing directional information.
        normalized_slope = pd.Series(
            np.tanh(normalized_slope),
            index=df.index,
        )

        self._add_feature(
            df,
            "RealizedVolSlope",
            normalized_slope,
            postfix=slope_postfix,
            valid_range=(-1.0, 1.0),
        )

        # =========================================================================
        # Retrieve through BaseFeatureGenerator
        # =========================================================================

        vol_slope = self._get_feature(
            df,
            "RealizedVolSlope",
            postfix=slope_postfix,
        )

        # =========================================================================
        # 2. Volatility acceleration
        #
        # Positive:
        #     volatility trend is becoming more expansionary.
        #
        # Negative:
        #     volatility expansion is slowing/reversing.
        # =========================================================================

        acceleration = vol_slope.diff()

        acceleration = pd.Series(
            np.tanh(acceleration),
            index=df.index,
        )

        self._add_feature(
            df,
            "RealizedVolAcceleration",
            acceleration,
            postfix=slope_postfix,
            valid_range=(-1.0, 1.0),
        )

        # =========================================================================
        # 3. Volatility of Volatility
        #
        # Measures instability of the volatility process itself.
        #
        # Normalize by mean realized volatility so stocks with different
        # absolute volatility levels remain comparable.
        # =========================================================================

        vol_of_vol_raw = realized_vol.rolling(
            window=medium_window,
            min_periods=medium_window,
        ).std(ddof=1)

        vol_of_vol = vol_of_vol_raw / (rolling_vol_mean.abs() + EPS)

        self._add_feature(
            df,
            "VolatilityOfVolatility",
            vol_of_vol,
            postfix=realized_regime_postfix,
            valid_range=(0.0, None),
        )

        # =========================================================================
        # 4. Volatility Persistence
        #
        # Determine whether volatility changes are consistently occurring in
        # the same direction.
        #
        # Current direction:
        #     +1 = volatility increasing
        #     -1 = volatility decreasing
        #
        # Persistence = fraction of recent changes matching current direction.
        # =========================================================================

        vol_change = realized_vol.diff()

        vol_direction = pd.Series(np.sign(vol_change))

        current_direction = vol_direction

        same_direction = pd.Series(
            np.nan,
            index=df.index,
            dtype=np.float64,
        )

        increasing = current_direction > 0
        decreasing = current_direction < 0

        valid_direction = vol_direction.notna()
        increasing_observations = (vol_direction > 0).astype(np.float64).where(
            valid_direction
        )
        decreasing_observations = (vol_direction < 0).astype(np.float64).where(
            valid_direction
        )

        increasing_persistence = (
            increasing_observations
            .rolling(
                window=medium_window,
                min_periods=medium_window,
            )
            .mean()
        )

        decreasing_persistence = (
            decreasing_observations
            .rolling(
                window=medium_window,
                min_periods=medium_window,
            )
            .mean()
        )

        same_direction.loc[increasing] = increasing_persistence.loc[increasing]

        same_direction.loc[decreasing] = decreasing_persistence.loc[decreasing]

        # If volatility is exactly unchanged, persistence is intentionally
        # neutral rather than bullish/bearish.
        persistence_ready = increasing_persistence.notna()
        unchanged = (current_direction == 0) & persistence_ready

        same_direction.loc[unchanged] = 0.0

        self._add_feature(
            df,
            "VolatilityPersistence",
            same_direction,
            postfix=realized_regime_postfix,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # 5. Downside Volatility
        #
        # Use squared negative log returns.
        #
        # Zeros are preserved when the return is positive, because this measures
        # downside semivariance over the complete trailing window.
        # =========================================================================

        negative_returns = external_cache.log_returns.clip(upper=0.0)

        downside_variance = (
            negative_returns.pow(2)
            .rolling(
                window=realized_window,
                min_periods=realized_window,
            )
            .mean()
        )

        downside_volatility = np.sqrt(downside_variance.clip(lower=0.0)) * annualization

        self._add_feature(
            df,
            "DownsideVolatility",
            downside_volatility,
            postfix=str(realized_window),
            valid_range=(0.0, None),
        )

        # =========================================================================
        # 6. Upside Volatility
        # =========================================================================

        positive_returns = external_cache.log_returns.clip(lower=0.0)

        upside_variance = (
            positive_returns.pow(2)
            .rolling(
                window=realized_window,
                min_periods=realized_window,
            )
            .mean()
        )

        upside_volatility = np.sqrt(upside_variance.clip(lower=0.0)) * annualization

        self._add_feature(
            df,
            "UpsideVolatility",
            upside_volatility,
            postfix=str(realized_window),
            valid_range=(0.0, None),
        )

        # =========================================================================
        # Retrieve generated semivolatility features
        # =========================================================================

        downside_vol = self._get_feature(
            df,
            "DownsideVolatility",
            postfix=str(realized_window),
        )

        upside_vol = self._get_feature(
            df,
            "UpsideVolatility",
            postfix=str(realized_window),
        )

        # =========================================================================
        # 7. Downside / Upside Volatility Ratio
        #
        # > 1:
        #     downside movements dominate.
        #
        # < 1:
        #     upside movements dominate.
        #
        # A logarithmic ratio is preferable to a raw ratio because it is symmetric:
        #
        #     downside = 2 × upside  -> +log(2)
        #     upside   = 2 × downside -> -log(2)
        #
        # tanh bounds it to [-1,1].
        # =========================================================================

        downside_upside_log_ratio = np.log((downside_vol + EPS) / (upside_vol + EPS))

        downside_upside_score = pd.Series(
            np.tanh(downside_upside_log_ratio),
            index=df.index,
        )

        self._add_feature(
            df,
            "DownsideUpsideRatio",
            downside_upside_score,
            postfix=str(realized_window),
            valid_range=(-1.0, 1.0),
        )

        return df

    # =============================================================================
    # Iteration 5
    # Volatility Intelligence
    # =============================================================================

    def _volatility_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate high-level volatility intelligence features.

        Generated features
        ------------------
        VOLA_VolatilityStrength
            Normalized estimate of the current absolute/relative
            volatility environment.

        VOLA_RegimeConfidence
            Confidence that the current expansion/contraction regime
            is persistent rather than temporary noise.

        VOLA_EstimatorAgreement
            Degree of agreement among independent volatility estimators.

        VOLA_RiskPressure
            Downside-oriented volatility pressure.

        VOLA_BreakoutReadiness
            Measures whether volatility contraction is creating a
            potential breakout setup.

        VOLA_VolatilityCompositeScore
            Final high-level summary of the current volatility state.

        Notes
        -----
        All calculations are causal.

        No full-sample min/max normalization is used.
        """

        atr_length = self._config.atr_length
        realized_window = self._config.realized_window
        medium_window = self._config.medium_window
        long_window = self._config.long_window
        relative_atr_postfix = f"{atr_length}_{medium_window}"
        realized_regime_postfix = f"{realized_window}_{medium_window}"
        percentile_postfix = f"{realized_window}_{long_window}"
        expansion_postfix = f"{self._config.short_window}_{medium_window}"

        # =========================================================================
        # Retrieve previously generated features
        # =========================================================================

        atr_ratio = self._get_feature(
            df,
            "ATRRatio",
            postfix=str(atr_length),
        )

        relative_atr = self._get_feature(
            df,
            "RelativeATR",
            postfix=relative_atr_postfix,
        )

        vol_percentile = self._get_feature(
            df,
            "VolatilityPercentile",
            postfix=percentile_postfix,
        )

        expansion = self._get_feature(
            df,
            "VolatilityExpansion",
            postfix=expansion_postfix,
        )

        compression = self._get_feature(
            df,
            "VolatilityCompression",
            postfix=expansion_postfix,
        )

        estimator_consensus = self._get_feature(
            df,
            "EstimatorConsensus",
            postfix=realized_regime_postfix,
        )

        estimator_dispersion = self._get_feature(
            df,
            "EstimatorDispersion",
            postfix=realized_regime_postfix,
        )

        vol_of_vol = self._get_feature(
            df,
            "VolatilityOfVolatility",
            postfix=realized_regime_postfix,
        )

        persistence = self._get_feature(
            df,
            "VolatilityPersistence",
            postfix=realized_regime_postfix,
        )

        downside_upside = self._get_feature(
            df,
            "DownsideUpsideRatio",
            postfix=str(realized_window),
        )

        # =========================================================================
        # 1. Volatility Strength
        #
        # Combines:
        #   - absolute relative movement (ATR / Close)
        #   - volatility compared with its own recent history
        #   - rolling volatility percentile
        #
        # Output:
        #   [0, 1]
        # =========================================================================

        atr_level_score = pd.Series(
            np.tanh(
                10.0 * atr_ratio
            ),
            index=df.index,
        )

        relative_atr_score = (
            0.5
            +
            0.5
            * pd.Series(
                np.tanh(
                    relative_atr - 1.0
                ),
                index=df.index,
            )
        )

        volatility_strength = (
            0.30 * atr_level_score
            +
            0.35 * relative_atr_score
            +
            0.35 * vol_percentile
        )

        volatility_strength = (
            volatility_strength
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "VolatilityStrength",
            volatility_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # 2. Regime Confidence
        #
        # Strong expansion/contraction is more reliable when:
        #
        #   - magnitude is large
        #   - persistence is high
        #   - volatility-of-volatility is relatively low
        #
        # Output:
        #   [0, 1]
        # =========================================================================

        regime_magnitude = expansion.abs()

        vol_of_vol_penalty = (
            1.0
            /
            (
                1.0
                +
                vol_of_vol.clip(lower=0.0)
            )
        )

        regime_confidence = (
            regime_magnitude
            *
            persistence
            *
            vol_of_vol_penalty
        )

        self._add_feature(
            df,
            "RegimeConfidence",
            regime_confidence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # 3. Estimator Agreement
        #
        # EstimatorConsensus indicates common direction.
        #
        # EstimatorDispersion indicates disagreement.
        #
        # Agreement should therefore be high when:
        #
        #   abs(consensus) is high
        #   dispersion is low
        #
        # Output:
        #   [0,1]
        # =========================================================================

        dispersion_penalty = (
            1.0
            /
            (
                1.0
                +
                estimator_dispersion.clip(lower=0.0)
            )
        )

        estimator_agreement = (
            estimator_consensus.abs()
            *
            dispersion_penalty
        )

        estimator_agreement = (
            estimator_agreement
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "EstimatorAgreement",
            estimator_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # 4. Risk Pressure
        #
        # DownsideUpsideRatio:
        #
        #   -1 -> upside volatility dominates
        #    0 -> symmetric
        #   +1 -> downside volatility dominates
        #
        # Convert to [0,1] and combine with volatility strength.
        #
        # High RiskPressure therefore means:
        #
        #   strong volatility
        #   AND
        #   downside volatility dominates
        # =========================================================================

        downside_pressure = (
            downside_upside
            +
            1.0
        ) / 2.0

        volatility_strength_feature = self._get_feature(
            df,
            "VolatilityStrength",
        )

        risk_pressure = (
            volatility_strength_feature
            *
            downside_pressure
        )

        self._add_feature(
            df,
            "RiskPressure",
            risk_pressure,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # 5. Breakout Readiness
        #
        # A useful breakout setup often contains:
        #
        #   high volatility compression
        #   low volatility-of-volatility
        #   relatively stable regime
        #
        # We intentionally do NOT include price direction here.
        # Price/trend modules should provide directional information.
        #
        # Output:
        #   [0,1]
        # =========================================================================

        stability = (
            1.0
            /
            (
                1.0
                +
                vol_of_vol.clip(lower=0.0)
            )
        )

        # Low absolute expansion means volatility has not already exploded.
        pre_expansion_state = (
            1.0
            -
            expansion.abs()
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        breakout_readiness = (
            0.50 * compression
            +
            0.30 * stability
            +
            0.20 * pre_expansion_state
        )

        breakout_readiness = (
            breakout_readiness
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "BreakoutReadiness",
            breakout_readiness,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =========================================================================
        # Retrieve intelligence features
        # =========================================================================

        intelligence = self._get_features(
            df,
            names=[
                "VolatilityStrength",
                "RegimeConfidence",
                "EstimatorAgreement",
                "RiskPressure",
                "BreakoutReadiness",
            ],
        )

        volatility_strength_feature = intelligence.iloc[:, 0]
        regime_confidence_feature = intelligence.iloc[:, 1]
        estimator_agreement_feature = intelligence.iloc[:, 2]
        risk_pressure_feature = intelligence.iloc[:, 3]
        breakout_readiness_feature = intelligence.iloc[:, 4]

        # =========================================================================
        # 6. Volatility Composite Score
        #
        # Interpretation:
        #
        # High values represent an informative volatility state rather than
        # simply "high volatility".
        #
        # Components:
        #
        # 25% volatility strength
        # 20% regime confidence
        # 15% estimator agreement
        # 25% breakout readiness
        # 15% absence of downside risk pressure
        #
        # This formulation makes the score suitable for ENTRY analysis.
        # =========================================================================

        favorable_risk = (
            1.0
            -
            risk_pressure_feature
        )

        composite_score = (
            0.25 * volatility_strength_feature
            +
            0.20 * regime_confidence_feature
            +
            0.15 * estimator_agreement_feature
            +
            0.25 * breakout_readiness_feature
            +
            0.15 * favorable_risk
        )

        composite_score = (
            composite_score
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "VolatilityCompositeScore",
            composite_score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df
