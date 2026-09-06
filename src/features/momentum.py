"""Causal, configuration-driven momentum features for the feature pipeline.

The generator uses :class:`SharedFeatureCache` for validated OHLC primitives,
computes classical indicators through ``pandas_ta``, and builds dynamics,
divergence, regime, and composite intelligence through the protected batched
feature APIs supplied by :class:`BaseFeatureGenerator`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import pandas_ta as ta

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)
from .configuration import (
    SUPPORTED_FLOAT_DTYPES,
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class MomentumConfig:
    """
    Configuration of the Momentum feature engine.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"

    strict_range_validation: bool = False
    feature_prefix: str = "MOM"

    ##############################################################################
    # Indicator Parameters
    ##############################################################################

    rsi_lengths: tuple[int, ...] = (5, 7)
    roc_lengths: tuple[int, ...] = (3, 5)

    momentum_lengths: tuple[int, ...] = (5, 10)

    stochastic_k: int = 14
    stochastic_d: int = 3
    stochastic_smooth_k: int = 3


    ##############################################################################
    # Dynamics Configuration
    ##############################################################################

    dynamic_windows: tuple[int, ...] = (10, 20)
    ema_windows: tuple[int, ...] = (5, 10)
    slope_window: int = 5

    ##############################################################################
    # Oscillator intelligence
    ##############################################################################

    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0

    rsi_extreme_high: float = 80.0
    rsi_extreme_low: float = 20.0

    stochastic_overbought: float = 80.0
    stochastic_oversold: float = 20.0

    oscillator_baseline: float = 50.0

    # ------------------------------------------------------------------
    # Iteration 5: Divergence
    # ------------------------------------------------------------------

    divergence_window: int = 5
    divergence_normalization_window: int = 20

    # ------------------------------------------------------------------
    # Iteration 6: Momentum regime
    # ------------------------------------------------------------------

    regime_window: int = 10

    # ------------------------------------------------------------------
    # Iteration 7: Momentum intelligence
    # ------------------------------------------------------------------

    intelligence_window: int = 10

    def __post_init__(self) -> None:
        validate_common_config(self)

        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")

        try:
            float_dtype = np.dtype(self.float_dtype)
        except TypeError as cause:
            raise TypeError(
                "float_dtype must identify a NumPy floating dtype."
            ) from cause
        if float_dtype.name not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype.name)

        try:
            int_dtype = np.dtype(self.int_dtype)
        except TypeError as cause:
            raise TypeError(
                "int_dtype must identify a NumPy integer dtype."
            ) from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        object.__setattr__(self, "int_dtype", int_dtype.name)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        for name in ("rsi_lengths", "roc_lengths", "momentum_lengths"):
            object.__setattr__(
                self,
                name,
                validate_windows(name, getattr(self, name), minimum_count=2),
            )
        for name in ("dynamic_windows", "ema_windows"):
            object.__setattr__(
                self,
                name,
                validate_windows(name, getattr(self, name)),
            )

        integer_minimums = {
            "stochastic_k": 1,
            "stochastic_d": 1,
            "stochastic_smooth_k": 1,
            "slope_window": 2,
            "divergence_window": 2,
            "divergence_normalization_window": 2,
            "regime_window": 2,
            "intelligence_window": 1,
        }
        for name, minimum in integer_minimums.items():
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}.")

        threshold_names = (
            "rsi_extreme_low",
            "rsi_oversold",
            "oscillator_baseline",
            "rsi_overbought",
            "rsi_extreme_high",
            "stochastic_oversold",
            "stochastic_overbought",
        )
        for name in threshold_names:
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be numeric.")
            normalized = float(value)
            if not np.isfinite(normalized) or not 0.0 <= normalized <= 100.0:
                raise ValueError(f"{name} must be finite and between 0 and 100.")
            object.__setattr__(self, name, normalized)

        if not (
            self.rsi_extreme_low
            < self.rsi_oversold
            < self.oscillator_baseline
            < self.rsi_overbought
            < self.rsi_extreme_high
        ):
            raise ValueError(
                "RSI thresholds must satisfy extreme_low < oversold < baseline "
                "< overbought < extreme_high."
            )
        if not (
            self.stochastic_oversold
            < self.oscillator_baseline
            < self.stochastic_overbought
        ):
            raise ValueError(
                "Stochastic thresholds must satisfy oversold < baseline < "
                "overbought."
            )

##############################################################################
# Feature Generator
##############################################################################

class MomentumFeatures(BaseFeatureGenerator):
    """
    Production-quality momentum feature generator.

    All output columns are generated through
    BaseFeatureGenerator._add_feature().

    Consequently all momentum features automatically receive:

        - the configured momentum prefix
        - standardized dtype conversion
        - infinity -> NaN conversion
        - duplicate protection
        - range validation
        - generated-feature tracking

    Generated features should be retrieved through:

        self._get_feature(...)
        self._get_features(...)

    rather than directly referring to prefixed DataFrame column names.
    """

    def __init__(
            self, 
            config: MomentumConfig | None = None
    ) -> None:
        
        self._config = resolve_feature_config(config, MomentumConfig)
        
        feature_metadata = FeatureMetadata(
                name="MomentumFeatures",
                version="3.0.0",
                category="momentum",
                description="Momentum feature generator.",
                feature_prefix=self._config.feature_prefix,
            )
        
        super().__init__(
            feature_metadata,
            configuration=self._config,
        )

    ##########################################################################

    def _endpoint_periods(
        self,
        periods: tuple[int, ...],
        family: str,
    ) -> tuple[int, int]:
        """Return configured shortest/longest horizons for pairwise features."""
        if len(periods) < 2:
            raise ValueError(f"{family} requires at least two configured periods.")
        return periods[0], periods[-1]

    def _stochastic_postfix(self, component: str) -> str:
        """Return the complete configured suffix for a stochastic component."""
        if component == "K":
            return (
                f"{self._config.stochastic_k}"
                f"_Smooth{self._config.stochastic_smooth_k}"
            )
        if component == "D":
            return (
                f"{self._config.stochastic_k}"
                f"_Smooth{self._config.stochastic_smooth_k}"
                f"_D{self._config.stochastic_d}"
            )
        raise ValueError("component must be 'K' or 'D'.")

    @staticmethod
    def _masked_state(
        condition: pd.Series,
        available: pd.Series,
    ) -> pd.Series:
        """Return floating state values while preserving unavailable rows."""
        return pd.Series(
            np.where(
                available,
                condition.astype(np.float64),
                np.nan,
            ),
            index=condition.index,
        )

    ##########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:
        """
        Generate all Momentum features.
        """

        if not self._config.enabled:
            return df

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        cache = get_shared_feature_cache(data, context)

        ###################################################################
        # Feature generation stages
        ###################################################################

        data = self._classical_indicators(data, cache)

        data = self._indicator_dynamics(data)

        data = self._oscillator_intelligence(data)

        data = self._momentum_divergence(data, cache)

        data = self._momentum_regime(data)

        data = self._momentum_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ##########################################################################
    # Utilities
    ##########################################################################

    @staticmethod
    def _find_pandas_ta_column(
        dataframe: pd.DataFrame,
        prefix: str,
    ) -> str:
        """
        Locate a pandas-ta output column by semantic prefix.

        This avoids depending on the exact parameter-dependent suffix generated
        by pandas-ta.

        Examples
        --------
        STOCHk_14_3_3
        STOCHd_14_3_3
        """

        matches = [
            column
            for column in dataframe.columns
            if str(column).lower().startswith(prefix.lower())
        ]

        if not matches:
            raise RuntimeError(
                f"Could not locate pandas-ta column beginning with "
                f"'{prefix}'. Available columns: "
                f"{list(dataframe.columns)}"
            )

        if len(matches) > 1:
            raise RuntimeError(
                f"Multiple pandas-ta columns matched '{prefix}': {matches}"
            )

        return matches[0]

    @staticmethod
    def _aligned_indicator(
        values: pd.Series | None,
        index: pd.Index,
    ) -> pd.Series:
        """Return an aligned indicator, preserving insufficient history as NaN."""
        if values is None:
            return pd.Series(np.nan, index=index, dtype=np.float64)
        if not isinstance(values, pd.Series):
            raise TypeError(
                "pandas_ta indicator output must be a Series or None."
            )
        return values.reindex(index).astype(np.float64, copy=False)

    ###############################################################################
    # Iteration 2
    # Classical Momentum Indicators
    ###############################################################################

    def _classical_indicators(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate the base classical momentum indicators using pandas-ta.

        Generated logical feature names
        -------------------------------
        RSI + each configured ``rsi_lengths`` postfix

        ROC + each configured ``roc_lengths`` postfix

        MOMReturn + each configured ``momentum_lengths`` postfix

        STOCH_K + configured K/smoothing postfix
        STOCH_D + configured K/smoothing/D postfix

        Because BaseFeatureGenerator supplies the feature prefix,
        the physical DataFrame columns become:

            Momentum_RSI{period}
            Momentum_ROC{period}
            Momentum_MOMReturn{period}
            Momentum_STOCH_K14_Smooth3
            Momentum_STOCH_D14_Smooth3_D3

        Notes
        -----
        Standard indicator computation is delegated to pandas-ta.
        All insertion into the DataFrame is delegated to `_add_feature()`.
        """

        config = self._config

        ###########################################################################
        # Return
        ###########################################################################

        self._add_feature(
            df=df,
            name="Return",
            values=cache.close_returns,
        )

        ###########################################################################
        # RSI
        ###########################################################################

        for length in config.rsi_lengths:
            values = ta.rsi(
                close=cache.close,
                length=length,
            )
            values = self._aligned_indicator(values, df.index)

            self._add_feature(
                df=df,
                name="RSI",
                postfix=str(length),
                values=values,
                valid_range=(0.0, 100.0)
            )

        ###########################################################################
        # Rate of Change
        ###########################################################################

        for length in config.roc_lengths:
            values = ta.roc(
                close=cache.close,
                length=length,
            )
            values = self._aligned_indicator(values, df.index)

            self._add_feature(
                df=df,
                name="ROC",
                postfix=str(length),
                values=values,
            )

        ###########################################################################
        # Momentum
        ###########################################################################

        for length in config.momentum_lengths:
            raw_momentum = ta.mom(
                close=cache.close,
                length=length,
            )
            raw_momentum = self._aligned_indicator(raw_momentum, df.index)
            values = utils.safe_ratio(
                numerator=raw_momentum,
                denominator=cache.close.shift(length),
            )

            self._add_feature(
                df=df,
                name="MOMReturn",
                postfix=str(length),
                values=values,
            )

        ###########################################################################
        # Stochastic Oscillator
        ###########################################################################

        stochastic = ta.stoch(
            high=cache.high,
            low=cache.low,
            close=cache.close,
            k=config.stochastic_k,
            d=config.stochastic_d,
            smooth_k=config.stochastic_smooth_k,
        )

        if stochastic is None or stochastic.empty:
            stoch_k = self._aligned_indicator(None, df.index)
            stoch_d = self._aligned_indicator(None, df.index)
        else:
            stoch_k_column = self._find_pandas_ta_column(
                dataframe=stochastic,
                prefix="STOCHk",
            )

            stoch_d_column = self._find_pandas_ta_column(
                dataframe=stochastic,
                prefix="STOCHd",
            )

            stoch_k = self._aligned_indicator(
                stochastic[stoch_k_column],
                df.index,
            )
            stoch_d = self._aligned_indicator(
                stochastic[stoch_d_column],
                df.index,
            )

        self._add_feature(
            df=df,
            name="STOCH_K",
            postfix=self._stochastic_postfix("K"),
            values=stoch_k,
            valid_range=(0.0, 100.0),
        )


        self._add_feature(
            df=df,
            name="STOCH_D",
            postfix=self._stochastic_postfix("D"),
            values=stoch_d,
            valid_range=(0.0, 100.0)
        )

        return df

    ###############################################################################
    # Iteration 3
    # Indicator Dynamics
    ###############################################################################

    def _indicator_dynamics(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate dynamic features for every base momentum indicator.

        The base indicators are generated by ``_classical_indicators`` and
        retrieved from the active feature batch through ``_get_feature``.

        Dynamic feature families
        ------------------------
        1. One-bar change
        2. Acceleration
        3. Relative change
        4. EMA smoothing
        5. Distance from EMA
        6. Rolling mean
        7. Rolling standard deviation
        8. Rolling min/max range
        9. Z-score
        10. Percentile
        11. Position inside trailing range
        12. Distance from rolling mean
        13. Linear-regression slope
        14. Linear-regression R²

        Notes
        -----
        All features are trailing and therefore contain no future information.
        """

        for length in self._config.rsi_lengths:
            rsi = self._get_feature(
                df=df,
                name="RSI",
                postfix=str(length),
            )

            self._add_single_indicator_dynamics(
                df=df,
                indicator=rsi,
                name="RSI",
                postfix=str(length),
            )
            
        for length in self._config.roc_lengths:
            roc = self._get_feature(
                df=df,
                name="ROC",
                postfix=str(length),
            )

            self._add_single_indicator_dynamics(
                df=df,
                indicator=roc,
                name="ROC",
                postfix=str(length),
            )
            
        for length in self._config.momentum_lengths:
            mom = self._get_feature(
                df=df,
                name="MOMReturn",
                postfix=str(length),
            )

            self._add_single_indicator_dynamics(
                df=df,
                indicator=mom,
                name="MOMReturn",
                postfix=str(length),
            )

        stoch_k = self._get_feature(
            df=df,
            name="STOCH_K",
            postfix=self._stochastic_postfix("K"),
        )

        self._add_single_indicator_dynamics(
            df=df,
            indicator=stoch_k,
            name="STOCH_K",
            postfix=self._stochastic_postfix("K"),
        )

        stoch_d = self._get_feature(
            df=df,
            name="STOCH_D",
            postfix=self._stochastic_postfix("D"),
        )

        self._add_single_indicator_dynamics(
            df=df,
            indicator=stoch_d,
            name="STOCH_D",
            postfix=self._stochastic_postfix("D"),
        )
            

        return df

    ###############################################################################
    # Dynamics for One Indicator
    ###############################################################################

    def _add_single_indicator_dynamics(
        self,
        df: pd.DataFrame,
        indicator: pd.Series,
        name: str,
        postfix: str | None = None,
    ) -> None:
        """
        Generate the standard dynamic feature family for one momentum indicator.

        Parameters
        ----------
        df:
            Target dataframe.

        indicator:
            Base momentum indicator retrieved using ``_get_feature()``.

        name:
            Logical base feature name, e.g. ``RSI`` or ``ROC``.

        postfix:
            Base indicator postfix, e.g. ``5``, ``7`` or ``14``.
        """

        config = self._config

        base_postfix = "" if postfix is None else str(postfix)

        ###########################################################################
        # 1. One-Bar Change
        ###########################################################################

        change = indicator.diff()

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_Change1",
            values=change,
        )

        ###########################################################################
        # 2. Acceleration
        ###########################################################################

        acceleration = change.diff()

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_Acceleration",
            values=acceleration,
        )

        ###########################################################################
        # 3. Relative Change
        ###########################################################################

        relative_change = change / (indicator.shift(1).abs() + EPS)

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_RelativeChange",
            values=relative_change,
        )

        ###########################################################################
        # 4. Direction
        ###########################################################################

        direction = pd.Series(np.sign(change), index=df.index).where(change.notna())

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_Direction",
            values=direction,
            dtype=self._config.float_dtype,
            valid_range=(-1, 1),
        )

        ###########################################################################
        # 5. EMA-Based Dynamics
        ###########################################################################

        for span in config.ema_windows:
            ema = indicator.ewm(
                span=span,
                adjust=False,
                min_periods=span,
            ).mean()

            # --------------------------------------------------------------
            # EMA
            # --------------------------------------------------------------

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_EMA{span}",
                values=ema,
            )

            # --------------------------------------------------------------
            # Distance from EMA
            # --------------------------------------------------------------

            distance = indicator - ema

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceEMA{span}",
                values=distance,
            )

            # --------------------------------------------------------------
            # Normalized distance from EMA
            # --------------------------------------------------------------

            normalized_distance = distance / (ema.abs() + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceEMA{span}_Norm",
                values=normalized_distance,
            )

            # --------------------------------------------------------------
            # EMA slope
            # --------------------------------------------------------------

            ema_slope = ema.diff()

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_EMA{span}_Slope",
                values=ema_slope,
            )

        ###########################################################################
        # 6. Linear Trend
        ###########################################################################

        slope_window = config.slope_window

        trend_slope = utils.rolling_slope(
            indicator,
            slope_window,
        )

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_TrendSlope{slope_window}",
            values=trend_slope,
        )

        ###########################################################################
        # 7. Linear Trend Quality - R²
        ###########################################################################

        trend_r2 = utils.rolling_r2(
            indicator,
            slope_window,
        )

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_TrendR2_{slope_window}",
            values=trend_r2,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 8. Signed Trend Quality
        #
        # Strong positive trend:
        #     positive slope + high R²
        #
        # Strong negative trend:
        #     negative slope + high R²
        ###########################################################################

        signed_trend_quality = np.sign(trend_slope) * trend_r2

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_TrendQuality{slope_window}",
            values=signed_trend_quality,
            valid_range=(-1, 1),
        )

        ###########################################################################
        # 9. Rolling Distribution Features
        ###########################################################################

        for window in config.dynamic_windows:
            rolling = indicator.rolling(
                window=window,
                min_periods=window,
            )

            rolling_mean = rolling.mean()
            rolling_std = rolling.std()

            rolling_min = rolling.min()
            rolling_max = rolling.max()

            rolling_range = rolling_max - rolling_min

            #######################################################################
            # Rolling Mean
            #######################################################################

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Mean{window}",
                values=rolling_mean,
            )

            #######################################################################
            # Rolling Standard Deviation
            #######################################################################

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Std{window}",
                values=rolling_std,
            )

            #######################################################################
            # Rolling Range
            #######################################################################

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Range{window}",
                values=rolling_range,
            )

            #######################################################################
            # Rolling Z-Score
            #######################################################################

            zscore = (indicator - rolling_mean) / (rolling_std + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_ZScore{window}",
                values=zscore,
            )

            #######################################################################
            # Percentile
            #######################################################################

            percentile = utils.rolling_percentile(
                indicator,
                window,
            )

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Percentile{window}",
                values=percentile,
                valid_range=(0, 1),
            )

            #######################################################################
            # Position inside rolling range
            #######################################################################

            position = (indicator - rolling_min) / (rolling_range + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Position{window}",
                values=position,
                valid_range=(0, 1),
            )

            #######################################################################
            # Distance from rolling mean
            #######################################################################

            distance_mean = indicator - rolling_mean

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceMean{window}",
                values=distance_mean,
            )

            #######################################################################
            # Normalized distance from rolling mean
            #######################################################################

            distance_mean_norm = distance_mean / (rolling_mean.abs() + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceMean{window}_Norm",
                values=distance_mean_norm,
            )

            #######################################################################
            # Relative variability
            #######################################################################

            variability = rolling_std / (rolling_mean.abs() + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Variability{window}",
                values=variability,
            )

    ###############################################################################
    # Iteration 4
    # Oscillator Intelligence
    ###############################################################################

    def _oscillator_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate high-level oscillator state and event features.

        Uses:
            The shortest and longest configured RSI horizons, plus the
            configured stochastic K and D oscillators.

        All required base indicators are retrieved through BaseFeatureGenerator.
        """

        config = self._config

        ###########################################################################
        # Retrieve Base Indicators
        ###########################################################################

        short_rsi_length, long_rsi_length = self._endpoint_periods(
            config.rsi_lengths,
            "RSI intelligence",
        )

        rsi_short = self._get_feature(
            df=df,
            name="RSI",
            postfix=str(short_rsi_length),
        )

        rsi_long = self._get_feature(
            df=df,
            name="RSI",
            postfix=str(long_rsi_length),
        )

        stoch_k = self._get_feature(
            df=df,
            name="STOCH_K",
            postfix=self._stochastic_postfix("K"),
        )

        stoch_d = self._get_feature(
            df=df,
            name="STOCH_D",
            postfix=self._stochastic_postfix("D"),
        )

        ###########################################################################
        # RSI
        ###########################################################################

        for length in config.rsi_lengths:

            rsi = self._get_feature(
                df=df,
                name="RSI",
                postfix=str(length),
            )
            
            self._add_feature(
                df=df,
                name=f"RSI{length}_Overbought",
                values=self._masked_state(
                    rsi >= config.rsi_overbought,
                    rsi.notna(),
                ),
                dtype=config.float_dtype,
                valid_range=(0, 1),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_Oversold",
                values=self._masked_state(
                    rsi <= config.rsi_oversold,
                    rsi.notna(),
                ),
                dtype=config.float_dtype,
                valid_range=(0, 1),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_BullZone",
                values=self._masked_state(
                    rsi > config.oscillator_baseline,
                    rsi.notna(),
                ),
                dtype=config.float_dtype,
                valid_range=(0, 1),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_Extreme",
                values=self._masked_state(
                    (rsi >= config.rsi_extreme_high)
                    | (rsi <= config.rsi_extreme_low),
                    rsi.notna(),
                ),
                dtype=config.float_dtype,
                valid_range=(0, 1),
            )

            ###########################################################################
            # RSI Cross Events
            ###########################################################################

            previous_rsi = rsi.shift(1)
            rsi_cross_up_50 = self._masked_state(
                (rsi > config.oscillator_baseline)
                & (previous_rsi <= config.oscillator_baseline),
                rsi.notna() & previous_rsi.notna(),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_CrossUp50",
                values=rsi_cross_up_50,
                dtype=config.float_dtype,
                valid_range=(0, 1),
            )

            rsi_cross_down_50 = self._masked_state(
                (rsi < config.oscillator_baseline)
                & (previous_rsi >= config.oscillator_baseline),
                rsi.notna() & previous_rsi.notna(),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_CrossDown50",
                values=rsi_cross_down_50,
                dtype=config.float_dtype,
                valid_range=(0, 1),
            )

        ###########################################################################
        # RSI Relative Structure
        ###########################################################################

        rsi_spread = rsi_short - rsi_long

        self._add_feature(
            df=df,
            name=f"RSI{short_rsi_length}_{long_rsi_length}_Spread",
            values=rsi_spread,
        )

        self._add_feature(
            df=df,
            name=f"RSI{short_rsi_length}_Above_RSI{long_rsi_length}",
            values=self._masked_state(
                rsi_short > rsi_long,
                rsi_short.notna() & rsi_long.notna(),
            ),
            dtype=config.float_dtype,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Stochastic State
        ###########################################################################

        self._add_feature(
            df=df,
            name="STOCH_Overbought",
            values=self._masked_state(
                stoch_k >= config.stochastic_overbought,
                stoch_k.notna(),
            ),
            dtype=config.float_dtype,
            valid_range=(0, 1),
        )

        self._add_feature(
            df=df,
            name="STOCH_Oversold",
            values=self._masked_state(
                stoch_k <= config.stochastic_oversold,
                stoch_k.notna(),
            ),
            dtype=config.float_dtype,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Stochastic Crossovers
        ###########################################################################

        previous_stoch_k = stoch_k.shift(1)
        previous_stoch_d = stoch_d.shift(1)
        stochastic_pair_available = stoch_k.notna() & stoch_d.notna()
        stochastic_cross_available = (
            stochastic_pair_available
            & previous_stoch_k.notna()
            & previous_stoch_d.notna()
        )
        bull_cross = self._masked_state(
            (stoch_k > stoch_d) & (previous_stoch_k <= previous_stoch_d),
            stochastic_cross_available,
        )

        self._add_feature(
            df=df,
            name="STOCH_BullCross",
            values=bull_cross,
            dtype=config.float_dtype,
            valid_range=(0, 1),
        )

        bear_cross = self._masked_state(
            (stoch_k < stoch_d) & (previous_stoch_k >= previous_stoch_d),
            stochastic_cross_available,
        )

        self._add_feature(
            df=df,
            name="STOCH_BearCross",
            values=bear_cross,
            dtype=config.float_dtype,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Stochastic Relationship
        ###########################################################################

        self._add_feature(
            df=df,
            name="STOCH_KAboveD",
            values=self._masked_state(
                stoch_k > stoch_d,
                stochastic_pair_available,
            ),
            dtype=config.float_dtype,
            valid_range=(0, 1),
        )

        stoch_spread = stoch_k - stoch_d

        self._add_feature(
            df=df,
            name="STOCH_Spread",
            values=stoch_spread,
        )

        ###########################################################################
        # Oscillator Agreement
        ###########################################################################

        bullish_votes = (
            (rsi_short > config.oscillator_baseline).astype(np.float32)
            + (rsi_long > config.oscillator_baseline).astype(np.float32)
            + (stoch_k > config.oscillator_baseline).astype(np.float32)
            + (stoch_k > stoch_d).astype(np.float32)
        )

        oscillator_inputs_available = (
            rsi_short.notna()
            & rsi_long.notna()
            & stoch_k.notna()
            & stoch_d.notna()
        )
        oscillator_bullish_agreement = (bullish_votes / 4.0).where(
            oscillator_inputs_available
        )

        self._add_feature(
            df=df,
            name="OscillatorBullishAgreement",
            values=oscillator_bullish_agreement,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Oscillator Extreme Agreement
        ###########################################################################

        extreme_votes = (
            (
                (rsi_short >= config.rsi_overbought)
                | (rsi_short <= config.rsi_oversold)
            ).astype(
                np.float32
            )
            + (
                (rsi_long >= config.rsi_overbought)
                | (rsi_long <= config.rsi_oversold)
            ).astype(
                np.float32
            )
            + (
                (stoch_k >= config.stochastic_overbought)
                | (stoch_k <= config.stochastic_oversold)
            ).astype(np.float32)
        )

        oscillator_extreme_agreement = (extreme_votes / 3.0).where(
            rsi_short.notna() & rsi_long.notna() & stoch_k.notna()
        )

        self._add_feature(
            df=df,
            name="OscillatorExtremeAgreement",
            values=oscillator_extreme_agreement,
            normalized=True,
            valid_range=(0, 1),
        )

        return df

    ###############################################################################
    # Iteration 5
    # Momentum Divergence
    ###############################################################################

    def _momentum_divergence(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate quantitative price-momentum divergence features.

        The divergence engine compares the recent normalized trend of price with
        the recent normalized trend of momentum oscillators.

        Positive divergence
        -------------------
        Oscillator trend is stronger than the price trend.

        Negative divergence
        -------------------
        Oscillator trend is weaker than the price trend.

        Features
        --------
        RSI{period}PriceDivergence for every configured RSI horizon
        ROC{period}PriceDivergence for every configured ROC horizon
        MOMReturn{period}PriceDivergence for every configured momentum horizon
        STOCHKPriceDivergence
        STOCHDPriceDivergence

        BullishDivergenceStrength
        BearishDivergenceStrength

        BullishDivergenceAgreement
        BearishDivergenceAgreement

        DivergenceConsensus
        DivergenceMagnitude
        DivergencePersistence
        """

        config = self._config

        divergence_window = config.divergence_window

        normalization_window = config.divergence_normalization_window

        ###########################################################################
        # Retrieve base indicators
        ###########################################################################

        indicator_map: dict[str, pd.Series] = {}
        for indicator_name, periods in (
            ("RSI", config.rsi_lengths),
            ("ROC", config.roc_lengths),
            ("MOMReturn", config.momentum_lengths),
        ):
            for period in periods:
                indicator_map[f"{indicator_name}{period}"] = self._get_feature(
                    df=df,
                    name=indicator_name,
                    postfix=str(period),
                ).astype("float64")

        stochastic_k_postfix = self._stochastic_postfix("K")
        stochastic_d_postfix = self._stochastic_postfix("D")
        indicator_map[f"STOCHK{stochastic_k_postfix}"] = self._get_feature(
            df=df,
            name="STOCH_K",
            postfix=stochastic_k_postfix,
        ).astype("float64")
        indicator_map[f"STOCHD{stochastic_d_postfix}"] = self._get_feature(
            df=df,
            name="STOCH_D",
            postfix=stochastic_d_postfix,
        ).astype("float64")

        close = cache.close

        ###########################################################################
        # Price Trend
        #
        # Log prices are used because their slope is approximately scale
        # independent across stocks with very different nominal prices.
        ###########################################################################

        log_close = pd.Series(np.log(close))

        price_slope = utils.rolling_slope(
            log_close,
            divergence_window,
        )

        price_slope_normalized = utils.normalize_trend_series(
            price_slope,
            normalization_window,
        )

        ###########################################################################
        # Oscillator Divergence Helper
        ###########################################################################

        divergence_series: dict[str, pd.Series] = {}

        for indicator_name, indicator in indicator_map.items():
            oscillator_slope = utils.rolling_slope(
                indicator,
                divergence_window,
            )

            oscillator_slope_normalized = utils.normalize_trend_series(
                oscillator_slope,
                normalization_window,
            )

            divergence = oscillator_slope_normalized - price_slope_normalized

            # Compress extreme values while retaining direction.
            divergence = np.tanh(divergence)

            divergence = pd.Series(
                divergence,
                index=df.index,
            )

            divergence_series[indicator_name] = divergence

            self._add_feature(
                df=df,
                name=f"{indicator_name}PriceDivergence",
                values=divergence,
                valid_range=(-1.0, 1.0),
            )

        ###########################################################################
        # Divergence Matrix
        ###########################################################################

        divergence_frame = pd.DataFrame(
            divergence_series,
            index=df.index,
        )
        complete_divergence = divergence_frame.notna().all(axis=1)

        ###########################################################################
        # Bullish Divergence Strength
        #
        # Positive oscillator-price divergences indicate strengthening momentum
        # relative to price.
        ###########################################################################

        bullish_strength = divergence_frame.clip(lower=0.0).mean(
            axis=1,
            skipna=False,
        )

        self._add_feature(
            df=df,
            name="BullishDivergenceStrength",
            values=bullish_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bearish Divergence Strength
        #
        # Magnitude of negative oscillator-price divergence.
        ###########################################################################

        bearish_strength = -divergence_frame.clip(upper=0.0).mean(
            axis=1,
            skipna=False,
        )

        self._add_feature(
            df=df,
            name="BearishDivergenceStrength",
            values=bearish_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bullish Divergence Agreement
        #
        # Fraction of momentum indicators showing positive divergence.
        ###########################################################################

        bullish_agreement = divergence_frame.gt(0.0).mean(axis=1).where(
            complete_divergence
        )

        self._add_feature(
            df=df,
            name="BullishDivergenceAgreement",
            values=bullish_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bearish Divergence Agreement
        ###########################################################################

        bearish_agreement = divergence_frame.lt(0.0).mean(axis=1).where(
            complete_divergence
        )

        self._add_feature(
            df=df,
            name="BearishDivergenceAgreement",
            values=bearish_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Divergence Consensus
        #
        # Range:
        #     -1 -> unanimously bearish divergence
        #      0 -> mixed / no divergence
        #     +1 -> unanimously bullish divergence
        ###########################################################################

        divergence_consensus = bullish_agreement - bearish_agreement

        self._add_feature(
            df=df,
            name="DivergenceConsensus",
            values=divergence_consensus,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # Divergence Magnitude
        #
        # Measures how different momentum behavior is from price behavior,
        # regardless of direction.
        ###########################################################################

        divergence_magnitude = divergence_frame.abs().mean(
            axis=1,
            skipna=False,
        )

        self._add_feature(
            df=df,
            name="DivergenceMagnitude",
            values=divergence_magnitude,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Signed Divergence Score
        #
        # Combines direction, agreement, and strength.
        ###########################################################################

        signed_divergence_score = (
            bullish_strength * bullish_agreement - bearish_strength * bearish_agreement
        )

        signed_divergence_score = signed_divergence_score.clip(
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="DivergenceScore",
            values=signed_divergence_score,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # Divergence Persistence
        #
        # Measures whether the signed divergence has remained directionally
        # consistent during the recent divergence window.
        ###########################################################################

        divergence_direction = pd.Series(np.sign(signed_divergence_score))

        previous_divergence_direction = divergence_direction.shift(1)
        same_direction = (
            divergence_direction == previous_divergence_direction
        ).astype("float64")
        same_direction = same_direction.where(
            divergence_direction.notna() & previous_divergence_direction.notna()
        )

        # Zero-divergence observations should not count as persistence.
        same_direction = same_direction.where(
            divergence_direction != 0,
            0.0,
        )

        divergence_persistence = same_direction.rolling(
            window=divergence_window,
            min_periods=divergence_window,
        ).mean()

        self._add_feature(
            df=df,
            name="DivergencePersistence",
            values=divergence_persistence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bullish Divergence Setup
        #
        # Stronger when:
        #   price trend is weak / negative
        #   while momentum divergence is positive.
        ###########################################################################

        price_down_pressure = (-price_slope_normalized).clip(
            lower=0.0,
        )

        price_down_pressure = np.tanh(price_down_pressure)

        bullish_setup = bullish_strength * bullish_agreement * price_down_pressure

        bullish_setup = pd.Series(
            bullish_setup,
            index=df.index,
        ).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BullishDivergenceSetup",
            values=bullish_setup,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bearish Divergence Setup
        #
        # Stronger when:
        #   price trend remains positive
        #   while momentum begins weakening.
        ###########################################################################

        price_up_pressure = price_slope_normalized.clip(
            lower=0.0,
        )

        price_up_pressure = np.tanh(price_up_pressure)

        bearish_setup = bearish_strength * bearish_agreement * price_up_pressure

        bearish_setup = pd.Series(
            bearish_setup,
            index=df.index,
        ).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BearishDivergenceSetup",
            values=bearish_setup,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 6
    # Momentum Regime
    ###############################################################################

    def _momentum_regime(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct high-level momentum regime features.

        Regime dimensions
        -----------------
        MomentumDirection
            Signed market momentum in [-1, 1].

        MomentumStrength
            Absolute momentum strength in [0, 1].

        MomentumAgreement
            Degree of agreement between indicators in [0, 1].

        MomentumPersistence
            Degree to which bullish/bearish momentum has persisted.

        MomentumStability
            Smoothness of the momentum state in [0, 1].

        MomentumAcceleration
            Whether the aggregate momentum regime is strengthening or weakening.

        MomentumExpansion
            Whether momentum dispersion is currently expanding.

        MomentumCompression
            Whether momentum dispersion is contracting.

        BullishMomentumRegime
            Continuous confidence of a bullish momentum regime.

        BearishMomentumRegime
            Continuous confidence of a bearish momentum regime.

        NeutralMomentumRegime
            Continuous confidence of a neutral / conflicting regime.

        MomentumRegimeScore
            Final signed regime score in [-1, 1].
        """

        config = self._config

        regime_window = config.regime_window

        ###########################################################################
        # Retrieve base momentum indicators
        ###########################################################################

        stoch_k = self._get_feature(
            df=df,
            name="STOCH_K",
            postfix=self._stochastic_postfix("K"),
        ).astype("float64")

        stoch_d = self._get_feature(
            df=df,
            name="STOCH_D",
            postfix=self._stochastic_postfix("D"),
        ).astype("float64")

        ###########################################################################
        # Retrieve divergence information from Iteration 5
        ###########################################################################

        divergence_score = self._get_feature(
            df=df,
            name="DivergenceScore",
        ).astype("float64")

        bullish_divergence = self._get_feature(
            df=df,
            name="BullishDivergenceStrength",
        ).astype("float64")

        bearish_divergence = self._get_feature(
            df=df,
            name="BearishDivergenceStrength",
        ).astype("float64")

        ###########################################################################
        # 1. Normalize each indicator into approximately [-1, 1]
        ###########################################################################

        normalized_indicators: dict[str, pd.Series] = {}
        for period in config.rsi_lengths:
            rsi = self._get_feature(
                df=df,
                name="RSI",
                postfix=str(period),
            ).astype("float64")
            normalized_indicators[f"RSI{period}"] = utils.center_oscillator(
                rsi,
                midpoint=config.oscillator_baseline,
                half_range=50.0,
            )

        stoch_k_norm = utils.center_oscillator(
            stoch_k,
            midpoint=50.0,
            half_range=50.0,
        )

        stoch_d_norm = utils.center_oscillator(
            stoch_d,
            midpoint=50.0,
            half_range=50.0,
        )

        # ROC is already percentage-like, but potentially unbounded. Preserve
        # the former default short/long scales while supporting any configured
        # number of horizons through deterministic interpolation.
        roc_scales = np.linspace(5.0, 7.5, num=len(config.roc_lengths))
        for period, scale in zip(config.roc_lengths, roc_scales):
            roc = self._get_feature(
                df=df,
                name="ROC",
                postfix=str(period),
            ).astype("float64")
            normalized_indicators[f"ROC{period}"] = utils.signed_tanh(
                roc,
                scale=float(scale),
            )

        # MOM is nominal-price dependent, so normalize each configured horizon
        # by its own recent magnitude before cross-horizon aggregation.
        for period in config.momentum_lengths:
            momentum = self._get_feature(
                df=df,
                name="MOMReturn",
                postfix=str(period),
            ).astype("float64")
            momentum_scale = momentum.abs().rolling(
                regime_window,
                min_periods=regime_window,
            ).mean()
            normalized_indicators[f"MOMReturn{period}"] = pd.Series(
                np.tanh(momentum / (momentum_scale + EPS)),
                index=df.index,
            )

        ###########################################################################
        # Build normalized momentum matrix
        ###########################################################################

        normalized_indicators["STOCHK"] = stoch_k_norm
        normalized_indicators["STOCHD"] = stoch_d_norm
        normalized = pd.DataFrame(normalized_indicators, index=df.index)
        complete_momentum_state = normalized.notna().all(axis=1)

        ###########################################################################
        # 2. Momentum Direction
        #
        # -1 = strongly bearish
        #  0 = mixed / neutral
        # +1 = strongly bullish
        ###########################################################################

        momentum_direction = normalized.mean(
            axis=1,
            skipna=False,
        ).clip(-1.0, 1.0)

        self._add_feature(
            df=df,
            name="MomentumDirection",
            values=momentum_direction,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 3. Momentum Strength
        #
        # Absolute magnitude of normalized momentum.
        ###########################################################################

        momentum_strength = normalized.abs().mean(
            axis=1,
            skipna=False,
        ).clip(0.0, 1.0)

        self._add_feature(
            df=df,
            name="MomentumStrength",
            values=momentum_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 4. Momentum Agreement
        #
        # High when most indicators agree on bullish/bearish direction.
        ###########################################################################

        directions = pd.DataFrame(np.sign(normalized))

        bullish_fraction = directions.gt(0).mean(axis=1).where(
            complete_momentum_state
        )

        bearish_fraction = directions.lt(0).mean(axis=1).where(
            complete_momentum_state
        )

        momentum_agreement = np.maximum(
            bullish_fraction,
            bearish_fraction,
        )

        self._add_feature(
            df=df,
            name="MomentumAgreement",
            values=momentum_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 5. Momentum Conflict
        #
        # Near 1 when bullish and bearish votes are balanced.
        ###########################################################################

        momentum_conflict = (1.0 - np.abs(bullish_fraction - bearish_fraction)).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumConflict",
            values=momentum_conflict,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 6. Momentum Persistence
        #
        # Measures how consistently the aggregate momentum direction has remained
        # unchanged over the recent regime window.
        ###########################################################################

        aggregate_direction = pd.Series(np.sign(momentum_direction))

        previous_aggregate_direction = aggregate_direction.shift(1)
        same_direction = (
            aggregate_direction == previous_aggregate_direction
        ).astype("float64")
        same_direction = same_direction.where(
            aggregate_direction.notna() & previous_aggregate_direction.notna()
        )

        same_direction = same_direction.where(
            aggregate_direction != 0,
            0.0,
        )

        momentum_persistence = same_direction.rolling(
            window=regime_window,
            min_periods=regime_window,
        ).mean()

        self._add_feature(
            df=df,
            name="MomentumPersistence",
            values=momentum_persistence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 7. Momentum Stability
        #
        # Smooth directional momentum receives high stability.
        ###########################################################################

        direction_volatility = momentum_direction.rolling(
            window=regime_window,
            min_periods=regime_window,
        ).std()

        momentum_stability = (1.0 / (1.0 + direction_volatility)).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumStability",
            values=momentum_stability,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 8. Momentum Acceleration
        #
        # Positive = aggregate momentum strengthening.
        # Negative = aggregate momentum deteriorating.
        ###########################################################################

        momentum_acceleration = momentum_direction.diff()

        momentum_acceleration = np.tanh(momentum_acceleration)

        momentum_acceleration = pd.Series(
            momentum_acceleration,
            index=df.index,
        )

        self._add_feature(
            df=df,
            name="MomentumAcceleration",
            values=momentum_acceleration,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 9. Momentum Dispersion
        #
        # Cross-indicator disagreement in magnitude.
        ###########################################################################

        momentum_dispersion = normalized.std(
            axis=1,
            skipna=False,
        )

        # Maximum theoretical dispersion is limited for variables in [-1,1].
        momentum_dispersion = (momentum_dispersion / 1.0).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumDispersion",
            values=momentum_dispersion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 10. Momentum Expansion
        ###########################################################################

        dispersion_mean = momentum_dispersion.rolling(
            window=regime_window,
            min_periods=regime_window,
        ).mean()

        momentum_expansion = momentum_dispersion / (dispersion_mean + EPS)

        momentum_expansion = np.tanh(momentum_expansion)

        momentum_expansion = pd.Series(
            momentum_expansion,
            index=df.index,
        ).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumExpansion",
            values=momentum_expansion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 11. Momentum Compression
        ###########################################################################

        momentum_compression = pd.Series((1.0 - momentum_expansion)).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumCompression",
            values=momentum_compression,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 12. Bullish Regime Confidence
        ###########################################################################

        bullish_direction = momentum_direction.clip(lower=0.0)

        bullish_regime = bullish_direction * momentum_strength * momentum_agreement

        # Give bullish divergence a modest confirmation role.
        bullish_regime = 0.85 * bullish_regime + 0.15 * bullish_divergence

        bullish_regime = bullish_regime.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BullishMomentumRegime",
            values=bullish_regime,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 13. Bearish Regime Confidence
        ###########################################################################

        bearish_direction = (-momentum_direction).clip(
            lower=0.0,
        )

        bearish_regime = bearish_direction * momentum_strength * momentum_agreement

        bearish_regime = 0.85 * bearish_regime + 0.15 * bearish_divergence

        bearish_regime = bearish_regime.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BearishMomentumRegime",
            values=bearish_regime,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 14. Neutral / Conflicted Regime
        ###########################################################################

        neutral_regime = momentum_conflict * (1.0 - momentum_strength)

        neutral_regime = neutral_regime.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="NeutralMomentumRegime",
            values=neutral_regime,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 15. Momentum Regime Quality
        #
        # High when momentum is:
        #     strong
        #     agreed upon
        #     persistent
        #     stable
        ###########################################################################

        momentum_quality = (
            momentum_strength
            * momentum_agreement
            * momentum_persistence
            * momentum_stability
        )

        momentum_quality = momentum_quality.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumRegimeQuality",
            values=momentum_quality,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 16. Final Signed Momentum Regime Score
        #
        # -1 = strong bearish regime
        #  0 = neutral/conflicted
        # +1 = strong bullish regime
        ###########################################################################

        momentum_regime_score = bullish_regime - bearish_regime

        # Allow divergence to influence the final regime slightly.
        momentum_regime_score = 0.90 * momentum_regime_score + 0.10 * divergence_score

        momentum_regime_score = momentum_regime_score.clip(
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumRegimeScore",
            values=momentum_regime_score,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 7
    # Momentum Intelligence
    ###############################################################################

    def _momentum_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct high-level momentum intelligence features.

        These features summarize the outputs of Iterations 2-6.

        Generated features
        ------------------
        MomentumConfidence
            Confidence in the current directional momentum state.

        MomentumQuality
            Strength adjusted for agreement, persistence, and stability.

        MomentumExhaustion
            Degree to which momentum appears overextended or vulnerable
            to reversal.

        MomentumTiming
            Measures whether momentum is favorable and not yet excessively
            exhausted.

        MomentumCompositeScore
            Final signed momentum intelligence score in [-1, 1].

        Notes
        -----
        All generated features are derived from backward-looking features only.
        """

        ###########################################################################
        # Retrieve regime features
        ###########################################################################

        momentum_direction = self._get_feature(
            df=df,
            name="MomentumDirection",
        ).astype("float64")

        momentum_strength = self._get_feature(
            df=df,
            name="MomentumStrength",
        ).astype("float64")

        momentum_agreement = self._get_feature(
            df=df,
            name="MomentumAgreement",
        ).astype("float64")

        momentum_persistence = self._get_feature(
            df=df,
            name="MomentumPersistence",
        ).astype("float64")

        momentum_stability = self._get_feature(
            df=df,
            name="MomentumStability",
        ).astype("float64")

        momentum_acceleration = self._get_feature(
            df=df,
            name="MomentumAcceleration",
        ).astype("float64")

        regime_quality = self._get_feature(
            df=df,
            name="MomentumRegimeQuality",
        ).astype("float64")

        ###########################################################################
        # Retrieve divergence features
        ###########################################################################

        divergence_score = self._get_feature(
            df=df,
            name="DivergenceScore",
        ).astype("float64")

        bullish_divergence_setup = self._get_feature(
            df=df,
            name="BullishDivergenceSetup",
        ).astype("float64")

        bearish_divergence_setup = self._get_feature(
            df=df,
            name="BearishDivergenceSetup",
        ).astype("float64")

        divergence_persistence = self._get_feature(
            df=df,
            name="DivergencePersistence",
        ).astype("float64")

        ###########################################################################
        # Retrieve oscillator intelligence
        ###########################################################################

        oscillator_agreement = self._get_feature(
            df=df,
            name="OscillatorBullishAgreement",
        ).astype("float64")

        oscillator_extreme = self._get_feature(
            df=df,
            name="OscillatorExtremeAgreement",
        ).astype("float64")

        ###########################################################################
        # Retrieve base oscillators
        ###########################################################################

        short_rsi_length, long_rsi_length = self._endpoint_periods(
            self._config.rsi_lengths,
            "Momentum intelligence",
        )
        rsi_short = self._get_feature(
            df=df,
            name="RSI",
            postfix=str(short_rsi_length),
        ).astype("float64")

        rsi_long = self._get_feature(
            df=df,
            name="RSI",
            postfix=str(long_rsi_length),
        ).astype("float64")

        stoch_k = self._get_feature(
            df=df,
            name="STOCH_K",
            postfix=self._stochastic_postfix("K"),
        ).astype("float64")

        ###########################################################################
        # 1. Momentum Confidence
        #
        # High when:
        #   - momentum is strong
        #   - indicators agree
        #   - direction persists
        #   - regime is structurally good
        ###########################################################################

        momentum_confidence = (
            0.30 * momentum_strength
            +
            0.25 * momentum_agreement
            +
            0.20 * momentum_persistence
            +
            0.15 * momentum_stability
            +
            0.10 * regime_quality
        )

        momentum_confidence = (
            momentum_confidence
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df=df,
            name="MomentumConfidence",
            values=momentum_confidence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Momentum Quality
        #
        # Multiplicative formulation penalizes weak links:
        #
        # strong momentum + poor agreement
        # should not receive high quality.
        ###########################################################################

        momentum_quality = (
            momentum_strength
            *
            momentum_agreement
            *
            momentum_persistence
            *
            momentum_stability
        )

        # Fourth-root keeps the score interpretable instead of becoming
        # excessively small after multiplication.
        momentum_quality = (
            momentum_quality
            .clip(lower=0.0)
            ** 0.25
        )

        momentum_quality = momentum_quality.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumQuality",
            values=momentum_quality,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 3. Momentum Exhaustion
        #
        # Exhaustion is stronger when:
        #   - RSI is highly stretched
        #   - Stochastic is highly stretched
        #   - oscillators broadly agree that conditions are extreme
        #   - divergence exists against current momentum direction
        ###########################################################################

        rsi_short_extreme = (
            (
                rsi_short - self._config.oscillator_baseline
            ).abs()
            / 50.0
        ).clip(
            0.0,
            1.0,
        )

        rsi_long_extreme = (
            (
                rsi_long - self._config.oscillator_baseline
            ).abs()
            / 50.0
        ).clip(
            0.0,
            1.0,
        )

        stoch_extreme = (
            (
                stoch_k - 50.0
            ).abs()
            / 50.0
        ).clip(
            0.0,
            1.0,
        )

        oscillator_stretch = (
            rsi_short_extreme
            +
            rsi_long_extreme
            +
            stoch_extreme
        ) / 3.0

        ###########################################################################
        # Direction-specific adverse divergence
        ###########################################################################

        bullish_direction = (
            momentum_direction
            .clip(lower=0.0)
        )

        bearish_direction = (
            -momentum_direction
        ).clip(lower=0.0)

        adverse_divergence = (
            bullish_direction
            * bearish_divergence_setup
            +
            bearish_direction
            * bullish_divergence_setup
        )

        exhaustion = (
            0.40 * oscillator_stretch
            +
            0.25 * oscillator_extreme
            +
            0.25 * adverse_divergence
            +
            0.10 * divergence_persistence
        )

        exhaustion = exhaustion.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumExhaustion",
            values=exhaustion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 4. Momentum Timing
        #
        # Good timing requires:
        #   high confidence
        #   high quality
        #   low exhaustion
        #   favorable acceleration
        ###########################################################################

        acceleration_support = (
            0.5
            +
            0.5 * momentum_acceleration
        ).clip(
            0.0,
            1.0,
        )

        timing = (
            momentum_confidence
            *
            momentum_quality
            *
            (
                1.0
                -
                exhaustion
            )
        )

        # Blend in acceleration rather than multiplying fully,
        # otherwise one noisy acceleration observation may destroy the score.
        timing = (
            0.80 * timing
            +
            0.20 * acceleration_support
        )

        timing = timing.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumTiming",
            values=timing,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 5. Momentum Composite Score
        #
        # Final signed score:
        #
        #   -1 -> high-quality bearish momentum
        #    0 -> neutral / conflicted
        #   +1 -> high-quality bullish momentum
        #
        # Direction remains explicit; quality and timing scale its magnitude.
        ###########################################################################

        directional_core = (
            momentum_direction
            *
            (
                0.40 * momentum_confidence
                +
                0.35 * momentum_quality
                +
                0.25 * timing
            )
        )

        ###########################################################################
        # Divergence adjustment
        ###########################################################################

        divergence_adjustment = (
            0.10
            *
            divergence_score
        )

        ###########################################################################
        # Oscillator agreement adjustment
        #
        # Convert [0,1] bullish agreement to [-1,1].
        ###########################################################################

        oscillator_direction = (
            2.0 * oscillator_agreement
            -
            1.0
        )

        oscillator_adjustment = (
            0.05
            *
            oscillator_direction
        )

        ###########################################################################
        # Exhaustion penalty
        #
        # Preserve direction but reduce confidence when stretched.
        ###########################################################################

        exhaustion_penalty = (
            1.0
            -
            0.50 * exhaustion
        )

        composite = (
            directional_core
            *
            exhaustion_penalty
            +
            divergence_adjustment
            +
            oscillator_adjustment
        )

        composite = composite.clip(
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumCompositeScore",
            values=composite,
            valid_range=(-1.0, 1.0),
        )

        return df
