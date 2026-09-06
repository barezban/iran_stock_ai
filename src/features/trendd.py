"""
===============================================================================
Trend Features
===============================================================================

This module constructs price-trend features for machine learning models.

Design goals
------------
1. Fully causal implementation.
2. Production quality.
3. No data leakage.
4. Compatible with FeaturePipeline.
5. Cross-stock comparable features.
6. Multi-horizon trend representation.
7. Reusable shared-cache architecture.

Iterations
----------
1. Infrastructure and Trend Cache
2. Rolling Return and Price Direction
3. Regression Trend Slope and R²
4. Trend Persistence and Directional Consistency
5. Trend Acceleration and Deceleration
6. Multi-Horizon Trend Alignment
7. Trend Strength, Quality and Maturity
8. Trend Intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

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
    validate_windows,
)

from .shared_cache import (
    SharedFeatureCache,
    get_shared_feature_cache,
)

from . import utils


###############################################################################
# Constants
###############################################################################

EPS = 1e-12

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class TrendConfig:
    """
    Configuration of the trend feature generator.
    """

    ###########################################################################
    # Common configuration
    ###########################################################################

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "TREND"

    ###########################################################################
    # Trend horizons
    ###########################################################################

    trend_windows: tuple[int, ...] = (
        5,
        10,
        20,
        50,
    )

    ###########################################################################
    # Regression horizons
    ###########################################################################

    regression_windows: tuple[int, ...] = (
        10,
        20,
        50,
    )

    ###########################################################################
    # Persistence / consistency
    ###########################################################################

    persistence_windows: tuple[int, ...] = (
        5,
        10,
        20,
    )

    ###########################################################################
    # Acceleration
    ###########################################################################

    acceleration_window: int = 5

    ###########################################################################
    # Primary trend horizons used in intelligence layers
    ###########################################################################

    short_window: int = 5
    medium_window: int = 20
    long_window: int = 50

    ###########################################################################
    # Validation
    ###########################################################################

    def __post_init__(self) -> None:

        validate_common_config(self)

        for name in (
            "trend_windows",
            "regression_windows",
            "persistence_windows",
        ):
            object.__setattr__(
                self,
                name,
                validate_windows(
                    name,
                    getattr(self, name),
                ),
            )

        for name in (
            "acceleration_window",
            "short_window",
            "medium_window",
            "long_window",
        ):
            object.__setattr__(
                self,
                name,
                validate_positive_integer(
                    name,
                    getattr(self, name),
                ),
            )

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank(
                "feature_prefix",
                self.feature_prefix,
            ),
        )

        if self.short_window not in self.trend_windows:
            raise ValueError(
                "short_window must be included in trend_windows."
            )

        if self.medium_window not in self.trend_windows:
            raise ValueError(
                "medium_window must be included in trend_windows."
            )

        if self.long_window not in self.trend_windows:
            raise ValueError(
                "long_window must be included in trend_windows."
            )

        if not (
            self.short_window
            <
            self.medium_window
            <
            self.long_window
        ):
            raise ValueError(
                "Expected short_window < medium_window < long_window."
            )

###############################################################################
# Trend Cache
###############################################################################

@dataclass(slots=True)
class TrendCache:
    """
    Frequently reused price-series inputs and primitive trend states.
    """
    ###########################################################################
    # Primitive price direction
    ###########################################################################

    price_change: pd.Series

    higher_close: pd.Series
    lower_close: pd.Series
    unchanged_close: pd.Series

    ###########################################################################
    # Structural direction
    ###########################################################################

    higher_high: pd.Series
    lower_high: pd.Series

    higher_low: pd.Series
    lower_low: pd.Series

    ###########################################################################
    # Normalized one-bar movement
    ###########################################################################

    normalized_change: pd.Series

###############################################################################
# Trend Feature Generator
###############################################################################

class TrendFeatures(BaseFeatureGenerator):
    """
    Production-quality price-trend feature generator.

    Trend is represented independently from moving-average features.

    This module focuses primarily on:

        - directional price movement
        - multi-horizon return trend
        - rolling regression trend
        - trend persistence
        - acceleration / deceleration
        - horizon alignment
        - trend strength and quality
        - trend intelligence

    Moving-average relationships remain the responsibility of
    moving_average.py.
    """

    def __init__(
        self,
        config: TrendConfig | None = None,
    ) -> None:

        self._config = resolve_feature_config(config, TrendConfig)

        metadata = FeatureMetadata(
            name="TrendFeatures",
            category="trend",
            description=(
                "Price trend, persistence, regression and "
                "multi-horizon trend intelligence generator."
            ),
            feature_prefix=self._config.feature_prefix,
        )

        super().__init__(
            metadata=metadata,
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
        """
        Generate trend features.
        """

        if not self._config.enabled:
            return df

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df,context)

        external_cache = get_shared_feature_cache(data, context)

        cache = self._build_cache(external_cache)

        #######################################################################
        # Future iterations
        #######################################################################

        data = self._rolling_trend_features(data, cache)

        data = self.flush_feature_batch(data,continue_batch=True)

        data = self._regression_trend_features(data, cache)

        data = self.flush_feature_batch(data,continue_batch=True)

        data = self._trend_persistence_features(data, cache)

        data = self.flush_feature_batch(data,continue_batch=True)

        data = self._trend_acceleration_features(data, cache)

        data = self.flush_feature_batch(data,continue_batch=True)

        data = self._multi_horizon_trend_features(data, cache)

        data = self.flush_feature_batch(data,continue_batch=True)

        data = self._trend_quality_features(data, cache)

        data = self.flush_feature_batch(data,continue_batch=True)

        data = self._trend_intelligence(data)

        return self.finalize_frame(data, source_columns)


    ###########################################################################
    # Cache Builder
    ###########################################################################

    @staticmethod
    def _build_cache(
        shared: SharedFeatureCache,
    ) -> TrendCache:
        """
        Construct primitive trend states from the shared market cache.
        """

        #######################################################################
        # Price direction
        #######################################################################

        close = shared.close

        price_change = close.diff()

        higher_close = (
            close
            >
            close.shift(1)
        )

        lower_close = (
            close
            <
            close.shift(1)
        )

        unchanged_close = (
            close
            ==
            close.shift(1)
        )

        #######################################################################
        # Price structure
        #######################################################################

        high = shared.high

        higher_high = (
            high
            >
            high.shift(1)
        )

        lower_high = (
            high
            <
            high.shift(1)
        )

        low = shared.low

        higher_low = (
            low
            >
            low.shift(1)
        )

        lower_low = (
            low
            <
            low.shift(1)
        )

        #######################################################################
        # Cross-stock comparable one-bar price movement
        #######################################################################

        normalized_change = (
            price_change
            /
            (
                close.shift(1).abs()
                +
                EPS
            )
        )

        return TrendCache(

            price_change=price_change,

            higher_close=higher_close,
            lower_close=lower_close,
            unchanged_close=unchanged_close,

            higher_high=higher_high,
            lower_high=lower_high,

            higher_low=higher_low,
            lower_low=lower_low,

            normalized_change=normalized_change,
        )

    ###########################################################################
    # Rolling Sign Consistency
    ###########################################################################

    @staticmethod
    def _rolling_sign_consistency(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Measure directional consistency of a signed series.

        Returns
        -------
        pd.Series

            1.0 -> all observations have the same non-zero sign
            0.0 -> perfectly mixed / neutral signs

        Notes
        -----
        The measure is based on the absolute rolling mean of the sign series.
        """

        signed = np.sign(
            series.astype(np.float64)
        )

        return (
            pd.Series(
                signed,
                index=series.index,
                dtype=np.float64,
            )
            .rolling(
                window=window,
                min_periods=window,
            )
            .mean()
            .abs()
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

    ###########################################################################
    # Directional Agreement
    ###########################################################################

    @staticmethod
    def _directional_agreement(
        *series: pd.Series,
    ) -> pd.Series:
        """
        Measure directional agreement across multiple signed series.

        Returns
        -------
        pd.Series

            1.0 -> all signals point in the same direction
            0.0 -> signals are balanced, neutral, or strongly conflicting
        """

        frame = pd.concat(
            series,
            axis=1,
        )

        mean_abs = (
            frame
            .mean(axis=1)
            .abs()
        )

        abs_mean = (
            frame
            .abs()
            .mean(axis=1)
        )

        return (
            mean_abs
            /
            abs_mean.replace(
                0.0,
                np.nan,
            )
        ).fillna(
            0.0
        ).clip(
            lower=0.0,
            upper=1.0,
        )

    ###########################################################################
    # Safe Mean
    ###########################################################################

    @staticmethod
    def _safe_mean(
        series_list: list[pd.Series],
    ) -> pd.Series:
        """
        Row-wise mean across aligned Series.
        """

        frame = pd.concat(
            series_list,
            axis=1,
        )

        return frame.mean(
            axis=1,
        )

    ###########################################################################
    # Iteration 2 — Rolling Return and Price-Direction Trend
    ###########################################################################

    def _rolling_trend_features(
        self,
        df: pd.DataFrame,
        shared_cache: SharedFeatureCache,
        cache: TrendCache,
    ) -> pd.DataFrame:
        """
        Generate rolling return and directional trend features.
        """

        cfg = self._config

        for window in cfg.trend_windows:

            ###################################################################
            # Rolling cumulative return
            ###################################################################

            rolling_return = shared_cache.close.pct_change(window)

            self._add_feature(
                df,
                "Return",
                rolling_return,
                postfix=str(window)
            )

            ###################################################################
            # Rolling log return
            ###################################################################

            rolling_log_return = (
                np.log(
                    shared_cache.close
                    /
                    shared_cache.close.shift(window)
                )
            )

            self._add_feature(
                df,
                "LogReturn",
                rolling_log_return,
                postfix=str(window)
            )

            ###################################################################
            # Mean one-bar return
            ###################################################################

            mean_return = (
                shared_cache.close_returns
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            self._add_feature(
                df,
                "MeanReturn",
                mean_return,
                postfix=str(window)
            )

            ###################################################################
            # Positive / negative close ratios
            ###################################################################

            higher_close_ratio = (
                cache.higher_close
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            lower_close_ratio = (
                cache.lower_close
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            self._add_feature(
                df,
                "HigherCloseRatio",
                higher_close_ratio,
                postfix=str(window)
            )

            self._add_feature(
                df,
                "LowerCloseRatio",
                lower_close_ratio,
                postfix=str(window)
            )

            ###################################################################
            # Close direction balance
            #
            # +1 -> all closes rising
            #  0 -> balanced
            # -1 -> all closes falling
            ###################################################################

            close_direction_balance = (
                higher_close_ratio
                -
                lower_close_ratio
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "CloseDirectionBalance",
                close_direction_balance,
                postfix=str(window)
            )

            ###################################################################
            # Higher-high ratio
            ###################################################################

            higher_high_ratio = (
                cache.higher_high
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            ###################################################################
            # Lower-high ratio
            ###################################################################

            lower_high_ratio = (
                cache.lower_high
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            ###################################################################
            # Higher-low ratio
            ###################################################################

            higher_low_ratio = (
                cache.higher_low
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            ###################################################################
            # Lower-low ratio
            ###################################################################

            lower_low_ratio = (
                cache.lower_low
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            self._add_feature(
                df,
                "HigherHighRatio",
                higher_high_ratio,
                postfix=str(window)
            )

            self._add_feature(
                df,
                "HigherLowRatio",
                higher_low_ratio,
                postfix=str(window)
            )

            ###################################################################
            # High / low structural balances
            ###################################################################

            high_structure_balance = (
                higher_high_ratio
                -
                lower_high_ratio
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            low_structure_balance = (
                higher_low_ratio
                -
                lower_low_ratio
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "HighStructureBalance",
                high_structure_balance,
                postfix=str(window)
            )

            self._add_feature(
                df,
                "LowStructureBalance",
                low_structure_balance,
                postfix=str(window)
            )

            ###################################################################
            # Combined price structure
            ###################################################################

            price_structure_balance = (
                0.5 * high_structure_balance
                +
                0.5 * low_structure_balance
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "PriceStructureBalance",
                price_structure_balance,
                postfix=str(window)
            )

            ###################################################################
            # Normalized return strength
            #
            # tanh compression prevents large-return outliers from dominating.
            ###################################################################

            return_strength = np.tanh(
                rolling_return
                * 10.0
            )

            self._add_feature(
                df,
                "ReturnStrength",
                return_strength,
                postfix=str(window)
            )

            ###################################################################
            # Price-direction trend score
            #
            # Combines:
            # - realized return
            # - close-direction persistence
            # - HH/HL structural direction
            ###################################################################

            price_trend_score = (
                0.40 * return_strength
                +
                0.30 * close_direction_balance
                +
                0.30 * price_structure_balance
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "PriceTrendScore",
                price_trend_score,
                postfix=str(window)
            )

        return df

    ###########################################################################
    # Iteration 3 — Regression Trend Slope and R²
    ###########################################################################

    def _regression_trend_features(
        self,
        df: pd.DataFrame,
        shared_cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate rolling regression-based trend features.
        """

        cfg = self._config

        for window in cfg.regression_windows:

            ###################################################################
            # Rolling price regression
            ###################################################################

            regression = utils.linear_regression(
                shared_cache.close,
                window,
            )

            ###################################################################
            # Raw normalized slope
            ###################################################################

            self._add_feature(
                df,
                "RegressionSlope",
                regression.normalized_slope,
                postfix=str(window)
            )

            ###################################################################
            # Bounded normalized slope
            #
            # Typical daily fractional slopes are small. Scaling before tanh
            # makes the signal useful while maintaining bounded output.
            ###################################################################

            slope_strength = np.tanh(
                regression.normalized_slope
                * 100.0
            )

            self._add_feature(
                df,
                "RegressionSlopeStrength",
                slope_strength,
                postfix=str(window)
            )

            ###################################################################
            # Regression R²
            #
            # 1 -> price closely follows a linear trend
            # 0 -> highly irregular / non-linear movement
            ###################################################################

            self._add_feature(
                df,
                "RegressionR2",
                regression.r2,
                postfix=str(window),
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            ###################################################################
            # Signed trend quality
            #
            # Direction from slope
            # Quality from R²
            ###################################################################

            regression_trend_quality = (
                slope_strength
                *
                regression.r2
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "RegressionTrendQuality",
                regression_trend_quality,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Regression trend magnitude
            #
            # Direction-independent measure of trend strength.
            ###################################################################

            regression_trend_strength = (
                abs(slope_strength)
                *
                regression.r2
            ).clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "RegressionTrendStrength",
                regression_trend_strength,
                postfix=str(window),
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        return df

    ###########################################################################
    # Iteration 4 — Trend Persistence and Directional Consistency
    ###########################################################################

    def _trend_persistence_features(
        self,
        df: pd.DataFrame,
        shared_cache: SharedFeatureCache,
        cache: TrendCache,
    ) -> pd.DataFrame:
        """
        Generate trend persistence and directional consistency features.
        """

        cfg = self._config

        for window in cfg.persistence_windows:

            ###################################################################
            # Rising / falling close persistence
            ###################################################################

            rising_ratio = (
                cache.higher_close
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            falling_ratio = (
                cache.lower_close
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            close_persistence = (
                rising_ratio
                -
                falling_ratio
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "ClosePersistence",
                close_persistence,
                postfix=str(window)
            )

            ###################################################################
            # Return sign consistency
            ###################################################################

            return_consistency = (
                self._rolling_sign_consistency(
                    shared_cache.close_returns,
                    window,
                )
            )

            self._add_feature(
                df,
                "ReturnSignConsistency",
                return_consistency,
                postfix=str(window)
            )

            ###################################################################
            # Bullish structure persistence
            ###################################################################

            bullish_structure = (
                cache.higher_high
                &
                cache.higher_low
            )

            bearish_structure = (
                cache.lower_high
                &
                cache.lower_low
            )

            bullish_structure_ratio = (
                bullish_structure
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            bearish_structure_ratio = (
                bearish_structure
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            structure_persistence = (
                bullish_structure_ratio
                -
                bearish_structure_ratio
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "StructurePersistence",
                structure_persistence,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # High persistence
            ###################################################################

            high_persistence = (
                cache.higher_high
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
                -
                cache.lower_high
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "HighPersistence",
                high_persistence,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Low persistence
            ###################################################################

            low_persistence = (
                cache.higher_low
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
                -
                cache.lower_low
                .astype(np.float64)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "LowPersistence",
                low_persistence,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Directional consistency
            #
            # This measures agreement among:
            # - close direction
            # - high structure
            # - low structure
            ###################################################################

            directional_consistency = (
                (
                    close_persistence.abs()
                    +
                    high_persistence.abs()
                    +
                    low_persistence.abs()
                )
                /
                3.0
            ).clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "DirectionalConsistency",
                directional_consistency,
                postfix=str(window),
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            ###################################################################
            # Signed structural agreement
            #
            # Strongly positive when close/high/low structures all point up.
            # Strongly negative when all point down.
            ###################################################################

            directional_balance = (
                close_persistence
                +
                high_persistence
                +
                low_persistence
            ) / 3.0

            directional_balance = (
                directional_balance.clip(
                    lower=-1.0,
                    upper=1.0,
                )
            )

            self._add_feature(
                df,
                "DirectionalBalance",
                directional_balance,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Persistence quality
            #
            # Direction-independent quality of the persistent trend.
            ###################################################################

            persistence_quality = (
                0.40 * directional_consistency
                +
                0.30 * return_consistency
                +
                0.30 * structure_persistence.abs()
            ).clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "PersistenceQuality",
                persistence_quality,
                postfix=str(window),
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            ###################################################################
            # Signed persistence score
            ###################################################################

            persistence_score = (
                directional_balance
                *
                persistence_quality
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                "TrendPersistenceScore",
                persistence_score,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        return df

    ###########################################################################
    # Iteration 5 — Trend Acceleration and Deceleration
    ###########################################################################

    def _trend_acceleration_features(
        self,
        df: pd.DataFrame,
        shared_cache: SharedFeatureCache,
        cache: TrendCache,
    ) -> pd.DataFrame:
        """
        Generate trend acceleration and deceleration features.
        """

        cfg = self._config

        acceleration_window = cfg.acceleration_window

        #######################################################################
        # Regression-based acceleration
        #######################################################################

        for window in cfg.regression_windows:

            ###################################################################
            # Recompute rolling regression
            ###################################################################

            slope_strength = self._get_feature(
                df,
                "RegressionSlopeStrength",
                postfix=str(window),
            )
            
            ###################################################################
            # Slope acceleration
            #
            # Positive:
            #     trend slope becoming more bullish
            #
            # Negative:
            #     trend slope becoming more bearish
            ###################################################################

            slope_acceleration = slope_strength.diff(acceleration_window)

            slope_acceleration = slope_acceleration.clip(
                    lower=-2.0,
                    upper=2.0,
                ) / 2.0


            self._add_feature(
                df,
                "RegressionAcceleration",
                slope_acceleration,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Change in trend linearity
            ###################################################################

            r2 = self._get_feature(
                df,
                "RegressionR2",
                postfix=str(window),
            )
            
            linearity_change = r2.diff(acceleration_window)

            self._add_feature(
                df,
                "TrendLinearityChange",
                linearity_change,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Change in regression quality
            ###################################################################

            regression_quality = self._get_feature(
                df,
                "RegressionTrendQuality",
                postfix=str(window),
            )

            regression_quality_change = regression_quality.diff(acceleration_window).clip(
                lower=-2.0,
                upper=2.0
            ) / 2.0

            self._add_feature(
                df,
                "RegressionQualityChange",
                regression_quality_change,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        #######################################################################
        # Price velocity
        #######################################################################

        price_velocity = cache.normalized_change.rolling(
            window=acceleration_window,
            min_periods=acceleration_window,
        ).mean()

        self._add_feature(
            df,
            "PriceVelocity",
            np.tanh(price_velocity * 100.0),
        )

        #######################################################################
        # Price acceleration
        #
        # Change in rolling price velocity.
        #######################################################################

        price_acceleration = price_velocity - price_velocity.shift(
            acceleration_window
        )

        price_acceleration = np.tanh(price_acceleration * 100.0)

        self._add_feature(
            df,
            "PriceAcceleration",
            price_acceleration,
        )

        #######################################################################
        # Short / medium / long trend strength
        #######################################################################

        short_return = shared_cache.close.pct_change(cfg.short_window)

        medium_return = shared_cache.close.pct_change(cfg.medium_window)

        long_return = shared_cache.close.pct_change(cfg.long_window)

        short_strength = pd.Series(np.tanh(short_return * 10.0))

        medium_strength = pd.Series(np.tanh(medium_return * 10.0))

        long_strength = pd.Series(np.tanh(long_return * 10.0))

        #######################################################################
        # Trend expansion
        #
        # Positive when short-term trend is stronger in the same direction
        # than medium and long-term trend.
        #######################################################################

        trend_expansion = short_strength - 0.5 * (medium_strength + long_strength)

        trend_expansion = trend_expansion.clip(
            lower=-1.0,
            upper=1.0
        )

        self._add_feature(
            df,
            "TrendExpansion",
            trend_expansion,
        )

        #######################################################################
        # Trend strengthening score
        #
        # Positive:
        #     current dominant trend is accelerating
        #
        # Negative:
        #     dominant trend is losing strength
        #######################################################################

        dominant_direction = np.sign(
            (short_strength + medium_strength + long_strength) / 3.0
        )

        trend_strengthening = (trend_expansion * dominant_direction).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendStrengthening",
            trend_strengthening,
        )

        #######################################################################
        # Composite trend acceleration
        #######################################################################

        short_acceleration = short_strength.diff(acceleration_window)

        medium_acceleration = medium_strength.diff(acceleration_window)

        long_acceleration = long_strength.diff(acceleration_window)

        composite_acceleration = (
            0.50 * short_acceleration
            + 0.30 * medium_acceleration
            + 0.20 * long_acceleration
        )

        composite_acceleration = np.tanh(composite_acceleration * 2.0)

        self._add_feature(
            df,
            "TrendAccelerationScore",
            composite_acceleration,
        )

        return df

    ###########################################################################
    # Iteration 6 — Multi-Horizon Trend Alignment
    ###########################################################################

    def _multi_horizon_trend_features(
        self,
        df: pd.DataFrame,
        shared_cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate multi-horizon trend alignment features.
        """

        cfg = self._config

        short_window = cfg.short_window
        medium_window = cfg.medium_window
        long_window = cfg.long_window

        #######################################################################
        # Rolling returns
        #######################################################################

        short_return = shared_cache.close.pct_change (short_window)

        medium_return = shared_cache.close.pct_change (medium_window)

        long_return = shared_cache.close.pct_change (long_window)

        #######################################################################
        # Bounded return trend signals
        #######################################################################

        short_trend = pd.Series(
            np.tanh(
                short_return
                * 10.0
            )
        )

        medium_trend = pd.Series(
            np.tanh(
                medium_return
                * 10.0
            )
        )

        long_trend = pd.Series(
            np.tanh(
                long_return
                * 10.0
            )
        )

        self._add_feature(
            df,
            "ShortTrend",
            short_trend,
        )

        self._add_feature(
            df,
            "MediumTrend",
            medium_trend,
        )

        self._add_feature(
            df,
            "LongTrend",
            long_trend,
        )

        #######################################################################
        # Horizon spreads
        #######################################################################

        short_medium_spread = (short_trend - medium_trend).clip(
            lower=-2.0,
            upper=2.0,
        ) / 2.0

        medium_long_spread = (medium_trend - long_trend).clip(
            lower=-2.0,
            upper=2.0,
        ) / 2.0

        short_long_spread = (short_trend - long_trend).clip(
            lower=-2.0,
            upper=2.0,
        ) / 2.0

        self._add_feature(
            df,
            "ShortMediumTrendSpread",
            short_medium_spread,
        )

        self._add_feature(
            df,
            "MediumLongTrendSpread",
            medium_long_spread,
        )

        self._add_feature(
            df,
            "ShortLongTrendSpread",
            short_long_spread,
        )

        #######################################################################
        # Multi-horizon trend direction
        #######################################################################

        trend_alignment = (
            0.50 * short_trend
            +
            0.30 * medium_trend
            +
            0.20 * long_trend
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendAlignment",
            trend_alignment,
        )

        #######################################################################
        # Multi-horizon agreement
        #######################################################################

        trend_agreement = (
            self._directional_agreement(
                short_trend,
                medium_trend,
                long_trend,
            )
        )

        self._add_feature(
            df,
            "TrendAlignmentAgreement",
            trend_agreement,
        )

        #######################################################################
        # Alignment conviction
        #######################################################################

        trend_alignment_conviction = (
            trend_alignment
            *
            trend_agreement
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendAlignmentConviction",
            trend_alignment_conviction,
        )

        #######################################################################
        # Trend dispersion
        #
        # Low  -> horizons agree closely
        # High -> horizons are materially different
        #######################################################################

        trend_matrix = pd.concat(
            [
                short_trend,
                medium_trend,
                long_trend,
            ],
            axis=1,
        )

        trend_dispersion = (
            trend_matrix
            .std(
                axis=1,
                ddof=0,
            )
        )

        trend_dispersion = np.tanh(
            trend_dispersion
            * 2.0
        )

        self._add_feature(
            df,
            "TrendHorizonDispersion",
            trend_dispersion,
        )

        #######################################################################
        # Bullish / bearish full alignment
        #######################################################################

        bullish_alignment = (
            (
                short_trend > 0.0
            )
            &
            (
                medium_trend > 0.0
            )
            &
            (
                long_trend > 0.0
            )
        )

        bearish_alignment = (
            (
                short_trend < 0.0
            )
            &
            (
                medium_trend < 0.0
            )
            &
            (
                long_trend < 0.0
            )
        )

        self._add_feature(
            df,
            "BullishTrendAlignment",
            bullish_alignment,
            dtype=np.int8,
            valid_range=(0, 1)
        )

        self._add_feature(
            df,
            "BearishTrendAlignment",
            bearish_alignment,
            dtype=np.int8,
            valid_range=(0, 1)
        )

        #######################################################################
        # Alignment strength
        #######################################################################

        bullish_alignment_strength = (
            (
                short_trend.clip(
                    lower=0.0
                )
                +
                medium_trend.clip(
                    lower=0.0
                )
                +
                long_trend.clip(
                    lower=0.0
                )
            )
            /
            3.0
        )

        bullish_alignment_strength = (
            bullish_alignment_strength
            *
            bullish_alignment.astype(
                np.float64
            )
        )

        bearish_alignment_strength = (
            (
                (-short_trend).clip(
                    lower=0.0
                )
                +
                (-medium_trend).clip(
                    lower=0.0
                )
                +
                (-long_trend).clip(
                    lower=0.0
                )
            )
            /
            3.0
        )

        bearish_alignment_strength = (
            bearish_alignment_strength
            *
            bearish_alignment.astype(
                np.float64
            )
        )

        self._add_feature(
            df,
            "BullishTrendAlignmentStrength",
            bullish_alignment_strength,
        )

        self._add_feature(
            df,
            "BearishTrendAlignmentStrength",
            bearish_alignment_strength,
        )

        #######################################################################
        # Counter-trend states
        #
        # Short-term direction disagrees with the dominant medium/long trend.
        #######################################################################

        long_term_direction = np.sign(
            (
                0.60 * medium_trend
                +
                0.40 * long_trend
            )
        )

        short_direction = np.sign(
            short_trend
        )

        counter_trend = (
            (
                short_direction
                != 0
            )
            &
            (
                long_term_direction
                != 0
            )
            &
            (
                short_direction
                != long_term_direction
            )
        )

        self._add_feature(
            df,
            "CounterTrendState",
            counter_trend.astype(
                np.int8
            ),
        )

        #######################################################################
        # Counter-trend pressure
        #
        # Positive:
        #     bullish short-term move against bearish medium/long trend
        #
        # Negative:
        #     bearish short-term move against bullish medium/long trend
        #######################################################################

        counter_trend_pressure = (
            short_trend
            -
            (
                0.60 * medium_trend
                +
                0.40 * long_trend
            )
        )

        counter_trend_pressure = (
            counter_trend_pressure
            *
            counter_trend.astype(
                np.float64
            )
        )

        counter_trend_pressure = np.tanh(
            counter_trend_pressure
        )

        self._add_feature(
            df,
            "CounterTrendPressure",
            counter_trend_pressure,
        )

        #######################################################################
        # Composite multi-horizon alignment score
        #######################################################################

        multi_horizon_alignment_score = (
            trend_alignment
            *
            (
                0.60
                +
                0.40 * trend_agreement
            )
            *
            (
                1.0
                -
                0.50 * trend_dispersion
            )
        )

        multi_horizon_alignment_score = (
            multi_horizon_alignment_score
            .clip(
                lower=-1.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "MultiHorizonTrendScore",
            multi_horizon_alignment_score,
        )

        return df

    ###########################################################################
    # Iteration 7 — Trend Strength, Quality, and Maturity
    ###########################################################################

    def _trend_quality_features(
        self,
        df: pd.DataFrame,
        shared_cache: SharedFeatureCache,
        cache: TrendCache,
    ) -> pd.DataFrame:
        """
        Generate higher-level trend strength, quality, maturity,
        confidence, and stability features.
        """

        cfg = self._config

        #######################################################################
        # 1. Multi-horizon price trend strength
        #######################################################################

        price_trend_scores = []

        for window in cfg.trend_windows:

            price_trend_score = self._get_feature(
                df,
                "PriceTrendScore",
                postfix=str(window),
            )

            price_trend_scores.append(
                price_trend_score
            )

        #######################################################################
        # Signed average trend
        #######################################################################

        average_price_trend = self._safe_mean(
            price_trend_scores
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        #######################################################################
        # Direction-independent strength
        #######################################################################

        price_trend_strength = self._safe_mean(
            [
                score.abs()
                for score
                in price_trend_scores
            ]
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendStrength",
            price_trend_strength,
        )

        #######################################################################
        # 2. Regression trend quality
        #######################################################################

        regression_quality_list = []

        regression_strength_list = []

        regression_r2_list = []

        for window in cfg.regression_windows:

            r2 = self._get_feature(
                df,
                "RegressionR2",
                postfix=str(window),
            )

            regression_trend_quality = self._get_feature(
                df,
                "RegressionTrendQuality",
                postfix=str(window),
            )

            regression_trend_strength = self._get_feature(
                df,
                "RegressionTrendStrength",
                postfix=str(window),
            )

            regression_quality_list.append(
                regression_trend_quality
            )

            regression_strength_list.append(
                regression_trend_strength
            )

            regression_r2_list.append(
                r2
            )

        regression_quality = self._safe_mean(
            regression_quality_list
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        regression_strength = self._safe_mean(
            regression_strength_list
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        trend_linearity = self._safe_mean(
            regression_r2_list
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendRegressionStrength",
            regression_strength,
        )

        self._add_feature(
            df,
            "TrendAverageLinearity",
            trend_linearity,
        )

        #######################################################################
        # 3. Trend persistence
        #######################################################################

        persistence_scores = []

        persistence_quality_list = []

        for window in cfg.persistence_windows:

            close_persistence = self._get_feature(
                df,
                "ClosePersistence",
                postfix=str(window),
            )

            structure_persistence = self._get_feature(
                df,
                "StructurePersistence",
                postfix=str(window),
            )

            persistence_quality = self._get_feature(
                df,
                "PersistenceQuality",
                postfix=str(window),
            )

            persistence_score = (
                (
                    0.60 * close_persistence
                    +
                    0.40 * structure_persistence
                )
                *
                persistence_quality
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            persistence_scores.append(
                persistence_score
            )

            persistence_quality_list.append(
                persistence_quality
            )

        average_persistence_scores = self._safe_mean(
            persistence_scores
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        average_persistence_quality = self._safe_mean(
            persistence_quality_list
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendPersistence",
            average_persistence_scores
        )

        self._add_feature(
            df,
            "TrendPersistenceQuality",
            average_persistence_quality,
        )

        #######################################################################
        # 4. Overall trend quality
        #
        # Direction-independent.
        #######################################################################

        trend_quality = (
            0.35 * price_trend_strength
            +
            0.30 * regression_strength
            +
            0.20 * average_persistence_quality
            +
            0.15 * trend_linearity
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendQuality",
            trend_quality,
        )

        #######################################################################
        # 5. Aggregate signed trend direction
        #######################################################################

        trend_direction = (
            0.40 * average_price_trend
            +
            0.30 * regression_quality
            +
            0.30 * average_persistence_scores
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendDirection",
            trend_direction,
        )

        #######################################################################
        # 6. Multi-horizon agreement
        #######################################################################

        short_return = shared_cache.close.pct_change(cfg.short_window)

        medium_return = shared_cache.close.pct_change(cfg.medium_window)

        long_return = shared_cache.close.pct_change(cfg.long_window)

        short_trend = self._get_feature(
            df,
            "ShortTrend",
        )

        medium_trend = self._get_feature(
            df,
            "MediumTrend",
        )

        long_trend = self._get_feature(
            df,
            "LongTrend",
        )

        horizon_agreement = self._get_feature(
            df,
            "TrendAlignmentAgreement",
        )

        #######################################################################
        # 7. Trend confidence
        #
        # High when:
        # - quality is high
        # - persistence is high
        # - horizons agree
        # - regression is linear
        #######################################################################

        trend_confidence = (
            0.35 * trend_quality
            +
            0.25 * average_persistence_quality
            +
            0.25 * horizon_agreement
            +
            0.15 * trend_linearity
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendConfidence",
            trend_confidence,
        )

        #######################################################################
        # 8. Trend stability
        #
        # Measures cross-horizon robustness of trend direction.
        #######################################################################

        trend_matrix = pd.concat(
            [
                short_trend,
                medium_trend,
                long_trend,
            ],
            axis=1,
        )

        dispersion = (
            trend_matrix
            .std(
                axis=1,
                ddof=0,
            )
        )

        trend_stability = (
            1.0
            -
            np.tanh(
                dispersion
                * 2.0
            )
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        trend_stability = (
            trend_stability
            *
            horizon_agreement
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendStability",
            trend_stability,
        )

        #######################################################################
        # 9. Trend maturity
        #######################################################################

        short_strength = pd.Series(
            np.tanh(
                short_return * 10.0
            )
        )

        medium_strength = pd.Series(
            np.tanh(
                medium_return * 10.0
            )
        )

        short_acceleration = short_strength.diff(cfg.acceleration_window)

        medium_acceleration = medium_strength.diff(cfg.acceleration_window)

        acceleration_magnitude = (
            0.60 * short_acceleration.abs()
            +
            0.40 * medium_acceleration.abs()
        )

        acceleration_stability = (
            1.0
            -
            np.tanh(
                acceleration_magnitude
                * 2.0
            )
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        trend_maturity = (
            0.30 * price_trend_strength
            +
            0.25 * average_persistence_quality
            +
            0.25 * trend_stability
            +
            0.20 * acceleration_stability
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendMaturity",
            trend_maturity,
        )

        #######################################################################
        # 10. Trend conviction
        #######################################################################

        trend_conviction = (
            trend_direction
            *
            trend_confidence
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendConviction",
            trend_conviction,
        )

        return df

    ###############################################################################
    # Iteration 8 — Trend Intelligence / Composite Features
    ###############################################################################

    def _trend_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate final trend intelligence features.

        This layer combines the previously generated lower-level
        trend features into a compact set of high-level signals.
        """

        ###########################################################################
        # Required upstream features
        ###########################################################################

        trend_direction = df[self.feature_name("TrendDirection")].astype(np.float64)

        trend_strength = df[self.feature_name("TrendStrength")].astype(np.float64)

        trend_quality = df[self.feature_name("TrendQuality")].astype(np.float64)

        trend_confidence = df[self.feature_name("TrendConfidence")].astype(np.float64)

        trend_stability = df[self.feature_name("TrendStability")].astype(np.float64)

        trend_maturity = df[self.feature_name("TrendMaturity")].astype(np.float64)

        trend_conviction = df[self.feature_name("TrendConviction")].astype(np.float64)

        trend_persistence = df[self.feature_name("TrendPersistence")].astype(np.float64)

        trend_acceleration = df[self.feature_name("TrendAccelerationScore")].astype(
            np.float64
        )

        multi_horizon_score = df[self.feature_name("MultiHorizonTrendScore")].astype(
            np.float64
        )

        alignment_agreement = df[self.feature_name("TrendAlignmentAgreement")].astype(
            np.float64
        )

        horizon_dispersion = df[self.feature_name("TrendHorizonDispersion")].astype(
            np.float64
        )

        counter_trend_pressure = df[self.feature_name("CounterTrendPressure")].astype(
            np.float64
        )

        ###########################################################################
        # 1. Trend consensus
        #
        # Signed agreement among:
        # - aggregate trend direction
        # - persistence
        # - multi-horizon trend
        ###########################################################################

        trend_consensus = (
            0.45 * trend_direction
            + 0.30 * trend_persistence
            + 0.25 * multi_horizon_score
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendConsensus",
            trend_consensus,
        )

        ###########################################################################
        # 2. Trend consensus confidence
        #
        # Consensus weighted by:
        # - trend confidence
        # - alignment agreement
        ###########################################################################

        trend_consensus_confidence = (
            trend_consensus * (0.60 * trend_confidence + 0.40 * alignment_agreement)
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendConsensusConfidence",
            trend_consensus_confidence,
        )

        ###########################################################################
        # 3. Trend robustness
        #
        # Direction-independent measure of how robust the trend is.
        ###########################################################################

        trend_robustness = (
            0.30 * trend_quality
            + 0.25 * trend_stability
            + 0.20 * trend_confidence
            + 0.15 * alignment_agreement
            + 0.10
            * (
                1.0
                - horizon_dispersion.clip(
                    lower=0.0,
                    upper=1.0,
                )
            )
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendRobustness",
            trend_robustness,
        )

        ###########################################################################
        # 4. Trend continuation potential
        #
        # High when:
        # - trend is strong
        # - quality is high
        # - persistence is aligned
        # - acceleration supports the current trend
        ###########################################################################

        acceleration_support = (trend_acceleration * np.sign(trend_direction)).clip(
            lower=-1.0,
            upper=1.0,
        )

        continuation_potential = (
            0.30 * trend_strength
            + 0.25 * trend_quality
            + 0.20 * trend_stability
            + 0.15 * trend_persistence.abs()
            + 0.10 * acceleration_support
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendContinuationPotential",
            continuation_potential,
        )

        ###########################################################################
        # 5. Signed continuation score
        ###########################################################################

        signed_continuation = (np.sign(trend_direction) * continuation_potential).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendContinuationScore",
            signed_continuation,
        )

        ###########################################################################
        # 6. Trend deterioration
        #
        # High when:
        # - acceleration opposes the current trend
        # - cross-horizon dispersion is elevated
        # - stability is weak
        # - counter-trend pressure exists
        ###########################################################################

        adverse_acceleration = (-acceleration_support).clip(
            lower=0.0,
            upper=1.0,
        )

        deterioration = (
            0.30 * adverse_acceleration
            + 0.25
            * horizon_dispersion.clip(
                lower=0.0,
                upper=1.0,
            )
            + 0.20 * (1.0 - trend_stability)
            + 0.15 * counter_trend_pressure.abs()
            + 0.10 * (1.0 - alignment_agreement)
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendDeterioration",
            deterioration,
        )

        ###########################################################################
        # 7. Trend extension
        #
        # Represents an established / mature / strong trend.
        ###########################################################################

        trend_extension = (
            0.35 * trend_maturity
            + 0.30 * trend_strength
            + 0.20 * trend_persistence.abs()
            + 0.15 * trend_stability
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendExtension",
            trend_extension,
        )

        ###########################################################################
        # 8. Trend reversal risk
        #
        # High when an extended trend begins deteriorating.
        ###########################################################################

        reversal_risk = (trend_extension * deterioration).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendReversalRisk",
            reversal_risk,
        )

        ###########################################################################
        # 9. Signed reversal pressure
        #
        # Positive:
        #     bearish trend may reverse upward
        #
        # Negative:
        #     bullish trend may reverse downward
        ###########################################################################

        reversal_pressure = (-np.sign(trend_direction) * reversal_risk).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendReversalPressure",
            reversal_pressure,
        )

        ###########################################################################
        # 10. Trend opportunity score
        #
        # Favors:
        # - strong conviction
        # - robust trend
        # - continuation potential
        # Penalizes:
        # - deterioration
        # - reversal risk
        ###########################################################################

        trend_opportunity = (
            0.35 * trend_conviction
            + 0.25 * (trend_consensus * trend_robustness)
            + 0.20 * signed_continuation
            - 0.10 * (np.sign(trend_direction) * deterioration)
            - 0.10 * (np.sign(trend_direction) * reversal_risk)
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "TrendOpportunityScore",
            trend_opportunity,
        )

        ###########################################################################
        # 11. Final trend composite
        ###########################################################################

        composite = (
            0.25 * trend_consensus_confidence
            + 0.20 * trend_conviction
            + 0.20 * (trend_direction * trend_robustness)
            + 0.15 * signed_continuation
            + 0.10 * trend_acceleration
            + 0.10 * reversal_pressure
        )

        composite = np.tanh(composite)

        self._add_feature(
            df,
            "TrendCompositeScore",
            composite,
        )

        return df