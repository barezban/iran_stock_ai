"""
===============================================================================
Ichimoku Features
===============================================================================

Machine-learning-oriented Ichimoku feature engineering.

This module computes Ichimoku lines directly with causal pandas/NumPy rolling
operations and transforms them into machine-learning-oriented features.

Design Principles
-----------------
1. Production quality
2. No look-ahead bias
3. Fully causal
4. Configuration-driven
5. Cached intermediate computations
6. Local, dependency-light pandas/NumPy implementation

Iterations
----------
1. Infrastructure
2. Line Features
3. Cloud Features
4. Signal Features
5. Trend Features
6. Strength Features
7. Time Features
8. Ichimoku Intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    validate_positive_float,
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
class IchimokuConfig:
    """
    Configuration for IchimokuFeatures.
    """
    
    enabled: bool = True
    copy: bool = False
    dtype: str | None = None
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    _legacy_unprefixed_output: bool = field(init=False, repr=False)

    strict_range_validation: bool = False
    feature_prefix: str = "ICH"

    ###########################################################################
    # Ichimoku Parameters
    ###########################################################################

    tenkan_length: int = 9
    kijun_length: int = 26
    senkou_b_length: int = 52
    tenkan: int | None = None
    kijun: int | None = None
    senkou: int | None = None

    # ------------------------------------------------------------------
    # Derived-feature parameters
    # ------------------------------------------------------------------

    slope_window: int = 5

    persistence_cap: int = 52

    # Smooth compression of normalized price/line distances.
    distance_scale: float = 0.03

    ###############################################################################
    # Cloud Feature Parameters
    ###############################################################################

    cloud_distance_scale: float = 0.05

    cloud_thickness_scale: float = 0.05

    cloud_slope_scale: float = 0.005


    def __post_init__(self) -> None:
        object.__setattr__(self, "_legacy_unprefixed_output", self.dtype is not None)
        dtype = self.float_dtype if self.dtype is None else self.dtype
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "float_dtype", dtype)
        validate_common_config(self)
        object.__setattr__(self, "float_dtype", self.dtype)
        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")

        try:
            int_dtype = np.dtype(self.int_dtype)
        except (TypeError, ValueError) as cause:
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

        tenkan_length = validate_positive_integer(
            "tenkan",
            self.tenkan if self.tenkan is not None else self.tenkan_length,
        )
        kijun_length = validate_positive_integer(
            "kijun",
            self.kijun if self.kijun is not None else self.kijun_length,
        )
        senkou_b_length = validate_positive_integer(
            "senkou",
            self.senkou if self.senkou is not None else self.senkou_b_length,
        )

        object.__setattr__(self, "tenkan_length", tenkan_length)
        object.__setattr__(self, "kijun_length", kijun_length)
        object.__setattr__(self, "senkou_b_length", senkou_b_length)

        periods = (tenkan_length, kijun_length, senkou_b_length)
        if periods != tuple(sorted(set(periods))):
            raise ValueError("tenkan, kijun, and senkou must be strictly increasing.")

        slope_window = validate_positive_integer("slope_window", self.slope_window)
        if slope_window < 2:
            raise ValueError("slope_window must be at least 2.")
        validate_positive_integer("persistence_cap", self.persistence_cap)

        for name in (
            "distance_scale",
            "cloud_distance_scale",
            "cloud_thickness_scale",
            "cloud_slope_scale",
        ):
            object.__setattr__(
                self,
                name,
                validate_positive_float(name, getattr(self, name)),
            )

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class IchimokuCache:

    # ------------------------------------------------------------------
    # Core lines
    # ------------------------------------------------------------------

    tenkan: pd.Series
    kijun: pd.Series

    # ------------------------------------------------------------------
    # Cloud visible at t
    # ------------------------------------------------------------------

    visible_senkou_a: pd.Series
    visible_senkou_b: pd.Series

    visible_cloud_top: pd.Series
    visible_cloud_bottom: pd.Series
    visible_cloud_mid: pd.Series
    visible_cloud_thickness: pd.Series

    # ------------------------------------------------------------------
    # Cloud projected from information known at t
    # ------------------------------------------------------------------

    leading_senkou_a: pd.Series
    leading_senkou_b: pd.Series

    leading_cloud_top: pd.Series
    leading_cloud_bottom: pd.Series
    leading_cloud_mid: pd.Series
    leading_cloud_thickness: pd.Series

    # ------------------------------------------------------------------
    # Causal Chikou reference
    # ------------------------------------------------------------------

    historical_close_kijun: pd.Series
    historical_high_kijun: pd.Series
    historical_low_kijun: pd.Series

    historical_cloud_top_kijun: pd.Series
    historical_cloud_bottom_kijun: pd.Series
    historical_cloud_mid_kijun: pd.Series

    # ------------------------------------------------------------------
    # Basic volatility/scale reference
    # ------------------------------------------------------------------

    price_range: pd.Series

    @property
    def senkou_a(self) -> pd.Series:
        """Backward-compatible alias for the causal leading Senkou A line."""
        return self.leading_senkou_a

    @property
    def senkou_b(self) -> pd.Series:
        """Backward-compatible alias for the causal leading Senkou B line."""
        return self.leading_senkou_b

    @property
    def chikou(self) -> pd.Series:
        """Backward-compatible alias for close shifted by the Kijun period."""
        return self.historical_close_kijun

###############################################################################
# Generator
###############################################################################

class IchimokuFeatures(BaseFeatureGenerator):
    def __init__(
        self,
        config: IchimokuConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, IchimokuConfig)
        
        feature_metadata = FeatureMetadata(
            name="IchimokuFeatures",
            category="ichimoku",
            description="Causal Ichimoku feature generator.",
            feature_prefix=self._config.feature_prefix,
            tags=("price", "trend", "ichimoku"),
        )

        super().__init__(
            metadata=feature_metadata,
            configuration=self._config,
        )

    ###############################################################################
    # Public API
    ###############################################################################

    @staticmethod
    def _binary_state(
        condition: pd.Series,
        *required: pd.Series,
    ) -> pd.Series:
        """Return a numeric 0/1 state while preserving unavailable inputs."""
        valid = pd.Series(True, index=condition.index)
        for series in required:
            valid &= series.notna()
        return condition.astype(np.float64).where(valid)

    @staticmethod
    def _all_states(*states: pd.Series) -> pd.Series:
        """Combine binary states without interpreting missing as ``False``."""
        matrix = pd.concat(states, axis=1)
        return matrix.eq(1.0).all(axis=1).astype(np.float64).where(
            matrix.notna().all(axis=1)
        )

    @staticmethod
    def _any_states(*states: pd.Series) -> pd.Series:
        """Combine alternative events while retaining unknown observations."""
        matrix = pd.concat(states, axis=1)
        return matrix.eq(1.0).any(axis=1).astype(np.float64).where(
            matrix.notna().all(axis=1)
        )

    @staticmethod
    def _state_run_length(state: pd.Series) -> pd.Series:
        """Count a binary state without manufacturing warm-up zeros."""
        return utils.consecutive_true_count(state.eq(1.0)).astype(np.float64).where(
            state.notna()
        )

    @staticmethod
    def _cross_state(
        left: pd.Series,
        right: pd.Series,
        *,
        above: bool,
    ) -> pd.Series:
        """Return a causal crossing event with explicit warm-up missingness."""
        event = (
            utils.cross_above(left, right)
            if above
            else utils.cross_below(left, right)
        )
        valid = (
            left.notna()
            & right.notna()
            & left.shift(1).notna()
            & right.shift(1).notna()
        )
        return event.astype(np.float64).where(valid)

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """
        Generate all Ichimoku features.
        """

        if not self._config.enabled:
            return df
                
        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        external_cache = get_shared_feature_cache(data, context)

        internal_cache = self._build_cache(data, external_cache)

        ###########################################################################
        # Feature Generation Iterations
        ###########################################################################

        data = self._line_features(data, external_cache, internal_cache)

        data = self._cloud_features(data, external_cache, internal_cache)

        data = self._tk_signal_features(data, internal_cache)

        data = self._price_cloud_features(data, external_cache, internal_cache)

        data = self._chikou_features(data, external_cache, internal_cache)

        data = self._time_features(data)

        data = self._intelligence_features(data)

        data = self.finalize_frame(data, source_columns)
        # ``dtype`` is the legacy direct-call contract, whose public column
        # names predate family prefixes. Keep that narrow compatibility alias
        # without changing the established default ICH_* feature set.
        prefixed_tenkan = self._feature_column_name("TenkanDistance")
        if self._config._legacy_unprefixed_output and prefixed_tenkan in data:
            data["TenkanDistance"] = data[prefixed_tenkan]
        return data

    ###############################################################################
    # Validation
    ###############################################################################

    ###############################################################################
    # Cache Builder
    ###############################################################################

    def _build_cache(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache | None = None,
    ) -> IchimokuCache:
        if external_cache is None:
            external_cache = get_shared_feature_cache(df)
        
        cache_dtype = self._config.float_dtype
        high = external_cache.high.astype(cache_dtype, copy=False)
        low = external_cache.low.astype(cache_dtype, copy=False)
        price = external_cache.close.astype(cache_dtype, copy=False)

        ###########################################################################
        # 1. Tenkan-sen
        #
        # Conversion Line:
        #
        #   (highest high + lowest low) / 2
        #
        # over the previous tenkan_length candles including the current candle.
        ###########################################################################

        tenkan = (
            (
                high.rolling(self._config.tenkan_length, min_periods=self._config.tenkan_length).max()
                + low.rolling(self._config.tenkan_length, min_periods=self._config.tenkan_length).min()
            )
            .div(2.0)
            .astype(cache_dtype)
        )

        ###########################################################################
        # 2. Kijun-sen
        #
        # Base Line:
        #
        #   (highest high + lowest low) / 2
        #
        # over kijun_length candles.
        ###########################################################################

        kijun = (
            (
                high.rolling(self._config.kijun_length, min_periods=self._config.kijun_length).max()
                + low.rolling(self._config.kijun_length, min_periods=self._config.kijun_length).min()
            )
            .div(2.0)
            .astype(cache_dtype)
        )

        ###########################################################################
        # 3. Leading Senkou Span A
        #
        # Calculated at candle t using only information known at candle t.
        #
        # Conventionally plotted kijun_length bars forward.
        ###########################################################################

        leading_senkou_a = ((tenkan + kijun) / 2.0).astype(cache_dtype)

        ###########################################################################
        # 4. Leading Senkou Span B
        #
        #   (52-period highest high + 52-period lowest low) / 2
        #
        # using the configured senkou_b_length.
        #
        # Like Span A, this is known at the current candle but conventionally
        # plotted kijun_length bars into the future.
        ###########################################################################

        leading_senkou_b = (
            (
                high.rolling(self._config.senkou_b_length, min_periods=self._config.senkou_b_length).max()
                + low.rolling(self._config.senkou_b_length, min_periods=self._config.senkou_b_length).min()
            )
            .div(2.0)
            .astype(cache_dtype)
        )

        ###########################################################################
        # 5. Visible Senkou Spans
        #
        # The cloud visible at candle t was calculated kijun_length candles ago.
        #
        # IMPORTANT:
        #
        #     shift(+kijun_length)
        #
        # is causal:
        #
        #     visible_span[t] = leading_span[t - kijun_length]
        #
        # No future information is introduced.
        ###########################################################################

        visible_senkou_a = leading_senkou_a.shift(self._config.kijun_length)

        visible_senkou_b = leading_senkou_b.shift(self._config.kijun_length)

        ###########################################################################
        # 6. Visible Cloud Geometry
        ###########################################################################

        visible_cloud_top = pd.concat(
            [
                visible_senkou_a,
                visible_senkou_b,
            ],
            axis=1,
        ).max(
            axis=1,
            skipna=False,
        )

        visible_cloud_bottom = pd.concat(
            [
                visible_senkou_a,
                visible_senkou_b,
            ],
            axis=1,
        ).min(
            axis=1,
            skipna=False,
        )

        visible_cloud_mid = (visible_senkou_a + visible_senkou_b) / 2.0

        visible_cloud_thickness = visible_cloud_top - visible_cloud_bottom

        ###########################################################################
        # 7. Leading / Projected Cloud Geometry
        ###########################################################################

        leading_cloud_top = pd.concat(
            [
                leading_senkou_a,
                leading_senkou_b,
            ],
            axis=1,
        ).max(
            axis=1,
            skipna=False,
        )

        leading_cloud_bottom = pd.concat(
            [
                leading_senkou_a,
                leading_senkou_b,
            ],
            axis=1,
        ).min(
            axis=1,
            skipna=False,
        )

        leading_cloud_mid = (leading_senkou_a + leading_senkou_b) / 2.0

        leading_cloud_thickness = leading_cloud_top - leading_cloud_bottom

        ###########################################################################
        # 8. Causal Chikou Reference
        #
        # Traditional Chikou:
        #
        #     today's Close plotted kijun_length bars backward
        #
        # For machine learning we must NOT generate:
        #
        #     close.shift(-kijun_length)
        #
        # because that would place future Close values into historical rows.
        #
        # Instead, for candle t we compare:
        #
        #     Close[t]
        #
        # against:
        #
        #     Close[t - kijun_length]
        #
        # which is entirely causal.
        ###########################################################################

        historical_close_kijun = price.shift(self._config.kijun_length)

        ###############################################################################
        # Historical references for causal Chikou interpretation
        ###############################################################################

        historical_high_kijun = high.shift(self._config.kijun_length)

        historical_low_kijun = low.shift(self._config.kijun_length)

        historical_cloud_top_kijun = visible_cloud_top.shift(self._config.kijun_length)

        historical_cloud_bottom_kijun = visible_cloud_bottom.shift(self._config.kijun_length)

        historical_cloud_mid_kijun = visible_cloud_mid.shift(self._config.kijun_length)

        ###########################################################################
        # 9. Basic Candle Range
        #
        # Useful later as a local scale/reference quantity.
        ###########################################################################

        price_range = high - low

        return IchimokuCache(
            tenkan=tenkan,
            kijun=kijun,

            visible_senkou_a=visible_senkou_a,
            visible_senkou_b=visible_senkou_b,

            visible_cloud_top=visible_cloud_top,
            visible_cloud_bottom=visible_cloud_bottom,
            visible_cloud_mid=visible_cloud_mid,
            visible_cloud_thickness=visible_cloud_thickness,

            leading_senkou_a=leading_senkou_a,
            leading_senkou_b=leading_senkou_b,

            leading_cloud_top=leading_cloud_top,
            leading_cloud_bottom=leading_cloud_bottom,
            leading_cloud_mid=leading_cloud_mid,
            leading_cloud_thickness=leading_cloud_thickness,

            historical_close_kijun=historical_close_kijun,
            historical_high_kijun=historical_high_kijun,
            historical_low_kijun=historical_low_kijun,
            historical_cloud_top_kijun=historical_cloud_top_kijun,
            historical_cloud_bottom_kijun=historical_cloud_bottom_kijun,
            historical_cloud_mid_kijun=historical_cloud_mid_kijun,

            price_range=price_range,
        )

    ###############################################################################
    # Utilities
    ###############################################################################

    @staticmethod
    def _distance_to_interval(
        value: pd.Series,
        lower: pd.Series,
        upper: pd.Series,
        reference: pd.Series,
    ) -> pd.Series:
        """
        Signed normalized distance from ``value`` to an interval.

        Returns
        -------
        pd.Series

            > 0
                value is above the interval.

            = 0
                value is inside the interval.

            < 0
                value is below the interval.

        Notes
        -----
        The distance is normalized by ``reference`` so that the result
        is comparable across stocks with different price levels.
        """

        denominator = reference.abs() + EPS

        distance_above = (value - upper) / denominator

        distance_below = (value - lower) / denominator

        result = np.where(
            value > upper,
            distance_above,
            np.where(
                value < lower,
                distance_below,
                0.0,
            ),
        )

        return pd.Series(
            result,
            index=value.index,
            dtype=np.float64,
        ).where(value.notna() & lower.notna() & upper.notna() & reference.notna())

    ###############################################################################
    # Iteration 2
    # Core Line / Price Geometry
    ###############################################################################

    def _line_features(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate core Tenkan/Kijun geometry and dynamics features.

        Feature groups
        --------------
        Price relative to lines
            TenkanDistance
            KijunDistance

        Tenkan/Kijun geometry
            TKSpread
            TKCenterDistance
            TKRelativeWidth
            PriceInsideTKZone

        Directional state
            PriceAboveTenkan
            PriceAboveKijun
            TenkanAboveKijun

        Dynamics
            TenkanSlope
            KijunSlope
            TKSpreadSlope
            TenkanAcceleration
            KijunAcceleration

        Parameters
        ----------
        df
            Working DataFrame.

        cache
            Causal Ichimoku cache produced by _build_cache().

        Returns
        -------
        pd.DataFrame
            DataFrame containing the newly generated Ichimoku features.
        """

        close = external_cache.close
        tenkan = internal_cache.tenkan
        kijun = internal_cache.kijun

        ###########################################################################
        # 1. Price -> Tenkan normalized distance
        #
        # Positive:
        #     Close above Tenkan
        #
        # Negative:
        #     Close below Tenkan
        ###########################################################################

        tenkan_distance_raw = utils.relative_difference(
            close,
            tenkan,
            close,
        )

        tenkan_distance = utils.signed_tanh(
            tenkan_distance_raw,
            scale=self._config.distance_scale,
        )

        self._add_feature(
            df=df,
            name="TenkanDistance",
            values=tenkan_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 2. Price -> Kijun normalized distance
        ###########################################################################

        kijun_distance_raw = utils.relative_difference(
            close,
            kijun,
            close,
        )

        kijun_distance = utils.signed_tanh(
            kijun_distance_raw,
            scale=self._config.distance_scale,
        )

        self._add_feature(
            df=df,
            name="KijunDistance",
            values=kijun_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 3. Tenkan-Kijun spread
        #
        # Positive:
        #     Tenkan > Kijun
        #
        # Negative:
        #     Tenkan < Kijun
        ###########################################################################

        tk_spread_raw = utils.relative_difference(
            tenkan,
            kijun,
            close,
        )

        tk_spread = utils.signed_tanh(
            tk_spread_raw,
            scale=self._config.distance_scale,
        )

        self._add_feature(
            df=df,
            name="TKSpread",
            values=tk_spread,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 4. Price relative to TK center
        #
        # TK center gives a useful equilibrium reference between the fast
        # and slow Ichimoku lines.
        ###########################################################################

        tk_center = (tenkan + kijun) / 2.0

        tk_center_distance_raw = utils.relative_difference(
            close,
            tk_center,
            close,
        )

        tk_center_distance = utils.signed_tanh(
            tk_center_distance_raw,
            scale=self._config.distance_scale,
        )

        self._add_feature(
            df=df,
            name="TKCenterDistance",
            values=tk_center_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 5. Relative width of TK zone
        #
        # Unlike TKSpread this feature ignores direction and measures structural
        # separation between the two lines.
        #
        # Range after tanh:
        #     [0, 1)
        ###########################################################################

        tk_relative_width_raw = (tenkan - kijun).abs() / (close.abs() + EPS)

        tk_relative_width = pd.Series(
            np.tanh(
                tk_relative_width_raw.to_numpy(dtype=np.float64)
                / self._config.distance_scale
            ),
            index=df.index,
        )

        self._add_feature(
            df=df,
            name="TKRelativeWidth",
            values=tk_relative_width,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 6. Price inside Tenkan-Kijun zone
        #
        # This identifies cases where price is trapped between the two lines.
        ###########################################################################

        tk_top = pd.concat(
            [
                tenkan,
                kijun,
            ],
            axis=1,
        ).max(
            axis=1,
            skipna=False,
        )

        tk_bottom = pd.concat(
            [
                tenkan,
                kijun,
            ],
            axis=1,
        ).min(
            axis=1,
            skipna=False,
        )

        price_inside_tk_zone = self._binary_state(
            (close >= tk_bottom) & (close <= tk_top), close, tk_bottom, tk_top
        )

        self._add_feature(
            df=df,
            name="PriceInsideTKZone",
            values=price_inside_tk_zone,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 7. Price above Tenkan
        ###########################################################################

        price_above_tenkan = self._binary_state(close > tenkan, close, tenkan)

        self._add_feature(
            df=df,
            name="PriceAboveTenkan",
            values=price_above_tenkan,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 8. Price above Kijun
        ###########################################################################

        price_above_kijun = self._binary_state(close > kijun, close, kijun)

        self._add_feature(
            df=df,
            name="PriceAboveKijun",
            values=price_above_kijun,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 9. Tenkan above Kijun
        ###########################################################################

        tenkan_above_kijun = self._binary_state(tenkan > kijun, tenkan, kijun)

        self._add_feature(
            df=df,
            name="TenkanAboveKijun",
            values=tenkan_above_kijun,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 10. Tenkan normalized slope
        #
        # First calculate rolling regression slope.
        # Then normalize by current Close rather than raw line value.
        ###########################################################################

        tenkan_slope_raw = utils.rolling_slope(
            tenkan,
            window=self._config.slope_window,
        )

        tenkan_slope_normalized = tenkan_slope_raw / (close.abs() + EPS)

        tenkan_slope = utils.signed_tanh(
            tenkan_slope_normalized,
            scale=0.005,
        )

        self._add_feature(
            df=df,
            name="TenkanSlope",
            values=tenkan_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 11. Kijun normalized slope
        ###########################################################################

        kijun_slope_raw = utils.rolling_slope(
            kijun,
            window=self._config.slope_window,
        )

        kijun_slope_normalized = kijun_slope_raw / (close.abs() + EPS)

        kijun_slope = utils.signed_tanh(
            kijun_slope_normalized,
            scale=0.005,
        )

        self._add_feature(
            df=df,
            name="KijunSlope",
            values=kijun_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 12. TK spread slope
        #
        # Detects whether Tenkan and Kijun are separating or converging.
        #
        # Positive:
        #     TK spread becoming more bullish.
        #
        # Negative:
        #     TK spread becoming more bearish.
        ###########################################################################

        tk_spread_series = tenkan - kijun

        tk_spread_slope_raw = utils.rolling_slope(
            tk_spread_series,
            window=self._config.slope_window,
        )

        tk_spread_slope_normalized = tk_spread_slope_raw / (close.abs() + EPS)

        tk_spread_slope = utils.signed_tanh(
            tk_spread_slope_normalized,
            scale=0.005,
        )

        self._add_feature(
            df=df,
            name="TKSpreadSlope",
            values=tk_spread_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 13. Tenkan acceleration
        #
        # We intentionally retrieve TenkanSlope through BaseFeatureGenerator,
        # rather than directly referencing the prefixed DataFrame column.
        ###########################################################################

        tenkan_slope_feature = self._get_feature(
            df,
            "TenkanSlope",
        )

        tenkan_acceleration = tenkan_slope_feature.diff()

        tenkan_acceleration = utils.signed_tanh(
            tenkan_acceleration,
            scale=0.25,
        )

        self._add_feature(
            df=df,
            name="TenkanAcceleration",
            values=tenkan_acceleration,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 14. Kijun acceleration
        ###########################################################################

        kijun_slope_feature = self._get_feature(
            df,
            "KijunSlope",
        )

        kijun_acceleration = kijun_slope_feature.diff()

        kijun_acceleration = utils.signed_tanh(
            kijun_acceleration,
            scale=0.25,
        )

        self._add_feature(
            df=df,
            name="KijunAcceleration",
            values=kijun_acceleration,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 3
    # Cloud Structure
    ###############################################################################

    def _cloud_features(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate visible and leading Ichimoku cloud features.

        The feature set is divided into four groups:

        1. Visible cloud geometry
        2. Leading cloud geometry
        3. Price/cloud positional state
        4. Cloud evolution and transition

        All continuous price-dependent quantities are normalized and,
        where appropriate, smoothly compressed.

        No future price information is used.
        """

        close = external_cache.close

        ###########################################################################
        # PART A
        # Visible Cloud Geometry
        ###########################################################################

        ###########################################################################
        # 1. Visible Cloud Thickness
        #
        # Measures structural thickness of the currently visible Kumo.
        #
        # 0 -> very thin cloud
        # 1 -> very thick relative to price
        ###########################################################################

        visible_thickness_raw = utils.safe_ratio(internal_cache.visible_cloud_thickness, close)

        visible_thickness = utils.signed_tanh(
            visible_thickness_raw,
            scale=self._config.cloud_thickness_scale,
        )

        self._add_feature(
            df=df,
            name="VisibleCloudThickness",
            values=visible_thickness,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Visible Cloud Bias
        #
        # Span A > Span B -> bullish cloud
        # Span A < Span B -> bearish cloud
        #
        # Unlike a binary flag, magnitude is retained.
        ###########################################################################

        visible_bias_raw = utils.relative_difference(
            internal_cache.visible_senkou_a,
            internal_cache.visible_senkou_b,
            close,
        )

        visible_bias = utils.signed_tanh(
            visible_bias_raw,
            scale=self._config.cloud_thickness_scale,
        )

        self._add_feature(
            df=df,
            name="VisibleCloudBias",
            values=visible_bias,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 3. Price relative to visible cloud midpoint
        ###########################################################################

        visible_mid_distance_raw = utils.relative_difference(
            close,
            internal_cache.visible_cloud_mid,
            close,
        )

        visible_mid_distance = utils.signed_tanh(
            visible_mid_distance_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="VisibleCloudMidDistance",
            values=visible_mid_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 4. Distance to visible Kumo boundary
        #
        # Above cloud  -> positive
        # Inside cloud -> zero
        # Below cloud  -> negative
        ###########################################################################

        visible_edge_distance_raw = self._distance_to_interval(
            value=close,
            lower=internal_cache.visible_cloud_bottom,
            upper=internal_cache.visible_cloud_top,
            reference=close,
        )

        visible_edge_distance = utils.signed_tanh(
            visible_edge_distance_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="VisibleCloudEdgeDistance",
            values=visible_edge_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 5. Continuous Price Position within/around Cloud
        #
        # Unlike EdgeDistance, this remains informative while price is inside
        # the cloud.
        #
        # Approximately:
        #
        #     0    -> cloud midpoint
        #
        #     +0.5 -> cloud upper edge
        #
        #     -0.5 -> cloud lower edge
        #
        # Values outside cloud continue beyond +/-0.5 before tanh compression.
        ###########################################################################

        visible_half_width = internal_cache.visible_cloud_thickness / 2.0

        visible_position_raw = (close - internal_cache.visible_cloud_mid) / (
            visible_half_width.abs() + close.abs() * 1e-6 + EPS
        )

        visible_position = utils.signed_tanh(
            visible_position_raw,
            scale=2.0,
        )

        self._add_feature(
            df=df,
            name="VisibleCloudPosition",
            values=visible_position,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 6. Price Above Visible Cloud
        ###########################################################################

        price_above_visible = self._binary_state(
            close > internal_cache.visible_cloud_top,
            close,
            internal_cache.visible_cloud_top,
        )

        self._add_feature(
            df=df,
            name="PriceAboveVisibleCloud",
            values=price_above_visible,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 7. Price Below Visible Cloud
        ###########################################################################

        price_below_visible = self._binary_state(
            close < internal_cache.visible_cloud_bottom,
            close,
            internal_cache.visible_cloud_bottom,
        )

        self._add_feature(
            df=df,
            name="PriceBelowVisibleCloud",
            values=price_below_visible,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 8. Price Inside Visible Cloud
        ###########################################################################

        price_inside_visible = self._binary_state(
            (close >= internal_cache.visible_cloud_bottom)
            & (close <= internal_cache.visible_cloud_top),
            close,
            internal_cache.visible_cloud_bottom,
            internal_cache.visible_cloud_top,
        )

        self._add_feature(
            df=df,
            name="PriceInsideVisibleCloud",
            values=price_inside_visible,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 9. Visible Cloud Midpoint Slope
        ###########################################################################

        visible_mid_slope_raw = utils.rolling_slope(
            internal_cache.visible_cloud_mid,
            window=self._config.slope_window,
        )

        visible_mid_slope_normalized = visible_mid_slope_raw / (close.abs() + EPS)

        visible_mid_slope = utils.signed_tanh(
            visible_mid_slope_normalized,
            scale=self._config.cloud_slope_scale,
        )

        self._add_feature(
            df=df,
            name="VisibleCloudSlope",
            values=visible_mid_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 10. Visible Span A Slope
        ###########################################################################

        visible_a_slope_raw = utils.rolling_slope(
            internal_cache.visible_senkou_a,
            window=self._config.slope_window,
        )

        visible_a_slope_normalized = visible_a_slope_raw / (close.abs() + EPS)

        visible_a_slope = utils.signed_tanh(
            visible_a_slope_normalized,
            scale=self._config.cloud_slope_scale,
        )

        self._add_feature(
            df=df,
            name="VisibleSpanASlope",
            values=visible_a_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 11. Visible Span B Slope
        ###########################################################################

        visible_b_slope_raw = utils.rolling_slope(
            internal_cache.visible_senkou_b,
            window=self._config.slope_window,
        )

        visible_b_slope_normalized = visible_b_slope_raw / (close.abs() + EPS)

        visible_b_slope = utils.signed_tanh(
            visible_b_slope_normalized,
            scale=self._config.cloud_slope_scale,
        )

        self._add_feature(
            df=df,
            name="VisibleSpanBSlope",
            values=visible_b_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART B
        # Leading / Projected Cloud Geometry
        ###########################################################################

        ###########################################################################
        # 12. Leading Cloud Thickness
        ###########################################################################

        leading_thickness_raw = internal_cache.leading_cloud_thickness / (close.abs() + EPS)

        leading_thickness = utils.signed_tanh(
            leading_thickness_raw,
            scale=self._config.cloud_thickness_scale,
        )

        self._add_feature(
            df=df,
            name="LeadingCloudThickness",
            values=leading_thickness,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 13. Leading Cloud Bias
        #
        # This is one of the most important forward-structure Ichimoku features.
        #
        # It does NOT use future market observations.
        ###########################################################################

        leading_bias_raw = utils.relative_difference(
            internal_cache.leading_senkou_a,
            internal_cache.leading_senkou_b,
            close,
        )

        leading_bias = utils.signed_tanh(
            leading_bias_raw,
            scale=self._config.cloud_thickness_scale,
        )

        self._add_feature(
            df=df,
            name="LeadingCloudBias",
            values=leading_bias,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 14. Price relative to projected cloud midpoint
        ###########################################################################

        leading_mid_distance_raw = utils.relative_difference(
            close,
            internal_cache.leading_cloud_mid,
            close,
        )

        leading_mid_distance = utils.signed_tanh(
            leading_mid_distance_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="LeadingCloudMidDistance",
            values=leading_mid_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 15. Leading cloud midpoint slope
        ###########################################################################

        leading_mid_slope_raw = utils.rolling_slope(
            internal_cache.leading_cloud_mid,
            window=self._config.slope_window,
        )

        leading_mid_slope_normalized = leading_mid_slope_raw / (close.abs() + EPS)

        leading_mid_slope = utils.signed_tanh(
            leading_mid_slope_normalized,
            scale=self._config.cloud_slope_scale,
        )

        self._add_feature(
            df=df,
            name="LeadingCloudSlope",
            values=leading_mid_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 16. Leading Span A slope
        ###########################################################################

        leading_a_slope_raw = utils.rolling_slope(
            internal_cache.leading_senkou_a,
            window=self._config.slope_window,
        )

        leading_a_slope_normalized = leading_a_slope_raw / (close.abs() + EPS)

        leading_a_slope = utils.signed_tanh(
            leading_a_slope_normalized,
            scale=self._config.cloud_slope_scale,
        )

        self._add_feature(
            df=df,
            name="LeadingSpanASlope",
            values=leading_a_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 17. Leading Span B slope
        ###########################################################################

        leading_b_slope_raw = utils.rolling_slope(
            internal_cache.leading_senkou_b,
            window=self._config.slope_window,
        )

        leading_b_slope_normalized = leading_b_slope_raw / (close.abs() + EPS)

        leading_b_slope = utils.signed_tanh(
            leading_b_slope_normalized,
            scale=self._config.cloud_slope_scale,
        )

        self._add_feature(
            df=df,
            name="LeadingSpanBSlope",
            values=leading_b_slope,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 18. Leading Cloud Bullish State
        ###########################################################################

        leading_bullish = self._binary_state(
            internal_cache.leading_senkou_a > internal_cache.leading_senkou_b,
            internal_cache.leading_senkou_a,
            internal_cache.leading_senkou_b,
        )

        self._add_feature(
            df=df,
            name="LeadingCloudBullish",
            values=leading_bullish,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # PART C
        # Cloud Evolution
        ###########################################################################

        ###########################################################################
        # Retrieve generated cloud features through BaseFeatureGenerator.
        ###########################################################################

        cloud_features = self._get_features(
            df,
            [
                "VisibleCloudThickness",
                "VisibleCloudBias",
                "VisibleCloudSlope",
                "LeadingCloudThickness",
                "LeadingCloudBias",
                "LeadingCloudSlope",
            ],
        )

        visible_thickness_feature = cloud_features[self._feature_column_name("VisibleCloudThickness")]

        visible_bias_feature = cloud_features[self._feature_column_name("VisibleCloudBias")]

        visible_slope_feature = cloud_features[self._feature_column_name("VisibleCloudSlope")]

        leading_thickness_feature = cloud_features[self._feature_column_name("LeadingCloudThickness")]

        leading_bias_feature = cloud_features[self._feature_column_name("LeadingCloudBias")]

        leading_slope_feature = cloud_features[self._feature_column_name("LeadingCloudSlope")]

        ###########################################################################
        # 19. Cloud Bias Transition
        #
        # Positive:
        #     projected cloud is more bullish than visible cloud
        #
        # Negative:
        #     projected cloud is more bearish
        ###########################################################################

        cloud_bias_transition = leading_bias_feature - visible_bias_feature

        cloud_bias_transition = utils.signed_tanh(
            cloud_bias_transition,
            scale=0.50,
        )

        self._add_feature(
            df=df,
            name="CloudBiasTransition",
            values=cloud_bias_transition,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 20. Cloud Thickness Transition
        #
        # Positive:
        #     future/projection cloud becoming structurally thicker
        #
        # Negative:
        #     future cloud becoming thinner
        ###########################################################################

        thickness_transition = leading_thickness_feature - visible_thickness_feature

        self._add_feature(
            df=df,
            name="CloudThicknessTransition",
            values=thickness_transition.clip(
                -1.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 21. Cloud Slope Transition
        #
        # Captures projected trend direction relative to visible cloud direction.
        ###########################################################################

        slope_transition = leading_slope_feature - visible_slope_feature

        slope_transition = utils.signed_tanh(
            slope_transition,
            scale=0.50,
        )

        self._add_feature(
            df=df,
            name="CloudSlopeTransition",
            values=slope_transition,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 22. Projected Cloud Vertical Shift
        #
        # Measures how much the projected Kumo midpoint has moved relative to the
        # currently visible Kumo midpoint.
        ###########################################################################

        cloud_projection_shift_raw = utils.relative_difference(
            internal_cache.leading_cloud_mid,
            internal_cache.visible_cloud_mid,
            close,
        )

        cloud_projection_shift = utils.signed_tanh(
            cloud_projection_shift_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="CloudProjectionShift",
            values=cloud_projection_shift,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 23. Cloud Regime Agreement
        #
        # +1:
        #     visible and projected clouds both bullish or both bearish
        #
        # -1:
        #     they have opposite bias
        #
        # 0:
        #     one of the clouds is exactly neutral
        ###########################################################################

        cloud_regime_agreement = np.sign(visible_bias_feature) * np.sign(
            leading_bias_feature
        )

        self._add_feature(
            df=df,
            name="CloudRegimeAgreement",
            values=cloud_regime_agreement,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1, 1),
        )

        ###########################################################################
        # 24. Leading Cloud Twist Event
        #
        # Detects a new crossing between projected Senkou A and B.
        #
        # This is causal because both leading spans are calculated using only
        # current and historical data.
        ###########################################################################

        leading_twist_bullish = self._cross_state(
            internal_cache.leading_senkou_a,
            internal_cache.leading_senkou_b,
            above=True,
        )

        self._add_feature(
            df=df,
            name="LeadingCloudBullishTwist",
            values=leading_twist_bullish,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 25. Bearish projected twist
        ###########################################################################

        leading_twist_bearish = self._cross_state(
            internal_cache.leading_senkou_a,
            internal_cache.leading_senkou_b,
            above=False,
        )

        self._add_feature(
            df=df,
            name="LeadingCloudBearishTwist",
            values=leading_twist_bearish,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        return df

    ###############################################################################
    # Iteration 4
    # Tenkan-Kijun Signal Engine
    ###############################################################################

    def _tk_signal_features(
        self,
        df: pd.DataFrame,
        internal_cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate Tenkan-Kijun signal features.

        Feature groups
        --------------
        Cross events
            TKBullishCross
            TKBearishCross

        Cross strength
            TKCrossStrength
            TKCrossMomentum

        Cross location
            TKBullishCrossAboveCloud
            TKBullishCrossInsideCloud
            TKBullishCrossBelowCloud
            TKBearishCrossAboveCloud
            TKBearishCrossInsideCloud
            TKBearishCrossBelowCloud

        Structural agreement
            TKCloudAgreement
            TKDirectionalAgreement

        Cross quality
            TKBullishCrossQuality
            TKBearishCrossQuality
        """

        tenkan = internal_cache.tenkan
        kijun = internal_cache.kijun

        ###########################################################################
        # Retrieve previously generated features
        ###########################################################################

        previous = self._get_features(
            df,
            [
                "TKSpread",
                "TKSpreadSlope",
                "TenkanAboveKijun",
                "VisibleCloudBias",
                "PriceAboveVisibleCloud",
                "PriceBelowVisibleCloud",
                "PriceInsideVisibleCloud",
                "VisibleCloudThickness",
            ],
        )

        tk_spread = previous[self._feature_column_name("TKSpread")]

        tk_spread_slope = previous[self._feature_column_name("TKSpreadSlope")]

        tenkan_above_kijun = previous[self._feature_column_name("TenkanAboveKijun")]

        visible_cloud_bias = previous[self._feature_column_name("VisibleCloudBias")]

        price_above_cloud = previous[self._feature_column_name("PriceAboveVisibleCloud")]

        price_below_cloud = previous[self._feature_column_name("PriceBelowVisibleCloud")]

        price_inside_cloud = previous[self._feature_column_name("PriceInsideVisibleCloud")]

        visible_cloud_thickness = previous[self._feature_column_name("VisibleCloudThickness")]

        ###########################################################################
        # 1. Bullish TK Cross Event
        ###########################################################################

        bullish_cross = self._cross_state(
            tenkan,
            kijun,
            above=True,
        )

        self._add_feature(
            df=df,
            name="TKBullishCross",
            values=bullish_cross,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 2. Bearish TK Cross Event
        ###########################################################################

        bearish_cross = self._cross_state(
            tenkan,
            kijun,
            above=False,
        )

        self._add_feature(
            df=df,
            name="TKBearishCross",
            values=bearish_cross,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 3. TK Cross Strength
        #
        # Uses the already-normalized TKSpread.
        #
        # Positive:
        #     bullish separation
        #
        # Negative:
        #     bearish separation
        ###########################################################################

        tk_cross_strength = tk_spread.astype(np.float64)

        self._add_feature(
            df=df,
            name="TKCrossStrength",
            values=tk_cross_strength,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 4. TK Cross Momentum
        #
        # Measures whether the TK relationship is strengthening or weakening.
        ###########################################################################

        tk_cross_momentum = tk_spread_slope.astype(np.float64)

        self._add_feature(
            df=df,
            name="TKCrossMomentum",
            values=tk_cross_momentum,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 5. Bullish Cross Above Cloud
        ###########################################################################

        bullish_cross_above = self._all_states(bullish_cross, price_above_cloud)

        self._add_feature(
            df=df,
            name="TKBullishCrossAboveCloud",
            values=bullish_cross_above,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 6. Bullish Cross Inside Cloud
        ###########################################################################

        bullish_cross_inside = self._all_states(bullish_cross, price_inside_cloud)

        self._add_feature(
            df=df,
            name="TKBullishCrossInsideCloud",
            values=bullish_cross_inside,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 7. Bullish Cross Below Cloud
        ###########################################################################

        bullish_cross_below = self._all_states(bullish_cross, price_below_cloud)

        self._add_feature(
            df=df,
            name="TKBullishCrossBelowCloud",
            values=bullish_cross_below,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 8. Bearish Cross Above Cloud
        ###########################################################################

        bearish_cross_above = self._all_states(bearish_cross, price_above_cloud)

        self._add_feature(
            df=df,
            name="TKBearishCrossAboveCloud",
            values=bearish_cross_above,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 9. Bearish Cross Inside Cloud
        ###########################################################################

        bearish_cross_inside = self._all_states(bearish_cross, price_inside_cloud)

        self._add_feature(
            df=df,
            name="TKBearishCrossInsideCloud",
            values=bearish_cross_inside,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 10. Bearish Cross Below Cloud
        ###########################################################################

        bearish_cross_below = self._all_states(bearish_cross, price_below_cloud)

        self._add_feature(
            df=df,
            name="TKBearishCrossBelowCloud",
            values=bearish_cross_below,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 11. TK / Cloud Agreement
        #
        # +1:
        #     bullish TK + bullish cloud
        #     or bearish TK + bearish cloud
        #
        # -1:
        #     TK and cloud disagree
        #
        # 0:
        #     cloud is neutral / undefined
        ###########################################################################

        tk_direction = pd.Series(
            np.where(tenkan_above_kijun > 0, 1.0, -1.0), index=df.index
        ).where(tenkan_above_kijun.notna())

        cloud_direction = np.sign(visible_cloud_bias.to_numpy(dtype=np.float64))

        tk_cloud_agreement = tk_direction * cloud_direction

        self._add_feature(
            df=df,
            name="TKCloudAgreement",
            values=pd.Series(
                tk_cloud_agreement,
                index=df.index,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 12. Directional Agreement
        #
        # Combines:
        #
        # TK direction
        # Price position vs cloud
        #
        # +1 -> coherent bullish structure
        # -1 -> coherent bearish structure
        #  0 -> mixed / neutral
        ###########################################################################

        price_cloud_direction = pd.Series(np.where(
            price_above_cloud > 0,
            1.0,
            np.where(
                price_below_cloud > 0,
                -1.0,
                0.0,
            ),
        ), index=df.index).where(price_above_cloud.notna() & price_below_cloud.notna())

        tk_directional_agreement = tk_direction * price_cloud_direction

        self._add_feature(
            df=df,
            name="TKDirectionalAgreement",
            values=pd.Series(
                tk_directional_agreement,
                index=df.index,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 13. Bullish TK Cross Quality
        #
        # A strong bullish cross is preferred when:
        #
        # - the cross just occurred,
        # - price is above the visible cloud,
        # - visible cloud is bullish,
        # - cloud is structurally meaningful,
        # - TK separation is increasing bullishly.
        ###########################################################################

        bullish_location_score = np.where(
            price_above_cloud > 0,
            1.0,
            np.where(
                price_inside_cloud > 0,
                0.5,
                0.0,
            ),
        )

        bullish_cloud_score = (
            visible_cloud_bias.clip(lower=0.0)
        ) * visible_cloud_thickness

        bullish_momentum_score = tk_spread_slope.clip(lower=0.0)

        bullish_quality = (
            0.40 * bullish_location_score
            + 0.30 * bullish_cloud_score
            + 0.30 * bullish_momentum_score
        )

        bullish_quality = bullish_quality * bullish_cross.astype(np.float64)

        self._add_feature(
            df=df,
            name="TKBullishCrossQuality",
            values=bullish_quality.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 14. Bearish TK Cross Quality
        #
        # Symmetric bearish formulation.
        ###########################################################################

        bearish_location_score = np.where(
            price_below_cloud > 0,
            1.0,
            np.where(
                price_inside_cloud > 0,
                0.5,
                0.0,
            ),
        )

        bearish_cloud_score = (
            -visible_cloud_bias.clip(upper=0.0)
        ) * visible_cloud_thickness

        bearish_momentum_score = -tk_spread_slope.clip(upper=0.0)

        bearish_quality = (
            0.40 * bearish_location_score
            + 0.30 * bearish_cloud_score
            + 0.30 * bearish_momentum_score
        )

        bearish_quality = bearish_quality * bearish_cross.astype(np.float64)

        self._add_feature(
            df=df,
            name="TKBearishCrossQuality",
            values=bearish_quality.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 5
    # Price / Kumo Breakout Engine
    ###############################################################################

    def _price_cloud_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
        internal_cache: IchimokuCache
    ) -> pd.DataFrame:
        """
        Generate price-vs-Kumo breakout and rejection features.

        Feature groups
        --------------
        Breakout events
            KumoBullishBreakout
            KumoBearishBreakout

        Breakout geometry
            KumoBreakoutStrength
            KumoBreakoutVelocity

        Confirmation
            BullishBreakoutTKConfirmed
            BearishBreakoutTKConfirmed
            BullishBreakoutCloudConfirmed
            BearishBreakoutCloudConfirmed

        Rejection
            UpperCloudRejection
            LowerCloudRejection
            CloudRejectionStrength

        Breakout quality
            BullishKumoBreakoutQuality
            BearishKumoBreakoutQuality
        """

        close = cache.close

        ###########################################################################
        # Retrieve previously generated features
        ###########################################################################

        features = self._get_features(
            df,
            [
                "VisibleCloudEdgeDistance",
                "VisibleCloudThickness",
                "VisibleCloudBias",
                "VisibleCloudSlope",
                "PriceAboveVisibleCloud",
                "PriceBelowVisibleCloud",
                "TKSpread",
                "TKSpreadSlope",
                "LeadingCloudBias",
                "CloudBiasTransition",
            ],
        )

        cloud_edge_distance = features[self._feature_column_name("VisibleCloudEdgeDistance")]

        cloud_thickness = features[self._feature_column_name("VisibleCloudThickness")]

        visible_cloud_bias = features[self._feature_column_name("VisibleCloudBias")]

        visible_cloud_slope = features[self._feature_column_name("VisibleCloudSlope")]

        price_above_cloud = features[self._feature_column_name("PriceAboveVisibleCloud")]

        price_below_cloud = features[self._feature_column_name("PriceBelowVisibleCloud")]

        tk_spread = features[self._feature_column_name("TKSpread")]

        tk_spread_slope = features[self._feature_column_name("TKSpreadSlope")]

        leading_cloud_bias = features[self._feature_column_name("LeadingCloudBias")]

        cloud_bias_transition = features[self._feature_column_name("CloudBiasTransition")]

        ###########################################################################
        # PART A
        # Fresh Kumo Breakout Events
        ###########################################################################

        ###########################################################################
        # 1. Bullish Kumo Breakout
        #
        # Current price is above cloud, but previous candle was not.
        #
        # This detects a fresh transition rather than persistent above-cloud state.
        ###########################################################################

        bullish_breakout = self._binary_state(
            (price_above_cloud == 1.0) & (price_above_cloud.shift(1) == 0.0),
            price_above_cloud,
            price_above_cloud.shift(1),
        )

        self._add_feature(
            df=df,
            name="KumoBullishBreakout",
            values=bullish_breakout,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 2. Bearish Kumo Breakout
        ###########################################################################

        bearish_breakout = self._binary_state(
            (price_below_cloud == 1.0) & (price_below_cloud.shift(1) == 0.0),
            price_below_cloud,
            price_below_cloud.shift(1),
        )

        self._add_feature(
            df=df,
            name="KumoBearishBreakout",
            values=bearish_breakout,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # PART B
        # Breakout Geometry
        ###########################################################################

        ###########################################################################
        # 3. Kumo Breakout Strength
        #
        # Uses normalized signed distance from cloud boundary.
        #
        # Positive:
        #     price above cloud
        #
        # Negative:
        #     price below cloud
        #
        # Zero:
        #     price inside cloud
        ###########################################################################

        kumo_breakout_strength = cloud_edge_distance.astype(np.float64)

        self._add_feature(
            df=df,
            name="KumoBreakoutStrength",
            values=kumo_breakout_strength,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 4. Kumo Breakout Velocity
        #
        # Measures how quickly price is moving away from / toward the cloud edge.
        #
        # Positive:
        #     breakout structure becoming more bullish
        #
        # Negative:
        #     becoming more bearish
        ###########################################################################

        kumo_breakout_velocity_raw = cloud_edge_distance - cloud_edge_distance.shift(1)

        kumo_breakout_velocity = utils.signed_tanh(
            kumo_breakout_velocity_raw,
            scale=0.25,
        )

        self._add_feature(
            df=df,
            name="KumoBreakoutVelocity",
            values=kumo_breakout_velocity,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 5. Distance Expansion
        #
        # Measures whether absolute separation from cloud is increasing.
        ###########################################################################

        distance_expansion_raw = (
            cloud_edge_distance.abs() - cloud_edge_distance.shift(1).abs()
        )

        distance_expansion = utils.signed_tanh(
            distance_expansion_raw,
            scale=0.25,
        )

        self._add_feature(
            df=df,
            name="KumoDistanceExpansion",
            values=distance_expansion,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART C
        # TK Confirmation
        ###########################################################################

        ###########################################################################
        # 6. Bullish Breakout confirmed by TK structure
        ###########################################################################

        bullish_tk_confirmed = self._binary_state(
            (bullish_breakout == 1.0) & (tk_spread > 0.0) & (tk_spread_slope >= 0.0),
            bullish_breakout,
            tk_spread,
            tk_spread_slope,
        )

        self._add_feature(
            df=df,
            name="BullishBreakoutTKConfirmed",
            values=bullish_tk_confirmed,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 7. Bearish Breakout confirmed by TK structure
        ###########################################################################

        bearish_tk_confirmed = self._binary_state(
            (bearish_breakout == 1.0) & (tk_spread < 0.0) & (tk_spread_slope <= 0.0),
            bearish_breakout,
            tk_spread,
            tk_spread_slope,
        )

        self._add_feature(
            df=df,
            name="BearishBreakoutTKConfirmed",
            values=bearish_tk_confirmed,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # PART D
        # Cloud Confirmation
        ###########################################################################

        ###########################################################################
        # 8. Bullish breakout confirmed by visible + leading cloud
        ###########################################################################

        bullish_cloud_confirmed = self._binary_state(
            (bullish_breakout == 1.0)
            & (visible_cloud_bias > 0.0)
            & (leading_cloud_bias > 0.0),
            bullish_breakout,
            visible_cloud_bias,
            leading_cloud_bias,
        )

        self._add_feature(
            df=df,
            name="BullishBreakoutCloudConfirmed",
            values=bullish_cloud_confirmed,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 9. Bearish breakout confirmed by visible + leading cloud
        ###########################################################################

        bearish_cloud_confirmed = self._binary_state(
            (bearish_breakout == 1.0)
            & (visible_cloud_bias < 0.0)
            & (leading_cloud_bias < 0.0),
            bearish_breakout,
            visible_cloud_bias,
            leading_cloud_bias,
        )

        self._add_feature(
            df=df,
            name="BearishBreakoutCloudConfirmed",
            values=bearish_cloud_confirmed,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # PART E
        # Cloud Edge Rejection
        ###########################################################################

        ###########################################################################
        # 10. Upper Cloud Rejection
        #
        # Candle penetrates/reaches upper Kumo boundary but closes below it.
        #
        # Uses High for interaction and Close for rejection.
        ###########################################################################

        upper_cloud_rejection = self._binary_state(
            (cache.high >= internal_cache.visible_cloud_top)
            & (close < internal_cache.visible_cloud_top),
            cache.high,
            close,
            internal_cache.visible_cloud_top,
        )

        self._add_feature(
            df=df,
            name="UpperCloudRejection",
            values=upper_cloud_rejection,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 11. Lower Cloud Rejection
        #
        # Candle penetrates/reaches lower boundary but closes above it.
        ###########################################################################

        lower_cloud_rejection = self._binary_state(
            (cache.low <= internal_cache.visible_cloud_bottom)
            & (close > internal_cache.visible_cloud_bottom),
            cache.low,
            close,
            internal_cache.visible_cloud_bottom,
        )

        self._add_feature(
            df=df,
            name="LowerCloudRejection",
            values=lower_cloud_rejection,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 12. Signed Cloud Rejection Strength
        #
        # Positive:
        #     bullish lower-edge rejection
        #
        # Negative:
        #     bearish upper-edge rejection
        ###########################################################################

        lower_penetration = (internal_cache.visible_cloud_bottom - cache.low) / (
            close.abs() + EPS
        )

        upper_penetration = (cache.high - internal_cache.visible_cloud_top) / (close.abs() + EPS)

        bullish_rejection_strength = lower_penetration.clip(
            lower=0.0
        ) * lower_cloud_rejection.astype(np.float64)

        bearish_rejection_strength = upper_penetration.clip(
            lower=0.0
        ) * upper_cloud_rejection.astype(np.float64)

        rejection_strength_raw = bullish_rejection_strength - bearish_rejection_strength

        cloud_rejection_strength = utils.signed_tanh(
            rejection_strength_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="CloudRejectionStrength",
            values=cloud_rejection_strength,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART F
        # Breakout Structural Agreement
        ###########################################################################

        ###########################################################################
        # 13. Breakout Direction vs Cloud Slope
        #
        # +1:
        #     price direction and cloud slope agree
        #
        # -1:
        #     disagree
        #
        # 0:
        #     price inside cloud / flat cloud
        ###########################################################################

        breakout_direction = np.where(
            price_above_cloud > 0,
            1.0,
            np.where(
                price_below_cloud > 0,
                -1.0,
                0.0,
            ),
        )

        cloud_slope_direction = np.sign(visible_cloud_slope.to_numpy(dtype=np.float64))

        breakout_slope_agreement = breakout_direction * cloud_slope_direction

        self._add_feature(
            df=df,
            name="BreakoutCloudSlopeAgreement",
            values=pd.Series(
                breakout_slope_agreement,
                index=df.index,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 14. Breakout vs Future Cloud Transition
        #
        # Positive when current breakout direction is supported by improving
        # leading-cloud structure.
        ###########################################################################

        breakout_future_alignment_raw = (
            breakout_direction * cloud_bias_transition.to_numpy(dtype=np.float64)
        )

        self._add_feature(
            df=df,
            name="BreakoutFutureCloudAlignment",
            values=pd.Series(
                breakout_future_alignment_raw,
                index=df.index,
            ).clip(
                -1.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART G
        # Breakout Quality
        ###########################################################################

        ###########################################################################
        # 15. Bullish Kumo Breakout Quality
        #
        # Components:
        #
        # - actual fresh bullish breakout
        # - distance outside cloud
        # - bullish TK structure
        # - bullish visible cloud
        # - bullish projected cloud
        # - cloud slope
        # - cloud thickness
        #
        # Output:
        #     [0, 1]
        ###########################################################################

        bullish_distance = cloud_edge_distance.clip(lower=0.0)

        bullish_tk_strength = tk_spread.clip(lower=0.0)

        bullish_visible_bias = visible_cloud_bias.clip(lower=0.0)

        bullish_leading_bias = leading_cloud_bias.clip(lower=0.0)

        bullish_slope = visible_cloud_slope.clip(lower=0.0)

        bullish_quality = (
            0.25 * bullish_distance
            + 0.20 * bullish_tk_strength
            + 0.15 * bullish_visible_bias
            + 0.15 * bullish_leading_bias
            + 0.10 * bullish_slope
            + 0.15 * cloud_thickness
        )

        bullish_quality = bullish_quality * bullish_breakout.astype(np.float64)

        self._add_feature(
            df=df,
            name="BullishKumoBreakoutQuality",
            values=bullish_quality.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 16. Bearish Kumo Breakout Quality
        ###########################################################################

        bearish_distance = -cloud_edge_distance.clip(upper=0.0)

        bearish_tk_strength = -tk_spread.clip(upper=0.0)

        bearish_visible_bias = -visible_cloud_bias.clip(upper=0.0)

        bearish_leading_bias = -leading_cloud_bias.clip(upper=0.0)

        bearish_slope = -visible_cloud_slope.clip(upper=0.0)

        bearish_quality = (
            0.25 * bearish_distance
            + 0.20 * bearish_tk_strength
            + 0.15 * bearish_visible_bias
            + 0.15 * bearish_leading_bias
            + 0.10 * bearish_slope
            + 0.15 * cloud_thickness
        )

        bearish_quality = bearish_quality * bearish_breakout.astype(np.float64)

        self._add_feature(
            df=df,
            name="BearishKumoBreakoutQuality",
            values=bearish_quality.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 6
    # Causal Chikou Confirmation Engine
    ###############################################################################

    def _chikou_features(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate causal Chikou-style confirmation features.

        Traditional Chikou plots today's Close ``kijun_length`` bars backward.

        For machine learning, we instead evaluate today's Close against
        historical information located ``kijun_length`` bars in the past.

        This preserves the Chikou interpretation without introducing future
        information into historical rows.

        Feature groups
        --------------
        Historical price comparison
            ChikouPriceDistance
            ChikouAboveHistoricalPrice
            ChikouBelowHistoricalPrice

        Historical candle-range comparison
            ChikouAboveHistoricalHigh
            ChikouBelowHistoricalLow
            ChikouHistoricalRangePosition

        Historical cloud comparison
            ChikouHistoricalCloudDistance
            ChikouAboveHistoricalCloud
            ChikouBelowHistoricalCloud
            ChikouInsideHistoricalCloud

        Confirmation / agreement
            ChikouBullishConfirmation
            ChikouBearishConfirmation
            ChikouTrendAgreement
            ChikouCloudAgreement

        Strength
            ChikouConfirmationStrength
            ChikouClearance
        """

        close = external_cache.close

        historical_close = cache.historical_close_kijun
        historical_high = cache.historical_high_kijun
        historical_low = cache.historical_low_kijun

        historical_cloud_top = cache.historical_cloud_top_kijun
        historical_cloud_bottom = cache.historical_cloud_bottom_kijun
        historical_cloud_mid = cache.historical_cloud_mid_kijun

        ###########################################################################
        # Retrieve previously generated features
        ###########################################################################

        previous = self._get_features(
            df,
            [
                "TKSpread",
                "VisibleCloudBias",
                "LeadingCloudBias",
                "PriceAboveVisibleCloud",
                "PriceBelowVisibleCloud",
            ],
        )

        tk_spread = previous[self._feature_column_name("TKSpread")]

        visible_cloud_bias = previous[self._feature_column_name("VisibleCloudBias")]

        leading_cloud_bias = previous[self._feature_column_name("LeadingCloudBias")]

        price_above_cloud = previous[self._feature_column_name("PriceAboveVisibleCloud")]

        price_below_cloud = previous[self._feature_column_name("PriceBelowVisibleCloud")]

        ###########################################################################
        # PART A
        # Current Price vs Historical Price
        ###########################################################################

        ###########################################################################
        # 1. Chikou Price Distance
        #
        # Classical interpretation:
        #
        # Today's Close plotted 26 bars backward is above/below the historical
        # price located there.
        #
        # Positive:
        #     bullish Chikou clearance
        #
        # Negative:
        #     bearish
        ###########################################################################

        chikou_price_distance_raw = utils.relative_difference(
            close,
            historical_close,
            historical_close,
        )

        chikou_price_distance = utils.signed_tanh(
            chikou_price_distance_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="ChikouPriceDistance",
            values=chikou_price_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 2. Above Historical Price
        ###########################################################################

        chikou_above_price = self._binary_state(
            close > historical_close, close, historical_close
        )

        self._add_feature(
            df=df,
            name="ChikouAboveHistoricalPrice",
            values=chikou_above_price,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 3. Below Historical Price
        ###########################################################################

        chikou_below_price = self._binary_state(
            close < historical_close, close, historical_close
        )

        self._add_feature(
            df=df,
            name="ChikouBelowHistoricalPrice",
            values=chikou_below_price,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # PART B
        # Chikou vs Historical Candle Range
        ###########################################################################

        ###########################################################################
        # 4. Above Historical High
        #
        # Stronger than merely being above historical Close.
        ###########################################################################

        chikou_above_high = self._binary_state(
            close > historical_high, close, historical_high
        )

        self._add_feature(
            df=df,
            name="ChikouAboveHistoricalHigh",
            values=chikou_above_high,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 5. Below Historical Low
        ###########################################################################

        chikou_below_low = self._binary_state(
            close < historical_low, close, historical_low
        )

        self._add_feature(
            df=df,
            name="ChikouBelowHistoricalLow",
            values=chikou_below_low,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 6. Position within historical candle range
        #
        # Around:
        #
        #     -1 -> below historical low
        #      0 -> near historical midpoint
        #     +1 -> above historical high
        ###########################################################################

        historical_range_mid = (historical_high + historical_low) / 2.0

        historical_half_range = (historical_high - historical_low) / 2.0

        range_position_raw = (close - historical_range_mid) / (
            historical_half_range.abs() + historical_close.abs() * 1e-6 + EPS
        )

        range_position = utils.signed_tanh(
            range_position_raw,
            scale=2.0,
        )

        self._add_feature(
            df=df,
            name="ChikouHistoricalRangePosition",
            values=range_position,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART C
        # Chikou vs Historical Cloud
        ###########################################################################

        ###########################################################################
        # 7. Signed distance to historical cloud
        ###########################################################################

        historical_cloud_distance_raw = self._distance_to_interval(
            value=close,
            lower=historical_cloud_bottom,
            upper=historical_cloud_top,
            reference=close,
        )

        historical_cloud_distance = utils.signed_tanh(
            historical_cloud_distance_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="ChikouHistoricalCloudDistance",
            values=historical_cloud_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 8. Above Historical Cloud
        ###########################################################################

        chikou_above_historical_cloud = self._binary_state(
            close > historical_cloud_top, close, historical_cloud_top
        )

        self._add_feature(
            df=df,
            name="ChikouAboveHistoricalCloud",
            values=chikou_above_historical_cloud,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 9. Below Historical Cloud
        ###########################################################################

        chikou_below_historical_cloud = self._binary_state(
            close < historical_cloud_bottom, close, historical_cloud_bottom
        )

        self._add_feature(
            df=df,
            name="ChikouBelowHistoricalCloud",
            values=chikou_below_historical_cloud,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 10. Inside Historical Cloud
        ###########################################################################

        chikou_inside_historical_cloud = self._binary_state(
            (close >= historical_cloud_bottom) & (close <= historical_cloud_top),
            close,
            historical_cloud_bottom,
            historical_cloud_top,
        )

        self._add_feature(
            df=df,
            name="ChikouInsideHistoricalCloud",
            values=chikou_inside_historical_cloud,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 11. Historical Cloud Midpoint Position
        ###########################################################################

        historical_cloud_mid_distance_raw = utils.relative_difference(
            close,
            historical_cloud_mid,
            close,
        )

        historical_cloud_mid_distance = utils.signed_tanh(
            historical_cloud_mid_distance_raw,
            scale=self._config.cloud_distance_scale,
        )

        self._add_feature(
            df=df,
            name="ChikouHistoricalCloudMidDistance",
            values=historical_cloud_mid_distance,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART D
        # Directional Confirmation
        ###########################################################################

        ###########################################################################
        # 12. Bullish Chikou Confirmation
        #
        # Strong bullish historical confirmation:
        #
        # - above historical price
        # - above historical high
        # - above historical cloud
        ###########################################################################

        bullish_confirmation = self._all_states(
            chikou_above_price, chikou_above_high, chikou_above_historical_cloud
        )

        self._add_feature(
            df=df,
            name="ChikouBullishConfirmation",
            values=bullish_confirmation,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 13. Bearish Chikou Confirmation
        ###########################################################################

        bearish_confirmation = self._all_states(
            chikou_below_price, chikou_below_low, chikou_below_historical_cloud
        )

        self._add_feature(
            df=df,
            name="ChikouBearishConfirmation",
            values=bearish_confirmation,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 14. Chikou vs TK Agreement
        #
        # +1:
        #     Chikou direction and current TK structure agree
        #
        # -1:
        #     disagree
        #
        # 0:
        #     Chikou approximately neutral
        ###########################################################################

        chikou_direction = np.sign(
            self._get_feature(
                df,
                "ChikouPriceDistance",
            ).to_numpy(dtype=np.float64)
        )

        tk_direction = np.sign(tk_spread.to_numpy(dtype=np.float64))

        chikou_trend_agreement = chikou_direction * tk_direction

        self._add_feature(
            df=df,
            name="ChikouTrendAgreement",
            values=pd.Series(
                chikou_trend_agreement,
                index=df.index,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 15. Chikou vs Current Cloud Agreement
        ###########################################################################

        current_cloud_direction = np.sign(visible_cloud_bias.to_numpy(dtype=np.float64))

        chikou_cloud_agreement = chikou_direction * current_cloud_direction

        self._add_feature(
            df=df,
            name="ChikouCloudAgreement",
            values=pd.Series(
                chikou_cloud_agreement,
                index=df.index,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART E
        # Chikou Clearance
        ###########################################################################

        ###########################################################################
        # 16. Chikou Clearance
        #
        # Measures how clearly current price has escaped historical congestion.
        #
        # We combine:
        #
        # - distance from historical Close
        # - distance from historical cloud
        #
        # Signed:
        #     positive bullish
        #     negative bearish
        ###########################################################################

        chikou_price_feature = self._get_feature(
            df,
            "ChikouPriceDistance",
        )

        chikou_cloud_feature = self._get_feature(
            df,
            "ChikouHistoricalCloudDistance",
        )

        chikou_clearance = (chikou_price_feature + chikou_cloud_feature) / 2.0

        self._add_feature(
            df=df,
            name="ChikouClearance",
            values=chikou_clearance.clip(
                -1.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART F
        # Multi-component Chikou Confirmation Strength
        ###########################################################################

        ###########################################################################
        # 17. Chikou Confirmation Strength
        #
        # Unlike the binary Bullish/BearishConfirmation features, this remains
        # continuous.
        #
        # Components:
        #
        # - historical-price clearance
        # - historical-cloud clearance
        # - current TK structure
        # - current visible cloud
        # - leading cloud
        ###########################################################################

        chikou_price_component = self._get_feature(
            df,
            "ChikouPriceDistance",
        )

        chikou_cloud_component = self._get_feature(
            df,
            "ChikouHistoricalCloudDistance",
        )

        confirmation_strength_raw = (
            0.30 * chikou_price_component
            + 0.25 * chikou_cloud_component
            + 0.15 * tk_spread
            + 0.15 * visible_cloud_bias
            + 0.15 * leading_cloud_bias
        )

        confirmation_strength = confirmation_strength_raw.clip(
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="ChikouConfirmationStrength",
            values=confirmation_strength,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 18. Chikou Full-System Agreement
        #
        # Measures directional consensus across:
        #
        # Chikou
        # TK structure
        # current price/cloud position
        # visible cloud
        # projected cloud
        ###########################################################################

        price_cloud_direction = np.where(
            price_above_cloud > 0,
            1.0,
            np.where(
                price_below_cloud > 0,
                -1.0,
                0.0,
            ),
        )

        consensus = (
            chikou_direction
            + np.sign(tk_spread.to_numpy(dtype=np.float64))
            + price_cloud_direction
            + np.sign(visible_cloud_bias.to_numpy(dtype=np.float64))
            + np.sign(leading_cloud_bias.to_numpy(dtype=np.float64))
        ) / 5.0

        self._add_feature(
            df=df,
            name="ChikouSystemAgreement",
            values=pd.Series(
                consensus,
                index=df.index,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 7
    # Persistence, Maturity, and Recency Engine
    ###############################################################################

    def _time_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate Ichimoku temporal, persistence, and maturity features.

        Feature groups
        --------------
        Event recency
            BarsSinceTKBullishCross
            BarsSinceTKBearishCross
            BarsSinceTKCross

            BarsSinceBullishKumoBreakout
            BarsSinceBearishKumoBreakout
            BarsSinceKumoBreakout

            BarsSinceBullishCloudTwist
            BarsSinceBearishCloudTwist
            BarsSinceCloudTwist

        State persistence
            BarsAboveVisibleCloud
            BarsBelowVisibleCloud
            BarsInsideVisibleCloud

            BarsTKBullish
            BarsTKBearish

            BarsBullishChikouConfirmation
            BarsBearishChikouConfirmation

        Normalized maturity
            BullishCloudPersistence
            BearishCloudPersistence
            CloudConsolidationPersistence

            TKBullishMaturity
            TKBearishMaturity

            ChikouBullishMaturity
            ChikouBearishMaturity

            BullishTrendMaturity
            BearishTrendMaturity

        Transition maturity
            TKCrossRecency
            KumoBreakoutRecency
            CloudTwistRecency
        """

        persistence_cap = float(self._config.persistence_cap)

        ###########################################################################
        # Retrieve previously generated event/state features
        ###########################################################################

        features = self._get_features(
            df,
            [
                # TK state/events
                "TKBullishCross",
                "TKBearishCross",
                "TenkanAboveKijun",
                # Cloud state/events
                "PriceAboveVisibleCloud",
                "PriceBelowVisibleCloud",
                "PriceInsideVisibleCloud",
                "KumoBullishBreakout",
                "KumoBearishBreakout",
                "LeadingCloudBullishTwist",
                "LeadingCloudBearishTwist",
                # Chikou confirmation
                "ChikouBullishConfirmation",
                "ChikouBearishConfirmation",
                # Continuous structural information
                "TKSpread",
                "VisibleCloudBias",
                "LeadingCloudBias",
                "ChikouConfirmationStrength",
            ],
        )

        ###########################################################################
        # Extract
        ###########################################################################

        tk_bullish_cross = features[self._feature_column_name("TKBullishCross")]

        tk_bearish_cross = features[self._feature_column_name("TKBearishCross")]

        tenkan_above_kijun = features[self._feature_column_name("TenkanAboveKijun")]

        price_above_cloud = features[self._feature_column_name("PriceAboveVisibleCloud")]

        price_below_cloud = features[self._feature_column_name("PriceBelowVisibleCloud")]

        price_inside_cloud = features[self._feature_column_name("PriceInsideVisibleCloud")]

        bullish_kumo_breakout = features[self._feature_column_name("KumoBullishBreakout")]

        bearish_kumo_breakout = features[self._feature_column_name("KumoBearishBreakout")]

        bullish_cloud_twist = features[self._feature_column_name("LeadingCloudBullishTwist")]

        bearish_cloud_twist = features[self._feature_column_name("LeadingCloudBearishTwist")]

        bullish_chikou = features[self._feature_column_name("ChikouBullishConfirmation")]

        bearish_chikou = features[self._feature_column_name("ChikouBearishConfirmation")]

        tk_spread = features[self._feature_column_name("TKSpread")]

        visible_cloud_bias = features[self._feature_column_name("VisibleCloudBias")]

        leading_cloud_bias = features[self._feature_column_name("LeadingCloudBias")]

        chikou_strength = features[self._feature_column_name("ChikouConfirmationStrength")]

        ###########################################################################
        # PART A
        # TK Cross Recency
        ###########################################################################

        ###########################################################################
        # 1. Bars Since Bullish TK Cross
        ###########################################################################

        bars_since_tk_bullish = utils.bars_since_event(tk_bullish_cross)

        self._add_feature(
            df=df,
            name="BarsSinceTKBullishCross",
            values=bars_since_tk_bullish,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 2. Bars Since Bearish TK Cross
        ###########################################################################

        bars_since_tk_bearish = utils.bars_since_event(tk_bearish_cross)

        self._add_feature(
            df=df,
            name="BarsSinceTKBearishCross",
            values=bars_since_tk_bearish,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 3. Bars Since Either TK Cross
        ###########################################################################

        any_tk_cross = self._any_states(tk_bullish_cross, tk_bearish_cross)

        bars_since_tk_cross = utils.bars_since_event(any_tk_cross)

        self._add_feature(
            df=df,
            name="BarsSinceTKCross",
            values=bars_since_tk_cross,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # PART B
        # Kumo Breakout Recency
        ###########################################################################

        ###########################################################################
        # 4. Bars Since Bullish Kumo Breakout
        ###########################################################################

        bars_since_bullish_breakout = utils.bars_since_event(bullish_kumo_breakout)

        self._add_feature(
            df=df,
            name="BarsSinceBullishKumoBreakout",
            values=bars_since_bullish_breakout,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 5. Bars Since Bearish Kumo Breakout
        ###########################################################################

        bars_since_bearish_breakout = utils.bars_since_event(bearish_kumo_breakout)

        self._add_feature(
            df=df,
            name="BarsSinceBearishKumoBreakout",
            values=bars_since_bearish_breakout,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 6. Bars Since Any Kumo Breakout
        ###########################################################################

        any_kumo_breakout = self._any_states(
            bullish_kumo_breakout, bearish_kumo_breakout
        )

        bars_since_kumo_breakout = utils.bars_since_event(any_kumo_breakout)

        self._add_feature(
            df=df,
            name="BarsSinceKumoBreakout",
            values=bars_since_kumo_breakout,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # PART C
        # Projected Cloud Twist Recency
        ###########################################################################

        ###########################################################################
        # 7. Bars Since Bullish Cloud Twist
        ###########################################################################

        bars_since_bullish_twist = utils.bars_since_event(bullish_cloud_twist)

        self._add_feature(
            df=df,
            name="BarsSinceBullishCloudTwist",
            values=bars_since_bullish_twist,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 8. Bars Since Bearish Cloud Twist
        ###########################################################################

        bars_since_bearish_twist = utils.bars_since_event(bearish_cloud_twist)

        self._add_feature(
            df=df,
            name="BarsSinceBearishCloudTwist",
            values=bars_since_bearish_twist,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 9. Bars Since Any Cloud Twist
        ###########################################################################

        any_cloud_twist = self._any_states(
            bullish_cloud_twist, bearish_cloud_twist
        )

        bars_since_cloud_twist = utils.bars_since_event(any_cloud_twist)

        self._add_feature(
            df=df,
            name="BarsSinceCloudTwist",
            values=bars_since_cloud_twist,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # PART D
        # Cloud State Persistence
        ###########################################################################

        ###########################################################################
        # 10. Consecutive Bars Above Visible Cloud
        ###########################################################################

        bars_above_cloud = self._state_run_length(price_above_cloud)

        self._add_feature(
            df=df,
            name="BarsAboveVisibleCloud",
            values=bars_above_cloud,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 11. Consecutive Bars Below Visible Cloud
        ###########################################################################

        bars_below_cloud = self._state_run_length(price_below_cloud)

        self._add_feature(
            df=df,
            name="BarsBelowVisibleCloud",
            values=bars_below_cloud,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 12. Consecutive Bars Inside Visible Cloud
        ###########################################################################

        bars_inside_cloud = self._state_run_length(price_inside_cloud)

        self._add_feature(
            df=df,
            name="BarsInsideVisibleCloud",
            values=bars_inside_cloud,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # PART E
        # TK State Persistence
        ###########################################################################

        ###########################################################################
        # 13. Consecutive Bullish TK Bars
        ###########################################################################

        bars_tk_bullish = self._state_run_length(tenkan_above_kijun)

        self._add_feature(
            df=df,
            name="BarsTKBullish",
            values=bars_tk_bullish,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 14. Consecutive Bearish TK Bars
        ###########################################################################

        tk_bearish = (1.0 - tenkan_above_kijun).where(tenkan_above_kijun.notna())
        bars_tk_bearish = self._state_run_length(tk_bearish)

        self._add_feature(
            df=df,
            name="BarsTKBearish",
            values=bars_tk_bearish,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # PART F
        # Chikou Confirmation Persistence
        ###########################################################################

        ###########################################################################
        # 15. Consecutive Bullish Chikou Confirmation
        ###########################################################################

        bars_bullish_chikou = self._state_run_length(bullish_chikou)

        self._add_feature(
            df=df,
            name="BarsBullishChikouConfirmation",
            values=bars_bullish_chikou,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # 16. Consecutive Bearish Chikou Confirmation
        ###########################################################################

        bars_bearish_chikou = self._state_run_length(bearish_chikou)

        self._add_feature(
            df=df,
            name="BarsBearishChikouConfirmation",
            values=bars_bearish_chikou,
            dtype=self._config.float_dtype,
        )

        ###########################################################################
        # PART G
        # Normalized State Persistence
        #
        # Raw duration is valuable, but normalized nonlinear maturity is also
        # useful because the information gain between 1 and 5 bars is usually
        # much larger than between, for example, 100 and 104 bars.
        #
        # tanh(duration / persistence_cap) maps:
        #
        #     0 -> 0
        #     increasing duration -> asymptotically toward 1
        ###########################################################################

        ###########################################################################
        # 17. Bullish Cloud Persistence
        ###########################################################################

        bullish_cloud_persistence = utils.signed_tanh(
            bars_above_cloud,
            persistence_cap,
        )

        self._add_feature(
            df=df,
            name="BullishCloudPersistence",
            values=bullish_cloud_persistence,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 18. Bearish Cloud Persistence
        ###########################################################################

        bearish_cloud_persistence = utils.signed_tanh(
            bars_below_cloud,
            persistence_cap,
        )

        self._add_feature(
            df=df,
            name="BearishCloudPersistence",
            values=bearish_cloud_persistence,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 19. Cloud Consolidation Persistence
        ###########################################################################

        consolidation_persistence = utils.signed_tanh(
            bars_inside_cloud,
            persistence_cap,
        )

        self._add_feature(
            df=df,
            name="CloudConsolidationPersistence",
            values=consolidation_persistence,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 20. TK Bullish Maturity
        ###########################################################################

        tk_bullish_maturity = utils.signed_tanh(
            bars_tk_bullish,
            persistence_cap,
        )

        self._add_feature(
            df=df,
            name="TKBullishMaturity",
            values=tk_bullish_maturity,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 21. TK Bearish Maturity
        ###########################################################################

        tk_bearish_maturity = utils.signed_tanh(
            bars_tk_bearish,
            persistence_cap,
        )

        self._add_feature(
            df=df,
            name="TKBearishMaturity",
            values=tk_bearish_maturity,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 22. Chikou Bullish Maturity
        ###########################################################################

        chikou_bullish_maturity = utils.signed_tanh(
            bars_bullish_chikou,
            persistence_cap,
        )

        self._add_feature(
            df=df,
            name="ChikouBullishMaturity",
            values=chikou_bullish_maturity,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 23. Chikou Bearish Maturity
        ###########################################################################

        chikou_bearish_maturity = utils.signed_tanh(
            bars_bearish_chikou,
            persistence_cap,
        )

        self._add_feature(
            df=df,
            name="ChikouBearishMaturity",
            values=chikou_bearish_maturity,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART H
        # Event Recency Scores
        #
        # Raw BarsSince features are retained.
        #
        # These complementary normalized features map:
        #
        #     fresh event -> 1
        #     old event   -> approaches 0
        ###########################################################################

        ###########################################################################
        # 24. TK Cross Recency
        ###########################################################################

        tk_cross_recency = pd.Series(
            np.exp(-bars_since_tk_cross.to_numpy(dtype=np.float64) / persistence_cap),
            index=df.index,
        )

        self._add_feature(
            df=df,
            name="TKCrossRecency",
            values=tk_cross_recency,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 25. Kumo Breakout Recency
        ###########################################################################

        kumo_breakout_recency = pd.Series(
            np.exp(
                -bars_since_kumo_breakout.to_numpy(dtype=np.float64) / persistence_cap
            ),
            index=df.index,
        )

        self._add_feature(
            df=df,
            name="KumoBreakoutRecency",
            values=kumo_breakout_recency,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 26. Cloud Twist Recency
        ###########################################################################

        cloud_twist_recency = pd.Series(
            np.exp(
                -bars_since_cloud_twist.to_numpy(dtype=np.float64) / persistence_cap
            ),
            index=df.index,
        )

        self._add_feature(
            df=df,
            name="CloudTwistRecency",
            values=cloud_twist_recency,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART I
        # Integrated Trend Maturity
        ###########################################################################

        ###########################################################################
        # 27. Bullish Trend Maturity
        #
        # Measures persistence of an already-bullish Ichimoku structure.
        #
        # This is NOT a bullish signal probability.
        #
        # A trend can be:
        #     strongly bullish but immature,
        # or
        #     moderately bullish but very mature.
        ###########################################################################

        bullish_structure_strength = (
            tk_spread.clip(lower=0.0)
            + visible_cloud_bias.clip(lower=0.0)
            + leading_cloud_bias.clip(lower=0.0)
            + chikou_strength.clip(lower=0.0)
        ) / 4.0

        bullish_persistence = (
            bullish_cloud_persistence + tk_bullish_maturity + chikou_bullish_maturity
        ) / 3.0

        bullish_trend_maturity = bullish_structure_strength * bullish_persistence

        self._add_feature(
            df=df,
            name="BullishTrendMaturity",
            values=bullish_trend_maturity.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 28. Bearish Trend Maturity
        ###########################################################################

        bearish_structure_strength = (
            (-tk_spread.clip(upper=0.0))
            + (-visible_cloud_bias.clip(upper=0.0))
            + (-leading_cloud_bias.clip(upper=0.0))
            + (-chikou_strength.clip(upper=0.0))
        ) / 4.0

        bearish_persistence = (
            bearish_cloud_persistence + tk_bearish_maturity + chikou_bearish_maturity
        ) / 3.0

        bearish_trend_maturity = bearish_structure_strength * bearish_persistence

        self._add_feature(
            df=df,
            name="BearishTrendMaturity",
            values=bearish_trend_maturity.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df
    
###############################################################################
# Iteration 8
# Ichimoku Intelligence Layer
###############################################################################

    def _intelligence_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate high-level Ichimoku intelligence features.

        Feature groups
        --------------
        Consensus
            DirectionalConsensus
            TrendConsensusStrength

        Confidence
            TrendConfidence
            StructuralQuality

        Breakout readiness
            BullishBreakoutReadiness
            BearishBreakoutReadiness

        Exhaustion
            BullishTrendExhaustion
            BearishTrendExhaustion

        Opportunity
            BullishOpportunityStrength
            BearishOpportunityStrength

        Regime
            BullishRegimeScore
            BearishRegimeScore
            NeutralRegimeScore

        Composite structure
            IchimokuTrendStrength
            IchimokuSignalQuality
        """

        ###########################################################################
        # Retrieve previously generated features
        ###########################################################################

        features = self._get_features(
            df,
            [
                # -----------------------------------------------------------------
                # Line geometry
                # -----------------------------------------------------------------
                "TenkanDistance",
                "KijunDistance",
                "TKSpread",
                "TKSpreadSlope",
                "TenkanSlope",
                "KijunSlope",

                # -----------------------------------------------------------------
                # Cloud
                # -----------------------------------------------------------------
                "VisibleCloudThickness",
                "VisibleCloudBias",
                "VisibleCloudSlope",
                "VisibleCloudPosition",

                "LeadingCloudThickness",
                "LeadingCloudBias",
                "LeadingCloudSlope",

                "CloudBiasTransition",
                "CloudThicknessTransition",
                "CloudSlopeTransition",
                "CloudRegimeAgreement",

                # -----------------------------------------------------------------
                # TK engine
                # -----------------------------------------------------------------
                "TKCloudAgreement",
                "TKDirectionalAgreement",
                "TKCrossStrength",
                "TKCrossMomentum",

                # -----------------------------------------------------------------
                # Price / Kumo
                # -----------------------------------------------------------------
                "KumoBreakoutStrength",
                "KumoBreakoutVelocity",
                "KumoDistanceExpansion",

                "BreakoutCloudSlopeAgreement",
                "BreakoutFutureCloudAlignment",

                "BullishKumoBreakoutQuality",
                "BearishKumoBreakoutQuality",

                "CloudRejectionStrength",

                # -----------------------------------------------------------------
                # Chikou
                # -----------------------------------------------------------------
                "ChikouPriceDistance",
                "ChikouHistoricalCloudDistance",
                "ChikouClearance",

                "ChikouTrendAgreement",
                "ChikouCloudAgreement",
                "ChikouSystemAgreement",
                "ChikouConfirmationStrength",

                # -----------------------------------------------------------------
                # Persistence / maturity
                # -----------------------------------------------------------------
                "BullishCloudPersistence",
                "BearishCloudPersistence",
                "CloudConsolidationPersistence",

                "TKBullishMaturity",
                "TKBearishMaturity",

                "ChikouBullishMaturity",
                "ChikouBearishMaturity",

                "BullishTrendMaturity",
                "BearishTrendMaturity",

                "TKCrossRecency",
                "KumoBreakoutRecency",
                "CloudTwistRecency",
            ],
        )

        ###########################################################################
        # Convenience helper
        ###########################################################################

        def f(name: str) -> pd.Series:
            return features[self._feature_column_name(name)]

        ###########################################################################
        # PART A
        # Directional Consensus
        ###########################################################################

        ###########################################################################
        # 1. Directional Consensus
        #
        # Combines the major independent directional structures:
        #
        # - TK
        # - visible cloud
        # - projected cloud
        # - Chikou
        # - price relative to Kumo
        #
        # Range:
        #     [-1, 1]
        ###########################################################################

        directional_consensus = (
            np.sign(f("TKSpread"))
            +
            np.sign(f("VisibleCloudBias"))
            +
            np.sign(f("LeadingCloudBias"))
            +
            np.sign(f("ChikouConfirmationStrength"))
            +
            np.sign(f("KumoBreakoutStrength"))
        ) / 5.0

        self._add_feature(
            df=df,
            name="DirectionalConsensus",
            values=directional_consensus,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 2. Trend Consensus Strength
        #
        # Unlike DirectionalConsensus, this also incorporates magnitude.
        ###########################################################################

        trend_consensus_strength = (
            f("TKSpread")
            +
            f("VisibleCloudBias")
            +
            f("LeadingCloudBias")
            +
            f("ChikouConfirmationStrength")
            +
            f("KumoBreakoutStrength")
        ) / 5.0

        self._add_feature(
            df=df,
            name="TrendConsensusStrength",
            values=trend_consensus_strength.clip(
                -1.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # PART B
        # Trend Confidence
        ###########################################################################

        ###########################################################################
        # 3. Trend Confidence
        #
        # Confidence should not encode direction.
        #
        # It measures how consistently independent Ichimoku structures agree.
        ###########################################################################

        agreement_strength = (
            f("TKCloudAgreement").abs()
            +
            f("TKDirectionalAgreement").abs()
            +
            f("ChikouTrendAgreement").abs()
            +
            f("ChikouCloudAgreement").abs()
            +
            f("CloudRegimeAgreement").abs()
        ) / 5.0

        directional_strength = (
            f("TKSpread").abs()
            +
            f("VisibleCloudBias").abs()
            +
            f("LeadingCloudBias").abs()
            +
            f("ChikouConfirmationStrength").abs()
        ) / 4.0

        trend_confidence = (
            0.60 * agreement_strength
            +
            0.40 * directional_strength
        )

        self._add_feature(
            df=df,
            name="TrendConfidence",
            values=trend_confidence.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART C
        # Structural Quality
        ###########################################################################

        ###########################################################################
        # 4. Structural Quality
        #
        # Measures whether the Kumo and line structure itself is well formed.
        #
        # This intentionally ignores bullish/bearish direction.
        ###########################################################################

        cloud_definition = (
            f("VisibleCloudThickness")
            +
            f("LeadingCloudThickness")
        ) / 2.0

        cloud_direction_quality = (
            f("VisibleCloudBias").abs()
            +
            f("LeadingCloudBias").abs()
        ) / 2.0

        line_definition = (
            f("TKSpread").abs()
            +
            f("TKCrossMomentum").abs()
        ) / 2.0

        structural_quality = (
            0.35 * cloud_definition
            +
            0.35 * cloud_direction_quality
            +
            0.30 * line_definition
        )

        self._add_feature(
            df=df,
            name="StructuralQuality",
            values=structural_quality.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART D
        # Breakout Readiness
        ###########################################################################

        ###########################################################################
        # 5. Bullish Breakout Readiness
        #
        # This is NOT restricted to an actual breakout candle.
        #
        # It asks:
        #
        # "How prepared is the current structure for a bullish Kumo breakout?"
        ###########################################################################

        bullish_position = (
            f("VisibleCloudPosition")
            .clip(lower=0.0)
        )

        bullish_tk = (
            f("TKSpread")
            .clip(lower=0.0)
        )

        bullish_tk_momentum = (
            f("TKSpreadSlope")
            .clip(lower=0.0)
        )

        bullish_visible_cloud = (
            f("VisibleCloudBias")
            .clip(lower=0.0)
        )

        bullish_leading_cloud = (
            f("LeadingCloudBias")
            .clip(lower=0.0)
        )

        bullish_chikou = (
            f("ChikouConfirmationStrength")
            .clip(lower=0.0)
        )

        bullish_breakout_readiness = (
            0.20 * bullish_position
            +
            0.20 * bullish_tk
            +
            0.15 * bullish_tk_momentum
            +
            0.15 * bullish_visible_cloud
            +
            0.15 * bullish_leading_cloud
            +
            0.15 * bullish_chikou
        )

        self._add_feature(
            df=df,
            name="BullishBreakoutReadiness",
            values=bullish_breakout_readiness.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 6. Bearish Breakout Readiness
        ###########################################################################

        bearish_position = (
            -f("VisibleCloudPosition")
            .clip(upper=0.0)
        )

        bearish_tk = (
            -f("TKSpread")
            .clip(upper=0.0)
        )

        bearish_tk_momentum = (
            -f("TKSpreadSlope")
            .clip(upper=0.0)
        )

        bearish_visible_cloud = (
            -f("VisibleCloudBias")
            .clip(upper=0.0)
        )

        bearish_leading_cloud = (
            -f("LeadingCloudBias")
            .clip(upper=0.0)
        )

        bearish_chikou = (
            -f("ChikouConfirmationStrength")
            .clip(upper=0.0)
        )

        bearish_breakout_readiness = (
            0.20 * bearish_position
            +
            0.20 * bearish_tk
            +
            0.15 * bearish_tk_momentum
            +
            0.15 * bearish_visible_cloud
            +
            0.15 * bearish_leading_cloud
            +
            0.15 * bearish_chikou
        )

        self._add_feature(
            df=df,
            name="BearishBreakoutReadiness",
            values=bearish_breakout_readiness.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART E
        # Trend Exhaustion
        ###########################################################################

        ###########################################################################
        # 7. Bullish Trend Exhaustion
        #
        # Exhaustion becomes larger when:
        #
        # - bullish trend is already mature
        # - price remains well above cloud
        # - TK momentum starts weakening
        # - projected cloud starts deteriorating
        ###########################################################################

        bullish_maturity = f(
            "BullishTrendMaturity"
        )

        bullish_extension = (
            f("KumoBreakoutStrength")
            .clip(lower=0.0)
        )

        tk_bullish_weakening = (
            -f("TKSpreadSlope")
            .clip(upper=0.0)
        )

        leading_bullish_weakening = (
            -f("CloudBiasTransition")
            .clip(upper=0.0)
        )

        bullish_exhaustion = (
            bullish_maturity
            *
            (
                0.35 * bullish_extension
                +
                0.35 * tk_bullish_weakening
                +
                0.30 * leading_bullish_weakening
            )
        )

        self._add_feature(
            df=df,
            name="BullishTrendExhaustion",
            values=bullish_exhaustion.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 8. Bearish Trend Exhaustion
        ###########################################################################

        bearish_maturity = f(
            "BearishTrendMaturity"
        )

        bearish_extension = (
            -f("KumoBreakoutStrength")
            .clip(upper=0.0)
        )

        tk_bearish_weakening = (
            f("TKSpreadSlope")
            .clip(lower=0.0)
        )

        leading_bearish_weakening = (
            f("CloudBiasTransition")
            .clip(lower=0.0)
        )

        bearish_exhaustion = (
            bearish_maturity
            *
            (
                0.35 * bearish_extension
                +
                0.35 * tk_bearish_weakening
                +
                0.30 * leading_bearish_weakening
            )
        )

        self._add_feature(
            df=df,
            name="BearishTrendExhaustion",
            values=bearish_exhaustion.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART F
        # Opportunity Strength
        ###########################################################################

        ###########################################################################
        # 9. Bullish Opportunity Strength
        #
        # Favors:
        #
        # - bullish structure
        # - good confidence
        # - recent breakout/cross activity
        # - low bullish exhaustion
        ###########################################################################

        bullish_structure = (
            trend_consensus_strength
            .clip(lower=0.0)
        )

        bullish_recency = (
            f("TKCrossRecency")
            +
            f("KumoBreakoutRecency")
            +
            f("CloudTwistRecency")
        ) / 3.0

        bullish_opportunity = (
            bullish_structure
            *
            trend_confidence
            *
            (
                0.60
                +
                0.40 * bullish_recency
            )
            *
            (
                1.0
                - bullish_exhaustion
            )
        )

        self._add_feature(
            df=df,
            name="BullishOpportunityStrength",
            values=bullish_opportunity.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 10. Bearish Opportunity Strength
        ###########################################################################

        bearish_structure = (
            -trend_consensus_strength
            .clip(upper=0.0)
        )

        bearish_recency = bullish_recency

        bearish_opportunity = (
            bearish_structure
            *
            trend_confidence
            *
            (
                0.60
                +
                0.40 * bearish_recency
            )
            *
            (
                1.0
                - bearish_exhaustion
            )
        )

        self._add_feature(
            df=df,
            name="BearishOpportunityStrength",
            values=bearish_opportunity.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART G
        # Regime Scores
        ###########################################################################

        ###########################################################################
        # 11. Bullish Regime Score
        ###########################################################################

        bullish_regime = (
            0.35 * trend_consensus_strength.clip(
                lower=0.0
            )
            +
            0.25 * f("BullishTrendMaturity")
            +
            0.20 * f("BullishCloudPersistence")
            +
            0.20 * trend_confidence
        )

        self._add_feature(
            df=df,
            name="BullishRegimeScore",
            values=bullish_regime.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 12. Bearish Regime Score
        ###########################################################################

        bearish_regime = (
            0.35 * (-trend_consensus_strength.clip(
                upper=0.0
            ))
            +
            0.25 * f("BearishTrendMaturity")
            +
            0.20 * f("BearishCloudPersistence")
            +
            0.20 * trend_confidence
        )

        self._add_feature(
            df=df,
            name="BearishRegimeScore",
            values=bearish_regime.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 13. Neutral / Consolidation Regime
        #
        # High when:
        #
        # - price spends time inside cloud
        # - trend consensus is weak
        # - trend confidence is low
        ###########################################################################

        neutral_regime = (
            f("CloudConsolidationPersistence")
            *
            (
                1.0
                - trend_consensus_strength.abs()
            )
            *
            (
                1.0
                - trend_confidence
            )
        )

        self._add_feature(
            df=df,
            name="NeutralRegimeScore",
            values=neutral_regime.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # PART H
        # Global Ichimoku Descriptors
        ###########################################################################

        ###########################################################################
        # 14. Ichimoku Trend Strength
        #
        # Signed high-level trend descriptor.
        #
        # -1 -> strong bearish
        #  0 -> neutral
        # +1 -> strong bullish
        ###########################################################################

        ichimoku_trend_strength = (
            trend_consensus_strength
            *
            trend_confidence
        )

        self._add_feature(
            df=df,
            name="IchimokuTrendStrength",
            values=ichimoku_trend_strength.clip(
                -1.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 15. Ichimoku Signal Quality
        #
        # Directionless quality metric.
        #
        # Useful when the model wants to know whether current Ichimoku
        # information is structurally reliable, regardless of direction.
        ###########################################################################

        signal_quality = (
            0.35 * trend_confidence
            +
            0.25 * structural_quality
            +
            0.20 * f("ChikouSystemAgreement").abs()
            +
            0.20 * (
                1.0
                -
                f("CloudConsolidationPersistence")
            )
        )

        self._add_feature(
            df=df,
            name="IchimokuSignalQuality",
            values=signal_quality.clip(
                0.0,
                1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df
