"""
===============================================================================
Moving Average Features
===============================================================================

Constructs moving-average-based features for machine learning models.

Design Goals
------------
1. Production quality
2. Fully vectorized
3. No look-ahead bias
4. Cross-stock comparable
5. Compatible with FeaturePipeline

Iterations
----------
1. Infrastructure
2. Moving Average Construction
3. Trend Position Features
4. Trend Alignment Features
5. Trend Slope Features
6. Crossovers
7. Distance Features
8. Trend Intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta as ta

from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
)

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_positive_integer,
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-12

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class MovingAverageConfig:
    """
    Configuration for MovingAverageFeatures.
    """
    
    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"

    strict_range_validation: bool = False

    ###########################################################################
    # Moving-average horizons
    ###########################################################################

    ema_periods: tuple[int, ...] = (10, 20, 50, 100)

    # ------------------------------------------------------------------
    # Rolling regression
    # ------------------------------------------------------------------

    slope_window: int = 5

    # ------------------------------------------------------------------
    # Robust normalization scales
    # ------------------------------------------------------------------

    position_scale: float = 5.0

    slope_scale: float = 100.0

    distance_scale: float = 5.0

    compression_scale: float = 20.0

    crossover_distance_scale: float = 10.0

    distance_delta_scale: float = 50.0

    distance_acceleration_scale: float = 50.0

    geometry_spread_scale: float = 20.0

    def __post_init__(self) -> None:
        validate_common_config(self)
        
        object.__setattr__(
            self,
            "ema_periods",
            validate_windows("ema_periods", self.ema_periods, minimum_count=2),
        )
        
        validate_positive_integer("slope_window", self.slope_window)


###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class MovingAverageCache:
    """
    Frequently reused series in moving average feature generator.
    """
    
    ema: dict[int, pd.Series]

###############################################################################
# Rolling Regression Result
###############################################################################

@dataclass(slots=True)
class RollingRegressionResult:
    """
    Results from one rolling least-squares regression calculation.

    These values are primarily internal diagnostics.

    Attributes
    ----------
    slope
        Raw regression slope.

    normalized_slope
        Slope divided by the rolling mean level of the regressed series.

    intercept
        Rolling regression intercept.

    r2
        Coefficient of determination in [0, 1].

    The normalized slope will eventually be exposed as an ML feature,
    while R² will be retained internally and used by Trend Intelligence
    to distinguish smooth trends from noisy ones.
    """

    slope: pd.Series
    normalized_slope: pd.Series
    intercept: pd.Series
    r2: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class MovingAverageFeatures(BaseFeatureGenerator):
    """
    Production-quality moving-average feature generator.
    """
    
    def __init__(
        self,
        config: MovingAverageConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, MovingAverageConfig)
        
        metadata = FeatureMetadata(
            name="MovingAverageFeatures",
            category="moving_average",
            description="Moving-average trend feature generator.",
            feature_prefix="MA",
            tags=("price", "trend", "moving_average"),
        )

        super().__init__(
            metadata=metadata,
            configuration=self._config,
        )

        # ------------------------------------------------------------------
        # Internal regression cache
        #
        # Populated during Iteration 5.
        #
        # Example:
        #
        # self._regression_cache[10]
        #     -> RollingRegressionResult(...)
        # ------------------------------------------------------------------

        self._regression_cache: dict[
            int,
            RollingRegressionResult,
        ] = {}

    ###########################################################################
    # Public API
    ###########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """
        Generate all Moving Average features.
        """

        if not self._config.enabled:
            return df

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        external_cache = get_shared_feature_cache(data, context)

        internal_cache = self._build_cache(data, external_cache)

        # Regression results belong to the current transformation only.
        self._regression_cache.clear()

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._trend_position(data, external_cache, internal_cache)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._trend_alignment(data, internal_cache)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._trend_slopes(data, internal_cache)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._crossovers(data, internal_cache)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._distance_features(data, internal_cache)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._trend_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Cache Builder
    ###########################################################################

    def _build_cache(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> MovingAverageCache:

        ema_dict: dict[int, pd.Series] = {}

        for period in self._config.ema_periods:

            ema = ta.ema(
                close=cache.close,
                length=period,
            )

            ema_dict[period] = pd.Series(ema, index=df.index, dtype=self._config.float_dtype)

        return MovingAverageCache(
            ema = ema_dict,
        )

    ###########################################################################
    # Utility Functions
    ###########################################################################
    def _adjacent_ema_pairs(
        self,
    ) -> tuple[tuple[int, int], ...]:
        """
        Return adjacent EMA periods from the configured hierarchy.

        Example
        -------
        ema_periods=(10,20,50,100)

        returns

        (
            (10,20),
            (20,50),
            (50,100)
        )
        """

        periods = self._config.ema_periods

        return tuple(
            zip(
                periods[:-1],
                periods[1:],
            )
        )

    @staticmethod
    def _rolling_regression(
        series: pd.Series,
        window: int,
    ) -> RollingRegressionResult:
        """
        Compute rolling ordinary least-squares regression statistics.

        For every complete rolling window, calculate:

            slope
            normalized slope
            intercept
            R²

        Parameters
        ----------
        series
            Input series, typically one generated EMA.

        window
            Rolling regression window.

        Returns
        -------
        RollingRegressionResult

        Notes
        -----
        normalized_slope is defined as:

            slope / abs(mean(series_window))

        This makes the slope approximately scale-independent across stocks
        with very different nominal prices.

        R² measures how consistently the EMA follows a linear trend:

            R² near 1
                smooth, persistent trend

            R² near 0
                noisy / poorly defined trend
        """

        ###########################################################################
        # Validation
        ###########################################################################

        if not isinstance(series, pd.Series):
            raise TypeError("series must be a pandas Series.")

        if not isinstance(window, int) or isinstance(window, bool) or window < 2:
            raise ValueError("window must be an integer >= 2.")

        ###########################################################################
        # Fixed X coordinates
        ###########################################################################

        x = np.arange(
            window,
            dtype=np.float64,
        )

        x_mean = x.mean()

        x_centered = x - x_mean

        ss_x = np.sum(x_centered**2)

        ###########################################################################
        # Input
        ###########################################################################

        values = series.to_numpy(
            dtype=np.float64,
            copy=False,
        )

        n = len(values)

        ###########################################################################
        # Output arrays
        ###########################################################################

        slopes = np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

        normalized_slopes = np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

        intercepts = np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

        r2_values = np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

        ###########################################################################
        # Rolling regression
        ###########################################################################

        for end in range(
            window - 1,
            n,
        ):
            start = end - window + 1

            y = values[start : end + 1]

            #######################################################################
            # Skip incomplete / invalid windows
            #######################################################################

            if not np.all(np.isfinite(y)):
                continue

            #######################################################################
            # Center Y
            #######################################################################

            y_mean = y.mean()

            y_centered = y - y_mean

            #######################################################################
            # Regression slope
            #######################################################################

            slope = np.sum(x_centered * y_centered) / ss_x

            #######################################################################
            # Intercept
            #######################################################################

            intercept = y_mean - slope * x_mean

            #######################################################################
            # Fitted values
            #######################################################################

            fitted = intercept + slope * x

            #######################################################################
            # R²
            #######################################################################

            ss_total = np.sum(y_centered**2)

            ss_residual = np.sum((y - fitted) ** 2)

            if ss_total <= EPS:
                r2 = 0.0
            else:
                r2 = 1.0 - ss_residual / ss_total

            r2 = np.clip(
                r2,
                0.0,
                1.0,
            )

            #######################################################################
            # Normalized slope
            #######################################################################

            normalized_slope = slope / (abs(y_mean) + EPS)

            #######################################################################
            # Store
            #######################################################################

            slopes[end] = slope

            normalized_slopes[end] = normalized_slope

            intercepts[end] = intercept

            r2_values[end] = r2

        ###########################################################################
        # Return indexed Series
        ###########################################################################

        return RollingRegressionResult(
            slope=pd.Series(slopes, index=series.index),
            normalized_slope=pd.Series(normalized_slopes, index=series.index),
            intercept=pd.Series(intercepts, index=series.index),
            r2=pd.Series(r2_values, index=series.index),
        )

    ###############################################################################
    # Iteration 2
    # EMA Construction
    ###############################################################################

    ###############################################################################
    # Iteration 3
    # Price / Trend Position Features
    ###############################################################################

    def _trend_position(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: MovingAverageCache,
    ) -> pd.DataFrame:
        """
        Construct price-position features relative to every configured EMA.

        For each EMA period, two features are generated:

        1. PriceAboveEMA{period}
           Binary feature:
               1 -> Close > EMA
               0 -> otherwise

        2. PricePositionEMA{period}
           Continuous, signed, robustly compressed price distance:

               raw_position = (Close - EMA) / EMA

               PricePositionEMA =
                   tanh(position_scale * raw_position)

        Interpretation
        --------------
        PriceAboveEMA
            Identifies which side of the EMA the current close lies on.

        PricePositionEMA
            Measures how far the close lies above or below the EMA while
            suppressing extreme outliers through tanh compression.

        All generated columns are inserted through
        BaseFeatureGenerator._add_feature().
        """

        close = external_cache.close

        ###########################################################################
        # Generate position features for every configured EMA
        ###########################################################################

        for period in self._config.ema_periods:

            #######################################################################
            # Retrieve EMA through internal cache
            #######################################################################

            ema = internal_cache.ema[period]

            #######################################################################
            # 1. Price Above EMA
            #######################################################################

            above = (close > ema)

            self._add_feature(
                df=df,
                name="PriceAboveEMA",
                values=above,
                postfix=str(period),
                dtype=self._config.int_dtype,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 2. Robust Continuous Price Position
            #######################################################################

            raw_position = utils.safe_ratio(
                numerator=close - ema,
                denominator=ema,
            )

            position = utils.squash_signed(
                series=raw_position,
                scale= self._config.position_scale,
            )

            self._add_feature(
                df=df,
                name="PricePositionEMA",
                values=position,
                valid_range=(-1.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 4
    # EMA Alignment and Structural Geometry
    ###############################################################################

    def _trend_alignment(
        self,
        df: pd.DataFrame,
        internal_cache: MovingAverageCache,
    ) -> pd.DataFrame:
        """
        Construct multi-horizon EMA structure features.

        Generated Features
        ------------------
        EMAAlignmentScore
            Directional EMA-ordering score in [-1, 1].

            +1
                Perfect bullish ordering:

                    EMA_fast > EMA_slow
                    for every adjacent pair.

            -1
                Perfect bearish ordering:

                    EMA_fast < EMA_slow
                    for every adjacent pair.

             0
                Mixed / neutral EMA structure.

        TrendCompression
            Measures how tightly clustered the configured EMAs are.

            Output range:
                [0, 1]

            Near 0
                EMA structure is tightly compressed.

            Near 1
                EMA structure is widely dispersed.

        TrendExpansion
            Signed distance between the shortest-horizon EMA and
            longest-horizon EMA.

            Output range:
                [-1, 1]

            Positive
                Short-term EMA above long-term EMA.

            Negative
                Short-term EMA below long-term EMA.

        Notes
        -----
        All source EMA values are retrieved through the
        BaseFeatureGenerator feature-retrieval API.

        All generated features are inserted through _add_feature().
        """

        periods = self._config.ema_periods

        if len(periods) < 2:
            raise RuntimeError(
                "Trend alignment requires at least two configured EMA periods."
            )

        ###########################################################################
        # Retrieve all EMA features
        ###########################################################################

        ema_series = [
            internal_cache.ema[period] for period in periods
        ]

        ###########################################################################
        # Build EMA matrix
        #
        # shape:
        #     (number_of_rows, number_of_emas)
        ###########################################################################

        ema_matrix = np.column_stack(
            [ema.to_numpy(dtype=np.float64) for ema in ema_series]
        )

        ###########################################################################
        # 1. Directional EMA Alignment Score
        ###########################################################################
        #
        # For every adjacent EMA pair:
        #
        #     fast > slow  -> +1
        #     fast < slow  -> -1
        #     fast == slow ->  0
        #
        # Final score is the mean across all adjacent pairs.
        #
        # Example:
        #
        # EMA10 > EMA20 > EMA50 > EMA100
        #
        # comparisons:
        #     +1, +1, +1
        #
        # score:
        #     +1
        #
        ###########################################################################

        alignment_components = []

        for fast_period, slow_period in self._adjacent_ema_pairs():
            fast = internal_cache.ema[fast_period]

            slow = internal_cache.ema[slow_period]

            component = np.select(
                [
                    fast > slow,
                    fast < slow,
                ],
                [
                    1.0,
                    -1.0,
                ],
                default=0.0,
            )

            alignment_components.append(component.astype(np.float32))

        alignment_matrix = np.column_stack(alignment_components)

        alignment_score = np.nanmean(
            alignment_matrix,
            axis=1,
        )

        self._add_feature(
            df=df,
            name="EMAAlignmentScore",
            values=pd.Series(
                alignment_score,
                index=df.index,
            ),
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 2. Trend Compression
        ###########################################################################
        #
        # Measure relative dispersion of all EMAs:
        #
        #     std(EMA values) / mean(EMA values)
        #
        # This makes the feature invariant to nominal stock price.
        #
        ###########################################################################

        ema_mean = np.nanmean(
            ema_matrix,
            axis=1,
        )

        ema_std = np.nanstd(
            ema_matrix,
            axis=1,
        )

        raw_compression = ema_std / (np.abs(ema_mean) + EPS)

        ###########################################################################
        # Robust bounded transformation
        ###########################################################################

        compression = np.tanh(self._config.compression_scale * raw_compression)

        self._add_feature(
            df=df,
            name="TrendCompression",
            values=pd.Series(
                compression,
                index=df.index,
            ),
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 3. Trend Expansion
        ###########################################################################
        #
        # Compare shortest EMA with longest EMA.
        #
        # Configuration-driven:
        #
        #     periods[0]
        #     periods[-1]
        #
        # No EMA period is hard-coded.
        #
        ###########################################################################

        shortest_period = periods[0]
        longest_period = periods[-1]

        shortest_ema = internal_cache.ema[shortest_period]

        longest_ema = internal_cache.ema[longest_period]

        raw_expansion = utils.safe_ratio(
            numerator=shortest_ema - longest_ema,
            denominator=longest_ema,
        )

        expansion = utils.squash_signed(
            series=raw_expansion,
            scale=self._config.distance_scale,
        )

        self._add_feature(
            df=df,
            name="TrendExpansion",
            values=expansion,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 5
    # EMA Trend Regression Features
    ###############################################################################

    def _trend_slopes(
        self,
        df: pd.DataFrame,
        internal_cache: MovingAverageCache,
    ) -> pd.DataFrame:
        """
        Construct regression-based EMA slope features.

        For every configured EMA period:

            EMA{period}Slope

        is generated as a normalized rolling linear-regression slope,
        compressed into [-1, 1] using tanh.

        In addition, the complete regression result is stored internally in:

            self._regression_cache[period]

        The cached result contains:

            slope
            normalized_slope
            intercept
            r2

        The R² values are intentionally NOT exposed as dataframe features here.
        They will be consumed internally by Iteration 8 when constructing
        TrendConfidence.
        """

        ###########################################################################
        # Reset regression cache for this transform
        ###########################################################################

        self._regression_cache.clear()

        ###########################################################################
        # Generate regression features for every EMA
        ###########################################################################

        for period in self._config.ema_periods:
            #######################################################################
            # Retrieve EMA through BaseFeatureGenerator API
            #######################################################################

            ema = internal_cache.ema[period]

            #######################################################################
            # Rolling regression
            #######################################################################

            regression = self._rolling_regression(
                series=ema,
                window=self._config.slope_window,
            )

            #######################################################################
            # Cache complete regression result
            #######################################################################

            self._regression_cache[period] = regression

            #######################################################################
            # Robust normalized slope
            #######################################################################

            slope_feature = utils.squash_signed(
                series=regression.normalized_slope,
                scale=self._config.slope_scale,
            )

            #######################################################################
            # Add ML feature through BaseFeatureGenerator
            #######################################################################

            self._add_feature(
                df=df,
                name="EMASlope",
                values=slope_feature,
                postfix=str(period),
                valid_range=(-1.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 6
    # EMA Crossover Features
    ###############################################################################

    def _crossovers(
        self,
        df: pd.DataFrame,
        internal_cache: MovingAverageCache,
    ) -> pd.DataFrame:
        """
        Construct EMA crossover features for every adjacent configured EMA pair.

        For each pair::

            (fast_period, slow_period)

        the following features are generated:

        EMAFastCrossAboveSlow{fast}_{slow}
            Binary bullish crossover event.

        EMAFastCrossBelowSlow{fast}_{slow}
            Binary bearish crossover event.

        EMACrossStrength{fast}_{slow}
            Continuous signed separation between fast and slow EMA,
            compressed into [-1, 1].

        Examples
        --------
        With::

            ema_periods = (10, 20, 50, 100)

        this method generates three feature families for:

            10 / 20
            20 / 50
            50 / 100

        Interpretation
        --------------
        CrossAbove
            1 only on the candle where the fast EMA moves from
            at-or-below the slow EMA to above it.

        CrossBelow
            1 only on the candle where the fast EMA moves from
            at-or-above the slow EMA to below it.

        CrossStrength
            Positive -> fast EMA above slow EMA.
            Negative -> fast EMA below slow EMA.
            Near zero -> EMA pair close to crossover.

        Notes
        -----
        Existing EMA features are retrieved through ``_get_ema()``.

        All newly generated features are inserted through
        :meth:`BaseFeatureGenerator._add_feature`.
        """

        ###########################################################################
        # Process every adjacent EMA pair
        ###########################################################################

        for fast_period, slow_period in self._adjacent_ema_pairs():
            postfix = f"{fast_period}_{slow_period}"

            #######################################################################
            # Retrieve EMA features
            #######################################################################

            fast = internal_cache.ema[fast_period]

            slow = internal_cache.ema[slow_period]

            #######################################################################
            # Previous-bar values
            #######################################################################

            fast_prev = fast.shift(1)
            slow_prev = slow.shift(1)

            #######################################################################
            # 1. Bullish crossover event
            #######################################################################

            bullish_cross = (fast > slow) & (fast_prev <= slow_prev)

            self._add_feature(
                df=df,
                name="EMACrossAbove",
                values=bullish_cross,
                postfix=postfix,
                dtype=self._config.int_dtype,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 2. Bearish crossover event
            #######################################################################

            bearish_cross = (fast < slow) & (fast_prev >= slow_prev)

            self._add_feature(
                df=df,
                name="EMACrossBelow",
                values=bearish_cross,
                postfix=postfix,
                dtype=self._config.int_dtype,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 3. Continuous crossover strength
            #
            # Raw distance:
            #
            #     (fast - slow) / slow
            #
            # This makes the feature scale-invariant across stocks.
            #######################################################################

            raw_strength = utils.safe_ratio(
                numerator=fast - slow,
                denominator=slow,
            )

            strength = utils.squash_signed(
                series=raw_strength,
                scale=self._config.crossover_distance_scale,
            )

            self._add_feature(
                df=df,
                name="EMACrossStrength",
                values=strength,
                postfix=postfix,
                valid_range=(-1.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 7
    # EMA Distance and Geometry Features
    ###############################################################################

    def _distance_features(
        self,
        df: pd.DataFrame,
        internal_cache: MovingAverageCache,
    ) -> pd.DataFrame:
        """
        Construct EMA spacing and geometry features.

        For every adjacent EMA pair, generate:

            EMADistance{fast}_{slow}
            EMADistanceDelta{fast}_{slow}
            EMADistanceAcceleration{fast}_{slow}

        In addition, generate hierarchy-level features:

            EMASpacingUniformity
            EMAHierarchySpread

        Definitions
        -----------
        EMADistance
            Signed normalized separation between adjacent EMAs.

        EMADistanceDelta
            First derivative of normalized EMA separation.

        EMADistanceAcceleration
            Second derivative of normalized EMA separation.

        EMASpacingUniformity
            Measures whether adjacent EMA distances are distributed uniformly
            throughout the EMA hierarchy.

        EMAHierarchySpread
            Overall relative dispersion of all configured EMAs.

        Notes
        -----
        Every required EMA is retrieved directly through
        BaseFeatureGenerator.get_feature().

        All generated features are inserted exclusively through _add_feature().
        """

        periods = self._config.ema_periods

        if len(periods) < 2:
            raise RuntimeError(
                "EMA distance features require at least two EMA periods."
            )

        ###########################################################################
        # Store raw adjacent distances internally during this calculation
        ###########################################################################

        adjacent_raw_distances: list[pd.Series] = []

        ###########################################################################
        # Pair-level features
        ###########################################################################

        for fast_period, slow_period in self._adjacent_ema_pairs():
            postfix = f"{fast_period}_{slow_period}"

            #######################################################################
            # Retrieve generated EMA features DIRECTLY
            #######################################################################

            fast = internal_cache.ema[fast_period]

            slow = internal_cache.ema[slow_period]

            #######################################################################
            # Raw normalized distance
            #
            # Example:
            #
            #     EMA10 - EMA20
            #     -------------
            #          EMA20
            #
            #######################################################################

            raw_distance = utils.safe_ratio(
                numerator=fast - slow,
                denominator=slow,
            )

            adjacent_raw_distances.append(raw_distance)

            #######################################################################
            # 1. Signed EMA Distance
            #######################################################################

            distance = utils.squash_signed(
                series=raw_distance,
                scale=self._config.crossover_distance_scale
            )

            self._add_feature(
                df=df,
                name="EMADistance",
                values=distance,
                postfix=postfix,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 2. Change in EMA Distance
            #
            # Positive:
            #     fast and slow EMAs are separating in the positive direction.
            #
            # Negative:
            #     separation is moving in the negative direction.
            #######################################################################

            distance_delta_raw = raw_distance.diff()

            distance_delta = utils.squash_signed(
                series=distance_delta_raw,
                scale=self._config.distance_delta_scale
            )

            self._add_feature(
                df=df,
                name="EMADistanceDelta",
                values=distance_delta,
                postfix=postfix,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 3. EMA Distance Acceleration
            #######################################################################

            distance_acceleration_raw = distance_delta_raw.diff()

            distance_acceleration = utils.squash_signed(
                series=distance_acceleration_raw,
                scale=self._config.distance_acceleration_scale
            )

            self._add_feature(
                df=df,
                name="EMADistanceAcceleration",
                values=distance_acceleration,
                postfix=postfix,
                valid_range=(-1.0, 1.0),
            )

        ###########################################################################
        # Construct adjacent-distance matrix
        ###########################################################################

        distance_matrix = np.column_stack(
            [
                series.to_numpy(
                    dtype=np.float64,
                )
                for series in adjacent_raw_distances
            ]
        )

        abs_distance_matrix = np.abs(distance_matrix)

        ###########################################################################
        # 4. EMA Spacing Uniformity
        ###########################################################################
        #
        # A healthy established trend often exhibits a reasonably organized EMA
        # hierarchy rather than one pair being extremely separated while another
        # pair remains tangled.
        #
        # coefficient of variation:
        #
        #     std(spacing) / mean(spacing)
        #
        # Convert it into uniformity:
        #
        #     1 / (1 + CV)
        #
        # Output:
        #
        #     1 -> highly uniform spacing
        #     0 -> highly irregular spacing
        #
        ###########################################################################

        spacing_mean = np.nanmean(
            abs_distance_matrix,
            axis=1,
        )

        spacing_std = np.nanstd(
            abs_distance_matrix,
            axis=1,
        )

        spacing_cv = spacing_std / (spacing_mean + EPS)

        spacing_uniformity = 1.0 / (1.0 + spacing_cv)

        ###########################################################################
        # Handle rows before all EMAs become available
        ###########################################################################

        all_missing = np.all(
            ~np.isfinite(distance_matrix),
            axis=1,
        )

        spacing_uniformity[all_missing] = np.nan

        self._add_feature(
            df=df,
            name="EMASpacingUniformity",
            values=pd.Series(
                spacing_uniformity,
                index=df.index,
            ),
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 5. EMA Hierarchy Spread
        ###########################################################################
        #
        # Retrieve every EMA DIRECTLY through get_feature().
        #
        # This represents total dispersion of the full EMA hierarchy and is
        # different from any individual adjacent pair.
        ###########################################################################

        ema_series = []

        for period in periods:
            ema = internal_cache.ema[period]

            ema_series.append(ema)

        ema_matrix = np.column_stack(
            [
                ema.to_numpy(
                    dtype=np.float64,
                )
                for ema in ema_series
            ]
        )

        ema_max = np.nanmax(
            ema_matrix,
            axis=1,
        )

        ema_min = np.nanmin(
            ema_matrix,
            axis=1,
        )

        ema_mean = np.nanmean(
            ema_matrix,
            axis=1,
        )

        hierarchy_spread_raw = (ema_max - ema_min) / (np.abs(ema_mean) + EPS)

        hierarchy_spread = np.tanh(
            self._config.geometry_spread_scale * hierarchy_spread_raw
        )

        all_ema_missing = np.all(
            ~np.isfinite(ema_matrix),
            axis=1,
        )

        hierarchy_spread[all_ema_missing] = np.nan

        self._add_feature(
            df=df,
            name="EMAHierarchySpread",
            values=pd.Series(
                hierarchy_spread,
                index=df.index,
            ),
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 8
    # Trend Intelligence
    ###############################################################################
    
    def _trend_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct high-level moving-average trend intelligence.
    
        Generated Features
        ------------------
        TrendConfidence
            Non-directional measure of trend quality/reliability.
    
            Range:
                [0, 1]
    
            High values indicate:
                - consistent EMA slopes,
                - strong rolling-regression R²,
                - orderly EMA alignment,
                - organized EMA spacing.
    
        MovingAverageCompositeScore
            Directional summary of the complete moving-average structure.
    
            Range:
                [-1, 1]
    
            Positive:
                bullish trend structure.
    
            Negative:
                bearish trend structure.
    
            Near zero:
                neutral, mixed, or weak trend structure.
    
        Notes
        -----
        Previously generated dataframe features are retrieved directly through
        BaseFeatureGenerator.get_feature().
    
        Regression R² values are taken from ``self._regression_cache``,
        populated during Iteration 5.
        """
    
        periods = self._config.ema_periods
    
        if len(periods) < 2:
            raise RuntimeError(
                "Trend intelligence requires at least two configured EMA periods."
            )
    
        if not self._regression_cache:
            raise RuntimeError(
                "Regression cache is empty. "
                "Iteration 5 must run before Trend Intelligence."
            )
    
        ###########################################################################
        # 1. Retrieve directional structural features
        ###########################################################################
    
        alignment = self.get_feature(
            df=df,
            name="EMAAlignmentScore",
        ).astype(np.float64)
    
        trend_expansion = self.get_feature(
            df=df,
            name="TrendExpansion",
        ).astype(np.float64)
    
        trend_compression = self.get_feature(
            df=df,
            name="TrendCompression",
        ).astype(np.float64)
    
        spacing_uniformity = self.get_feature(
            df=df,
            name="EMASpacingUniformity",
        ).astype(np.float64)
    
        hierarchy_spread = self.get_feature(
            df=df,
            name="EMAHierarchySpread",
        ).astype(np.float64)
    
        ###########################################################################
        # 2. Price position across all EMA horizons
        ###########################################################################
    
        position_series = []
    
        for period in periods:
    
            position = self.get_feature(
                df=df,
                name="PricePositionEMA",
                postfix=str(period),
            )
    
            position_series.append(
                position.to_numpy(dtype=np.float64)
            )
    
        position_matrix = np.column_stack(
            position_series
        )
    
        mean_price_position = np.nanmean(
            position_matrix,
            axis=1,
        )
    
        mean_price_position = np.clip(
            mean_price_position,
            -1.0,
            1.0,
        )
    
        ###########################################################################
        # 3. EMA slope + regression-quality matrix
        ###########################################################################
    
        slope_series = []
        r2_series = []
    
        for period in periods:
    
            #######################################################################
            # Model-facing normalized slope
            #######################################################################
    
            slope = self.get_feature(
                df=df,
                name="EMASlope",
                postfix=str(period),
            )
    
            slope_series.append(
                slope.to_numpy(dtype=np.float64)
            )
    
            #######################################################################
            # Internal regression quality
            #######################################################################
    
            if period not in self._regression_cache:
                raise RuntimeError(
                    f"Missing rolling-regression result for EMA({period})."
                )
    
            regression = self._regression_cache[
                period
            ]
    
            r2_series.append(
                regression.r2.to_numpy(
                    dtype=np.float64
                )
            )
    
        slope_matrix = np.column_stack(
            slope_series
        )
    
        r2_matrix = np.column_stack(
            r2_series
        )
    
        ###########################################################################
        # R²-weighted slopes
        ###########################################################################
    
        weighted_slope_matrix = (
            slope_matrix
            *
            r2_matrix
        )
    
        ###########################################################################
        # Directional slope consensus
        #
        # Range approximately [-1, 1].
        ###########################################################################
    
        directional_slope = np.nanmean(
            weighted_slope_matrix,
            axis=1,
        )
    
        directional_slope = np.clip(
            directional_slope,
            -1.0,
            1.0,
        )
    
        ###########################################################################
        # Absolute slope quality
        ###########################################################################
    
        slope_strength = np.nanmean(
            np.abs(weighted_slope_matrix),
            axis=1,
        )
    
        slope_strength = np.clip(
            slope_strength,
            0.0,
            1.0,
        )
    
        ###########################################################################
        # Mean regression quality
        ###########################################################################
    
        regression_quality = np.nanmean(
            r2_matrix,
            axis=1,
        )
    
        regression_quality = np.clip(
            regression_quality,
            0.0,
            1.0,
        )
    
        ###########################################################################
        # 4. Crossover-state consensus
        ###########################################################################
    
        cross_strength_series = []
    
        for fast_period, slow_period in self._adjacent_ema_pairs():
    
            cross_strength = self.get_feature(
                df=df,
                name="EMACrossStrength",
                postfix=f"{fast_period}_{slow_period}",
            )
    
            cross_strength_series.append(
                cross_strength.to_numpy(
                    dtype=np.float64
                )
            )
    
        cross_strength_matrix = np.column_stack(
            cross_strength_series
        )
    
        crossover_consensus = np.nanmean(
            cross_strength_matrix,
            axis=1,
        )
    
        crossover_consensus = np.clip(
            crossover_consensus,
            -1.0,
            1.0,
        )
    
        ###########################################################################
        # 5. Distance-dynamics consensus
        ###########################################################################
    
        distance_delta_series = []
    
        for fast_period, slow_period in self._adjacent_ema_pairs():
    
            delta = self.get_feature(
                df=df,
                name="EMADistanceDelta",
                postfix=f"{fast_period}_{slow_period}",
            )
    
            distance_delta_series.append(
                delta.to_numpy(
                    dtype=np.float64
                )
            )
    
        distance_delta_matrix = np.column_stack(
            distance_delta_series
        )
    
        distance_expansion_direction = np.nanmean(
            distance_delta_matrix,
            axis=1,
        )
    
        distance_expansion_direction = np.clip(
            distance_expansion_direction,
            -1.0,
            1.0,
        )
    
        ###########################################################################
        # 6. Trend Confidence
        #
        # Confidence is intentionally NON-DIRECTIONAL.
        #
        # High confidence requires:
        #
        # - reliable regression fits,
        # - meaningful EMA slope strength,
        # - strong absolute alignment,
        # - organized EMA spacing,
        # - sufficiently developed EMA hierarchy.
        ###########################################################################
    
        alignment_quality = np.abs(
            alignment.to_numpy(
                dtype=np.float64
            )
        )
    
        spacing_quality = spacing_uniformity.to_numpy(
            dtype=np.float64
        )
    
        hierarchy_quality = hierarchy_spread.to_numpy(
            dtype=np.float64
        )
    
        confidence = (
            0.30 * regression_quality
            +
            0.25 * slope_strength
            +
            0.20 * alignment_quality
            +
            0.15 * spacing_quality
            +
            0.10 * hierarchy_quality
        )
    
        confidence = np.clip(
            confidence,
            0.0,
            1.0,
        )
    
        self._add_feature(
            df=df,
            name="TrendConfidence",
            values=pd.Series(
                confidence,
                index=df.index,
            ),
            valid_range=(0.0, 1.0),
        )
    
        ###########################################################################
        # 7. Directional Trend Score
        #
        # This score deliberately excludes TrendConfidence initially.
        #
        # It represents direction from several independent perspectives:
        #
        # - price location
        # - EMA ordering
        # - regression slope
        # - long/short EMA expansion
        # - pairwise crossover state
        # - changing EMA spacing
        ###########################################################################
    
        directional_score = (
            0.20 * mean_price_position
            +
            0.20 * alignment.to_numpy(dtype=np.float64)
            +
            0.20 * directional_slope
            +
            0.15 * trend_expansion.to_numpy(dtype=np.float64)
            +
            0.15 * crossover_consensus
            +
            0.10 * distance_expansion_direction
        )
    
        ###########################################################################
        # Weight direction by confidence
        #
        # Low-quality trend:
        #     directional signal is suppressed.
        #
        # High-quality trend:
        #     directional structure is preserved.
        ###########################################################################
    
        confidence_weight = (
            0.50
            +
            0.50 * confidence
        )
    
        composite = (
            directional_score
            *
            confidence_weight
        )
    
        ###########################################################################
        # Penalize excessive compression
        #
        # TrendCompression:
        #     0 -> compressed
        #     1 -> widely separated
        #
        # We do NOT eliminate compressed setups because compression can precede
        # breakouts. We apply only a mild quality adjustment.
        ###########################################################################
    
        compression = trend_compression.to_numpy(
            dtype=np.float64
        )
    
        structure_weight = (
            0.85
            +
            0.15 * compression
        )
    
        composite = (
            composite
            *
            structure_weight
        )
    
        ###########################################################################
        # Final robust bounding
        ###########################################################################
    
        composite = np.tanh(
            composite
        )
    
        composite = np.clip(
            composite,
            -1.0,
            1.0,
        )
    
        self._add_feature(
            df=df,
            name="MovingAverageCompositeScore",
            values=pd.Series(
                composite,
                index=df.index,
            ),
            valid_range=(-1.0, 1.0),
        )
    
        return df