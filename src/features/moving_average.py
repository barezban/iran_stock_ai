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
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    ema_periods: tuple[int, ...] = (10, 20, 50, 100)

    slope_window: int = 5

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

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series
    
    returns: pd.Series
    log_returns: pd.Series

###############################################################################
# Rolling Regression Result
###############################################################################

@dataclass(slots=True)
class RollingRegressionResult:
    """
    Rolling least-squares regression result.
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
            feature_prefix="MovAvg",
            tags=("price", "trend", "moving_average"),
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

        if not self.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        self._validate(df)

        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._build_emas(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._trend_position(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._trend_alignment(data)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._trend_slopes(data)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._crossovers(data)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._distance_features(data)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._trend_intelligence(data)

        if self.config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        required = (
            OPEN,
            HIGH,
            LOW,
            CLOSE,
        )

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    ###########################################################################
    # Cache Builder
    ###########################################################################

    @staticmethod
    def _build_cache(
        df: pd.DataFrame,
    ) -> MovingAverageCache:
        close = df[CLOSE]

        return MovingAverageCache(
            open=df[OPEN],
            high=df[HIGH],
            low=df[LOW],
            close=close,
            returns=close.pct_change(),
            log_returns=np.log(close / close.shift(1)),
        )

    ###########################################################################
    # Utility Functions
    ###########################################################################

    @staticmethod
    def rolling_regression(
        series: pd.Series,
        window: int,
    ) -> RollingRegressionResult:
        """
        Rolling linear regression.

        Computes

        - slope
        - normalized slope
        - intercept
        - R²

        using a single rolling calculation.
        """

        values = series.to_numpy(dtype=np.float64)

        n = len(values)

        slope = np.full(n, np.nan, dtype=np.float32)
        normalized = np.full(n, np.nan, dtype=np.float32)
        intercept = np.full(n, np.nan, dtype=np.float32)
        r2 = np.full(n, np.nan, dtype=np.float32)

        x = np.arange(window, dtype=np.float64)

        x_mean = x.mean()

        x_center = x - x_mean

        denominator = np.sum(x_center**2)

        for i in range(window - 1, n):
            y = values[i - window + 1 : i + 1]

            if np.isnan(y).any():
                continue

            y_mean = y.mean()

            y_center = y - y_mean

            m = np.sum(x_center * y_center) / denominator

            b = y_mean - m * x_mean

            prediction = m * x + b

            ss_res = np.sum((y - prediction) ** 2)

            ss_tot = np.sum((y - y_mean) ** 2)

            if ss_tot <= EPS:
                score = 0.0
            else:
                score = 1.0 - ss_res / ss_tot

            slope[i] = m

            normalized[i] = m / (y_mean + EPS)

            intercept[i] = b

            r2[i] = np.clip(score, 0.0, 1.0)

        return RollingRegressionResult(
            slope=pd.Series(slope, index=series.index),
            normalized_slope=pd.Series(
                normalized,
                index=series.index,
            ),
            intercept=pd.Series(
                intercept,
                index=series.index,
            ),
            r2=pd.Series(
                r2,
                index=series.index,
            ),
        )

    @staticmethod
    def rolling_zscore(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        mean = series.rolling(
            window,
            min_periods=window,
        ).mean()

        std = series.rolling(
            window,
            min_periods=window,
        ).std()

        return ((series - mean) / (std + EPS)).astype(np.float32)

    @staticmethod
    def normalize(
        numerator: pd.Series,
        denominator: pd.Series,
    ) -> pd.Series:
        return (numerator / (denominator + EPS)).astype(np.float32)

    @staticmethod
    def _fill_missing(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        return df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    @staticmethod
    def _normalized_ema_distance(
        fast: pd.Series,
        slow: pd.Series,
        scale: float = 5.0,
    ) -> pd.Series:
        distance = (fast - slow) / (slow + EPS)
        return np.tanh(scale * distance).astype(np.float32)

    ###############################################################################
    # Iteration 2
    # EMA Construction
    ###############################################################################

    def _build_emas(
        self,
        df: pd.DataFrame,
        cache: MovingAverageCache,
    ) -> pd.DataFrame:
        """
        Construct all exponential moving averages defined in the configuration.

        Notes
        -----
        These EMA columns are considered INTERNAL FEATURES and are intended
        to support later feature groups (trend position, alignment, slope,
        crossovers, etc.).

        No model-ready features are produced in this iteration.
        """

        close = cache.close

        # Optional registry of internal columns
        if not hasattr(self, "_internal_columns"):
            self._internal_columns = []

        for period in self.config.ema_periods:
            column = f"EMA{period}"

            ema = ta.ema(
                close=close,
                length=period,
            )

            if ema is None:
                raise RuntimeError(f"Unable to compute EMA({period}) using pandas-ta.")

            self.add_feature(
                df=df,
                name=column,
                values=pd.Series(ema.astype(np.float32), index=df.index),
            )

            self._internal_columns.append(column)

        return df

    ###############################################################################
    # Iteration 3
    # Trend Position Features
    ###############################################################################

    def _trend_position(
        self,
        df: pd.DataFrame,
        cache: MovingAverageCache,
    ) -> pd.DataFrame:
        """
        Construct trend-position features.

        For every EMA period defined in the configuration, generate:

        Binary
        ------
        PriceAboveEMA{period}

        Continuous
        ----------
        PricePositionEMA{period}

        where

        PricePositionEMA = (Close - EMA) / EMA

        Positive values indicate price above the EMA.

        Negative values indicate price below the EMA.
        """

        close = cache.close

        # Optional registry of model features
        if not hasattr(self, "_feature_columns"):
            self._feature_columns = []

        for period in self.config.ema_periods:
            ema_column = f"EMA{period}"

            if ema_column not in df.columns:
                raise RuntimeError(f"{ema_column} has not been constructed.")

            ema = df[ema_column]

            ####################################################################
            # Binary feature
            ####################################################################

            above_column = f"PriceAboveEMA{period}"

            self.add_feature(
                df=df,
                name=above_column,
                values=pd.Series((close > ema).astype(np.int8), index=df.index),
            )

            ####################################################################
            # Continuous feature
            ####################################################################

            position_column = f"PricePositionEMA{period}"

            position = (close - ema) / (ema + EPS)

            self.add_feature(
                df=df,
                name=position_column,
                values=pd.Series(
                    np.tanh(5.0 * position).astype(np.float32), index=df.index
                ),
            )

            self._feature_columns.extend(
                [
                    above_column,
                    position_column,
                ]
            )

        return df

    ###############################################################################
    # Iteration 4
    # Trend Alignment Features
    ###############################################################################

    def _trend_alignment(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct trend alignment features.

        Produces
        --------
        EMAAlignmentScore
        TrendCompression
        TrendExpansion
        """

        periods = self.config.ema_periods

        ema_columns = [f"EMA{p}" for p in periods]

        for col in ema_columns:
            if col not in df.columns:
                raise RuntimeError(f"{col} has not been computed.")

        ####################################################################
        # 1. EMA Alignment Score
        ####################################################################

        bullish = np.column_stack(
            [
                (df[f"EMA{periods[i]}"] > df[f"EMA{periods[i + 1]}"]).astype(np.float32)
                for i in range(len(periods) - 1)
            ]
        ).mean(axis=1)

        bearish = np.column_stack(
            [
                (df[f"EMA{periods[i]}"] < df[f"EMA{periods[i + 1]}"]).astype(np.float32)
                for i in range(len(periods) - 1)
            ]
        ).mean(axis=1)

        self.add_feature(
            df=df,
            name="EMAAlignmentScore",
            values=pd.Series((bullish - bearish).astype(np.float32), index=df.index),
        )

        ####################################################################
        # 2. Trend Compression
        #
        # Small values indicate compressed EMAs.
        # Large values indicate well-separated EMAs.
        ####################################################################

        ema_matrix = np.column_stack(
            [df[col].to_numpy(dtype=np.float32) for col in ema_columns]
        )

        ema_mean = ema_matrix.mean(axis=1)

        compression = ema_matrix.std(axis=1) / (ema_mean + EPS)

        self.add_feature(
            df=df,
            name="TrendCompression",
            values=pd.Series(
                np.tanh(20.0 * compression).astype(np.float32), index=df.index
            ),
        )

        ####################################################################
        # 3. Trend Expansion
        #
        # Distance between shortest and longest EMA.
        ####################################################################

        shortest = df[f"EMA{periods[0]}"]

        longest = df[f"EMA{periods[-1]}"]

        expansion = (shortest - longest) / (longest + EPS)

        self.add_feature(
            df=df,
            name="TrendExpansion",
            values=pd.Series(
                np.tanh(5.0 * expansion).astype(np.float32), index=df.index
            ),
        )

        ####################################################################
        # Register ML features
        ####################################################################

        if not hasattr(self, "_feature_columns"):
            self._feature_columns = []

        self._feature_columns.extend(
            [
                "EMAAlignmentScore",
                "TrendCompression",
                "TrendExpansion",
            ]
        )

        return df

    ###############################################################################
    # Iteration 5
    # Trend Slope Features
    ###############################################################################

    def _trend_slopes(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct normalized EMA slope features.

        For every EMA period defined in the configuration:

            EMA{period}Slope

        The slope is computed by fitting a rolling least-squares regression
        to the EMA series and then normalizing it by the EMA itself.

        Positive values
            Rising trend

        Negative values
            Falling trend

        Values are compressed into [-1, 1] using tanh().
        """

        if not hasattr(self, "_feature_columns"):
            self._feature_columns = []

        ####################################################################
        # Regression cache
        ####################################################################

        self._regression_cache: dict[
            str,
            RollingRegressionResult,
        ] = {}

        ####################################################################
        # Compute regression for every EMA
        ####################################################################

        for period in self.config.ema_periods:
            ema_column = f"EMA{period}"

            if ema_column not in df.columns:
                raise RuntimeError(f"{ema_column} has not been computed.")

            reg = self.rolling_regression(
                df[ema_column],
                window=self.config.slope_window,
            )

            ####################################################################
            # Cache complete regression result
            ####################################################################

            self._regression_cache[ema_column] = reg

            ####################################################################
            # Expose only normalized slope
            ####################################################################

            feature = f"EMA{period}Slope"

            self.add_feature(
                df=df,
                name=feature,
                values=pd.Series(
                    np.tanh(100.0 * reg.normalized_slope).astype(np.float32),
                    index=df.index,
                ),
            )

            self._feature_columns.append(feature)

        return df

    ###############################################################################
    # Iteration 6
    # EMA Crossovers
    ###############################################################################

    def _crossovers(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct EMA crossover features.

        For every adjacent EMA pair, generate:

            EMAxCrossAboveEMAy
            EMAxCrossBelowEMAy
            EMAx_yCrossStrength

        where

            x < y

        CrossStrength is a normalized continuous feature that measures
        the separation between the two EMAs.

        This implementation automatically supports any number of EMA periods.
        """

        if not hasattr(self, "_feature_columns"):
            self._feature_columns = []

        periods = self.config.ema_periods

        for fast_period, slow_period in zip(periods[:-1], periods[1:]):
            fast_col = f"EMA{fast_period}"
            slow_col = f"EMA{slow_period}"

            if fast_col not in df.columns:
                raise RuntimeError(f"{fast_col} not found.")

            if slow_col not in df.columns:
                raise RuntimeError(f"{slow_col} not found.")

            fast = df[fast_col]
            slow = df[slow_col]

            ####################################################################
            # Bullish crossover
            ####################################################################

            bullish_col = f"EMA{fast_period}CrossAboveEMA{slow_period}"

            bullish = (fast > slow) & (fast.shift(1) <= slow.shift(1))

            self.add_feature(
                df=df,
                name=bullish_col,
                values=pd.Series(bullish.astype(np.int8), index=df.index),
            )

            ####################################################################
            # Bearish crossover
            ####################################################################

            bearish_col = f"EMA{fast_period}CrossBelowEMA{slow_period}"

            bearish = (fast < slow) & (fast.shift(1) >= slow.shift(1))

            self.add_feature(
                df=df,
                name=bearish_col,
                values=pd.Series(bearish.astype(np.int8), index=df.index),
            )

            ####################################################################
            # Cross strength
            ####################################################################

            strength_col = f"EMA{fast_period}_{slow_period}CrossStrength"

            self.add_feature(
                df=df,
                name=strength_col,
                values=pd.Series(
                    self._normalized_ema_distance(fast, slow, 5.0), index=df.index
                ),
            )

            self._feature_columns.extend(
                [
                    bullish_col,
                    bearish_col,
                    strength_col,
                ]
            )

        return df

    ###############################################################################
    # Iteration 7
    # Inter-EMA Distance Features
    ###############################################################################

    def _distance_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct normalized inter-EMA distance features.

        For every adjacent EMA pair:

            EMAx_yDistance

        where

            x < y

        Positive values
            Fast EMA above slow EMA

        Negative values
            Fast EMA below slow EMA

        Values are compressed into [-1, 1] using tanh().
        """

        if not hasattr(self, "_feature_columns"):
            self._feature_columns = []

        periods = self.config.ema_periods

        for fast_period, slow_period in zip(periods[:-1], periods[1:]):
            fast_column = f"EMA{fast_period}"
            slow_column = f"EMA{slow_period}"

            if fast_column not in df.columns:
                raise RuntimeError(f"{fast_column} not found.")

            if slow_column not in df.columns:
                raise RuntimeError(f"{slow_column} not found.")

            fast = df[fast_column]
            slow = df[slow_column]

            feature_name = f"EMA{fast_period}_{slow_period}Distance"

            self.add_feature(
                df=df,
                name=feature_name,
                values=pd.Series(
                    self._normalized_ema_distance(fast, slow, 5.0), index=df.index
                ),
            )

            self._feature_columns.append(feature_name)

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
        Construct the final moving-average intelligence features.

        ML Features
        -----------
        MovingAverageTrendConfidence

        MovingAverageCompositeScore

        Notes
        -----
        MovingAverageTrendConfidence measures how reliable the current trend is.

        MovingAverageCompositeScore summarizes all moving-average information
        into a single normalized feature for downstream ML models.
        """

        ###########################################################################
        # Required columns
        ###########################################################################

        required = [
            "EMAAlignmentScore",
            "TrendCompression",
            "TrendExpansion",
        ]

        for p in self.config.ema_periods:
            required.append(f"PricePositionEMA{p}")
            required.append(f"EMA{p}Slope")

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise RuntimeError(f"Missing moving-average features: {missing}")

        ###########################################################################
        # Collect slope features
        ###########################################################################

        slope_columns = [f"EMA{p}Slope" for p in self.config.ema_periods]

        slopes = df[slope_columns].to_numpy(dtype=np.float32)

        ###########################################################################
        # Internal R² weighting
        #
        # During Iteration 5 the rolling regression engine should store
        # the R² internally:
        #
        # self._regression_cache["EMA10"] = reg
        #
        ###########################################################################

        if hasattr(self, "_regression_cache"):
            r2_matrix = np.column_stack(
                [
                    self._regression_cache[f"EMA{p}"].r2.to_numpy(dtype=np.float32)
                    for p in self.config.ema_periods
                ]
            )

        else:
            #
            # Fallback for backward compatibility
            #
            r2_matrix = np.ones_like(slopes)

        ###########################################################################
        # Weighted slopes
        ###########################################################################

        weighted_slopes = slopes * r2_matrix

        ###########################################################################
        # Trend Confidence
        #
        # High confidence when:
        #
        # • EMA slopes are large
        # • R² is high
        # • EMA alignment is strong
        ###########################################################################

        slope_strength = np.mean(
            np.abs(weighted_slopes),
            axis=1,
        )

        alignment = np.abs(df["EMAAlignmentScore"]).to_numpy(dtype=np.float32)

        confidence = 0.60 * slope_strength + 0.40 * alignment

        confidence = np.clip(
            confidence,
            0.0,
            1.0,
        )

        self.add_feature(
            df=df,
            name="MovingAverageTrendConfidence",
            values=pd.Series(confidence.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Composite Score
        ###########################################################################

        position_columns = [f"PricePositionEMA{p}" for p in self.config.ema_periods]

        position = df[position_columns].mean(axis=1)

        alignment = df["EMAAlignmentScore"]

        expansion = df["TrendExpansion"]

        compression = 1.0 - df["TrendCompression"]

        score = (
            0.30 * position
            + 0.25 * alignment
            + 0.20 * expansion
            + 0.15 * compression
            + 0.10 * confidence
        )

        ###########################################################################
        # Squash into [-1,1]
        ###########################################################################

        score = np.tanh(score)

        self.add_feature(
            df=df,
            name="MovingAverageCompositeScore",
            values=pd.Series(score.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        if not hasattr(self, "_feature_columns"):
            self._feature_columns = []

        self._feature_columns.extend(
            [
                "MovingAverageTrendConfidence",
                "MovingAverageCompositeScore",
            ]
        )

        return df
