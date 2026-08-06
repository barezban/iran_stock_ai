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

    ema: pd.DataFrame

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
            return df

        self._validate(df)

        cache = self._build_cache(self, df)

        #######################################################################
        # Feature generation
        #######################################################################

        self._build_emas(df, cache)
        self._trend_position(df, cache)
        self._trend_alignment(df)
        self._trend_slopes(df)
        self._crossovers(df)
        self._distance_features(df)
        self._trend_intelligence(df)

        # if self.config.fillna:
        #     data = self._fill_missing(data)

        return df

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

    def _build_cache(
        self,
        df: pd.DataFrame,
    ) -> MovingAverageCache:

        close = df[CLOSE]
        ema = self._build_emas(df)

        return MovingAverageCache(
            open=df[OPEN],
            high=df[HIGH],
            low=df[LOW],
            close=close,
            returns=close.pct_change(),
            log_returns=pd.Series(np.log(close / close.shift(1)), index=close.index),
            ema=ema,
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

        close = df[CLOSE]
        ema_all = pd.DataFrame()

        for period in self._config.ema_periods:

            ema = ta.ema(
                close=close,
                length=period,
            )

            if ema is None:
                raise RuntimeError(f"Unable to compute EMA({period}) using pandas-ta.")

            ema_all[f"EMA{period}"] = pd.Series(ema.astype(np.float32), index=df.index)

        return ema_all
            

    ###############################################################################
    # Iteration 3
    # Trend Position Features
    ###############################################################################

    def _trend_position(
        self,
        df: pd.DataFrame,
        cache: MovingAverageCache,
    ) -> None:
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
        emas = cache.ema

        for period in self._config.ema_periods:
            
            ema = emas[f"EMA{period}"]

            ####################################################################
            # Binary feature
            ####################################################################

            self.add_feature(
                df=df,
                name="PriceAboveEMA",
                values=pd.Series((close > ema).astype(np.int8), index=df.index),
                postfix=str(period),
            )

            ####################################################################
            # Continuous feature
            ####################################################################

            position = (close - ema) / (ema + EPS)

            self.add_feature(
                df=df,
                name="PricePositionEMA",
                values=pd.Series(
                    np.tanh(5.0 * position).astype(np.float32), index=df.index
                ),
                postfix=str(period),
            )

    ###############################################################################
    # Iteration 4
    # Trend Alignment Features
    ###############################################################################

    def _trend_alignment(
        self,
        df: pd.DataFrame,
        cache: MovingAverageCache,
    ) -> None:
        """
        Construct trend alignment features.

        Produces
        --------
        EMAAlignmentScore
        TrendCompression
        TrendExpansion
        """

        periods = self._config.ema_periods
        emas = cache.ema

        ####################################################################
        # 1. EMA Alignment Score
        ####################################################################

        bullish = np.column_stack(
            [
                (emas[f"EMA{periods[i]}"] > emas[f"EMA{periods[i+1]}"]).astype(np.float32)
                for i in range(len(periods) - 1)
            ]
        ).mean(axis=1)

        bearish = np.column_stack(
            [
                (emas[f"EMA{periods[i]}"] < emas[f"EMS{periods[i+1]}"]).astype(np.float32)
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

        ema_mean = emas.mean(axis=1)

        compression = emas.std(axis=1) / (ema_mean + EPS)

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

        shortest = emas[f"EMA{periods[0]}"]

        longest = emas[f"EMA{periods[-1]}"]

        expansion = (shortest - longest) / (longest + EPS)

        self.add_feature(
            df=df,
            name="TrendExpansion",
            values=pd.Series(
                np.tanh(5.0 * expansion).astype(np.float32),
                index=df.index
            ),
        )

    ###############################################################################
    # Iteration 5
    # Trend Slope Features
    ###############################################################################

    def _trend_slopes(
        self,
        df: pd.DataFrame,
        cache: MovingAverageCache,
    ) -> None:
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

        emas = cache.ema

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

        for period in self._config.ema_periods:
            ema_column = f"EMA{period}"

            if ema_column not in emas.columns:
                raise RuntimeError(f"{ema_column} has not been computed.")

            reg = self.rolling_regression(
                df[ema_column],
                window=self._config.slope_window,
            )

            ####################################################################
            # Cache complete regression result
            ####################################################################

            self._regression_cache[ema_column] = reg

            ####################################################################
            # Expose only normalized slope
            ####################################################################

            self.add_feature(
                df=df,
                name=f"EMA{period}Slope",
                values=pd.Series(
                    np.tanh(100.0 * reg.normalized_slope).astype(np.float32),
                    index=df.index,
                ),
            )

    ###############################################################################
    # Iteration 6
    # EMA Crossovers
    ###############################################################################

    def _crossovers(
        self,
        df: pd.DataFrame,
        cache: MovingAverageCache,
    ) -> None:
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

        emas = cache.ema

        periods = self._config.ema_periods

        for fast_period, slow_period in zip(periods[:-1], periods[1:]):
            fast_col = f"EMA{fast_period}"
            slow_col = f"EMA{slow_period}"

            if fast_col not in emas.columns:
                raise RuntimeError(f"{fast_col} not found.")

            if slow_col not in emas.columns:
                raise RuntimeError(f"{slow_col} not found.")

            fast = emas[fast_col]
            slow = emas[slow_col]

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
                    self._normalized_ema_distance(fast, slow, 5.0),
                    index=df.index
                ),
            )

    ###############################################################################
    # Iteration 7
    # Inter-EMA Distance Features
    ###############################################################################

    def _distance_features(
        self,
        df: pd.DataFrame,
        cache: MovingAverageCache,
    ) -> None:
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

        emas = cache.ema

        periods = self._config.ema_periods

        for fast_period, slow_period in zip(periods[:-1], periods[1:]):
            fast_column = f"EMA{fast_period}"
            slow_column = f"EMA{slow_period}"

            if fast_column not in emas.columns:
                raise RuntimeError(f"{fast_column} not found.")

            if slow_column not in emas.columns:
                raise RuntimeError(f"{slow_column} not found.")

            fast = emas[fast_column]
            slow = emas[slow_column]

            feature_name = f"EMA{fast_period}_{slow_period}Distance"

            self.add_feature(
                df=df,
                name=feature_name,
                values=pd.Series(
                    self._normalized_ema_distance(fast, slow, 5.0), index=df.index
                ),
            )

    ###############################################################################
    # Iteration 8
    # Trend Intelligence
    ###############################################################################

    def _trend_intelligence(
        self,
        df: pd.DataFrame,
    ) -> None:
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
        # Collect slope features
        ###########################################################################
        col_names = [f"EMA{p}Slope" for p in self._config.ema_periods]

        slopes_dataframe = self.get_features(df, col_names)

        slopes = slopes_dataframe.to_numpy(dtype=np.float32)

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
                    for p in self._config.ema_periods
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

        alignment = abs(self.get_feature(df, "EMAAlignmentScore")).to_numpy(dtype=np.float32)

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

        position_columns = [f"PricePositionEMA{p}" for p in self._config.ema_periods]

        price_position_emas = self.get_features(df, position_columns)

        position = price_position_emas.mean(axis=1)

        alignment = self.get_feature(df, "EMAAlignmentScore")

        expansion = self.get_feature(df, "TrendExpansion")

        compression = 1.0 - self.get_feature(df, "TrendCompression")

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
