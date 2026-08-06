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

from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
)

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from .configuration import resolve_feature_config, validate_common_config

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
    dtype: str = "float32"
    copy: bool = True
    fillna: bool = False

    atr_length = 14
    hv_window = 20
    regime_window = 20

    def __post_init__(self) -> None:
        validate_common_config(self)

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class VolatilityCache:
    """
    Frequently used cached series.
    """

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

    returns: pd.Series
    log_returns: pd.Series

    true_range: pd.Series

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
            version="1.0.0",
            description="Volatility and volatility-regime feature generator.",
            feature_prefix="Volatility",
            tags=("price", "volatility", "risk"),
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

        if not self.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        self._validate(df)

        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        ###################################################################
        # Feature generation
        ###################################################################

        data = self._atr_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)

        data = self._historical_volatility(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)

        data = self._volatility_regime(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)

        data = self._volatility_intelligence(data)

        if self._config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(
        df: pd.DataFrame,
    ) -> None:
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
    ) -> VolatilityCache:
        
        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open_ = df[OPEN]

        previous_close = close.shift(1)
        
        returns = close.pct_change()
        log_returns = pd.Series(np.log(close / close.shift(1)), index=close.index)

        true_range = pd.concat(
            [
                high - low,
                (high - previous_close).abs(),
                (low - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        return VolatilityCache(
            open=open_,
            high=high,
            low=low,
            close=close,
            returns=returns,
            log_returns=log_returns,
            true_range=true_range,
        )

    ###########################################################################
    # Utilities
    ###########################################################################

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
    def rolling_percentile(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        def func(x):
            return np.mean(x <= x[-1])

        return (
            series.rolling(window, min_periods=window)
            .apply(func, raw=True)
            .astype(np.float32)
        )

    @staticmethod
    def slope(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Rolling least-squares slope.
        """

        x = np.arange(window, dtype=np.float64)

        x_center = x - x.mean()

        denom = np.sum(x_center**2)

        def calc(y):
            y = np.asarray(y, dtype=np.float64)

            yc = y - y.mean()

            return np.sum(yc * x_center) / denom

        return (
            series.rolling(window, min_periods=window)
            .apply(calc, raw=True)
            .astype(np.float32)
        )

    @staticmethod
    def r2(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Rolling linear regression coefficient of determination.
        """

        x = np.arange(window, dtype=np.float64)

        def calc(y):
            y = np.asarray(y, dtype=np.float64)

            if np.any(np.isnan(y)):
                return np.nan

            coef = np.polyfit(x, y, 1)

            pred = coef[0] * x + coef[1]

            ss_res = np.sum((y - pred) ** 2)

            ss_tot = np.sum((y - y.mean()) ** 2)

            if ss_tot < EPS:
                return np.nan

            return 1.0 - ss_res / ss_tot

        return (
            series.rolling(window, min_periods=window)
            .apply(calc, raw=True)
            .astype(np.float32)
        )

    @staticmethod
    def normalize(
        series: pd.Series,
        reference: pd.Series,
    ) -> pd.Series:
        """
        Scale-invariant normalization.
        """

        return (series / (reference + EPS)).astype(np.float32)

    @staticmethod
    def _fill_missing(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        return df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    ###############################################################################
    # Iteration 2
    # ATR Features
    ###############################################################################

    def _atr_features(
        self,
        df: pd.DataFrame,
        cache: VolatilityCache,
    ) -> pd.DataFrame:
        """
        Compute ATR-based volatility features.

        Internal Features
        -----------------
        ATR14

        ML Features
        -----------
        ATRRatio14
        """

        ####################################################################
        # Average True Range (ATR)
        ####################################################################

        atr = cache.true_range.rolling(self._config.atr_length).mean()

        ####################################################################
        # ATR normalized by price
        ####################################################################

        self.add_feature(
            df=df,
            name="ATRRatio",
            values=pd.Series(
                (atr / (cache.close + EPS)).astype(np.float32), index=df.index
            ),
            postfix=str(self._config.atr_length)
        )

        return df

    ###############################################################################
    # Iteration 3
    # Historical Volatility
    ###############################################################################

    def _historical_volatility(
        self,
        df: pd.DataFrame,
        cache: VolatilityCache,
    ) -> pd.DataFrame:
        """
        Construct statistical volatility features.

        Internal
        --------
        ATR14

        ML Features
        -----------
        HistoricalVolatility20
        RelativeATR
        """

        ####################################################################
        # Historical Volatility
        #
        # Standard deviation of log returns.
        #
        # We intentionally DO NOT annualize because our prediction horizon
        # is only 5 candles.
        ####################################################################

        hv = cache.log_returns.rolling(
            self._config.hv_window,
            min_periods= self._config.hv_window,
        ).std()

        self.add_feature(
            df=df,
            name="HistoricalVolatility",
            values=pd.Series(hv.astype(np.float32), index=df.index),
            postfix=str(self._config.hv_window)
        )

        ####################################################################
        # Relative ATR
        #
        # ATR compared to its own recent average.
        ####################################################################

        atr = cache.true_range.rolling(self._config.atr_length).mean()

        atr_mean = (
            atr.rolling(
                self._config.regime_window,
                min_periods=self._config.regime_window,
            )
            .mean()
        )

        self.add_feature(
            df=df,
            name="RelativeATR",
            values=pd.Series(
                (atr / (atr_mean + EPS)).astype(np.float32),
                index=df.index
            ),
        )

        return df

    ###############################################################################
    # Iteration 4
    # Volatility Regime
    ###############################################################################

    def _volatility_regime(
        self,
        df: pd.DataFrame,
        cache: VolatilityCache,
    ) -> pd.DataFrame:
        """
        Construct volatility regime features.

        ML Features
        -----------
        VolatilityExpansion

        Notes
        -----
        Positive values indicate expanding volatility.

        Negative values indicate contracting volatility.

        Approximately zero indicates a stable volatility regime.
        """

        ####################################################################
        # Short-term and long-term ATR averages
        ####################################################################

        atr = cache.true_range.rolling(self._config.atr_length).mean()

        atr_short = (
            atr.rolling(
                5,
                min_periods=5,
            )
            .mean()
        )

        atr_long = (
            atr.rolling(
                20,
                min_periods=20,
            )
            .mean()
        )

        ####################################################################
        # Volatility Expansion
        #
        # > 0  : expanding volatility
        # < 0  : contracting volatility
        ####################################################################

        expansion = (atr_short - atr_long) / (atr_long + EPS)

        ####################################################################
        # Prevent extreme outliers
        ####################################################################

        expansion = np.tanh(expansion)

        self.add_feature(
            df=df,
            name="VolatilityExpansion",
            values=pd.Series(expansion.astype(np.float32), index=df.index),
        )

        return df

    ###############################################################################
    # Iteration 5
    # Volatility Intelligence
    ###############################################################################

    def _volatility_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct the final volatility intelligence feature.

        ML Features
        -----------
        VolatilityCompositeScore

        Notes
        -----
        The score summarizes the current volatility environment by combining:
            • Absolute volatility (ATRRatio14)
            • Statistical volatility (HistoricalVolatility20)
            • Relative volatility (RelativeATR)
            • Volatility regime (VolatilityExpansion)

        Output range:
            [0, 1]
        """

        ####################################################################
        # Robust normalization
        ####################################################################

        atr_ratio = self.get_feature(df, "ATRRatio", str(self._config.atr_length))
        historical_volatility = self.get_feature(df, "HistoricalVolatility", str(self._config.hv_window))
        relative_atr = self.get_feature(df, "RelativeATR")
        volatility_expansion = self.get_feature(df, "VolatilityExpansion")


        atr = np.tanh(10.0 * atr_ratio)
        hv = np.tanh(100.0 * historical_volatility)
        relative_atr = np.tanh(relative_atr - 1.0)
        regime = (volatility_expansion + 1.0) / 2.0

        ####################################################################
        # Composite score
        #
        # Weighting philosophy:
        #
        # 35%  Relative volatility
        # 30%  Volatility regime
        # 20%  ATR
        # 15%  Historical volatility
        ####################################################################

        score = 0.35 * relative_atr + 0.30 * regime + 0.20 * atr + 0.15 * hv

        ####################################################################
        # Normalize to [0, 1]
        ####################################################################

        score = (score - min(score)) / (max(score) - min(score) + EPS)

        self.add_feature(
            df=df,
            name="VolatilityCompositeScore",
            values=pd.Series(score.clip(0.0, 1.0).astype(np.float32), index=df.index),
        )

        return df
