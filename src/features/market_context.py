"""
===============================================================================
Market Context Features
===============================================================================

Feature engineering using market-wide information.

This module requires two aligned DataFrames:

1. stock_df
2. market_df

Design Goals
------------
1. Production quality
2. Fully causal
3. No look-ahead bias
4. Configuration-driven
5. Reusable cache
6. Compatible with FeaturePipeline

Iterations
----------
1. Infrastructure
2. Market Trend
3. Relative Strength
4. Breadth
5. Liquidity
6. Market Regime
7. Market Intelligence
===============================================================================
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.constants import (
    CLOSE,
    VOLUME,
)

from .base import FeatureGenerator

###############################################################################
# Configuration
###############################################################################

@dataclass(slots=True)
class MarketContextConfig:
    """
    Configuration for MarketContextFeatures.
    """
    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Market windows
    ###########################################################################

    trend_windows: tuple[int, ...] = (5, 20)

    ###########################################################################
    # Feature groups
    ###########################################################################

    include_market_trend: bool = True
    include_relative_strength: bool = True
    include_breadth: bool = True
    include_liquidity: bool = True
    include_regime: bool = True

    ###########################################################################
    # column names
    ###########################################################################

    market_close_column: str = "TEDPIX_Close"
    equal_weight_column: str = "EqualWeight_Close"
    advance_count_column: str = "AdvanceCount"
    decline_count_column: str = "DeclineCount"
    up_volume_column: str = "UpVolume"
    down_volume_column: str = "DownVolume"
    market_turnover_column: str = "MarketTurnover"
    money_flow_column: str = "MoneyFlow"

    ###############################################################################
    # Liquidity
    ###############################################################################

    liquidity_windows: tuple[int, ...] = (20,)

    ###############################################################################
    # Market Regime
    ###############################################################################

    regime_window: int = 20

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class MarketContextCache:
    """
    Cached market and stock series.
    """

    ###########################################################################
    # Stock
    ###########################################################################

    stock_close: pd.Series

    stock_volume: pd.Series

    ###########################################################################
    # Market
    ###########################################################################

    market_close: pd.Series

    equal_weight_close: pd.Series

    advance_count: pd.Series

    decline_count: pd.Series

    up_volume: pd.Series

    down_volume: pd.Series

    market_turnover: pd.Series

    money_flow: pd.Series

    market_value: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class MarketContextFeatures(FeatureGenerator):
    def __init__(
        self,
        config: MarketContextConfig | None = None,
    ) -> None:
        super().__init__()

        self.config = config or MarketContextConfig()

        self._feature_columns: list[str] = []

    ###############################################################################
    # Validation
    ###############################################################################

    def _validate(
        self,
        stock_df: pd.DataFrame,
        market_df: pd.DataFrame,
    ) -> None:
        """
        Validate inputs.
        """

        if len(stock_df) != len(market_df):
            raise ValueError("stock_df and market_df must have identical lengths.")

        if not stock_df.index.equals(market_df.index):
            raise ValueError("stock_df and market_df must be aligned by index.")

        stock_required = (
            CLOSE,
            VOLUME,
        )

        for column in stock_required:
            if column not in stock_df.columns:
                raise KeyError(f"Missing stock column '{column}'.")

        market_required = (
            MarketContextConfig.market_close_column,
            MarketContextConfig.equal_weight_column,
            MarketContextConfig.advance_count_column,
            MarketContextConfig.decline_count_column,
            MarketContextConfig.up_volume_column,
            MarketContextConfig.down_volume_column,
            MarketContextConfig.market_turnover_column,
            MarketContextConfig.money_flow_column,
        )

        for column in market_required:
            if column not in market_df.columns:
                raise KeyError(f"Missing market column '{column}'.")

    ###############################################################################
    # Cache Builder
    ###############################################################################

    def _build_cache(
        self,
        stock_df: pd.DataFrame,
        market_df: pd.DataFrame,
    ) -> MarketContextCache:
        return MarketContextCache(
            #######################################################################
            # Stock
            #######################################################################
            stock_close=stock_df[CLOSE],
            stock_volume=stock_df[VOLUME],
            #######################################################################
            # Market
            #######################################################################
            market_close=market_df[MarketContextConfig.market_close_column],
            equal_weight_close=market_df[MarketContextConfig.equal_weight_column],
            advance_count=market_df[MarketContextConfig.advance_count_column],
            decline_count=market_df[MarketContextConfig.decline_count_column],
            up_volume=market_df[MarketContextConfig.up_volume_column],
            down_volume=market_df[MarketContextConfig.down_volume_column],
            market_turnover=market_df[MarketContextConfig.market_turnover_column],
            money_flow=market_df[MarketContextConfig.money_flow_column],
        )

    ###############################################################################
    # Public API
    ###############################################################################

    def transform(
        self,
        stock_df: pd.DataFrame,
        market_df: pd.DataFrame,
    ) -> pd.DataFrame:
        self._validate(
            stock_df,
            market_df,
        )

        data = stock_df.copy() if self.config.copy else stock_df

        cache = self._build_cache(
            stock_df,
            market_df,
        )

        ###########################################################################
        # Future iterations
        ###########################################################################

        if self.config.include_market_trend:
            data = self._market_trend_features(data, cache)

        if self.config.include_relative_strength:
            data = self._relative_strength_features(data, cache)

        if self.config.include_breadth:
            data = self._breadth_features(data, cache)

        if self.config.include_liquidity:
            data = self._liquidity_features(data, cache)

        if self.config.include_regime:
            data = self._market_regime_features(data, cache)

        data = self._market_intelligence(data, cache)

        if self.config.fillna:
            data = self._fill_missing(data)

        return data

    ###############################################################################
    # Utilities
    ###############################################################################

    @staticmethod
    def _fill_missing(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        return df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    @staticmethod
    def _rolling_return(
        series: pd.Series,
        window: int,
        log: bool = False,
    ) -> pd.Series:
        """
        Compute causal percentage return over a rolling window.

        Parameters
        ----------
        series
            Price series.

        window
            Return horizon.

        Returns
        -------
        Percentage return expressed as a decimal.

        Example
        -------
        Close(t) / Close(t-window) - 1
        """

        if log:
            return np.log(series / series.shift(window)).astype(np.float32)

        return series.pct_change(window).astype(np.float32)

    @staticmethod
    def _relative_return(
        stock_return: pd.Series,
        benchmark_return: pd.Series,
    ) -> pd.Series:
        """
        Compute normalized relative return.

        Positive values indicate that the stock outperformed the benchmark.

        Formula
        -------
        (1 + Rs) / (1 + Rm) - 1

        where

        Rs = stock return

        Rm = benchmark return
        """

        return (((1.0 + stock_return) / (1.0 + benchmark_return + 1e-12)) - 1.0).astype(
            np.float32
        )

    @staticmethod
    def _safe_divide(
        numerator: pd.Series,
        denominator: pd.Series,
    ) -> pd.Series:
        """
        Safe element-wise division.
        """
        return (numerator / (denominator + 1e-12)).astype(np.float32)

    @staticmethod
    def _balance_ratio(
        positive: pd.Series,
        negative: pd.Series,
    ) -> pd.Series:
        """
        Compute a normalized balance score in [-1, 1].

        +1 : all positive
         0 : balanced
        -1 : all negative
        """

        return ((positive - negative) / (positive + negative + 1e-12)).astype(
            np.float32
        )

    @staticmethod
    def _rolling_zscore(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Rolling causal z-score.

        z = (x - rolling_mean) / rolling_std
        """

        mean = series.rolling(window).mean()

        std = series.rolling(window).std()

        return ((series - mean) / (std + 1e-12)).astype(np.float32)

    @staticmethod
    def _rolling_volatility(
        returns: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Causal rolling volatility computed as the rolling standard
        deviation of returns.
        """
        return returns.rolling(window).std().astype(np.float32)

    @staticmethod
    def _sigmoid(
        x: pd.Series,
    ) -> pd.Series:
        """
        Smoothly map values to [0, 1].
        """
        return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)

    @staticmethod
    def _rolling_correlation(
        x: pd.Series,
        y: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Compute the causal rolling Pearson correlation
        between two series.
        """

        return x.rolling(window).corr(y).astype(np.float32)

    @staticmethod
    def _clamp(
        series: pd.Series,
        lower: float = -1.0,
        upper: float = 1.0,
    ) -> pd.Series:
        """
        Clamp values into a fixed interval.
        """

        return series.clip(lower, upper).astype(np.float32)

    ###############################################################################
    # Iteration 2
    # Market Trend Features
    ###############################################################################

    def _market_trend_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> pd.DataFrame:
        """
        Generate market trend features.

        Produced Features
        -----------------
        TEDPIXReturn5

        TEDPIXReturn20

        EqualWeightReturn5

        EqualWeightReturn20
        """

        ###########################################################################
        # TEDPIX
        ###########################################################################

        for window in self.config.trend_windows:
            df[f"TEDPIXReturn{window}"] = self._rolling_return(
                cache.market_close,
                window,
            )

        ###########################################################################
        # Equal Weight Index
        ###########################################################################

        for window in self.config.trend_windows:
            df[f"EqualWeightReturn{window}"] = self._rolling_return(
                cache.equal_weight_close,
                window,
            )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [f"TEDPIXReturn{w}" for w in self.config.trend_windows]
            + [f"EqualWeightReturn{w}" for w in self.config.trend_windows]
        )

        return df

    ###############################################################################
    # Iteration 3
    # Relative Strength Features
    ###############################################################################

    def _relative_strength_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> pd.DataFrame:
        """
        Generate relative-strength features.

        Produced Features
        -----------------
        RelativeReturn5

        RelativeReturn20

        RelativeEqualWeight5

        RelativeEqualWeight20
        """

        for window in self.config.trend_windows:
            #######################################################################
            # Stock return
            #######################################################################

            stock_return = self._rolling_return(
                cache.stock_close,
                window,
            )

            #######################################################################
            # TEDPIX return
            #######################################################################

            market_return = self._rolling_return(
                cache.market_close,
                window,
            )

            #######################################################################
            # Equal Weight return
            #######################################################################

            equal_return = self._rolling_return(
                cache.equal_weight_close,
                window,
            )

            #######################################################################
            # Relative vs TEDPIX
            #######################################################################

            df[f"RelativeReturn{window}"] = self._relative_return(
                stock_return,
                market_return,
            )

            #######################################################################
            # Relative vs Equal Weight
            #######################################################################

            df[f"RelativeEqualWeight{window}"] = self._relative_return(
                stock_return,
                equal_return,
            )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [f"RelativeReturn{w}" for w in self.config.trend_windows]
            + [f"RelativeEqualWeight{w}" for w in self.config.trend_windows]
        )

        return df

    ###############################################################################
    # Iteration 4
    # Breadth Features
    ###############################################################################

    def _breadth_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> pd.DataFrame:
        """
        Generate market breadth features.

        Produced Features
        -----------------
        AdvanceRatio

        BreadthBalance

        UpVolumeRatio

        VolumeBalance

        BreadthStrength
        """

        ###########################################################################
        # Total traded symbols
        ###########################################################################

        total = cache.advance_count + cache.decline_count

        ###########################################################################
        # 1. Advance Ratio
        ###########################################################################

        advance_ratio = self._safe_divide(
            cache.advance_count,
            total,
        )

        df["AdvanceRatio"] = advance_ratio

        ###########################################################################
        # 2. Breadth Balance
        ###########################################################################

        breadth_balance = self._balance_ratio(
            cache.advance_count,
            cache.decline_count,
        )

        df["BreadthBalance"] = breadth_balance

        ###########################################################################
        # 3. Up Volume Ratio
        ###########################################################################

        total_volume = cache.up_volume + cache.down_volume

        up_volume_ratio = self._safe_divide(
            cache.up_volume,
            total_volume,
        )

        df["UpVolumeRatio"] = up_volume_ratio

        ###########################################################################
        # 4. Volume Balance
        ###########################################################################

        volume_balance = self._balance_ratio(
            cache.up_volume,
            cache.down_volume,
        )

        df["VolumeBalance"] = volume_balance

        ###########################################################################
        # 5. Breadth Strength
        ###########################################################################
        #
        # Strong breadth exists only when
        # both participation and volume agree.
        #
        ###########################################################################

        breadth_strength = breadth_balance * volume_balance

        df["BreadthStrength"] = breadth_strength.astype(np.float32)

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "AdvanceRatio",
                "BreadthBalance",
                "UpVolumeRatio",
                "VolumeBalance",
                "BreadthStrength",
            ]
        )

        return df

    ###############################################################################
    # Iteration 5
    # Liquidity Features
    ###############################################################################

    def _liquidity_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> pd.DataFrame:
        """
        Generate market liquidity features.

        Produced Features
        -----------------
        MarketTurnoverZ20

        MoneyFlowZ20

        RelativeLiquidity20
        """

        window = self.config.liquidity_windows[0]

        ###########################################################################
        # 1. Market Turnover Regime
        ###########################################################################

        turnover_z = self._rolling_zscore(
            cache.market_turnover,
            window,
        )

        df[f"MarketTurnoverZ{window}"] = turnover_z

        ###########################################################################
        # 2. Money Flow Regime
        ###########################################################################

        money_flow_z = self._rolling_zscore(
            cache.money_flow,
            window,
        )

        df[f"MoneyFlowZ{window}"] = money_flow_z

        ###########################################################################
        # 3. Relative Liquidity
        #
        # Stock volume relative to market turnover regime.
        ###########################################################################

        stock_volume_z = self._rolling_zscore(
            cache.stock_volume,
            window,
        )

        relative_liquidity = stock_volume_z - turnover_z

        df[f"RelativeLiquidity{window}"] = relative_liquidity.astype(np.float32)

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                f"MarketTurnoverZ{window}",
                f"MoneyFlowZ{window}",
                f"RelativeLiquidity{window}",
            ]
        )

        return df

    ###############################################################################
    # Iteration 6
    # Market Regime Features
    ###############################################################################

    def _market_regime_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> pd.DataFrame:
        """
        Generate continuous market regime features.

        Produced Features
        -----------------
        MarketTrendStrength

        MarketVolatility

        BullMarketProbability

        BearMarketProbability

        SidewaysMarketProbability
        """

        window = self.config.regime_window

        ###########################################################################
        # Market Return
        ###########################################################################

        market_return = self._rolling_return(
            cache.market_close,
            window,
        )

        ###########################################################################
        # Market Volatility
        ###########################################################################

        market_volatility = self._rolling_volatility(
            market_return,
            window,
        )

        df["MarketVolatility"] = market_volatility

        ###########################################################################
        # Trend Strength
        ###########################################################################

        trend_strength = self._rolling_zscore(
            market_return,
            window,
        )

        df["MarketTrendStrength"] = trend_strength

        ###########################################################################
        # Bull Probability
        ###########################################################################

        bull_probability = self._sigmoid(trend_strength)

        ###########################################################################
        # Bear Probability
        ###########################################################################

        bear_probability = self._sigmoid(-trend_strength)

        ###########################################################################
        # Sideways Probability
        ###########################################################################

        sideways_probability = (np.exp(-np.abs(trend_strength))).astype(np.float32)

        ###########################################################################
        # Normalize probabilities
        ###########################################################################

        total = bull_probability + bear_probability + sideways_probability + 1e-12

        df["BullMarketProbability"] = (bull_probability / total).astype(np.float32)

        df["BearMarketProbability"] = (bear_probability / total).astype(np.float32)

        df["SidewaysMarketProbability"] = (sideways_probability / total).astype(
            np.float32
        )

        ###########################################################################
        # Register feature names
        ###########################################################################

        self._feature_columns.extend(
            [
                "MarketTrendStrength",
                "MarketVolatility",
                "BullMarketProbability",
                "BearMarketProbability",
                "SidewaysMarketProbability",
            ]
        )

        return df

    ###############################################################################
    # Iteration 7
    # Market Intelligence
    ###############################################################################

    def _market_intelligence(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> pd.DataFrame:
        """
        Generate high-level market intelligence features.

        Produced Features
        -----------------
        RelativeStrengthScore

        LiquidityLeadershipScore

        MarketParticipationScore

        MarketOpportunityScore

        DefensiveStrengthScore
        """

        ###########################################################################
        # Relative Strength
        #
        # Average outperformance versus both market benchmarks.
        ###########################################################################

        relative_strength = (
            df["RelativeReturn5"]
            + df["RelativeReturn20"]
            + df["RelativeEqualWeight5"]
            + df["RelativeEqualWeight20"]
        ) / 4.0

        df["RelativeStrengthScore"] = self._clamp(relative_strength)

        ###########################################################################
        # Liquidity Leadership
        #
        # Stocks attracting liquidity while the overall market is quiet
        # are often institutional accumulation candidates.
        ###########################################################################

        liquidity_leadership = df["RelativeLiquidity20"] * (
            1.0 - df["MarketTurnoverZ20"].clip(-1.0, 1.0)
        )

        df["LiquidityLeadershipScore"] = self._clamp(liquidity_leadership)

        ###########################################################################
        # Market Participation
        #
        # Strong participation requires both breadth and volume agreement.
        ###########################################################################

        participation = df["BreadthStrength"] * (1.0 - df["BearMarketProbability"])

        df["MarketParticipationScore"] = self._clamp(participation)

        ###########################################################################
        # Market Opportunity
        #
        # Favor stocks outperforming during weak markets.
        ###########################################################################

        opportunity = df["RelativeStrengthScore"] * (1.0 - df["BullMarketProbability"])

        df["MarketOpportunityScore"] = self._clamp(opportunity)

        ###########################################################################
        # Defensive Strength
        #
        # Stocks holding up during bearish conditions.
        ###########################################################################

        defensive = df["RelativeStrengthScore"] * df["BearMarketProbability"]

        df["DefensiveStrengthScore"] = self._clamp(defensive)

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "RelativeStrengthScore",
                "LiquidityLeadershipScore",
                "MarketParticipationScore",
                "MarketOpportunityScore",
                "DefensiveStrengthScore",
            ]
        )

        return df