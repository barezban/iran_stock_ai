"""Point-in-time market context features for a single stock.

The stock frame remains the ordinary :class:`FeaturePipeline` input. Shared
market data is supplied through :class:`~src.features.base.FeatureContext`, so
the generator follows the same one-frame contract as every other pipeline
stage. The context builder records a content fingerprint in ``identity`` to
make persistent feature-cache reuse safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Final, Mapping, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from config.constants import CLOSE, VOLUME
from src.core.cache import fingerprint

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_positive_integer,
    validate_windows,
)


EPS = 1e-12
MARKET_FRAME_CONTEXT_KEY = "market_context.frame"
MARKET_FINGERPRINT_IDENTITY_KEY = "market_context.fingerprint"


@dataclass(frozen=True, slots=True)
class MarketContextConfig:
    """Configuration and input schema for market-context generation."""

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "Market"

    trend_windows: tuple[int, ...] = (5, 20)
    include_market_trend: bool = True
    include_relative_strength: bool = True
    include_breadth: bool = True
    include_liquidity: bool = True
    include_regime: bool = True
    market_close_column: str = "TEDPIX_Close"
    equal_weight_column: str = "EqualWeight_Close"
    advance_count_column: str = "AdvanceCount"
    decline_count_column: str = "DeclineCount"
    up_volume_column: str = "UpVolume"
    down_volume_column: str = "DownVolume"
    market_turnover_column: str = "MarketTurnover"
    money_flow_column: str = "MoneyFlow"
    liquidity_windows: tuple[int, ...] = (20,)
    regime_window: int = 20

    def __post_init__(self) -> None:
        validate_common_config(self)
        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        object.__setattr__(
            self,
            "trend_windows",
            validate_windows("trend_windows", self.trend_windows),
        )

        object.__setattr__(
            self,
            "liquidity_windows",
            validate_windows("liquidity_windows", self.liquidity_windows),
        )
        
        validate_positive_integer("regime_window", self.regime_window)
        
        group_fields = (
            "include_market_trend",
            "include_relative_strength",
            "include_breadth",
            "include_liquidity",
            "include_regime",
        )
        
        for name in group_fields:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        
        if not any(getattr(self, name) for name in group_fields):
            raise ValueError(
                "At least one market-context feature group must be enabled."
            )

        column_fields = (
            "market_close_column",
            "equal_weight_column",
            "advance_count_column",
            "decline_count_column",
            "up_volume_column",
            "down_volume_column",
            "market_turnover_column",
            "money_flow_column",
        )
        columns = tuple(
            validate_non_blank(name, getattr(self, name)) for name in column_fields
        )
        
        if len(set(columns)) != len(columns):
            raise ValueError("Market context column names must be unique.")
        
        for name, column in zip(column_fields, columns):
            object.__setattr__(self, name, column)

###############################################################################
# Cache
###############################################################################

@dataclass(frozen=True, slots=True)
class MarketContextCache:
    """
    Aligned series used during one transform invocation.
    """

    stock_close: pd.Series
    stock_volume: pd.Series | None
    market_close: pd.Series | None
    equal_weight_close: pd.Series | None
    advance_count: pd.Series | None
    decline_count: pd.Series | None
    up_volume: pd.Series | None
    down_volume: pd.Series | None
    market_turnover: pd.Series | None
    money_flow: pd.Series | None


class MarketContextFeatures(BaseFeatureGenerator):
    """Generate causal stock-relative features from aligned market data."""

    def __init__(self, config: MarketContextConfig | None = None) -> None:
        
        self._config = resolve_feature_config(config, MarketContextConfig)
        
        metadata = FeatureMetadata(
            name="MarketContextFeatures",
            category="market_context",
            description="Point-in-time stock-relative market context features.",
            # Market-context names are already globally descriptive and form
            # a long-standing public schema, so no family prefix is added.
            feature_prefix="",
        )

        super().__init__(
            metadata=metadata,
            configuration=self._config,
        )


    @staticmethod
    def build_context(
        market_df: pd.DataFrame,
        context: FeatureContext | None = None,
        *,
        copy: bool = False,
    ) -> FeatureContext:
        """Return a context containing market data and its cache identity.

        Existing context dictionaries are copied, so binding market data does
        not unexpectedly mutate a caller-owned context. With ``copy=False`` the
        frame is shared for memory efficiency; mutation is still detected by
        the fingerprint check performed before every transform.
        """
        BaseFeatureGenerator._validate_frame_contract(market_df)
        if context is not None and not isinstance(context, FeatureContext):
            raise TypeError("context must be FeatureContext when provided.")
        if not isinstance(copy, bool):
            raise TypeError("copy must be boolean.")
        bound = FeatureContext(
            cache=dict(context.cache) if context is not None else {},
            metadata=dict(context.metadata) if context is not None else {},
            identity=dict(context.identity) if context is not None else {},
        )
        frame = market_df.copy(deep=True) if copy else market_df
        bound.cache[MARKET_FRAME_CONTEXT_KEY] = frame
        bound.identity[MARKET_FINGERPRINT_IDENTITY_KEY] = fingerprint(frame)
        return bound

    def transform_with_market(
        self,
        stock_df: pd.DataFrame,
        market_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Convenience API for direct use outside :class:`FeaturePipeline`."""
        return self.transform(stock_df, self.build_context(market_df))

    def validate_context(self, context: FeatureContext) -> None:
        """Verify market content against identity before any cache lookup."""
        super().validate_context(context)
        self._market_frame(context)

    def transform(
        self,
        stock_df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:
        """Append configured features using market data bound to ``context``."""
        if not self._config.enabled:
            return self.disabled_frame(stock_df)

        market_df = self._market_frame(context)
        self._validate(stock_df, market_df)
        feature_names = self._expected_feature_names()
        collisions = sorted(set(feature_names).intersection(stock_df.columns))
        if collisions:
            raise ValueError(
                f"Market-context feature columns already exist: {collisions}."
            )

        source_columns = tuple(stock_df.columns)
        data = self.prepare_frame(stock_df, context)
        cache = self._build_cache(stock_df, market_df)
        self.generated_features = []

        if self._config.include_market_trend:
            self._market_trend_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)
        if self._config.include_relative_strength:
            self._relative_strength_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)
        if self._config.include_breadth:
            self._breadth_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)
        if self._config.include_liquidity:
            self._liquidity_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)
        if self._config.include_regime:
            self._market_regime_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)
        self._market_intelligence(data)
        data = self.flush_feature_batch(data)

        data.loc[:, feature_names] = data.loc[:, feature_names].replace(
            [np.inf, -np.inf], np.nan
        )

        self.generated_features = list(feature_names)

        return self.finalize_frame(data, source_columns)

    @staticmethod
    def _market_frame(context: FeatureContext | None) -> pd.DataFrame:
        if not isinstance(context, FeatureContext):
            raise TypeError(
                "MarketContextFeatures requires FeatureContext. Create one with "
                "MarketContextFeatures.build_context(market_df)."
            )
        market_df = context.cache.get(MARKET_FRAME_CONTEXT_KEY)
        if not isinstance(market_df, pd.DataFrame):
            raise ValueError(
                "FeatureContext does not contain a market DataFrame. Use "
                "MarketContextFeatures.build_context(market_df)."
            )
        declared = context.identity.get(MARKET_FINGERPRINT_IDENTITY_KEY)
        actual = fingerprint(market_df)
        if not isinstance(declared, str) or declared != actual:
            raise ValueError(
                "Market context fingerprint is missing or stale. Rebuild the "
                "context with MarketContextFeatures.build_context(market_df)."
            )
        return market_df

    def _validate(self, stock_df: pd.DataFrame, market_df: pd.DataFrame) -> None:
        """Validate alignment, configured schema, and numeric input types."""
        self._validate_frame_contract(stock_df)
        self._validate_frame_contract(market_df)
        if not stock_df.index.equals(market_df.index):
            raise ValueError("stock_df and market_df must be aligned by index.")

        stock_required = [CLOSE]
        if self._config.include_liquidity:
            stock_required.append(VOLUME)
        market_required = self._required_market_columns()
        missing_stock = [column for column in stock_required if column not in stock_df]
        missing_market = [
            column for column in market_required if column not in market_df
        ]
        if missing_stock:
            raise KeyError(f"Missing stock columns: {missing_stock}.")
        if missing_market:
            raise KeyError(f"Missing market columns: {missing_market}.")

        non_numeric_stock = [
            column
            for column in stock_required
            if not is_numeric_dtype(stock_df[column].dtype)
        ]
        non_numeric_market = [
            column
            for column in market_required
            if not is_numeric_dtype(market_df[column].dtype)
        ]
        if non_numeric_stock or non_numeric_market:
            raise TypeError(
                "Market-context inputs must be numeric; invalid stock columns "
                f"{non_numeric_stock}, invalid market columns {non_numeric_market}."
            )
        if np.isinf(stock_df.loc[:, stock_required].to_numpy(dtype=np.float64)).any():
            raise ValueError("Market-context stock inputs cannot contain infinity.")
        if np.isinf(market_df.loc[:, market_required].to_numpy(dtype=np.float64)).any():
            raise ValueError("Market-context market inputs cannot contain infinity.")

    def _required_market_columns(self) -> tuple[str, ...]:
        columns: list[str] = []
        if (
            self._config.include_market_trend
            or self._config.include_relative_strength
            or self._config.include_regime
        ):
            columns.append(self._config.market_close_column)
        if self._config.include_market_trend or self._config.include_relative_strength:
            columns.append(self._config.equal_weight_column)
        if self._config.include_breadth:
            columns.extend(
                (
                    self._config.advance_count_column,
                    self._config.decline_count_column,
                    self._config.up_volume_column,
                    self._config.down_volume_column,
                )
            )
        if self._config.include_liquidity:
            columns.extend(
                (
                    self._config.market_turnover_column,
                    self._config.money_flow_column,
                )
            )
        return tuple(dict.fromkeys(columns))

    def _build_cache(
        self,
        stock_df: pd.DataFrame,
        market_df: pd.DataFrame,
    ) -> MarketContextCache:
        """Build per-call state without retaining data on the generator."""
        return MarketContextCache(
            stock_close=stock_df[CLOSE],
            stock_volume=stock_df.get(VOLUME),
            market_close=market_df.get(self._config.market_close_column),
            equal_weight_close=market_df.get(self._config.equal_weight_column),
            advance_count=market_df.get(self._config.advance_count_column),
            decline_count=market_df.get(self._config.decline_count_column),
            up_volume=market_df.get(self._config.up_volume_column),
            down_volume=market_df.get(self._config.down_volume_column),
            market_turnover=market_df.get(self._config.market_turnover_column),
            money_flow=market_df.get(self._config.money_flow_column),
        )

    def _expected_feature_names(self) -> tuple[str, ...]:
        names: list[str] = []
        if self._config.include_market_trend:
            for window in self._config.trend_windows:
                names.extend(
                    (f"TEDPIXReturn{window}", f"EqualWeightReturn{window}")
                )
        if self._config.include_relative_strength:
            for window in self._config.trend_windows:
                names.extend(
                    (f"RelativeReturn{window}", f"RelativeEqualWeight{window}")
                )
        if self._config.include_breadth:
            names.extend(
                (
                    "AdvanceRatio",
                    "BreadthBalance",
                    "UpVolumeRatio",
                    "VolumeBalance",
                    "BreadthStrength",
                )
            )
        if self._config.include_liquidity:
            for window in self._config.liquidity_windows:
                names.extend(
                    (
                        f"MarketTurnoverZ{window}",
                        f"MoneyFlowZ{window}",
                        f"RelativeLiquidity{window}",
                    )
                )
        if self._config.include_regime:
            names.extend(
                (
                    "MarketTrendStrength",
                    "MarketVolatility",
                    "BullMarketProbability",
                    "BearMarketProbability",
                    "SidewaysMarketProbability",
                )
            )
        if self._config.include_relative_strength:
            names.append("RelativeStrengthScore")
        if self._config.include_liquidity:
            names.append("LiquidityLeadershipScore")
        if self._config.include_breadth and self._config.include_regime:
            names.append("MarketParticipationScore")
        if self._config.include_relative_strength and self._config.include_regime:
            names.extend(("MarketOpportunityScore", "DefensiveStrengthScore"))
        return tuple(names)

    @staticmethod
    def _required(series: pd.Series | None, name: str) -> pd.Series:
        if series is None:
            raise RuntimeError(f"Validated market-context series {name!r} is absent.")
        return series

    @staticmethod
    def _rolling_return(series: pd.Series, window: int) -> pd.Series:
        return series.pct_change(window, fill_method=None).astype(np.float32)

    @staticmethod
    def _relative_return(
        stock_return: pd.Series,
        benchmark_return: pd.Series,
    ) -> pd.Series:
        denominator = (1.0 + benchmark_return).where(
            (1.0 + benchmark_return).abs().gt(EPS)
        )
        return ((1.0 + stock_return) / denominator - 1.0).astype(np.float32)

    @staticmethod
    def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        valid = denominator.where(denominator.abs().gt(EPS))
        return numerator.div(valid).astype(np.float32)

    @classmethod
    def _balance_ratio(
        cls,
        positive: pd.Series,
        negative: pd.Series,
    ) -> pd.Series:
        return cls._safe_divide(positive - negative, positive + negative)

    @staticmethod
    def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
        mean = series.rolling(window, min_periods=window).mean()
        std = series.rolling(window, min_periods=window).std(ddof=0)
        return ((series - mean) / std.where(std.gt(EPS))).astype(np.float32)

    @staticmethod
    def _sigmoid(series: pd.Series) -> pd.Series:
        bounded = series.clip(-30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-bounded))).astype(np.float32)

    @staticmethod
    def _clamp(
        series: pd.Series,
        lower: float = -1.0,
        upper: float = 1.0,
    ) -> pd.Series:
        return series.clip(lower, upper).astype(np.float32)

    def _market_trend_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> None:
        market = self._required(cache.market_close, "market_close")
        equal_weight = self._required(cache.equal_weight_close, "equal_weight_close")
        for window in self._config.trend_windows:
            self._add_feature(
                df=df,
                name=f"TEDPIXReturn{window}",
                values=pd.Series(self._rolling_return(market, window), index=df.index),
            )
            self._add_feature(
                df=df,
                name=f"EqualWeightReturn{window}",
                values=pd.Series(
                    self._rolling_return(equal_weight, window), index=df.index
                ),
            )

    def _relative_strength_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> None:
        market = self._required(cache.market_close, "market_close")
        equal_weight = self._required(cache.equal_weight_close, "equal_weight_close")
        for window in self._config.trend_windows:
            stock_return = self._rolling_return(cache.stock_close, window)
            self._add_feature(
                df=df,
                name=f"RelativeReturn{window}",
                values=pd.Series(
                    self._relative_return(
                        stock_return, self._rolling_return(market, window)
                    ),
                    index=df.index,
                ),
            )
            self._add_feature(
                df=df,
                name=f"RelativeEqualWeight{window}",
                values=pd.Series(
                    self._relative_return(
                        stock_return, self._rolling_return(equal_weight, window)
                    ),
                    index=df.index,
                ),
            )

    def _breadth_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> None:
        advances = self._required(cache.advance_count, "advance_count")
        declines = self._required(cache.decline_count, "decline_count")
        up_volume = self._required(cache.up_volume, "up_volume")
        down_volume = self._required(cache.down_volume, "down_volume")
        self._add_feature(
            df=df,
            name="AdvanceRatio",
            values=pd.Series(
                self._safe_divide(advances, advances + declines), index=df.index
            ),
        )
        breadth_balance = pd.Series(
            self._balance_ratio(advances, declines), index=df.index
        )
        self._add_feature(
            df=df,
            name="BreadthBalance",
            values=breadth_balance,
        )
        self._add_feature(
            df=df,
            name="UpVolumeRatio",
            values=pd.Series(
                self._safe_divide(up_volume, up_volume + down_volume), index=df.index
            ),
        )
        volume_balance = pd.Series(
            self._balance_ratio(up_volume, down_volume), index=df.index
        )
        self._add_feature(
            df=df,
            name="VolumeBalance",
            values=volume_balance,
        )
        self._add_feature(
            df=df,
            name="BreadthStrength",
            values=pd.Series(
                (breadth_balance * volume_balance).astype(np.float32),
                index=df.index,
            ),
        )

    def _liquidity_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> None:
        turnover = self._required(cache.market_turnover, "market_turnover")
        money_flow = self._required(cache.money_flow, "money_flow")
        stock_volume = self._required(cache.stock_volume, "stock_volume")
        for window in self._config.liquidity_windows:
            turnover_z = self._rolling_zscore(turnover, window)
            self._add_feature(
                df=df,
                name=f"MarketTurnoverZ{window}",
                values=pd.Series(turnover_z, index=df.index),
            )
            self._add_feature(
                df=df,
                name=f"MoneyFlowZ{window}",
                values=pd.Series(
                    self._rolling_zscore(money_flow, window), index=df.index
                ),
            )
            self._add_feature(
                df=df,
                name=f"RelativeLiquidity{window}",
                values=pd.Series(
                    (self._rolling_zscore(stock_volume, window) - turnover_z).astype(
                        np.float32
                    ),
                    index=df.index,
                ),
            )

    def _market_regime_features(
        self,
        df: pd.DataFrame,
        cache: MarketContextCache,
    ) -> None:
        market = self._required(cache.market_close, "market_close")
        window = self._config.regime_window
        daily_return = market.pct_change(fill_method=None)
        volatility = daily_return.rolling(window, min_periods=window).std(ddof=0)
        horizon_return = self._rolling_return(market, window)
        scaled_volatility = volatility * np.sqrt(float(window))
        raw_strength = horizon_return / scaled_volatility.where(
            scaled_volatility.gt(EPS)
        )
        trend_strength = pd.Series(
            np.tanh(raw_strength.to_numpy(dtype=np.float64)),
            index=df.index,
            dtype=np.float32,
        )
        bull = self._sigmoid(3.0 * trend_strength)
        bear = self._sigmoid(-3.0 * trend_strength)
        sideways = np.exp(-3.0 * trend_strength.abs()).astype(np.float32)
        total = bull + bear + sideways

        self._add_feature(
            df=df,
            name="MarketTrendStrength",
            values=pd.Series(trend_strength, index=df.index),
        )
        self._add_feature(
            df=df,
            name="MarketVolatility",
            values=pd.Series(volatility.astype(np.float32), index=df.index),
        )
        self._add_feature(
            df=df,
            name="BullMarketProbability",
            values=pd.Series((bull / total).astype(np.float32), index=df.index),
        )
        self._add_feature(
            df=df,
            name="BearMarketProbability",
            values=pd.Series((bear / total).astype(np.float32), index=df.index),
        )
        self._add_feature(
            df=df,
            name="SidewaysMarketProbability",
            values=pd.Series((sideways / total).astype(np.float32), index=df.index),
        )

    def _market_intelligence(self, df: pd.DataFrame) -> None:
        relative_strength_score: pd.Series | None = None
        if self._config.include_relative_strength:
            relative_columns = [
                name
                for window in self._config.trend_windows
                for name in (
                    f"RelativeReturn{window}",
                    f"RelativeEqualWeight{window}",
                )
            ]
            relative_strength = df.loc[:, relative_columns].mean(axis=1)
            relative_strength_score = pd.Series(
                self._clamp(relative_strength), index=df.index
            )
            self._add_feature(
                df=df,
                name="RelativeStrengthScore",
                values=relative_strength_score,
            )

        if self._config.include_liquidity:
            window = self._config.liquidity_windows[-1]
            leadership = df[f"RelativeLiquidity{window}"] * (
                1.0 - df[f"MarketTurnoverZ{window}"].clip(-1.0, 1.0)
            )
            self._add_feature(
                df=df,
                name="LiquidityLeadershipScore",
                values=pd.Series(self._clamp(leadership), index=df.index),
            )

        if self._config.include_breadth and self._config.include_regime:
            participation = df["BreadthStrength"] * (1.0 - df["BearMarketProbability"])
            self._add_feature(
                df=df,
                name="MarketParticipationScore",
                values=pd.Series(self._clamp(participation), index=df.index),
            )

        if self._config.include_relative_strength and self._config.include_regime:
            if relative_strength_score is None:
                raise RuntimeError("Relative-strength score was not generated.")
            opportunity = relative_strength_score * (1.0 - df["BullMarketProbability"])
            defensive = relative_strength_score * df["BearMarketProbability"]
            self._add_feature(
                df=df,
                name="MarketOpportunityScore",
                values=pd.Series(self._clamp(opportunity), index=df.index),
            )
            self._add_feature(
                df=df,
                name="DefensiveStrengthScore",
                values=pd.Series(self._clamp(defensive), index=df.index),
            )
