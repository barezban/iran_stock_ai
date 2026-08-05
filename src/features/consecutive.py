from __future__ import annotations

from dataclasses import dataclass, field

from typing import Literal, Optional

import numpy as np
import pandas as pd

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
    validate_non_blank,
    validate_windows,
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

@dataclass(frozen=True, slots=True)
class ConsecutiveConfig:
    """
    Configuration for ConsecutiveFeatures.
    """

    enabled: bool = True

    copy: bool = True

    fillna: bool = False

    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    ###########################################################################
    # Thresholds
    ###########################################################################

    feature_prefix: str = "Consecutive"

    def __post_init__(self) -> None:
        validate_common_config(self)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class ConsecutiveCache:
    """
    Frequently reused series in ConsecutiveFeatures.
    """

    open: pd.Series

    high: pd.Series

    low: pd.Series

    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class ConsecutiveFeatures(BaseFeatureGenerator):
    """
    Production-quality consecutive feature generator.

    This class computes multiple groups of consecutive features, including:

    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
            self,
            config: ConsecutiveConfig | None = None,
    ) -> None:
        self._config = resolve_feature_config(config, ConsecutiveConfig)
        metadata = FeatureMetadata(

            name="ConsecutiveFeatures",

            category="consecutive",

            version="1.0.0",

            description="Consecutive feature generator.",

            feature_prefix=self._config.feature_prefix,

            tags=[
                "consecutive",
            ],
        )
        
        super().__init__(metadata, configuration=self._config)

    ####################################################################
    # public API
    ####################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        if not self.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)
        data = df.copy() if self._config.copy else df

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._consecutive_features(data)

        if self._config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
            df: pd.DataFrame,
    ) -> ConsecutiveCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return ConsecutiveCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    @staticmethod
    def _consecutive_count(condition: pd.Series) -> pd.Series:
        """
        Compute the length of the current consecutive run
        where `condition` is True.

        Example
        -------
        condition:
        F T T F T T T

        output:
        0 1 2 0 1 2 3
        """

        groups = (~condition).cumsum()
        return condition.groupby(groups).cumsum().astype(np.int16)

    ####################################################################
    # Consecutive Features: 22
    ####################################################################

    def _consecutive_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        prefix = self._config.feature_prefix

        close = df[CLOSE]
        open_ = df[OPEN]
        high = df[HIGH]
        low = df[LOW]

        body = close - open_
        body_abs = body.abs()
        rng = high - low
        upper_shadow = high - np.maximum(open_, close)
        lower_shadow = np.minimum(open_, close) - low
        upper_ratio = upper_shadow / (rng + EPS)
        lower_ratio = lower_shadow / (rng + EPS)
        marubozu_score = (
            1.0 - (upper_shadow + lower_shadow) / (rng + EPS)
        ).clip(0.0, 1.0)

        ################################################################
        # Price Direction
        ################################################################

        higher_close = close > close.shift(1)
        lower_close = close < close.shift(1)

        higher_open = open_ > open_.shift(1)
        lower_open = open_ < open_.shift(1)

        higher_high = high > high.shift(1)
        lower_high = high < high.shift(1)

        higher_low = low > low.shift(1)
        lower_low = low < low.shift(1)

        ################################################################
        # Basic Streaks: 8
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherCloseStreak",
            values= self._consecutive_count(higher_close)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerCloseStreak",
            values= self._consecutive_count(lower_close)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherOpenStreak",
            values= self._consecutive_count(higher_open)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerOpenStreak",
            values= self._consecutive_count(lower_open)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherHighStreak",
            values= self._consecutive_count(higher_high)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerHighStreak",
            values= self._consecutive_count(lower_high)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherLowStreak",
            values= self._consecutive_count(higher_low)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerLowStreak",
            values= self._consecutive_count(lower_low)
        )

        ################################################################
        # Bull / Bear Candles: 2
        ################################################################

        bullish = body > 0
        bearish = body < 0

        self.add_feature(
            df=df,
            name=f"{prefix}_BullishStreak",
            values= self._consecutive_count(bullish)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_BearishStreak",
            values= self._consecutive_count(bearish)
        )

        ################################################################
        # Larger Bodies: 2
        ################################################################

        larger_body = body_abs > body_abs.shift(1)
        smaller_body = body_abs < body_abs.shift(1)

        self.add_feature(
            df=df,
            name=f"{prefix}_GrowingBodyStreak",
            values= self._consecutive_count(larger_body)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ShrinkingBodyStreak",
            values= self._consecutive_count(smaller_body)
        )

        ################################################################
        # Range Expansion: 2
        ################################################################

        expanding = rng > rng.shift(1)
        contracting = rng < rng.shift(1)

        self.add_feature(
            df=df,
            name=f"{prefix}_ExpandingRangeStreak",
            values= self._consecutive_count(expanding)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ContractingRangeStreak",
            values= self._consecutive_count(contracting)
        )

        ################################################################
        # Breakout Sequence: 2
        ################################################################

        breakout = high > high.shift(1).rolling(5).max()

        breakdown = low < low.shift(1).rolling(5).min()

        self.add_feature(
            df=df,
            name=f"{prefix}_BreakoutStreak",
            values= self._consecutive_count(breakout.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_BreakdownStreak",
            values= self._consecutive_count(breakdown.fillna(False))
        )

        ################################################################
        # Strong Trend: 2
        ################################################################

        trend_up = higher_high & higher_low & higher_close

        trend_down = lower_high & lower_low & lower_close

        self.add_feature(
            df=df,
            name=f"{prefix}_TrendUpStreak",
            values= self._consecutive_count(trend_up.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_TrendDownStreak",
            values= self._consecutive_count(trend_down.fillna(False))
        )

        ################################################################
        # Momentum Persistence: 2
        ################################################################

        positive_return = close.pct_change() > 0
        negative_return = close.pct_change() < 0

        self.add_feature(
            df=df,
            name=f"{prefix}_PositiveReturnStreak",
            values= self._consecutive_count(positive_return.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_NegativeReturnStreak",
            values= self._consecutive_count(negative_return.fillna(False))
        )

        ################################################################
        # Consecutive Marubozu: 1
        ################################################################

        marubozu = marubozu_score > 0.85

        self.add_feature(
            df=df,
            name=f"{prefix}_MarubozuStreak",
            values= self._consecutive_count(marubozu.fillna(False))
        )

        ################################################################
        # Consecutive Large Bodies: 1
        ################################################################

        large_body = body_abs > body_abs.rolling(20).mean()

        self.add_feature(
            df=df,
            name=f"{prefix}_LargeBodyStreak",
            values= self._consecutive_count(large_body.fillna(False))
        )

        ################################################################
        # Consecutive Long Upper Wick: 2
        ################################################################

        long_upper = upper_ratio > 0.6

        long_lower = lower_ratio > 0.6

        self.add_feature(
            df=df,
            name=f"{prefix}_LongUpperShadowStreak",
            values= self._consecutive_count(long_upper.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LongLowerShadowStreak",
            values= self._consecutive_count(long_lower.fillna(False))
        )

        return df
