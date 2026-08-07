"""
candlestick.py

Production-quality candlestick pattern feature generator.

This module computes quantitative candlestick pattern scores for
machine learning applications.

Iteration 1 implements:

    • infrastructure
    • validation
    • normalized candle cache
    • helper utilities

Future iterations add:

    • single-candle patterns
    • two-candle patterns
    • three-candle patterns
    • pattern intelligence layer
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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
from .configuration import resolve_feature_config, validate_common_config

EPS = 1e-10

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class CandlestickConfig:
    """
    Configuration for candlestick features feature generator.
    """

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    def __post_init__(self) -> None:
        validate_common_config(self)

##############################################################################
# Normalized Candle Cache
##############################################################################


@dataclass(slots=True)
class CandleCache:
    """Normalized candle components reused by all pattern detectors."""

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

    body: np.ndarray
    abs_body: np.ndarray

    range: np.ndarray

    upper_shadow: np.ndarray
    lower_shadow: np.ndarray

    body_ratio: np.ndarray
    upper_ratio: np.ndarray
    lower_ratio: np.ndarray

    body_center: np.ndarray

    bullish: np.ndarray
    bearish: np.ndarray

    doji_ratio: np.ndarray

    prev_open: np.ndarray
    prev_high: np.ndarray
    prev_low: np.ndarray
    prev_close: np.ndarray

##############################################################################
# Candlestick Feature Generator
##############################################################################

class CandlestickFeatures(BaseFeatureGenerator):
    """
    Production-grade candlestick feature engine.
    """

    ##########################################################################

    def __init__(self, config: CandlestickConfig | None = None) -> None:
        
        self._config = resolve_feature_config(config, CandlestickConfig)
        
        metadata = FeatureMetadata(
            name="CandlestickFeatures",
            category="candlestick",
            description="Candlestick pattern feature generator.",
            feature_prefix="CandPatt",
            tags=("price", "candlestick", "patterns"),
        )

        super().__init__(
            metadata=metadata,
            configuration=self._config,
        )

    ##########################################################################
    # Public API
    ##########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        if not self.enabled:
            return df

        self._validate_input(df)

        cache = self._build_cache(df)

        #######################################################################
        # Feature generation
        #######################################################################

        self._single_candle_patterns(df, cache)
        self._double_candle_patterns(df, cache)
        self._triple_candle_patterns(df, cache)
        self._pattern_intelligence(df)

        if self._config.fillna:
            df[self.generated_features] = df[self.generated_features].replace([np.inf, -np.inf], np.nan)

        return df

    ##########################################################################
    # Validation
    ##########################################################################

    @staticmethod
    def _validate_input(df: pd.DataFrame):
        required = [
            OPEN,
            HIGH,
            LOW,
            CLOSE,
        ]

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    ##########################################################################
    # Candle Cache
    ##########################################################################

    @staticmethod
    def _build_cache(df: pd.DataFrame) -> CandleCache:
        open_ = df[OPEN]
        high = df[HIGH]
        low = df[LOW]
        close = df[CLOSE]

        body = close - open_
        abs_body = body.abs()
        candle_range = high - low
        upper_shadow = high - np.maximum(open_, close)
        lower_shadow = np.minimum(open_, close) - low
        body_ratio = abs_body / (candle_range + EPS)
        upper_ratio = upper_shadow / (candle_range + EPS)
        lower_ratio = lower_shadow / (candle_range + EPS)
        body_center = ((open_ + close) / 2 - low) / (candle_range + EPS)
        bullish = body > 0
        bearish = body < 0
        doji_ratio = abs_body / (candle_range + EPS)

        return CandleCache(
            open=open_,
            high=high,
            low=low,
            close=close,
            body=body.to_numpy(),
            abs_body=abs_body.to_numpy(),
            range=candle_range.to_numpy(),
            upper_shadow=upper_shadow.to_numpy(),
            lower_shadow=lower_shadow.to_numpy(),
            body_ratio=body_ratio.to_numpy(),
            upper_ratio=upper_ratio.to_numpy(),
            lower_ratio=lower_ratio.to_numpy(),
            body_center=body_center.to_numpy(),
            bullish=bullish.to_numpy(),
            bearish=bearish.to_numpy(),
            doji_ratio=doji_ratio.to_numpy(),
            prev_open=open_.shift(1).to_numpy(),
            prev_high=high.shift(1).to_numpy(),
            prev_low=low.shift(1).to_numpy(),
            prev_close=close.shift(1).to_numpy(),
        )

    ##########################################################################
    # Utility Functions
    ##########################################################################

    @staticmethod
    def _normalize(
        value: np.ndarray,
        minimum: float,
        maximum: float,
    ) -> np.ndarray:
        """
        Normalize values into [0, 1].
        """

        x = (value - minimum) / (maximum - minimum + EPS)

        return x.clip(0.0, 1.0)

    ##########################################################################

    @staticmethod
    def _inverse_score(
        value: np.ndarray,
        threshold: float,
    ) -> np.ndarray:
        """
        High score when value approaches zero.

        Example
        -------
        body_ratio

        smaller body -> larger score
        """

        score = 1.0 - value / (threshold + EPS)

        return score.clip(0.0, 1.0)

    ##########################################################################

    @staticmethod
    def _direct_score(
        value: np.ndarray,
        threshold: float,
    ) -> np.ndarray:
        """
        High score when value exceeds threshold.
        """

        score = value / (threshold + EPS)

        return score.clip(0.0, 1.0)

    ##########################################################################

    @staticmethod
    def _binary(score: np.ndarray, threshold: float = 0.70) -> np.ndarray:
        return (score >= threshold).astype(np.int8)

    ##########################################################################

    @staticmethod
    def _weighted_mean(*scores: np.ndarray) -> np.ndarray:
        stack = np.column_stack(scores)

        return np.nanmean(stack, axis=1)

    ##########################################################################

    @staticmethod
    def _weighted_product(*scores: np.ndarray) -> np.ndarray:
        stack = np.column_stack(scores)

        return np.prod(stack, axis=1)

    ##########################################################################

    @staticmethod
    def _safe_shift(series: np.ndarray, periods: int) -> np.ndarray:
        return series.shift(periods)

    ##########################################################################

    @staticmethod
    def _rolling_percentile(
        series: np.ndarray,
        window: int,
    ) -> np.ndarray:
        return series.rolling(window).rank(pct=True)

    ##########################################################################

    @staticmethod
    def _score_from_interval(
        value: np.ndarray,
        optimum_low: float,
        optimum_high: float,
        tolerance: float,
    ) -> np.ndarray:
        """
        Score values based on proximity to an optimal interval.

        Values inside [optimum_low, optimum_high] receive a score of 1.
        Values outside decrease linearly to 0 over the specified tolerance.
        """

        score = pd.Series(1.0, index=value.index, dtype=np.float32)

        below = value < optimum_low
        above = value > optimum_high

        score.loc[below] = 1.0 - (optimum_low - value.loc[below]) / tolerance

        score.loc[above] = 1.0 - (value.loc[above] - optimum_high) / tolerance

        return score.clip(0.0, 1.0).to_numpy()

    ##############################################################################
    # Consecutive Pair Score
    ##############################################################################

    @staticmethod
    def _pair_strength(
        current: np.ndarray,
        previous: np.ndarray,
    ) -> np.ndarray:
        """
        Relative size of current candle compared to previous candle.

        Returns values in [0,1].
        """

        ratio = current / (previous + EPS)

        return ratio.clip(0.0, 2.0) / 2.0

    ##############################################################################
    # Three-Candle Weighted Score
    ##############################################################################

    @staticmethod
    def _triple_score(*scores: np.ndarray) -> np.ndarray:
        """
        Combine multiple normalized scores into a single confidence score.
        """

        stack = np.column_stack(scores)

        return np.nanmean(stack, axis=1)

    ##############################################################################
    # Exponential Weighted Mean
    ##############################################################################

    @staticmethod
    def _ewm(series: np.ndarray, span: int) -> np.ndarray:
        return series.ewm(
            span=span,
            adjust=False,
        ).mean()

    ##############################################################################
    # Single Candle Patterns
    ##############################################################################

    def _single_candle_patterns(
        self,
        df: pd.DataFrame,
        c: CandleCache,
    ) -> None:
        ###############################################################
        # Frequently reused scores
        ###############################################################

        small_body = self._inverse_score(
            c.body_ratio,
            0.30,
        )

        long_body = self._direct_score(
            c.body_ratio,
            0.75,
        )

        upper_long = self._direct_score(
            c.upper_ratio,
            0.60,
        )

        lower_long = self._direct_score(
            c.lower_ratio,
            0.60,
        )

        upper_small = self._inverse_score(
            c.upper_ratio,
            0.15,
        )

        lower_small = self._inverse_score(
            c.lower_ratio,
            0.15,
        )

        centered = self._score_from_interval(
            c.body_center,
            0.45,
            0.55,
            0.45,
        )

        upper_position = self._score_from_interval(
            c.body_center,
            0.70,
            1.00,
            0.50,
        )

        lower_position = self._score_from_interval(
            c.body_center,
            0.00,
            0.30,
            0.50,
        )

        ####################################################################
        # Doji
        ####################################################################

        doji = small_body

        self.add_feature(
            df=df,
            name="DojiScore",
            values=doji.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="Doji",
            values=self._binary(doji),
        )

        ####################################################################
        # Dragonfly Doji
        ####################################################################

        dragonfly = self._weighted_mean(
            doji,
            lower_long,
            upper_small,
            upper_position,
        )

        self.add_feature(
            df=df,
            name="DragonflyDojiScore",
            values=dragonfly.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="DragonflyDoji",
            values=self._binary(dragonfly),
        )

        ####################################################################
        # Gravestone Doji
        ####################################################################

        gravestone = self._weighted_mean(
            doji,
            upper_long,
            lower_small,
            lower_position,
        )

        self.add_feature(
            df=df,
            name="GravestoneDojiScore",
            values=gravestone.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="GravestoneDoji",
            values=self._binary(gravestone),
        )

        ####################################################################
        # Long-legged Doji
        ####################################################################

        long_legged = self._weighted_mean(
            doji,
            upper_long,
            lower_long,
            centered,
        )

        self.add_feature(
            df=df,
            name="LongLeggedDojiScore",
            values=long_legged.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="LongLeggedDoji",
            values=self._binary(long_legged),
        )

        ####################################################################
        # Hammer
        ####################################################################

        hammer = self._weighted_mean(
            lower_long,
            upper_small,
            small_body,
            upper_position,
        )

        hammer *= c.bullish.astype(np.float32)

        self.add_feature(
            df=df,
            name="HammerScore",
            values=hammer.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="Hammer",
            values=self._binary(hammer),
        )

        ####################################################################
        # Hanging Man
        ####################################################################

        hanging = self._weighted_mean(
            lower_long,
            upper_small,
            small_body,
            upper_position,
        )

        hanging *= c.bearish.astype(np.float32)

        self.add_feature(
            df=df,
            name="HangingManScore",
            values=hanging.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="HangingMan",
            values=self._binary(hanging),
        )

        ####################################################################
        # Inverted Hammer
        ####################################################################

        inverted = self._weighted_mean(
            upper_long,
            lower_small,
            small_body,
            lower_position,
        )

        inverted *= c.bullish.astype(np.float32)

        self.add_feature(
            df=df,
            name="InvertedHammerScore",
            values=inverted.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="InvertedHammer",
            values=self._binary(inverted),
        )

        ####################################################################
        # Shooting Star
        ####################################################################

        shooting = self._weighted_mean(
            upper_long,
            lower_small,
            small_body,
            lower_position,
        )

        shooting *= c.bearish.astype(np.float32)

        self.add_feature(
            df=df,
            name="ShootingStarScore",
            values=shooting.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="ShootingStar",
            values=self._binary(shooting),
        )

        ####################################################################
        # Marubozu
        ####################################################################

        marubozu = self._weighted_mean(
            long_body,
            upper_small,
            lower_small,
        )

        self.add_feature(
            df=df,
            name="MarubozuScore",
            values=marubozu.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="Marubozu",
            values=self._binary(marubozu),
        )

        ####################################################################
        # Spinning Top
        ####################################################################

        spinning = self._weighted_mean(
            small_body,
            upper_long,
            lower_long,
            centered,
        )

        self.add_feature(
            df=df,
            name="SpinningTopScore",
            values=spinning.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="SpinningTop",
            values=self._binary(spinning),
        )

        ####################################################################
        # Confidence
        ####################################################################

        self.add_feature(
            df=df,
            name="BullishSinglePatternScore",
            values=np.maximum.reduce(
                    [
                        self.get_feature(df, "HammerScore").values,
                        self.get_feature(df, "DragonflyDojiScore").values,
                        self.get_feature(df, "InvertedHammerScore").values,
                        self.get_feature(df, "MarubozuScore").values,
                    ]
                ).astype(np.float32),
        )

        self.add_feature(
            df=df,
            name="BearishSinglePatternScore",
            values=np.maximum.reduce(
                    [
                        self.get_feature(df, "HangingManScore").values,
                        self.get_feature(df, "GravestoneDojiScore").values,
                        self.get_feature(df, "ShootingStarScore").values,
                    ]
                ).astype(np.float32),
        )

    ##############################################################################
    # Two Candle Patterns
    ##############################################################################

    def _double_candle_patterns(
        self,
        df: pd.DataFrame,
        c: CandleCache,
    ) -> None:
        prev_body = (c.prev_close - c.prev_open).abs()

        body_strength = self._pair_strength(
            c.abs_body,
            prev_body,
        )

        prev_bull = c.prev_close > c.prev_open
        prev_bear = c.prev_close < c.prev_open

        bull = c.bullish
        bear = c.bearish

        ###############################################################
        # Bullish Engulfing
        ###############################################################

        engulf_body = (c.open <= c.prev_close) & (c.close >= c.prev_open)

        engulf_score = self._weighted_mean(
            body_strength,
            self._direct_score(c.body_ratio, 0.70),
        )

        bullish_engulfing = (
            engulf_score
            * prev_bear.astype(np.float32)
            * bull.astype(np.float32)
            * engulf_body.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="BullishEngulfingScore",
            values=bullish_engulfing.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="BullishEngulfing",
            values=self._binary(bullish_engulfing),
        )

        ###############################################################
        # Bearish Engulfing
        ###############################################################

        engulf_body = (c.open >= c.prev_close) & (c.close <= c.prev_open)

        bearish_engulfing = (
            engulf_score
            * prev_bull.astype(np.float32)
            * bear.astype(np.float32)
            * engulf_body.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="BearishEngulfingScore",
            values=bearish_engulfing.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="BearishEngulfing",
            values=self._binary(bearish_engulfing),
        )

        ###############################################################
        # Bullish Harami
        ###############################################################

        inside = (c.open >= c.prev_close) & (c.close <= c.prev_open)

        harami_score = self._weighted_mean(
            self._inverse_score(body_strength, 0.70),
            self._inverse_score(c.body_ratio, 0.40),
        )

        bullish_harami = (
            harami_score
            * prev_bear.astype(np.float32)
            * bull.astype(np.float32)
            * inside.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="BullishHaramiScore",
            values=bullish_harami.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="BullishHarami",
            values=self._binary(bullish_harami),
        )

        ###############################################################
        # Bearish Harami
        ###############################################################

        bearish_harami = (
            harami_score
            * prev_bull.astype(np.float32)
            * bear.astype(np.float32)
            * inside.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="BearishHaramiScore",
            values=bearish_harami.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="BearishHarami",
            values=self._binary(bearish_harami),
        )

        ###############################################################
        # Piercing Line
        ###############################################################

        midpoint = (c.prev_open + c.prev_close) / 2

        piercing = (
            prev_bear
            & bull
            & (c.open < c.prev_close)
            & (c.close > midpoint)
            & (c.close < c.prev_open)
        )

        piercing_score = self._weighted_mean(
            body_strength,
            self._direct_score(c.body_ratio, 0.60),
        )

        piercing_score *= piercing.astype(np.float32)

        self.add_feature(
            df=df,
            name="PiercingScore",
            values=piercing_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="Piercing",
            values=self._binary(piercing_score),
        )

        ###############################################################
        # Dark Cloud Cover
        ###############################################################

        dark_cloud = (
            prev_bull
            & bear
            & (c.open > c.prev_close)
            & (c.close < midpoint)
            & (c.close > c.prev_open)
        )

        dark_score = self._weighted_mean(
            body_strength,
            self._direct_score(c.body_ratio, 0.60),
        )

        dark_score *= dark_cloud.astype(np.float32)

        self.add_feature(
            df=df,
            name="DarkCloudScore",
            values=dark_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="DarkCloud",
            values=self._binary(dark_score),
        )

        ###############################################################
        # Tweezer Top
        ###############################################################

        high_similarity = (1.0 - ((c.high - c.prev_high).abs() / (c.range + EPS))).clip(
            0.0, 1.0
        )

        tweezer_top = (
            high_similarity * prev_bull.astype(np.float32) * bear.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="TweezerTopScore",
            values=tweezer_top.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="TweezerTop",
            values=self._binary(tweezer_top),
        )

        ###############################################################
        # Tweezer Bottom
        ###############################################################

        low_similarity = (1.0 - ((c.low - c.prev_low).abs() / (c.range + EPS))).clip(
            0.0, 1.0
        )

        tweezer_bottom = (
            low_similarity * prev_bear.astype(np.float32) * bull.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="TweezerBottomScore",
            values=tweezer_bottom.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="TweezerBottom",
            values=self._binary(tweezer_bottom),
        )

        ###############################################################
        # Matching Low
        ###############################################################

        matching_low = (
            low_similarity * prev_bear.astype(np.float32) * bear.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="MatchingLowScore",
            values=matching_low.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="MatchingLow",
            values=self._binary(matching_low),
        )

        ###############################################################
        # Matching High
        ###############################################################

        matching_high = (
            high_similarity * prev_bull.astype(np.float32) * bull.astype(np.float32)
        )

        self.add_feature(
            df=df,
            name="MatchingHighScore",
            values=matching_high.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="MatchingHigh",
            values=self._binary(matching_high),
        )

        ###############################################################
        # Meeting Line
        ###############################################################

        close_similarity = (
            1.0 - ((c.close - c.prev_close).abs() / (c.range + EPS))
        ).clip(0.0, 1.0)

        meeting = close_similarity * (prev_bull != bull).astype(np.float32)

        self.add_feature(
            df=df,
            name="MeetingLineScore",
            values=meeting.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="MeetingLine",
            values=self._binary(meeting),
        )

        ###############################################################
        # Composite Scores
        ###############################################################

        bullish_scores = np.column_stack(
            [
                self.get_feature(df, "BullishEngulfingScore"),
                self.get_feature(df, "BullishHaramiScore"),
                self.get_feature(df, "PiercingScore"),
                self.get_feature(df, "TweezerBottomScore"),
            ]
        )

        bearish_scores = np.column_stack(
            [
                self.get_feature(df, "BearishEngulfingScore"),
                self.get_feature(df, "BearishHaramiScore"),
                self.get_feature(df, "DarkCloudScore"),
                self.get_feature(df, "TweezerTopScore"),
            ]
        )

        self.add_feature(
            df=df,
            name="BullishDoublePatternScore",
            values=np.nanmax(bullish_scores, axis=1).astype(np.float32),
        )

        self.add_feature(
            df=df,
            name="BearishDoublePatternScore",
            values=np.nanmax(bearish_scores, axis=1).astype(np.float32),
        )

    ##############################################################################
    # Three Candle Patterns
    ##############################################################################

    def _triple_candle_patterns(
        self,
        df: pd.DataFrame,
        c: CandleCache,
    ) -> None:
        ###################################################################
        # Previous candles
        ###################################################################

        o1 = c.open.shift(2)
        h1 = c.high.shift(2)
        l1 = c.low.shift(2)
        c1 = c.close.shift(2)

        o2 = c.prev_open
        h2 = c.prev_high
        l2 = c.prev_low
        c2 = c.prev_close

        o3 = c.open
        h3 = c.high
        l3 = c.low
        c3 = c.close

        ###################################################################
        # Candle properties
        ###################################################################

        body1 = (c1 - o1).abs()
        body2 = (c2 - o2).abs()
        body3 = (c3 - o3).abs()

        range1 = h1 - l1
        range2 = h2 - l2
        range3 = h3 - l3

        body_ratio1 = body1 / (range1 + EPS)
        body_ratio2 = body2 / (range2 + EPS)
        body_ratio3 = body3 / (range3 + EPS)

        bull1 = c1 > o1
        bear1 = c1 < o1

        bull2 = c2 > o2
        bear2 = c2 < o2

        bull3 = c3 > o3
        bear3 = c3 < o3

        ###################################################################
        # Long / Small body scores
        ###################################################################

        long1 = self._direct_score(body_ratio1, 0.70)
        long3 = self._direct_score(body_ratio3, 0.70)

        small2 = self._inverse_score(body_ratio2, 0.30)

        ###################################################################
        # Middle candle location
        ###################################################################

        middle1 = (o1 + c1) / 2

        close_strength_up = self._direct_score(
            (c3 - middle1).clip(lower=0),
            body1 + EPS,
        )

        close_strength_down = self._direct_score(
            (middle1 - c3).clip(lower=0),
            body1 + EPS,
        )

        ###################################################################
        # Morning Star
        ###################################################################

        morning = bear1.astype(np.float32) * bull3.astype(np.float32)

        morning *= self._triple_score(
            long1,
            small2,
            long3,
            close_strength_up,
        )

        self.add_feature(
            df=df,
            name="MorningStarScore",
            values=morning.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="MorningStar",
            values=self._binary(morning),
        )

        ###################################################################
        # Evening Star
        ###################################################################

        evening = bull1.astype(np.float32) * bear3.astype(np.float32)

        evening *= self._triple_score(
            long1,
            small2,
            long3,
            close_strength_down,
        )

        self.add_feature(
            df=df,
            name="EveningStarScore",
            values=evening.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="EveningStar",
            values=self._binary(evening),
        )

        ###################################################################
        # Three White Soldiers
        ###################################################################

        higher_close = (c3 > c2) & (c2 > c1)

        white = bull1 & bull2 & bull3 & higher_close

        soldier_score = self._triple_score(
            long1,
            self._direct_score(body_ratio2, 0.60),
            long3,
        )

        soldiers = white.astype(np.float32) * soldier_score

        self.add_feature(
            df=df,
            name="ThreeWhiteSoldiersScore",
            values=soldiers.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="ThreeWhiteSoldiers",
            values=self._binary(soldiers),
        )

        ###################################################################
        # Three Black Crows
        ###################################################################

        lower_close = (c3 < c2) & (c2 < c1)

        black = bear1 & bear2 & bear3 & lower_close

        crow_score = self._triple_score(
            long1,
            self._direct_score(body_ratio2, 0.60),
            long3,
        )

        crows = black.astype(np.float32) * crow_score

        self.add_feature(
            df=df,
            name="ThreeBlackCrowsScore",
            values=crows.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="ThreeBlackCrows",
            values=self._binary(crows),
        )

        ###################################################################
        # Three Inside Up
        ###################################################################

        inside_up = bear1 & bull2 & bull3 & (c3 > c1)

        inside_up_score = self._triple_score(
            long1,
            small2,
            close_strength_up,
        )

        inside_up_score *= inside_up.astype(np.float32)

        self.add_feature(
            df=df,
            name="ThreeInsideUpScore",
            values=inside_up_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="ThreeInsideUp",
            values=self._binary(inside_up_score),
        )

        ###################################################################
        # Three Inside Down
        ###################################################################

        inside_down = bull1 & bear2 & bear3 & (c3 < c1)

        inside_down_score = self._triple_score(
            long1,
            small2,
            close_strength_down,
        )

        inside_down_score *= inside_down.astype(np.float32)

        self.add_feature(
            df=df,
            name="ThreeInsideDownScore",
            values=inside_down_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="ThreeInsideDown",
            values=self._binary(inside_down_score),
        )

        ###################################################################
        # Three Outside Up
        ###################################################################

        outside_up = (
            self.get_feature(df, "BullishEngulfing").shift(1).fillna(0).astype(bool) & bull3 & (c3 > c2)
        )

        outside_up_score = self._triple_score(
            self.get_feature(df, "BullishEngulfingScore").shift(1),
            long3,
        )

        outside_up_score *= outside_up.astype(np.float32)

        self.add_feature(
            df=df,
            name="ThreeOutsideUpScore",
            values=outside_up_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="ThreeOutsideUp",
            values=self._binary(outside_up_score),
        )

        ###################################################################
        # Three Outside Down
        ###################################################################

        outside_down = (
            self.get_feature(df, "BearishEngulfing").shift(1).fillna(0).astype(bool) & bear3 & (c3 < c2)
        )

        outside_down_score = self._triple_score(
            self.get_feature(df, "BearishEngulfingScore").shift(1),
            long3,
        )

        outside_down_score *= outside_down.astype(np.float32)

        self.add_feature(
            df=df,
            name="ThreeOutsideDownScore",
            values=outside_down_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="ThreeOutsideDown",
            values=self._binary(outside_down_score),
        )

        ###################################################################
        # Advance Block
        ###################################################################

        advance = bull1 & bull2 & bull3

        shrinking = (body1 > body2) & (body2 > body3)

        advance_score = self._triple_score(
            long1,
            self._inverse_score(body2 / (body1 + EPS), 1.0),
            self._inverse_score(body3 / (body2 + EPS), 1.0),
        )

        advance_score *= (advance & shrinking).astype(np.float32)

        self.add_feature(
            df=df,
            name="AdvanceBlockScore",
            values=advance_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="AdvanceBlock",
            values=self._binary(advance_score),
        )

        ###################################################################
        # Deliberation
        ###################################################################

        deliberation = advance & (body3 < body2)

        deliberation_score = self._triple_score(
            long1,
            self._direct_score(body_ratio2, 0.60),
            small2,
        )

        deliberation_score *= deliberation.astype(np.float32)

        self.add_feature(
            df=df,
            name="DeliberationScore",
            values=deliberation_score.astype(np.float32),
        )
        self.add_feature(
            df=df,
            name="Deliberation",
            values=self._binary(deliberation_score),
        )

        ###################################################################
        # Composite Scores
        ###################################################################

        df = self.flush_feature_batch(df, continue_batch=True)

        bullish = np.column_stack(
            [
                self.get_feature(df, "MorningStarScore"),
                self.get_feature(df, "ThreeWhiteSoldiersScore"),
                self.get_feature(df, "ThreeInsideUpScore"),
                self.get_feature(df, "ThreeOutsideUpScore"),
            ]
        )

        bearish = np.column_stack(
            [
                self.get_feature(df, "EveningStarScore"),
                self.get_feature(df, "ThreeBlackCrowsScore"),
                self.get_feature(df, "ThreeInsideDownScore"),
                self.get_feature(df, "ThreeOutsideDownScore"),
            ]
        )

        self.add_feature(
            df=df,
            name="BullishTriplePatternScore",
            values=np.nanmax(bullish, axis=1).astype(np.float32),
        )

        self.add_feature(
            df=df,
            name="BearishTriplePatternScore",
            values=np.nanmax(bearish, axis=1).astype(np.float32),
        )

    ##############################################################################
    # Pattern Intelligence Layer
    ##############################################################################

    def _pattern_intelligence(
        self,
        df: pd.DataFrame,
    ) -> None:
        ##################################################################
        # Pattern Lists
        ##################################################################

        bullish_single = [
            "HammerScore",
            "DragonflyDojiScore",
            "InvertedHammerScore",
            "MarubozuScore",
        ]

        bearish_single = [
            "HangingManScore",
            "GravestoneDojiScore",
            "ShootingStarScore",
        ]

        bullish_double = [
            "BullishEngulfingScore",
            "BullishHaramiScore",
            "PiercingScore",
            "TweezerBottomScore",
            "MatchingLowScore",
        ]

        bearish_double = [
            "BearishEngulfingScore",
            "BearishHaramiScore",
            "DarkCloudScore",
            "TweezerTopScore",
            "MatchingHighScore",
        ]

        bullish_triple = [
            "MorningStarScore",
            "ThreeWhiteSoldiersScore",
            "ThreeInsideUpScore",
            "ThreeOutsideUpScore",
        ]

        bearish_triple = [
            "EveningStarScore",
            "ThreeBlackCrowsScore",
            "ThreeInsideDownScore",
            "ThreeOutsideDownScore",
        ]

        bullish_cols = bullish_single + bullish_double + bullish_triple

        bearish_cols = bearish_single + bearish_double + bearish_triple

        ##################################################################
        # Matrices
        ##################################################################

        bull = df[bullish_cols].fillna(0.0)

        bear = df[bearish_cols].fillna(0.0)

        ##################################################################
        # Counts
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternCount",
            values=bull.gt(0.7).sum(axis=1).astype(np.int16),
        )

        self.add_feature(
            df=df,
            name="BearishPatternCount",
            values=bear.gt(0.7).sum(axis=1).astype(np.int16),
        )

        ##################################################################
        # Mean Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternMean",
            values=bull.mean(axis=1).astype(np.float32),
        )

        self.add_feature(
            df=df,
            name="BearishPatternMean",
            values=bear.mean(axis=1).astype(np.float32),
        )

        ##################################################################
        # Maximum Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternMax",
            values=bull.max(axis=1).astype(np.float32),
        )

        self.add_feature(
            df=df,
            name="BearishPatternMax",
            values=bear.max(axis=1).astype(np.float32),
        )

        ##################################################################
        # Sum Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternStrength",
            values=bull.sum(axis=1).astype(np.float32),
        )

        self.add_feature(
            df=df,
            name="BearishPatternStrength",
            values=bear.sum(axis=1).astype(np.float32),
        )

        df = self.flush_feature_batch(df, continue_batch=True)

        ##################################################################
        # Net Sentiment
        ##################################################################

        self.add_feature(
            df=df,
            name="CandlestickSentiment",
            values=df["BullishPatternStrength"] - df["BearishPatternStrength"],
        )

        ##################################################################
        # Confidence Ratio
        ##################################################################

        self.add_feature(
            df=df,
            name="BullBearRatio",
            values=df["BullishPatternStrength"] / (df["BearishPatternStrength"] + EPS),
        )

        ##################################################################
        # Agreement
        ##################################################################

        total_patterns = df["BullishPatternCount"] + df["BearishPatternCount"]

        agreement = np.maximum(
            df["BullishPatternCount"],
            df["BearishPatternCount"],
        )

        self.add_feature(
            df=df,
            name="PatternAgreement",
            values=agreement / (total_patterns + EPS),
        )

        ##################################################################
        # Conflict
        ##################################################################

        conflict = np.minimum(
            df["BullishPatternCount"],
            df["BearishPatternCount"],
        )

        self.add_feature(
            df=df,
            name="PatternConflict",
            values=conflict / (total_patterns + EPS),
        )

        ##################################################################
        # Pattern Dominance
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishDominant",
            values=(df["BullishPatternStrength"] > df["BearishPatternStrength"]).astype(
                    np.int8
                ),
        )

        self.add_feature(
            df=df,
            name="BearishDominant",
            values=(df["BearishPatternStrength"] > df["BullishPatternStrength"]).astype(
                    np.int8
                ),
        )

        ##################################################################
        # Strongest Pattern Family
        ##################################################################

        df = self.flush_feature_batch(df, continue_batch=True)

        single_bull = df[
            [
                "BullishSinglePatternScore",
            ]
        ].max(axis=1)

        double_bull = df[
            [
                "BullishDoublePatternScore",
            ]
        ].max(axis=1)

        triple_bull = df[
            [
                "BullishTriplePatternScore",
            ]
        ].max(axis=1)

        single_bear = df[
            [
                "BearishSinglePatternScore",
            ]
        ].max(axis=1)

        double_bear = df[
            [
                "BearishDoublePatternScore",
            ]
        ].max(axis=1)

        triple_bear = df[
            [
                "BearishTriplePatternScore",
            ]
        ].max(axis=1)

        self.add_feature(
            df=df,
            name="BestBullishFamily",
            values=np.argmax(
                    np.column_stack([single_bull, double_bull, triple_bull]), axis=1
                ).astype(np.int8),
        )

        self.add_feature(
            df=df,
            name="BestBearishFamily",
            values=np.argmax(
                    np.column_stack([single_bear, double_bear, triple_bear]), axis=1
                ).astype(np.int8),
        )

        ##################################################################
        # Persistence
        ##################################################################

        for window in (3, 5, 10):
            bull_signal = (df["BullishPatternStrength"] > 1.5).astype(np.int8)

            bear_signal = (df["BearishPatternStrength"] > 1.5).astype(np.int8)

            self.add_feature(
                df=df,
                name=f"BullishPersistence{window}",
                values=bull_signal.rolling(window).mean(),
            )

            self.add_feature(
                df=df,
                name=f"BearishPersistence{window}",
                values=bear_signal.rolling(window).mean(),
            )

        ##################################################################
        # Exponentially Weighted Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternEWM",
            values=self._ewm(df["BullishPatternStrength"], span=5),
        )

        self.add_feature(
            df=df,
            name="BearishPatternEWM",
            values=self._ewm(df["BearishPatternStrength"], span=5),
        )

        ##################################################################
        # Momentum
        ##################################################################

        self.add_feature(
            df=df,
            name="PatternMomentum",
            values=df["CandlestickSentiment"].diff(),
        )

        ##################################################################
        # Volatility
        ##################################################################

        self.add_feature(
            df=df,
            name="PatternVolatility",
            values=df["CandlestickSentiment"].rolling(10).std(),
        )

        df = self.flush_feature_batch(df, continue_batch=True)

        ##################################################################
        # Stability
        ##################################################################

        self.add_feature(
            df=df,
            name="PatternStability",
            values=1.0 / (df["PatternVolatility"] + EPS),
        )

        ##################################################################
        # Final Confidence
        ##################################################################

        confidence = (
            df["PatternAgreement"]
            * (df["BullishPatternMax"] + df["BearishPatternMax"])
            / 2.0
        )

        self.add_feature(
            df=df,
            name="PatternConfidence",
            values=confidence.astype(np.float32),
        )

        df = self.flush_feature_batch(df, continue_batch=True)

        ##################################################################
        # Final ML Feature
        ##################################################################

        self.add_feature(
            df=df,
            name="CandlestickMLScore",
            values=df["CandlestickSentiment"]
                * df["PatternAgreement"]
                * df["PatternConfidence"],
        )