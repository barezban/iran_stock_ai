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

    body: pd.Series
    abs_body: pd.Series

    range: pd.Series

    upper_shadow: pd.Series
    lower_shadow: pd.Series

    body_ratio: pd.Series
    upper_ratio: pd.Series
    lower_ratio: pd.Series

    body_center: pd.Series

    bullish: pd.Series
    bearish: pd.Series

    doji_ratio: pd.Series

    prev_open: pd.Series
    prev_high: pd.Series
    prev_low: pd.Series
    prev_close: pd.Series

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
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        self._validate_input(data)

        cache = self._build_cache(data)

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._single_candle_patterns(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._double_candle_patterns(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._triple_candle_patterns(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._pattern_intelligence(data)

        if self._config.fillna:
            data = data.replace([np.inf, -np.inf], np.nan)

        return self.finalize_frame(data, source_columns)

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
        o = df[OPEN]

        h = df[HIGH]

        l = df[LOW]

        c = df[CLOSE]

        body = c - o

        abs_body = body.abs()

        candle_range = h - l

        upper_shadow = h - np.maximum(o, c)

        lower_shadow = np.minimum(o, c) - l

        body_ratio = abs_body / (candle_range + EPS)

        upper_ratio = upper_shadow / (candle_range + EPS)

        lower_ratio = lower_shadow / (candle_range + EPS)

        body_center = ((o + c) / 2 - l) / (candle_range + EPS)

        bullish = body > 0

        bearish = body < 0

        doji_ratio = abs_body / (candle_range + EPS)

        return CandleCache(
            open=o,
            high=h,
            low=l,
            close=c,
            body=body,
            abs_body=abs_body,
            range=candle_range,
            upper_shadow=upper_shadow,
            lower_shadow=lower_shadow,
            body_ratio=body_ratio,
            upper_ratio=upper_ratio,
            lower_ratio=lower_ratio,
            body_center=body_center,
            bullish=bullish,
            bearish=bearish,
            doji_ratio=doji_ratio,
            prev_open=o.shift(1),
            prev_high=h.shift(1),
            prev_low=l.shift(1),
            prev_close=c.shift(1),
        )

    ##########################################################################
    # Utility Functions
    ##########################################################################

    @staticmethod
    def _normalize(
        value: pd.Series,
        minimum: float,
        maximum: float,
    ) -> pd.Series:
        """
        Normalize values into [0, 1].
        """

        x = (value - minimum) / (maximum - minimum + EPS)

        return x.clip(0.0, 1.0)

    ##########################################################################

    @staticmethod
    def _inverse_score(
        value: pd.Series,
        threshold: float,
    ) -> pd.Series:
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
        value: pd.Series,
        threshold: float,
    ) -> pd.Series:
        """
        High score when value exceeds threshold.
        """

        score = value / (threshold + EPS)

        return score.clip(0.0, 1.0)

    ##########################################################################

    @staticmethod
    def _binary(score: pd.Series, threshold: float = 0.70) -> pd.Series:
        return (score >= threshold).astype(np.int8)

    ##########################################################################

    @staticmethod
    def _weighted_mean(*scores: pd.Series) -> pd.Series:
        stack = np.column_stack(scores)

        return np.nanmean(stack, axis=1)

    ##########################################################################

    @staticmethod
    def _weighted_product(*scores: pd.Series) -> pd.Series:
        stack = np.column_stack(scores)

        return np.prod(stack, axis=1)

    ##########################################################################

    @staticmethod
    def _safe_shift(series: pd.Series, periods: int) -> pd.Series:
        return series.shift(periods)

    ##########################################################################

    @staticmethod
    def _rolling_percentile(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        return series.rolling(window).rank(pct=True)

    ##########################################################################

    @staticmethod
    def _score_from_interval(
        value: pd.Series,
        optimum_low: float,
        optimum_high: float,
        tolerance: float,
    ) -> pd.Series:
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

        return score.clip(0.0, 1.0)

    ##############################################################################
    # Consecutive Pair Score
    ##############################################################################

    @staticmethod
    def _pair_strength(
        current: pd.Series,
        previous: pd.Series,
    ) -> pd.Series:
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
    def _triple_score(*scores: pd.Series) -> pd.Series:
        """
        Combine multiple normalized scores into a single confidence score.
        """

        stack = np.column_stack(scores)

        return np.nanmean(stack, axis=1)

    ##############################################################################
    # Exponential Weighted Mean
    ##############################################################################

    @staticmethod
    def _ewm(series: pd.Series, span: int) -> pd.Series:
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
    ) -> pd.DataFrame:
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
            values=pd.Series(doji.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="Doji",
            values=pd.Series(self._binary(doji), index=df.index),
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
            values=pd.Series(dragonfly.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="DragonflyDoji",
            values=pd.Series(self._binary(dragonfly), index=df.index),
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
            values=pd.Series(gravestone.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="GravestoneDoji",
            values=pd.Series(self._binary(gravestone), index=df.index),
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
            values=pd.Series(long_legged.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="LongLeggedDoji",
            values=pd.Series(self._binary(long_legged), index=df.index),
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
            values=pd.Series(hammer.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="Hammer",
            values=pd.Series(self._binary(hammer), index=df.index),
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
            values=pd.Series(hanging.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="HangingMan",
            values=pd.Series(self._binary(hanging), index=df.index),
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
            values=pd.Series(inverted.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="InvertedHammer",
            values=pd.Series(self._binary(inverted), index=df.index),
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
            values=pd.Series(shooting.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ShootingStar",
            values=pd.Series(self._binary(shooting), index=df.index),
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
            values=pd.Series(marubozu.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="Marubozu",
            values=pd.Series(self._binary(marubozu), index=df.index),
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
            values=pd.Series(spinning.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="SpinningTop",
            values=pd.Series(self._binary(spinning), index=df.index),
        )

        ####################################################################
        # Confidence
        ####################################################################

        df = self.flush_feature_batch(df, continue_batch=True)

        self.add_feature(
            df=df,
            name="BullishSinglePatternScore",
            values=pd.Series(
                np.maximum.reduce(
                    [
                        df["HammerScore"].values,
                        df["DragonflyDojiScore"].values,
                        df["InvertedHammerScore"].values,
                        df["MarubozuScore"].values,
                    ]
                ).astype(np.float32),
                index=df.index,
            ),
        )

        self.add_feature(
            df=df,
            name="BearishSinglePatternScore",
            values=pd.Series(
                np.maximum.reduce(
                    [
                        df["HangingManScore"].values,
                        df["GravestoneDojiScore"].values,
                        df["ShootingStarScore"].values,
                    ]
                ).astype(np.float32),
                index=df.index,
            ),
        )

        return df

    ##############################################################################
    # Two Candle Patterns
    ##############################################################################

    def _double_candle_patterns(
        self,
        df: pd.DataFrame,
        c: CandleCache,
    ) -> pd.DataFrame:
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
            values=pd.Series(bullish_engulfing.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="BullishEngulfing",
            values=pd.Series(self._binary(bullish_engulfing), index=df.index),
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
            values=pd.Series(bearish_engulfing.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="BearishEngulfing",
            values=pd.Series(self._binary(bearish_engulfing), index=df.index),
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
            values=pd.Series(bullish_harami.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="BullishHarami",
            values=pd.Series(self._binary(bullish_harami), index=df.index),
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
            values=pd.Series(bearish_harami.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="BearishHarami",
            values=pd.Series(self._binary(bearish_harami), index=df.index),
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
            values=pd.Series(piercing_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="Piercing",
            values=pd.Series(self._binary(piercing_score), index=df.index),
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
            values=pd.Series(dark_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="DarkCloud",
            values=pd.Series(self._binary(dark_score), index=df.index),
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
            values=pd.Series(tweezer_top.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="TweezerTop",
            values=pd.Series(self._binary(tweezer_top), index=df.index),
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
            values=pd.Series(tweezer_bottom.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="TweezerBottom",
            values=pd.Series(self._binary(tweezer_bottom), index=df.index),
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
            values=pd.Series(matching_low.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="MatchingLow",
            values=pd.Series(self._binary(matching_low), index=df.index),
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
            values=pd.Series(matching_high.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="MatchingHigh",
            values=pd.Series(self._binary(matching_high), index=df.index),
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
            values=pd.Series(meeting.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="MeetingLine",
            values=pd.Series(self._binary(meeting), index=df.index),
        )

        ###############################################################
        # Composite Scores
        ###############################################################

        df = self.flush_feature_batch(df, continue_batch=True)

        bullish_scores = np.column_stack(
            [
                df["BullishEngulfingScore"],
                df["BullishHaramiScore"],
                df["PiercingScore"],
                df["TweezerBottomScore"],
            ]
        )

        bearish_scores = np.column_stack(
            [
                df["BearishEngulfingScore"],
                df["BearishHaramiScore"],
                df["DarkCloudScore"],
                df["TweezerTopScore"],
            ]
        )

        self.add_feature(
            df=df,
            name="BullishDoublePatternScore",
            values=pd.Series(
                np.nanmax(bullish_scores, axis=1).astype(np.float32), index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name="BearishDoublePatternScore",
            values=pd.Series(
                np.nanmax(bearish_scores, axis=1).astype(np.float32), index=df.index
            ),
        )

        return df

    ##############################################################################
    # Three Candle Patterns
    ##############################################################################

    def _triple_candle_patterns(
        self,
        df: pd.DataFrame,
        c: CandleCache,
    ) -> pd.DataFrame:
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
            values=pd.Series(morning.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="MorningStar",
            values=pd.Series(self._binary(morning), index=df.index),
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
            values=pd.Series(evening.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="EveningStar",
            values=pd.Series(self._binary(evening), index=df.index),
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
            values=pd.Series(soldiers.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ThreeWhiteSoldiers",
            values=pd.Series(self._binary(soldiers), index=df.index),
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
            values=pd.Series(crows.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ThreeBlackCrows",
            values=pd.Series(self._binary(crows), index=df.index),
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
            values=pd.Series(inside_up_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ThreeInsideUp",
            values=pd.Series(self._binary(inside_up_score), index=df.index),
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
            values=pd.Series(inside_down_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ThreeInsideDown",
            values=pd.Series(self._binary(inside_down_score), index=df.index),
        )

        ###################################################################
        # Three Outside Up
        ###################################################################

        outside_up = (
            df["BullishEngulfing"].shift(1).fillna(0).astype(bool) & bull3 & (c3 > c2)
        )

        outside_up_score = self._triple_score(
            df["BullishEngulfingScore"].shift(1),
            long3,
        )

        outside_up_score *= outside_up.astype(np.float32)

        self.add_feature(
            df=df,
            name="ThreeOutsideUpScore",
            values=pd.Series(outside_up_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ThreeOutsideUp",
            values=pd.Series(self._binary(outside_up_score), index=df.index),
        )

        ###################################################################
        # Three Outside Down
        ###################################################################

        outside_down = (
            df["BearishEngulfing"].shift(1).fillna(0).astype(bool) & bear3 & (c3 < c2)
        )

        outside_down_score = self._triple_score(
            df["BearishEngulfingScore"].shift(1),
            long3,
        )

        outside_down_score *= outside_down.astype(np.float32)

        self.add_feature(
            df=df,
            name="ThreeOutsideDownScore",
            values=pd.Series(outside_down_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ThreeOutsideDown",
            values=pd.Series(self._binary(outside_down_score), index=df.index),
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
            values=pd.Series(advance_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="AdvanceBlock",
            values=pd.Series(self._binary(advance_score), index=df.index),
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
            values=pd.Series(deliberation_score.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="Deliberation",
            values=pd.Series(self._binary(deliberation_score), index=df.index),
        )

        ###################################################################
        # Composite Scores
        ###################################################################

        df = self.flush_feature_batch(df, continue_batch=True)

        bullish = np.column_stack(
            [
                df["MorningStarScore"],
                df["ThreeWhiteSoldiersScore"],
                df["ThreeInsideUpScore"],
                df["ThreeOutsideUpScore"],
            ]
        )

        bearish = np.column_stack(
            [
                df["EveningStarScore"],
                df["ThreeBlackCrowsScore"],
                df["ThreeInsideDownScore"],
                df["ThreeOutsideDownScore"],
            ]
        )

        self.add_feature(
            df=df,
            name="BullishTriplePatternScore",
            values=pd.Series(
                np.nanmax(bullish, axis=1).astype(np.float32), index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name="BearishTriplePatternScore",
            values=pd.Series(
                np.nanmax(bearish, axis=1).astype(np.float32), index=df.index
            ),
        )

        return df

    ##############################################################################
    # Pattern Intelligence Layer
    ##############################################################################

    def _pattern_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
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
            values=pd.Series(bull.gt(0.7).sum(axis=1).astype(np.int16), index=df.index),
        )

        self.add_feature(
            df=df,
            name="BearishPatternCount",
            values=pd.Series(bear.gt(0.7).sum(axis=1).astype(np.int16), index=df.index),
        )

        ##################################################################
        # Mean Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternMean",
            values=pd.Series(bull.mean(axis=1).astype(np.float32), index=df.index),
        )

        self.add_feature(
            df=df,
            name="BearishPatternMean",
            values=pd.Series(bear.mean(axis=1).astype(np.float32), index=df.index),
        )

        ##################################################################
        # Maximum Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternMax",
            values=pd.Series(bull.max(axis=1).astype(np.float32), index=df.index),
        )

        self.add_feature(
            df=df,
            name="BearishPatternMax",
            values=pd.Series(bear.max(axis=1).astype(np.float32), index=df.index),
        )

        ##################################################################
        # Sum Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternStrength",
            values=pd.Series(bull.sum(axis=1).astype(np.float32), index=df.index),
        )

        self.add_feature(
            df=df,
            name="BearishPatternStrength",
            values=pd.Series(bear.sum(axis=1).astype(np.float32), index=df.index),
        )

        df = self.flush_feature_batch(df, continue_batch=True)

        ##################################################################
        # Net Sentiment
        ##################################################################

        self.add_feature(
            df=df,
            name="CandlestickSentiment",
            values=pd.Series(
                df["BullishPatternStrength"] - df["BearishPatternStrength"],
                index=df.index,
            ),
        )

        ##################################################################
        # Confidence Ratio
        ##################################################################

        self.add_feature(
            df=df,
            name="BullBearRatio",
            values=pd.Series(
                df["BullishPatternStrength"] / (df["BearishPatternStrength"] + EPS),
                index=df.index,
            ),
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
            values=pd.Series(agreement / (total_patterns + EPS), index=df.index),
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
            values=pd.Series(conflict / (total_patterns + EPS), index=df.index),
        )

        ##################################################################
        # Pattern Dominance
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishDominant",
            values=pd.Series(
                (df["BullishPatternStrength"] > df["BearishPatternStrength"]).astype(
                    np.int8
                ),
                index=df.index,
            ),
        )

        self.add_feature(
            df=df,
            name="BearishDominant",
            values=pd.Series(
                (df["BearishPatternStrength"] > df["BullishPatternStrength"]).astype(
                    np.int8
                ),
                index=df.index,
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
            values=pd.Series(
                np.argmax(
                    np.column_stack([single_bull, double_bull, triple_bull]), axis=1
                ).astype(np.int8),
                index=df.index,
            ),
        )

        self.add_feature(
            df=df,
            name="BestBearishFamily",
            values=pd.Series(
                np.argmax(
                    np.column_stack([single_bear, double_bear, triple_bear]), axis=1
                ).astype(np.int8),
                index=df.index,
            ),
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
                values=pd.Series(bull_signal.rolling(window).mean(), index=df.index),
            )

            self.add_feature(
                df=df,
                name=f"BearishPersistence{window}",
                values=pd.Series(bear_signal.rolling(window).mean(), index=df.index),
            )

        ##################################################################
        # Exponentially Weighted Confidence
        ##################################################################

        self.add_feature(
            df=df,
            name="BullishPatternEWM",
            values=pd.Series(
                self._ewm(df["BullishPatternStrength"], span=5), index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name="BearishPatternEWM",
            values=pd.Series(
                self._ewm(df["BearishPatternStrength"], span=5), index=df.index
            ),
        )

        ##################################################################
        # Momentum
        ##################################################################

        self.add_feature(
            df=df,
            name="PatternMomentum",
            values=pd.Series(df["CandlestickSentiment"].diff(), index=df.index),
        )

        ##################################################################
        # Volatility
        ##################################################################

        self.add_feature(
            df=df,
            name="PatternVolatility",
            values=pd.Series(
                df["CandlestickSentiment"].rolling(10).std(), index=df.index
            ),
        )

        df = self.flush_feature_batch(df, continue_batch=True)

        ##################################################################
        # Stability
        ##################################################################

        self.add_feature(
            df=df,
            name="PatternStability",
            values=pd.Series(1.0 / (df["PatternVolatility"] + EPS), index=df.index),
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
            values=pd.Series(confidence.astype(np.float32), index=df.index),
        )

        df = self.flush_feature_batch(df, continue_batch=True)

        ##################################################################
        # Final ML Feature
        ##################################################################

        self.add_feature(
            df=df,
            name="CandlestickMLScore",
            values=pd.Series(
                df["CandlestickSentiment"]
                * df["PatternAgreement"]
                * df["PatternConfidence"],
                index=df.index,
            ),
        )

        return df
