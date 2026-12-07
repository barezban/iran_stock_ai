"""Causal candlestick-pattern features for quantitative modelling.

The generator implements single-, double-, and triple-candle pattern scores
and binary states, followed by a pattern-intelligence layer containing counts,
strengths, directional balance, persistence, family selection, momentum,
volatility, stability, confidence, and a final ML score. The default
configuration emits 101 uniquely prefixed features.

All multi-candle features preserve structural warm-up missingness and use only
current or historical OHLC observations. Pattern-family codes are ``-1`` for
no positive family, ``0`` for single-candle, ``1`` for double-candle, and ``2``
for triple-candle patterns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)
from .configuration import (
    SUPPORTED_FLOAT_DTYPES,
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_positive_float,
    validate_positive_integer,
    validate_windows,
)

from . import utils

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

###############################################################################
# Constants
###############################################################################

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
    dtype: str | None = None
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "CND"
    
    fluctuation_range: float = 0.1

    long_range_ratio_threshold: float = 0.6
    small_body_ratio_threshold: float = 0.30
    long_body_ratio_threshold: float = 0.80
    pattern_body_ratio_threshold: float = 0.75
    strong_body_ratio_threshold: float = 0.7
    harami_body_ratio_threshold: float = 0.40
    long_shadow_ratio_threshold: float = 0.60
    small_shadow_ratio_threshold: float = 0.15
    harami_body_strength_threshold: float = 0.65
    binary_score_threshold: float = 0.50
    persistence_strength_threshold: float = 1.50

    centered_position_lower: float = 0.45
    centered_position_upper: float = 0.55
    centered_position_tolerance: float = 0.45
    upper_position_lower: float = 0.70
    lower_position_upper: float = 0.30
    edge_position_tolerance: float = 0.50

    persistence_windows: tuple[int, ...] = (3, 5, 10)
    pattern_ewm_span: int = 5
    pattern_volatility_window: int = 10

    def __post_init__(self) -> None:
        if self.dtype is not None:
            object.__setattr__(self, "float_dtype", self.dtype)
        validate_common_config(self)
        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")

        try:
            float_dtype = np.dtype(self.float_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError(
                "float_dtype must identify a NumPy floating dtype."
            ) from cause
        if float_dtype.name not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype.name)
        object.__setattr__(self, "dtype", float_dtype.name)

        try:
            int_dtype = np.dtype(self.int_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError(
                "int_dtype must identify a NumPy signed integer dtype."
            ) from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        object.__setattr__(self, "int_dtype", int_dtype.name)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        unit_interval_fields = (
            "small_body_ratio_threshold",
            "long_body_ratio_threshold",
            "pattern_body_ratio_threshold",
            "strong_body_ratio_threshold",
            "harami_body_ratio_threshold",
            "long_shadow_ratio_threshold",
            "small_shadow_ratio_threshold",
            "harami_body_strength_threshold",
            "binary_score_threshold",
            "centered_position_lower",
            "centered_position_upper",
            "centered_position_tolerance",
            "upper_position_lower",
            "lower_position_upper",
            "edge_position_tolerance",
        )
        for name in unit_interval_fields:
            value = validate_positive_float(name, getattr(self, name))
            if value > 1.0:
                raise ValueError(f"{name} must be at most 1.0.")
            object.__setattr__(self, name, value)

        object.__setattr__(
            self,
            "persistence_strength_threshold",
            validate_positive_float(
                "persistence_strength_threshold",
                self.persistence_strength_threshold,
            ),
        )
        object.__setattr__(
            self,
            "persistence_windows",
            validate_windows("persistence_windows", self.persistence_windows),
        )
        object.__setattr__(
            self,
            "pattern_ewm_span",
            validate_positive_integer("pattern_ewm_span", self.pattern_ewm_span),
        )
        object.__setattr__(
            self,
            "pattern_volatility_window",
            validate_positive_integer(
                "pattern_volatility_window",
                self.pattern_volatility_window,
            ),
        )

        if not (
            self.small_shadow_ratio_threshold
            < self.long_shadow_ratio_threshold
            <= 1.0
        ):
            raise ValueError(
                "Shadow thresholds must satisfy small shadow < long shadow <= 1."
            )
        if not (
            self.small_body_ratio_threshold
            < self.harami_body_ratio_threshold
            < self.strong_body_ratio_threshold
            <= self.pattern_body_ratio_threshold
            < self.long_body_ratio_threshold
            <= 1.0
        ):
            raise ValueError(
                "Body thresholds must satisfy small < harami < strong <= "
                "pattern < long <= 1."
            )
        if not (
            self.centered_position_lower < self.centered_position_upper
        ):
            raise ValueError(
                "centered_position_lower must be below centered_position_upper."
            )
        if not (
            self.lower_position_upper < self.upper_position_lower
        ):
            raise ValueError(
                "lower_position_upper must be below upper_position_lower."
            )

##############################################################################
# Normalized Candle Cache
##############################################################################


@dataclass(slots=True)
class CandleCache:
    """Normalized candle components reused by all pattern detectors."""
    
    range_normal: pd.Series
    body_range_ratio: pd.Series
    upper_shadow_range_ratio: pd.Series
    lower_shadow_range_ratio: pd.Series

    body_center: pd.Series

##############################################################################
# Candlestick Feature Generator
##############################################################################

class CandlestickFeatures(BaseFeatureGenerator):
    """Generate causal candlestick patterns and aggregate intelligence."""

    ##########################################################################

    def __init__(
            self, 
            config: CandlestickConfig | None = None
    ) -> None:
        
        self._config = resolve_feature_config(config, CandlestickConfig)
        
        metadata = FeatureMetadata(
            name="CandlestickFeatures",
            category="candlestick",
            description="Candlestick pattern feature generator.",
            feature_prefix=self._config.feature_prefix,
        )

        super().__init__(
            metadata=metadata,
            configuration=self._config,
        )

    ##########################################################################
    # Public API
    ##########################################################################

    def _feature_contract(
        self,
        name: str,
    ) -> tuple[bool, tuple[float | None, float | None] | None]:
        """Return normalization and range metadata for a generated feature."""
        normalized_bounded = {
            "BullishPatternMean",
            "BearishPatternMean",
            "BullishPatternMax",
            "BearishPatternMax",
            "BullBearRatio",
            "PatternAgreement",
            "PatternConflict",
            "BullishDominant",
            "BearishDominant",
            "BullishPersistence",
            "BearishPersistence",
            "PatternStability",
            "PatternConfidence",
        }
        non_negative = {
            "BullishPatternCount",
            "BearishPatternCount",
            "BullishPatternStrength",
            "BearishPatternStrength",
            "BullishPatternEWM",
            "BearishPatternEWM",
            "PatternVolatility",
        }
        if name.endswith("Score") and name != "CandlestickMLScore":
            return True, (0.0, 1.0)
        score_name = self._feature_column_name(f"{name}Score")
        if score_name in self.generated_features or name in normalized_bounded:
            return True, (0.0, 1.0)
        if name in non_negative:
            return False, (0.0, None)
        if name in {"BestBullishFamily", "BestBearishFamily"}:
            return False, (-1.0, 2.0)
        return False, None

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        if not self._config.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        external_cache = get_shared_feature_cache(data, context)

        internal_cache = self._build_cache(external_cache)

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._single_candle_patterns(data, external_cache, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._double_candle_patterns(data, external_cache, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._triple_candle_patterns(data, external_cache, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._pattern_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ##########################################################################
    # Candle Cache
    ##########################################################################

    def _build_cache(
            self,
            external_cache: SharedFeatureCache,
    ) -> CandleCache:

        cfg = self._config

        coefficient = cfg.fluctuation_range

        o = external_cache.open
        c = external_cache.close
        l = external_cache.low  # noqa: E741

        abs_body = external_cache.abs_body
        candle_range = external_cache.candle_range
        upper_shadow = external_cache.upper_shadow
        lower_shadow = external_cache.lower_shadow

        candle_range_safe = candle_range.replace(0,np.nan)

        range_normal = candle_range / (coefficient * c)
        body_range_ratio = abs_body / candle_range_safe
        upper_shadow_range_ratio = upper_shadow / candle_range_safe
        lower_shadow_range_ratio = lower_shadow / candle_range_safe
        
        body_center = ((o + c) / 2 - l) / candle_range_safe


        return CandleCache(
            range_normal = range_normal,
            body_range_ratio=body_range_ratio,
            upper_shadow_range_ratio=pd.Series(upper_shadow_range_ratio),
            lower_shadow_range_ratio=pd.Series(lower_shadow_range_ratio),
            body_center=body_center,
        )

    ##########################################################################
    # Utility Functions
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

        score = pd.Series(1.0, index=value.index, dtype=np.float64)

        below = value < optimum_low
        above = value > optimum_high

        score.loc[below] = 1.0 - (optimum_low - value.loc[below]) / tolerance

        score.loc[above] = 1.0 - (value.loc[above] - optimum_high) / tolerance

        return score.clip(0.0, 1.0)


    @staticmethod
    def _best_pattern_family(
        single: pd.Series,
        double: pd.Series,
        triple: pd.Series,
    ) -> pd.Series:
        """Return ``-1/0/1/2`` for none/single/double/triple families."""
        families = pd.concat([single, double, triple], axis=1)
        available = families.fillna(-np.inf)
        best = pd.Series(
            np.argmax(available.to_numpy(), axis=1),
            index=families.index,
            dtype=np.int8,
        )
        maximum = families.max(axis=1, skipna=True)
        return best.where(maximum.gt(0.0), -1).astype(np.int8)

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
        external_cache: SharedFeatureCache,
        internal_cache: CandleCache,
    ) -> pd.DataFrame:

        o = external_cache.open
        c = external_cache.close

        bullish = c > o
        bearish = c < o

        ###############################################################
        # Frequently reused scores
        ################################ ###############################

        body_ratio = internal_cache.body_range_ratio
        upper_ratio = internal_cache.upper_shadow_range_ratio
        lower_ratio = internal_cache.lower_shadow_range_ratio

        long_range_normal = pd.Series(
            (internal_cache.range_normal / 0.6).clip(0.0, 1.0),
            index=df.index,
        )

        atr = external_cache.atr
        range_atr_ratio = external_cache.candle_range / atr
        
        long_body_range_ratio  = body_ratio
        long_upper_range_ratio = pd.Series(((upper_ratio - 0.75) / 0.25).clip(0.0, 1.0), index=df.index)
        long_lower_range_ratio = lower_ratio # pd.Series(((lower_ratio - 0.75) / 0.25).clip(0.0, 1.0), index=df.index)
        
        small_body_score  = pd.Series(1 - (body_ratio / 0.15).clip(0.0, 1.0), index=df.index)
        small_upper_range_ratio = 1 - upper_ratio # pd.Series(1 - (upper_ratio / 0.1).clip(0.0, 1.0), index=df.index)
        small_lower_range_ratio = pd.Series(1 - (lower_ratio / 0.1).clip(0.0, 1.0), index=df.index)

        dissimilarity = abs(upper_ratio - lower_ratio) / (upper_ratio + lower_ratio)

        similarity_score = pd.Series(
            1.0 - dissimilarity / 0.33, index = df.index
        ).clip(0.0, 1.0)

        centered = self._score_from_interval(
            internal_cache.body_center,
            self._config.centered_position_lower,
            self._config.centered_position_upper,
            self._config.centered_position_tolerance,
        )

        upper_position = self._score_from_interval(
            internal_cache.body_center,
            self._config.upper_position_lower,
            1.00,
            self._config.edge_position_tolerance,
        )

        lower_position = self._score_from_interval(
            internal_cache.body_center,
            0.00,
            self._config.lower_position_upper,
            self._config.edge_position_tolerance,
        )

        ####################################################################
        # Flat
        ####################################################################

        self._add_feature(
            df=df,
            name="FlatCandle",
            values=(long_range_normal == 0.0),
            dtype=np.int8,
        )

        ####################################################################
        # Doji
        ####################################################################

        doji = small_body_score

        self._add_feature(
            df=df,
            name="DojiScore",
            values=doji,
            dtype=np.float32,
        )

        self._add_feature(
            df=df,
            name="Doji",
            values=(body_ratio <= 0.1),
            dtype=np.int8
        )

        ####################################################################
        # Dragonfly Doji
        ####################################################################

        dragonfly_score = pd.concat(
            [
                # long_range_normal,
                doji,
                long_lower_range_ratio,
                small_upper_range_ratio,
                # upper_position
            ],
            axis=1,
        ).mean(axis=1)

        self._add_feature(
            df=df,
            name="DragonflyDojiScore",
            values=dragonfly_score,
            dtype=np.float32,
        )

        self._add_feature(
            df=df,
            name="DragonflyDoji",
            values=(lower_ratio >= 0.7) & (upper_ratio <= 0.3) & (body_ratio <= 0.1) & (range_atr_ratio >= 0.5),
            dtype=np.int8
        )

        ####################################################################
        # Gravestone Doji
        ####################################################################

        gravestone = pd.concat(
            [
                long_range_normal,
                doji,
                long_upper_range_ratio,
                small_lower_range_ratio,
                # lower_position,
            ],
            axis=1,
        ).mean(axis=1)

        self._add_feature(
            df=df,
            name="GravestoneDojiScore",
            values=gravestone,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="GravestoneDoji",
            values=(upper_ratio >= 0.7) & (lower_ratio <= 0.3) & (body_ratio <= 0.1) & (range_atr_ratio >= 0.5),
            dtype=np.int8,
        )

        ####################################################################
        # Long-legged Doji
        ####################################################################
        small_body = (body_ratio <= 0.15)
        small_dissimilarity = (dissimilarity <= 0.33)

        long_legged = pd.concat(
            [
                long_range_normal,
                doji,
                similarity_score,
            ],
            axis=1,
        ).mean(axis=1)

        long_legged *= small_body * small_dissimilarity

        self._add_feature(
            df=df,
            name="LongLeggedDojiScore",
            values=long_legged,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="LongLeggedDoji",
            values=(body_ratio <= 0.1) & (upper_ratio / (lower_ratio + EPS)).between(0.8, 1.2) & (range_atr_ratio >= 0.5),
            dtype=np.int8
        )

        ####################################################################
        # Hammer
        ####################################################################

        hammer = pd.concat(
            [
                long_range_normal,
                long_lower_range_ratio,
                small_upper_range_ratio,
                small_body_score,
                upper_position,
            ],
            axis=1,
        ).mean(axis=1)

        hammer *= bullish

        self._add_feature(
            df=df,
            name="HammerScore",
            values=hammer,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="Hammer",
            values=(hammer >= 0.7),
            dtype=np.int8,
        )

        ####################################################################
        # Hanging Man
        ####################################################################

        hanging = pd.concat(
            [
                long_range_normal,
                long_lower_range_ratio,
                small_upper_range_ratio,
                small_body_score,
                upper_position,
            ],
            axis=1,
        ).mean(axis=1)

        hanging *= bearish

        self._add_feature(
            df=df,
            name="HangingManScore",
            values=hanging,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="HangingMan",
            values=(hanging >= 0.7),
            dtype=np.int8,
        )

        ####################################################################
        # Inverted Hammer
        ####################################################################

        inverted_hammer = pd.concat(
            [
                long_range_normal,
                long_upper_range_ratio,
                small_lower_range_ratio,
                small_body_score,
                lower_position,
            ],
            axis=1,
        ).mean(axis=1)

        inverted_hammer *= bullish

        self._add_feature(
            df=df,
            name="InvertedHammerScore",
            values=inverted_hammer,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="InvertedHammer",
            values=(inverted_hammer >= 0.7),
            dtype=np.int8,
        )

        ####################################################################
        # Shooting Star
        ####################################################################

        shooting = pd.concat(
            [
                long_range_normal,
                long_upper_range_ratio,
                small_lower_range_ratio,
                small_body_score,
                lower_position,
            ],
            axis=1,
        ).mean(axis=1)

        shooting *= bearish

        self._add_feature(
            df=df,
            name="ShootingStarScore",
            values=shooting,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="ShootingStar",
            values=(shooting >= 0.65),
            dtype=np.int8,
        )

        ####################################################################
        # Marubozu
        ####################################################################

        marubozu = pd.concat(
            [
                long_range_normal,
                long_body_range_ratio,
            ],
            axis=1,
        ).mean(axis=1)

        self._add_feature(
            df=df,
            name="MarubozuScore",
            values=marubozu,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="Marubozu",
            values=(marubozu >= 0.7),
            dtype=np.int8,
        )

        bullish_marubozu = (
            marubozu * bullish
        )
        bearish_marubozu = (
            marubozu * bearish
        )

        self._add_feature(
            df=df,
            name="BullishMarubozuScore",
            values=bullish_marubozu,
        )
        self._add_feature(
            df=df,
            name="BullishMarubozu",
            values=(bullish_marubozu >= 0.7),
            dtype=np.int8,
        )
        self._add_feature(
            df=df,
            name="BearishMarubozuScore",
            values=bearish_marubozu,
        )
        self._add_feature(
            df=df,
            name="BearishMarubozu",
            values=(bearish_marubozu >= 0.7),
            dtype=np.int8,
        )

        ####################################################################
        # Spinning Top
        ####################################################################

        spinning = pd.concat(
            [
                long_range_normal,
                small_body_score,
                long_upper_range_ratio,
                long_lower_range_ratio,
                centered,
            ],
            axis=1,
        ).mean(axis=1)

        ####################################################################
        # Confidence
        ####################################################################

        bullish_single_pattern_score = pd.concat(
            [hammer, dragonfly_score, inverted_hammer, bullish_marubozu],
            axis=1,
        ).max(axis=1)

        self._add_feature(
            df=df,
            name="BullishSinglePatternScore",
            values=bullish_single_pattern_score,
        )

        bearish_single_pattern_score = pd.concat(
            [hanging, gravestone, shooting, bearish_marubozu],
            axis=1,
        ).max(axis=1)

        self._add_feature(
            df=df,
            name="BearishSinglePatternScore",
            values=bearish_single_pattern_score,
        )
        
        return df

    ##############################################################################
    # Two Candle Patterns
    ##############################################################################

    def _double_candle_patterns(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: CandleCache,
    ) -> pd.DataFrame:
        
        o1 = external_cache.previous_open
        h1 = external_cache.previous_high
        l1 = external_cache.previous_low
        c1 = external_cache.previous_close

        o2 = external_cache.open
        h2 = external_cache.high
        l2 = external_cache.low
        c2 = external_cache.close

        body2 = external_cache.abs_body
        body1 = (c1 - o1).abs()

        body_strength = pd.Series((body2 / body1).clip(0.0, 2.0) / 2.0)

        body_normal2= internal_cache.body_range_ratio * internal_cache.range_normal
        body_normal1 = body_normal2.shift(1)

        bull1 = c1 > o1
        bear1 = c1 < o1

        bull2 = c2 > o2
        bear2 = c2 < o2

        long_body_range_ratio = internal_cache.body_range_ratio

        long_range_normal = pd.Series(
            (internal_cache.range_normal / 0.6).clip(0.0, 1.0),
            index=df.index
        )

        long_body_normal1 = pd.Series((body_normal1 / 0.5).clip(0.0, 1.0), index=df.index)
        long_body_normal2 = pd.Series((body_normal2 / 0.5).clip(0.0, 1.0), index=df.index)

        small_body_normal2 = pd.Series((1 - (body_normal2 / 0.3).clip(0.0, 1.0)), index=df.index)

        ###############################################################
        # Bullish Engulfing
        ###############################################################

        engulf_body = ((o2 <= c1) & (c2 >= o1))

        engulf_score = pd.concat(
            [long_body_normal2, body_strength],
            axis=1
        ).mean(axis=1)

        bullish_engulfing = (
            engulf_score
            * bear1
            * bull2
            * engulf_body
        )

        self._add_feature(
            df=df,
            name="BullishEngulfingScore",
            values=bullish_engulfing,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="BullishEngulfing",
            values=(bullish_engulfing >= 0.7),
            dtype=np.int8,
        )

        ###############################################################
        # Bearish Engulfing
        ###############################################################

        engulf_body = ((o2 >= c1) & (c2 <= o1))

        bearish_engulfing = (
            engulf_score
            * bull1
            * bear2
            * engulf_body
        )


        self._add_feature(
            df=df,
            name="BearishEngulfingScore",
            values=bearish_engulfing,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="BearishEngulfing",
            values=(bearish_engulfing >= 0.7),
            dtype=np.int8,
        )

        ###############################################################
        # Bullish Harami
        ###############################################################

        bullish_inside = ((o2 >= c1) & (c2 <= o1))

        harami_score = pd.concat(
            [
                long_body_normal1,
                1 - body_strength
            ],
            axis=1,
        ).mean(axis=1)

        bullish_harami = (
            harami_score
            * bear1
            * bull2
            * bullish_inside
        )

        self._add_feature(
            df=df,
            name="BullishHaramiScore",
            values=bullish_harami,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="BullishHarami",
            values=(bullish_harami >= 0.7),
        )

        ###############################################################
        # Bearish Harami
        ###############################################################

        bearish_inside = (
            (o2 <= c1)
            & (c2 >= o1)
        )

        bearish_harami = (
            harami_score
            * bull1
            * bear2
            * bearish_inside
        )

        self._add_feature(
            df=df,
            name="BearishHaramiScore",
            values=bearish_harami,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="BearishHarami",
            values=(bearish_harami >= 0.7),
        )

        ###############################################################
        # Piercing Line
        ###############################################################

        midpoint = (o1 + c1) / 2

        piercing = (
            bear1
            & bull2
            & (o2 < c1)
            & (c2 > midpoint)
            & (c2 < o1)
        )

        piercing_score = pd.concat(
            [long_body_normal2, body_strength, long_body_range_ratio],
            axis=1,
        ).mean(axis=1)

        piercing_score *= piercing

        self._add_feature(
            df=df,
            name="PiercingScore",
            values=piercing_score,
            dtype=np.float32,
        )
        
        self._add_feature(
            df=df,
            name="Piercing",
            values=(piercing_score >= 0.6),
        )

        ###############################################################
        # Dark Cloud Cover
        ###############################################################

        dark_cloud = (
            bull1
            & bear2
            & (o2 > c1)
            & (c2< midpoint)
            & (c2> o1)
        )

        dark_score = pd.concat(
            [long_body_normal2, body_strength],
            axis=1,
        ).mean(axis=1)

        dark_score *= dark_cloud

        self._add_feature(
            df=df,
            name="DarkCloudScore",
            values=dark_score,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="DarkCloud",
            values=(dark_score >= 0.6),
            dtype=np.int8,
        )

        ###############################################################
        # Tweezer Top
        ###############################################################

        high_similarity = pd.Series(
            (1.0 - ((h2 - h1).abs() / (self._config.fluctuation_range * external_cache.close)) / 0.01).clip(0.0, 1.0),
            index=df.index
        )


        tweezer_top = (
            high_similarity * bull2 * bear1
        )

        self._add_feature(
            df=df,
            name="TweezerTopScore",
            values=tweezer_top,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="TweezerTop",
            values=(tweezer_top >= 0.7),
            dtype=np.int8,
        )

        ###############################################################
        # Tweezer Bottom
        ###############################################################

        low_similarity = pd.Series(
            ((1.0 - ((l2 - l1).abs() / (self._config.fluctuation_range * external_cache.close) / 0.01)).clip(0.0, 1.0)),
            index=df.index
        )


        tweezer_bottom = (
            low_similarity * bear2 * bull1
        )

        self._add_feature(
            df=df,
            name="TweezerBottomScore",
            values=tweezer_bottom,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="TweezerBottom",
            values=(tweezer_bottom >= 0.7),
            dtype=np.int8,
        )

        ###############################################################
        # Matching Low
        ###############################################################

        matching_low = (
            low_similarity * bear1 * bear2
        )

        self._add_feature(
            df=df,
            name="MatchingLowScore",
            values=matching_low,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="MatchingLow",
            values=(matching_low >= 0.7),
            dtype=np.int8,
        )

        ###############################################################
        # Matching High
        ###############################################################

        matching_high = (
            high_similarity * bull1 * bull2
        )

        self._add_feature(
            df=df,
            name="MatchingHighScore",
            values=matching_high,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="MatchingHigh",
            values=(matching_high >= 0.7),
            dtype=np.int8,
        )

        ###############################################################
        # Meeting Line
        ###############################################################

        close_similarity = (
            1.0 - ((c2- c1).abs() / (external_cache.candle_range + EPS))
        ).clip(0.0, 1.0)

        meeting = close_similarity * (bull1 != bull2)

        self._add_feature(
            df=df,
            name="MeetingLineScore",
            values=meeting,
            dtype=np.float32,
        )
        self._add_feature(
            df=df,
            name="MeetingLine",
            values=(meeting >= 0.7),
            dtype=np.int8,
        )

        ###############################################################
        # Composite Scores
        ###############################################################

        bullish_double_pattern_score = pd.concat(
            [
                pd.Series(bullish_engulfing, index=df.index),
                pd.Series(bullish_harami, index=df.index),
                pd.Series(piercing_score, index=df.index),
                pd.Series(tweezer_bottom, index=df.index)
            ],
            axis=1,
        ).max(axis=1)

        self._add_feature(
            df=df,
            name="BullishDoublePatternScore",
            values=bullish_double_pattern_score,
        )
        
        bearish_double_pattern_score = pd.concat(
            [
                pd.Series(bearish_engulfing, index=df.index),
                pd.Series(bearish_harami, index=df.index),
                pd.Series(dark_score, index=df.index),
                pd.Series(tweezer_top, index=df.index)
            ],
            axis=1,
        ).max(axis=1)

        self._add_feature(
            df=df,
            name="BearishDoublePatternScore",
            values=bearish_double_pattern_score,
        )
        
        return df

    ##############################################################################
    # Three Candle Patterns
    ##############################################################################

    def _triple_candle_patterns(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: CandleCache,
    ) -> pd.DataFrame:

        ###################################################################
        # Previous candles
        ###################################################################

        o1 = external_cache.open.shift(2)
        c1 = external_cache.close.shift(2)

        o2 = external_cache.previous_open
        c2 = external_cache.previous_close

        o3 = external_cache.open
        c3 = external_cache.close

        ###################################################################
        # Candle properties
        ###################################################################

        body1 = pd.Series((c1 - o1).abs(), index=df.index)
        body2 = pd.Series((c2 - o2).abs(), index=df.index)
        body3 = pd.Series((c3 - o3).abs(), index=df.index)

        body_normal3 = internal_cache.body_range_ratio * internal_cache.range_normal
        body_normal2 = body_normal3.shift(1)
        body_normal1 = body_normal3.shift(2)


        bull1 = c1 > o1
        bear1 = c1 < o1

        bull2 = c2 > o2
        bear2 = c2 < o2

        bull3 = c3 > o3
        bear3 = c3 < o3

        ###################################################################
        # Long / Small body scores
        ###################################################################

        long_body_normal1 = pd.Series((body_normal1 / 0.5).clip(0.0, 1.0), index=df.index)
        long_body_normal2 = pd.Series((body_normal2 / 0.5).clip(0.0, 1.0), index=df.index)
        long_body_normal3 = pd.Series((body_normal3 / 0.5).clip(0.0, 1.0), index=df.index)

        small_body_normal2 = pd.Series((1 - (body_normal2 / 0.3).clip(0.0, 1.0)), index=df.index)

        ###################################################################
        # Middle candle location
        ###################################################################

        middle1 = (o1 + c1) / 2

        close_strength_up = utils.direct_score(
            (c3 - middle1).clip(lower=0),
            (body1 + EPS),
        )

        close_strength_down = utils.direct_score(
            (middle1 - c3).clip(lower=0),
            (body1 + EPS),
        )

        ###################################################################
        # Morning Star
        ###################################################################

        morning = (())

        morning = bear1 * bull3

        morning *= pd.concat(
            [
                long_body_normal1,
                small_body_normal2,
                long_body_normal3,
                close_strength_up
            ],
            axis=1
        ).mean(axis=1)

        self._add_feature(
            df=df,
            name="MorningStarScore",
            values=morning,
        )
        self._add_feature(
            df=df,
            name="MorningStar",
            values=(morning >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Evening Star
        ###################################################################

        evening = bull1 * bear3

        evening *= pd.concat(
            [
                long_body_normal1,
                small_body_normal2,
                long_body_normal3,
                close_strength_down
            ],
            axis=1
        ).mean(axis=1)

        self._add_feature(
            df=df,
            name="EveningStarScore",
            values=evening,
        )
        self._add_feature(
            df=df,
            name="EveningStar",
            values=(evening >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Three White Soldiers
        ###################################################################

        higher_close = (c3 > c2) & (c2 > c1)

        white = bull1 & bull2 & bull3 & higher_close

        soldier_score = pd.concat(
            [long_body_normal1, long_body_normal2, long_body_normal3],
            axis=1,
        ).mean(axis=1)

        soldiers = white * soldier_score

        self._add_feature(
            df=df,
            name="ThreeWhiteSoldiersScore",
            values=soldiers,
        )
        self._add_feature(
            df=df,
            name="ThreeWhiteSoldiers",
            values=(soldiers >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Three Black Crows
        ###################################################################

        lower_close = (c3 < c2) & (c2 < c1)

        black = bear1 & bear2 & bear3 & lower_close

        crow_score = pd.concat(
            [long_body_normal1, long_body_normal2, long_body_normal3],
            axis=1,
        ).mean(axis=1)

        crows = black * crow_score

        self._add_feature(
            df=df,
            name="ThreeBlackCrowsScore",
            values=crows,
        )
        self._add_feature(
            df=df,
            name="ThreeBlackCrows",
            values=(crows >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Three Inside Up
        ###################################################################

        bullish_harami_body = (
            (o2 >= c1)
            & (c2 <= o1)
        )
        inside_up = (
            bear1
            & bull2
            & bullish_harami_body
            & bull3
            & (c3 > o1)
        )

        inside_up_score = pd.concat(
            [long_body_normal1, small_body_normal2, close_strength_up],
            axis=1,
        ).mean(axis=1)

        inside_up_score *= inside_up

        self._add_feature(
            df=df,
            name="ThreeInsideUpScore",
            values=inside_up_score,
        )
        self._add_feature(
            df=df,
            name="ThreeInsideUp",
            values=(inside_up_score >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Three Inside Down
        ###################################################################

        bearish_harami_body = (
            (o2 <= c1)
            & (c2 >= o1)
        )
        inside_down = (
            bull1
            & bear2
            & bearish_harami_body
            & bear3
            & (c3 < o1)
        )

        inside_down_score = pd.concat(
            [long_body_normal1, small_body_normal2, close_strength_down],
            axis=1,
        ).mean(axis=1)

        inside_down_score *= inside_down

        self._add_feature(
            df=df,
            name="ThreeInsideDownScore",
            values=inside_down_score,
        )
        self._add_feature(
            df=df,
            name="ThreeInsideDown",
            values=(inside_down_score >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Three Outside Up
        ###################################################################

        outside_up = (
            self._get_feature(df, "BullishEngulfing").shift(1).eq(1.0)
            & bull3
            & (c3 > c2)
        )

        outside_up_score = pd.concat(
            [self._get_feature(df, "BullishEngulfingScore").shift(1), long_body_normal3],
            axis=1,
        ).mean(axis=1)

        outside_up_score *= outside_up

        self._add_feature(
            df=df,
            name="ThreeOutsideUpScore",
            values=outside_up_score,
        )
        self._add_feature(
            df=df,
            name="ThreeOutsideUp",
            values=(outside_up_score >= 0.8),
            dtype=np.int8
        )

        ###################################################################
        # Three Outside Down
        ###################################################################

        outside_down = (
            self._get_feature(df, "BearishEngulfing").shift(1).eq(1.0)
            & bear3
            & (c3 < c2)
        )

        outside_down_score = pd.concat(
            [self._get_feature(df, "BearishEngulfingScore").shift(1), long_body_normal3],
            axis=1,
        ).mean(axis=1)

        outside_down_score *= outside_down

        self._add_feature(
            df=df,
            name="ThreeOutsideDownScore",
            values=outside_down_score,
        )
        self._add_feature(
            df=df,
            name="ThreeOutsideDown",
            values=(outside_down_score >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Advance Block
        ###################################################################

        advance = bull1 & bull2 & bull3

        shrinking = (body1 > body2) & (body2 > body3)

        advance_score = pd.concat(
            [
                long_body_normal1,
                pd.Series(1.0 - (body2 / (body1 + EPS)).clip(0.0, 1.0), index=df.index),
                pd.Series(1.0 - (body3 / (body2 + EPS)).clip(0.0, 1.0), index=df.index),
            ],
            axis=1,
        ).mean(axis=1)

        advance_score *= (advance & shrinking)

        self._add_feature(
            df=df,
            name="AdvanceBlockScore",
            values=advance_score,
        )
        self._add_feature(
            df=df,
            name="AdvanceBlock",
            values=(advance_score >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Deliberation
        ###################################################################

        deliberation = advance & (body3 < body2)

        deliberation_score = pd.concat(
            [
                long_body_normal1,
                long_body_normal2,
                small_body_normal2
            ],
            axis=1,
        ).mean(axis=1)

        deliberation_score *= deliberation

        self._add_feature(
            df=df,
            name="DeliberationScore",
            values=deliberation_score,
        )
        self._add_feature(
            df=df,
            name="Deliberation",
            values=(deliberation_score >= 0.6),
            dtype=np.int8
        )

        ###################################################################
        # Composite Scores
        ###################################################################

        bullish_triple_pattern_score = pd.concat(
            [
                pd.Series(morning, index=df.index),
                pd.Series(soldiers, index=df.index),
                pd.Series(inside_up_score, index=df.index),
                pd.Series(outside_up_score, index=df.index)
            ],
            axis=1,
        ).max(axis=1)

        self._add_feature(
            df=df,
            name="BullishTriplePatternScore",
            values=bullish_triple_pattern_score,
        )
        
        bearish_triple_pattern_score = pd.concat(
            [
                pd.Series(evening, index=df.index),
                pd.Series(crows, index=df.index),
                pd.Series(inside_down_score, index=df.index),
                pd.Series(outside_down_score, index=df.index),
            ],
            axis=1,
        ).max(axis=1)

        self._add_feature(
            df=df,
            name="BearishTriplePatternScore",
            values=bearish_triple_pattern_score,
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
            "BullishMarubozuScore",
        ]

        bearish_single = [
            "HangingManScore",
            "GravestoneDojiScore",
            "ShootingStarScore",
            "BearishMarubozuScore",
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

        bull = self._get_features(df, bullish_cols)

        bear = self._get_features(df, bearish_cols)

        bull_pattern_count = bull.ge(
            self._config.binary_score_threshold
        ).sum(axis=1).astype(np.int16)

        bear_pattern_count = bear.ge(
            self._config.binary_score_threshold
        ).sum(axis=1).astype(np.int16)

        bull_pattern_strength = bull.sum(axis=1, min_count=1).astype(np.float32)

        bear_pattern_strength = bear.sum(axis=1, min_count=1).astype(np.float32)

        ##################################################################
        # Counts
        ##################################################################

        self._add_feature(
            df=df,
            name="BullishPatternCount",
            values=bull_pattern_count,
        )

        self._add_feature(
            df=df,
            name="BearishPatternCount",
            values=bear_pattern_count,
        )

        ##################################################################
        # Mean Confidence
        ##################################################################

        self._add_feature(
            df=df,
            name="BullishPatternMean",
            values=bull.mean(axis=1).astype(np.float32),
        )

        self._add_feature(
            df=df,
            name="BearishPatternMean",
            values=bear.mean(axis=1).astype(np.float32),
        )

        ##################################################################
        # Maximum Confidence
        ##################################################################

        bullish_pattern_max = bull.max(axis=1).astype(np.float32)

        self._add_feature(
            df=df,
            name="BullishPatternMax",
            values=bullish_pattern_max,
        )
        
        bearish_pattern_max = bear.max(axis=1).astype(np.float32)

        self._add_feature(
            df=df,
            name="BearishPatternMax",
            values=bearish_pattern_max,
        )

        ##################################################################
        # Net Sentiment
        ##################################################################

        candlestick_sentiment = bull_pattern_strength - bear_pattern_strength

        self._add_feature(
            df=df,
            name="CandlestickSentiment",
            values=candlestick_sentiment,
        )

        ##################################################################
        # Bounded bullish share
        ##################################################################

        total_pattern_strength = bull_pattern_strength + bear_pattern_strength
        bull_bear_ratio = bull_pattern_strength / total_pattern_strength.replace(
            0.0,
            np.nan,
        )
        bull_bear_ratio = bull_bear_ratio.where(
            total_pattern_strength != 0.0,
            0.5,
        )

        self._add_feature(
            df=df,
            name="BullBearRatio",
            values=bull_bear_ratio,
        )

        ##################################################################
        # Agreement
        ##################################################################

        total_patterns = bull_pattern_count + bear_pattern_count

        agreement = np.maximum(
            bull_pattern_count,
            bear_pattern_count,
        )

        pattern_agreement = agreement / (total_patterns + EPS)

        self._add_feature(
            df=df,
            name="PatternAgreement",
            values=pattern_agreement,
        )

        ##################################################################
        # Conflict
        ##################################################################

        conflict = np.minimum(
            bull_pattern_count,
            bear_pattern_count,
        )

        self._add_feature(
            df=df,
            name="PatternConflict",
            values=conflict / (total_patterns + EPS),
        )

        ##################################################################
        # Pattern Dominance
        ##################################################################

        self._add_feature(
            df=df,
            name="BullishDominant",
            values=(bull_pattern_strength > bear_pattern_strength).astype(
                    np.int8
                ),
        )

        self._add_feature(
            df=df,
            name="BearishDominant",
            values=(bear_pattern_strength > bull_pattern_strength).astype(
                    np.int8
                ),
        )

        ##################################################################
        # Strongest Pattern Family
        ##################################################################

        single_bull = self._get_feature(df, "BullishSinglePatternScore")

        double_bull = self._get_feature(df, "BullishDoublePatternScore")

        triple_bull = self._get_feature(df, "BullishTriplePatternScore")

        single_bear = self._get_feature(df, "BearishSinglePatternScore")

        double_bear = self._get_feature(df, "BearishDoublePatternScore")

        triple_bear = self._get_feature(df, "BearishTriplePatternScore")

        self._add_feature(
            df=df,
            name="BestBullishFamily",
            values=self._best_pattern_family(
                single_bull,
                double_bull,
                triple_bull,
            ),
        )

        self._add_feature(
            df=df,
            name="BestBearishFamily",
            values=self._best_pattern_family(
                single_bear,
                double_bear,
                triple_bear,
            ),
        )

        ##################################################################
        # Persistence
        ##################################################################

        for window in self._config.persistence_windows:
            bull_signal = (
                bull_pattern_strength
                > self._config.persistence_strength_threshold
            ).astype(np.int8)

            bear_signal = (
                bear_pattern_strength
                > self._config.persistence_strength_threshold
            ).astype(np.int8)

            self._add_feature(
                df=df,
                name="BullishPersistence",
                values=bull_signal.rolling(window).mean(),
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name="BearishPersistence",
                values=bear_signal.rolling(window).mean(),
                postfix=str(window),
            )

        ##################################################################
        # Exponentially Weighted Confidence
        ##################################################################

        self._add_feature(
            df=df,
            name="BullishPatternEWM",
            values=self._ewm(
                bull_pattern_strength,
                span=self._config.pattern_ewm_span,
            ),
            postfix=str(self._config.pattern_ewm_span),
        )

        self._add_feature(
            df=df,
            name="BearishPatternEWM",
            values=self._ewm(
                bear_pattern_strength,
                span=self._config.pattern_ewm_span,
            ),
            postfix=str(self._config.pattern_ewm_span),
        )

        ##################################################################
        # Momentum
        ##################################################################

        self._add_feature(
            df=df,
            name="PatternMomentum",
            values=candlestick_sentiment.diff(),
        )

        ##################################################################
        # Volatility
        ##################################################################

        pattern_volatility = (candlestick_sentiment
                              .rolling(self._config.pattern_volatility_window)
                              .std()
                              )

        self._add_feature(
            df=df,
            name="PatternVolatility",
            values=pattern_volatility,
            postfix=str(self._config.pattern_volatility_window),
        )

        ##################################################################
        # Stability
        ##################################################################

        pattern_stability = 1.0 / (
                1.0
                + pattern_volatility
            )

        self._add_feature(
            df=df,
            name="PatternStability",
            values=pattern_stability,
            postfix=str(self._config.pattern_volatility_window),
        )

        ##################################################################
        # Final Confidence
        ##################################################################

        confidence = (
            pattern_agreement * (bullish_pattern_max + bearish_pattern_max) / 2.0
        )

        self._add_feature(
            df=df,
            name="PatternConfidence",
            values=confidence.astype(np.float32),
        )

        ##################################################################
        # Final ML Feature
        ##################################################################

        self._add_feature(
            df=df,
            name="CandlestickMLScore",
            values=candlestick_sentiment * pattern_agreement * confidence,
        )

        return df
