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
from typing import Any, Optional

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
    SUPPORTED_FLOAT_DTYPES,
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_positive_float,
    validate_positive_integer,
    validate_windows,
)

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

    small_body_ratio_threshold: float = 0.30
    long_body_ratio_threshold: float = 0.75
    pattern_body_ratio_threshold: float = 0.70
    strong_body_ratio_threshold: float = 0.60
    harami_body_ratio_threshold: float = 0.40
    long_shadow_ratio_threshold: float = 0.60
    small_shadow_ratio_threshold: float = 0.15
    harami_body_strength_threshold: float = 0.70
    binary_score_threshold: float = 0.70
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


##############################################################################
# Candlestick Feature Generator
##############################################################################

class CandlestickFeatures(BaseFeatureGenerator):
    """Generate causal candlestick patterns and aggregate intelligence."""

    ##########################################################################

    def __init__(self, config: CandlestickConfig | None = None) -> None:
        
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

    def _add_feature(
        self,
        df: pd.DataFrame,
        name: str,
        values: Any,
        **kwargs: Any,
    ) -> None:
        """Add one feature with the candlestick family's range contract."""
        if "normalized" not in kwargs and "valid_range" not in kwargs:
            normalized, valid_range = self._feature_contract(name)
            if normalized:
                kwargs["normalized"] = True
            if valid_range is not None:
                kwargs["valid_range"] = valid_range
        super()._add_feature(df, name, values, **kwargs)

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

        internal_cache = self._build_cache(data)

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._single_candle_patterns(data, external_cache, internal_cache)
        
        data = self._double_candle_patterns(data, external_cache, internal_cache)

        data = self._triple_candle_patterns(data, external_cache, internal_cache)

        data = self._pattern_intelligence(data)

        return self.finalize_frame(data, source_columns)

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
            body=body,
            abs_body=abs_body,
            range=candle_range,
            upper_shadow=pd.Series(upper_shadow),
            lower_shadow=pd.Series(lower_shadow),
            body_ratio=body_ratio,
            upper_ratio=pd.Series(upper_ratio),
            lower_ratio=pd.Series(lower_ratio),
            body_center=body_center,
            bullish=bullish,
            bearish=bearish,
            doji_ratio=doji_ratio,
        )

    ##########################################################################
    # Utility Functions
    ##########################################################################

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

    def _binary(self, score: pd.Series) -> pd.Series:
        """Return a binary score without converting unavailable input to zero."""
        state = score >= self._config.binary_score_threshold
        if score.notna().all():
            return state.astype(np.int8)
        return state.astype(np.float64).where(score.notna())

    ##########################################################################

    @staticmethod
    def _weighted_mean(*scores: pd.Series) -> pd.Series:
        """Average component scores only when every component is available."""
        frame = pd.concat(scores, axis=1)
        return frame.mean(axis=1).where(frame.notna().all(axis=1))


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

        return pd.Series(ratio.clip(0.0, 2.0) / 2.0)

    ##############################################################################
    # Three-Candle Weighted Score
    ##############################################################################

    @staticmethod
    def _triple_score(*scores: pd.Series) -> pd.Series:
        """
        Combine multiple normalized scores into a single confidence score.
        """

        frame = pd.concat(scores, axis=1)
        return frame.mean(axis=1).where(frame.notna().all(axis=1))

    @staticmethod
    def _row_max(*scores: pd.Series) -> pd.Series:
        """Return the available row maximum while preserving all-missing rows."""
        frame = pd.concat(scores, axis=1)
        return frame.max(axis=1).where(frame.notna().any(axis=1))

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
        ###############################################################
        # Frequently reused scores
        ###############################################################

        small_body = self._inverse_score(
            internal_cache.body_ratio,
            self._config.small_body_ratio_threshold,
        )

        long_body = self._direct_score(
            internal_cache.body_ratio,
            self._config.long_body_ratio_threshold,
        )

        upper_long = self._direct_score(
            internal_cache.upper_ratio,
            self._config.long_shadow_ratio_threshold,
        )

        lower_long = self._direct_score(
            internal_cache.lower_ratio,
            self._config.long_shadow_ratio_threshold,
        )

        upper_small = self._inverse_score(
            internal_cache.upper_ratio,
            self._config.small_shadow_ratio_threshold,
        )

        lower_small = self._inverse_score(
            internal_cache.lower_ratio,
            self._config.small_shadow_ratio_threshold,
        )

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
        # Doji
        ####################################################################

        doji = small_body

        self._add_feature(
            df=df,
            name="DojiScore",
            values=doji,
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="DragonflyDojiScore",
            values=dragonfly.astype(np.float32),
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="GravestoneDojiScore",
            values=gravestone.astype(np.float32),
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="LongLeggedDojiScore",
            values=long_legged.astype(np.float32),
        )
        self._add_feature(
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

        hammer *= internal_cache.bullish.astype(np.float32)

        self._add_feature(
            df=df,
            name="HammerScore",
            values=hammer.astype(np.float32),
        )
        self._add_feature(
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

        hanging *= internal_cache.bearish.astype(np.float32)

        self._add_feature(
            df=df,
            name="HangingManScore",
            values=hanging.astype(np.float32),
        )
        self._add_feature(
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

        inverted *= internal_cache.bullish.astype(np.float32)

        self._add_feature(
            df=df,
            name="InvertedHammerScore",
            values=inverted.astype(np.float32),
        )
        self._add_feature(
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

        shooting *= internal_cache.bearish.astype(np.float32)

        self._add_feature(
            df=df,
            name="ShootingStarScore",
            values=shooting.astype(np.float32),
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="MarubozuScore",
            values=marubozu.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="Marubozu",
            values=self._binary(marubozu),
        )

        bullish_marubozu = (
            marubozu * internal_cache.bullish.astype(np.float32)
        )
        bearish_marubozu = (
            marubozu * internal_cache.bearish.astype(np.float32)
        )

        self._add_feature(
            df=df,
            name="BullishMarubozuScore",
            values=bullish_marubozu,
        )
        self._add_feature(
            df=df,
            name="BullishMarubozu",
            values=self._binary(bullish_marubozu),
        )
        self._add_feature(
            df=df,
            name="BearishMarubozuScore",
            values=bearish_marubozu,
        )
        self._add_feature(
            df=df,
            name="BearishMarubozu",
            values=self._binary(bearish_marubozu),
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

        self._add_feature(
            df=df,
            name="SpinningTopScore",
            values=spinning.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="SpinningTop",
            values=self._binary(spinning),
        )

        ####################################################################
        # Confidence
        ####################################################################

        self._add_feature(
            df=df,
            name="BullishSinglePatternScore",
            values=self._row_max(
                self._get_feature(df, "HammerScore"),
                self._get_feature(df, "DragonflyDojiScore"),
                self._get_feature(df, "InvertedHammerScore"),
                self._get_feature(df, "BullishMarubozuScore"),
            ),
        )

        self._add_feature(
            df=df,
            name="BearishSinglePatternScore",
            values=self._row_max(
                self._get_feature(df, "HangingManScore"),
                self._get_feature(df, "GravestoneDojiScore"),
                self._get_feature(df, "ShootingStarScore"),
                self._get_feature(df, "BearishMarubozuScore"),
            ),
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
    
        prev_body = (c1- o1).abs()

        body_strength = self._pair_strength(
            internal_cache.abs_body,
            prev_body,
        )

        prev_bull = c1 > o1
        prev_bear = c1 < o1

        bull = internal_cache.bullish
        bear = internal_cache.bearish

        ###############################################################
        # Bullish Engulfing
        ###############################################################

        engulf_body = ((o2 <= c1) &
                       (c2 >= o1))

        engulf_score = self._weighted_mean(
            body_strength,
            self._direct_score(
                internal_cache.body_ratio,
                self._config.pattern_body_ratio_threshold,
            ),
        )

        bullish_engulfing = (
            engulf_score
            * prev_bear.astype(np.float32)
            * bull.astype(np.float32)
            * engulf_body.astype(np.float32)
        )

        self._add_feature(
            df=df,
            name="BullishEngulfingScore",
            values=bullish_engulfing.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="BullishEngulfing",
            values=self._binary(bullish_engulfing),
        )

        ###############################################################
        # Bearish Engulfing
        ###############################################################

        engulf_body = ((o2 >= c1) &
                       (c2 <= o1))

        bearish_engulfing = (
            engulf_score
            * prev_bull.astype(np.float32)
            * bear.astype(np.float32)
            * engulf_body.astype(np.float32)
        )

        self._add_feature(
            df=df,
            name="BearishEngulfingScore",
            values=bearish_engulfing.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="BearishEngulfing",
            values=self._binary(bearish_engulfing),
        )

        ###############################################################
        # Bullish Harami
        ###############################################################

        bullish_inside = (
            (o2 >= c1)
            & (c2 <= o1)
        )

        harami_score = self._weighted_mean(
            self._inverse_score(
                body_strength,
                self._config.harami_body_strength_threshold,
            ),
            self._inverse_score(
                internal_cache.body_ratio,
                self._config.harami_body_ratio_threshold,
            ),
        )

        bullish_harami = (
            harami_score
            * prev_bear.astype(np.float32)
            * bull.astype(np.float32)
            * bullish_inside.astype(np.float32)
        )

        self._add_feature(
            df=df,
            name="BullishHaramiScore",
            values=bullish_harami.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="BullishHarami",
            values=self._binary(bullish_harami),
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
            * prev_bull.astype(np.float32)
            * bear.astype(np.float32)
            * bearish_inside.astype(np.float32)
        )

        self._add_feature(
            df=df,
            name="BearishHaramiScore",
            values=bearish_harami.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="BearishHarami",
            values=self._binary(bearish_harami),
        )

        ###############################################################
        # Piercing Line
        ###############################################################

        midpoint = (o1 + c1) / 2

        piercing = (
            prev_bear
            & bull
            & (o2 < c1)
            & (c2> midpoint)
            & (c2< o1)
        )

        piercing_score = self._weighted_mean(
            body_strength,
            self._direct_score(
                internal_cache.body_ratio,
                self._config.strong_body_ratio_threshold,
            ),
        )

        piercing_score *= piercing.astype(np.float32)

        self._add_feature(
            df=df,
            name="PiercingScore",
            values=piercing_score.astype(np.float32),
        )
        self._add_feature(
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
            & (o2 > c1)
            & (c2< midpoint)
            & (c2> o1)
        )

        dark_score = self._weighted_mean(
            body_strength,
            self._direct_score(
                internal_cache.body_ratio,
                self._config.strong_body_ratio_threshold,
            ),
        )

        dark_score *= dark_cloud.astype(np.float32)

        self._add_feature(
            df=df,
            name="DarkCloudScore",
            values=dark_score.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="DarkCloud",
            values=self._binary(dark_score),
        )

        ###############################################################
        # Tweezer Top
        ###############################################################

        high_similarity = (1.0 - ((h2 - h1).abs() /
                                  (internal_cache.range + EPS))).clip(0.0, 1.0)

        tweezer_top = (
            high_similarity * prev_bull.astype(np.float32) * bear.astype(np.float32)
        )

        self._add_feature(
            df=df,
            name="TweezerTopScore",
            values=tweezer_top.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="TweezerTop",
            values=self._binary(tweezer_top),
        )

        ###############################################################
        # Tweezer Bottom
        ###############################################################

        low_similarity = (1.0 - ((l2 - l1).abs() /
                                 (internal_cache.range + EPS))).clip(0.0, 1.0)

        tweezer_bottom = (
            low_similarity * prev_bear.astype(np.float32) * bull.astype(np.float32)
        )

        self._add_feature(
            df=df,
            name="TweezerBottomScore",
            values=tweezer_bottom.astype(np.float32),
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="MatchingLowScore",
            values=matching_low.astype(np.float32),
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="MatchingHighScore",
            values=matching_high.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="MatchingHigh",
            values=self._binary(matching_high),
        )

        ###############################################################
        # Meeting Line
        ###############################################################

        close_similarity = (
            1.0 - ((c2- c1).abs() /
                   (internal_cache.range + EPS))).clip(0.0, 1.0)

        meeting = close_similarity * (prev_bull != bull).astype(np.float32)

        self._add_feature(
            df=df,
            name="MeetingLineScore",
            values=meeting.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="MeetingLine",
            values=self._binary(meeting),
        )

        ###############################################################
        # Composite Scores
        ###############################################################

        self._add_feature(
            df=df,
            name="BullishDoublePatternScore",
            values=self._row_max(
                pd.Series(bullish_engulfing, index=df.index),
                pd.Series(bullish_harami, index=df.index),
                pd.Series(piercing_score, index=df.index),
                pd.Series(tweezer_bottom, index=df.index),
            ),
        )

        self._add_feature(
            df=df,
            name="BearishDoublePatternScore",
            values=self._row_max(
                pd.Series(bearish_engulfing, index=df.index),
                pd.Series(bearish_harami, index=df.index),
                pd.Series(dark_score, index=df.index),
                pd.Series(tweezer_top, index=df.index),
            ),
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
        h1 = external_cache.high.shift(2)
        l1 = external_cache.low.shift(2)
        c1 = external_cache.close.shift(2)

        o2 = external_cache.previous_open
        h2 = external_cache.previous_high
        l2 = external_cache.previous_low
        c2 = external_cache.previous_close

        o3 = external_cache.open
        h3 = external_cache.high
        l3 = external_cache.low
        c3 = external_cache.close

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

        long1 = self._direct_score(
            body_ratio1,
            self._config.pattern_body_ratio_threshold,
        )
        long3 = self._direct_score(
            body_ratio3,
            self._config.pattern_body_ratio_threshold,
        )

        small2 = self._inverse_score(
            body_ratio2,
            self._config.small_body_ratio_threshold,
        )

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

        self._add_feature(
            df=df,
            name="MorningStarScore",
            values=morning.astype(np.float32),
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="EveningStarScore",
            values=evening.astype(np.float32),
        )
        self._add_feature(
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
            self._direct_score(
                body_ratio2,
                self._config.strong_body_ratio_threshold,
            ),
            long3,
        )

        soldiers = white.astype(np.float32) * soldier_score

        self._add_feature(
            df=df,
            name="ThreeWhiteSoldiersScore",
            values=soldiers.astype(np.float32),
        )
        self._add_feature(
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
            self._direct_score(
                body_ratio2,
                self._config.strong_body_ratio_threshold,
            ),
            long3,
        )

        crows = black.astype(np.float32) * crow_score

        self._add_feature(
            df=df,
            name="ThreeBlackCrowsScore",
            values=crows.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="ThreeBlackCrows",
            values=self._binary(crows),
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

        inside_up_score = self._triple_score(
            long1,
            small2,
            close_strength_up,
        )

        inside_up_score *= inside_up.astype(np.float32)

        self._add_feature(
            df=df,
            name="ThreeInsideUpScore",
            values=inside_up_score.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="ThreeInsideUp",
            values=self._binary(inside_up_score),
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

        inside_down_score = self._triple_score(
            long1,
            small2,
            close_strength_down,
        )

        inside_down_score *= inside_down.astype(np.float32)

        self._add_feature(
            df=df,
            name="ThreeInsideDownScore",
            values=inside_down_score.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="ThreeInsideDown",
            values=self._binary(inside_down_score),
        )

        ###################################################################
        # Three Outside Up
        ###################################################################

        outside_up = (
            self._get_feature(df, "BullishEngulfing").shift(1).eq(1.0)
            & bull3
            & (c3 > c2)
        )

        outside_up_score = self._triple_score(
            self._get_feature(df, "BullishEngulfingScore").shift(1),
            long3,
        )

        outside_up_score *= outside_up.astype(np.float32)

        self._add_feature(
            df=df,
            name="ThreeOutsideUpScore",
            values=outside_up_score.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="ThreeOutsideUp",
            values=self._binary(outside_up_score),
        )

        ###################################################################
        # Three Outside Down
        ###################################################################

        outside_down = (
            self._get_feature(df, "BearishEngulfing").shift(1).eq(1.0)
            & bear3
            & (c3 < c2)
        )

        outside_down_score = self._triple_score(
            self._get_feature(df, "BearishEngulfingScore").shift(1),
            long3,
        )

        outside_down_score *= outside_down.astype(np.float32)

        self._add_feature(
            df=df,
            name="ThreeOutsideDownScore",
            values=outside_down_score.astype(np.float32),
        )
        self._add_feature(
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

        self._add_feature(
            df=df,
            name="AdvanceBlockScore",
            values=advance_score.astype(np.float32),
        )
        self._add_feature(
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
            self._direct_score(
                body_ratio2,
                self._config.strong_body_ratio_threshold,
            ),
            small2,
        )

        deliberation_score *= deliberation.astype(np.float32)

        self._add_feature(
            df=df,
            name="DeliberationScore",
            values=deliberation_score.astype(np.float32),
        )
        self._add_feature(
            df=df,
            name="Deliberation",
            values=self._binary(deliberation_score),
        )

        ###################################################################
        # Composite Scores
        ###################################################################

        self._add_feature(
            df=df,
            name="BullishTriplePatternScore",
            values=self._row_max(
                pd.Series(morning, index=df.index),
                pd.Series(soldiers, index=df.index),
                pd.Series(inside_up_score, index=df.index),
                pd.Series(outside_up_score, index=df.index),
            ),
        )

        self._add_feature(
            df=df,
            name="BearishTriplePatternScore",
            values=self._row_max(
                pd.Series(evening, index=df.index),
                pd.Series(crows, index=df.index),
                pd.Series(inside_down_score, index=df.index),
                pd.Series(outside_down_score, index=df.index),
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

        self._add_feature(
            df=df,
            name="BullishPatternMax",
            values=bull.max(axis=1).astype(np.float32),
        )

        self._add_feature(
            df=df,
            name="BearishPatternMax",
            values=bear.max(axis=1).astype(np.float32),
        )

        ##################################################################
        # Sum Confidence
        ##################################################################

        self._add_feature(
            df=df,
            name="BullishPatternStrength",
            values=bull_pattern_strength,
        )

        self._add_feature(
            df=df,
            name="BearishPatternStrength",
            values=bear_pattern_strength,
        )

        ##################################################################
        # Net Sentiment
        ##################################################################

        self._add_feature(
            df=df,
            name="CandlestickSentiment",
            values=bull_pattern_strength - bear_pattern_strength,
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

        self._add_feature(
            df=df,
            name="PatternAgreement",
            values=agreement / (total_patterns + EPS),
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
            values=self._get_feature(df, "CandlestickSentiment").diff(),
        )

        ##################################################################
        # Volatility
        ##################################################################

        self._add_feature(
            df=df,
            name="PatternVolatility",
            values=self._get_feature(df, "CandlestickSentiment")
            .rolling(self._config.pattern_volatility_window)
            .std(),
            postfix=str(self._config.pattern_volatility_window),
        )

        ##################################################################
        # Stability
        ##################################################################

        self._add_feature(
            df=df,
            name="PatternStability",
            values=1.0
            / (
                1.0
                + self._get_feature(
                    df,
                    "PatternVolatility",
                    postfix=str(self._config.pattern_volatility_window),
                )
            ),
            postfix=str(self._config.pattern_volatility_window),
        )

        ##################################################################
        # Final Confidence
        ##################################################################

        confidence = (
            self._get_feature(df, "PatternAgreement")
            * (self._get_feature(df, "BullishPatternMax") + self._get_feature(df, "BearishPatternMax"))
            / 2.0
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
            values=self._get_feature(df, "CandlestickSentiment")
                * self._get_feature(df, "PatternAgreement")
                * self._get_feature(df, "PatternConfidence"),
        )

        return df
