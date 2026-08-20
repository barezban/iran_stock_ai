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
    resolve_feature_config,
    validate_common_config,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class ConsecutiveConfig:
    """
    Configuration for ConsecutiveFeatures.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False


    def __post_init__(self) -> None:
        validate_common_config(self)

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class ConsecutiveCache:
    """
    Frequently reused series in ConsecutiveFeatures.
    """

###############################################################################
# Feature Generator
###############################################################################

class ConsecutiveFeatures(BaseFeatureGenerator):
    """
    Production-quality consecutive feature generator.

    The generated features describe:

    - consecutive higher/lower closes
    - consecutive higher/lower highs
    - consecutive higher/lower lows
    - consecutive higher/lower opens
    - bullish and bearish candle streaks
    - directional persistence
    - recent bullish/bearish proportions
    - consecutive return direction
    - sequences of range expansion/contraction
    - sequences of higher highs + higher lows
    - sequences of lower highs + lower lows

    All features use only current and historical information.
    No future information is used.

    """

    def __init__(
            self,
            config: ConsecutiveConfig | None = None,
    ) -> None:

        self._config = resolve_feature_config(config, ConsecutiveConfig)

        metadata = FeatureMetadata(
            name="ConsecutiveFeatures",
            category="consecutive",
            description="Consecutive feature generator.",
            feature_prefix="CONS",
            tags=[
                "consecutive",
            ],
        )
        
        super().__init__(
            metadata=metadata,
            configuration=self._config
        )

    ####################################################################
    # public API
    ####################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        if not self._config.enabled:
            return df

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)
        
        external_cache = get_shared_feature_cache(data, context)

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._consecutive_features(data, external_cache)

        return self.finalize_frame(data, source_columns)

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
            df: pd.DataFrame,
    ) -> ConsecutiveCache:

        return ConsecutiveCache()

    ####################################################################
    # Utility Functions
    ####################################################################

    ####################################################################
    # Consecutive Features: 22
    ####################################################################

    def _consecutive_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache
    ) -> pd.DataFrame:

        o = cache.open
        h = cache.high
        l = cache.low  # noqa: E741
        c = cache.close

        prev_o = cache.previous_open
        prev_h = cache.previous_high
        prev_l = cache.previous_low
        prev_c = cache.previous_close

        # ==========================================================
        # 1. Higher / lower close sequences
        # ==========================================================

        higher_close = c > prev_c
        lower_close = c < prev_c
        equal_close = c == prev_c

        self._add_feature(
            df,
            "HigherClose",
            higher_close.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerClose",
            lower_close.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "EqualClose",
            equal_close.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherCloseStreak",
            utils.consecutive_true_count(higher_close),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerCloseStreak",
            utils.consecutive_true_count(lower_close),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 2. Higher / lower high sequences
        # ==========================================================

        higher_high = h > prev_h
        lower_high = h < prev_h

        self._add_feature(
            df,
            "HigherHigh",
            higher_high.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerHigh",
            lower_high.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherHighStreak",
            utils.consecutive_true_count(higher_high),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerHighStreak",
            utils.consecutive_true_count(lower_high),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 3. Higher / lower low sequences
        # ==========================================================

        higher_low = l > prev_l
        lower_low = l < prev_l

        self._add_feature(
            df,
            "HigherLow",
            higher_low.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerLow",
            lower_low.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherLowStreak",
            utils.consecutive_true_count(higher_low),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerLowStreak",
            utils.consecutive_true_count(lower_low),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 4. Higher / lower open sequences
        # ==========================================================

        higher_open = o > prev_o
        lower_open = o < prev_o

        self._add_feature(
            df,
            "HigherOpenStreak",
            utils.consecutive_true_count(higher_open),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerOpenStreak",
            utils.consecutive_true_count(lower_open),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 5. Bullish / bearish candle streak
        # ==========================================================

        bullish = c > o
        bearish = c < o

        bullish_streak = utils.consecutive_true_count(bullish)
        bearish_streak = utils.consecutive_true_count(bearish)

        self._add_feature(
            df,
            "BullishStreak",
            bullish_streak,
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BearishStreak",
            bearish_streak,
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 6. Net directional streak
        #
        # Positive = bullish streak
        # Negative = bearish streak
        # ==========================================================

        signed_streak = bullish_streak - bearish_streak

        self._add_feature(
            df,
            "SignedCandleStreak",
            signed_streak,
            dtype="int16",
        )

        # ==========================================================
        # 7. Market structure sequence
        #
        # Higher high + higher low:
        # classical short-term rising structure
        #
        # Lower high + lower low:
        # classical falling structure
        # ==========================================================

        rising_structure = higher_high & higher_low

        falling_structure = lower_high & lower_low

        self._add_feature(
            df,
            "RisingStructure",
            rising_structure.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "FallingStructure",
            falling_structure.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "RisingStructureStreak",
            utils.consecutive_true_count(rising_structure),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "FallingStructureStreak",
            utils.consecutive_true_count(falling_structure),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 8. Close + high directional agreement
        # ==========================================================

        bullish_confirmation = higher_close & higher_high

        bearish_confirmation = lower_close & lower_low

        self._add_feature(
            df,
            "BullishPriceConfirmation",
            bullish_confirmation.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishPriceConfirmation",
            bearish_confirmation.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 9. Close return
        # ==========================================================

        close_return = cache.returns - 1.0

        positive_return = close_return > 0
        negative_return = close_return < 0

        self._add_feature(
            df,
            "PositiveReturnStreak",
            utils.consecutive_true_count(positive_return),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "NegativeReturnStreak",
            utils.consecutive_true_count(negative_return),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 10. Recent directional proportions
        #
        # These often contain more information than the raw streak.
        # ==========================================================

        bullish_float = bullish.astype("float64")
        bearish_float = bearish.astype("float64")

        higher_close_float = higher_close.astype("float64")
        lower_close_float = lower_close.astype("float64")

        for window in (3, 5, 10):
            self._add_feature(
                df,
                f"BullishFraction{window}",
                bullish_float.rolling(
                    window=window,
                    min_periods=1,
                ).mean(),
                normalized=True,
            )

            self._add_feature(
                df,
                f"BearishFraction{window}",
                bearish_float.rolling(
                    window=window,
                    min_periods=1,
                ).mean(),
                normalized=True,
            )

            self._add_feature(
                df,
                f"HigherCloseFraction{window}",
                higher_close_float.rolling(
                    window=window,
                    min_periods=1,
                ).mean(),
                normalized=True,
            )

            self._add_feature(
                df,
                f"LowerCloseFraction{window}",
                lower_close_float.rolling(
                    window=window,
                    min_periods=1,
                ).mean(),
                normalized=True,
            )

        # ==========================================================
        # 11. Directional balance
        #
        # Range:
        # -1 = fully bearish
        # +1 = fully bullish
        # ==========================================================

        for window in (3, 5, 10):
            bullish_count = bullish_float.rolling(
                window=window,
                min_periods=1,
            ).sum()

            bearish_count = bearish_float.rolling(
                window=window,
                min_periods=1,
            ).sum()

            available = bullish_float.rolling(
                window=window,
                min_periods=1,
            ).count()

            balance = (bullish_count - bearish_count) / available.replace(0, np.nan)

            self._add_feature(
                df,
                f"DirectionalBalance{window}",
                balance,
                valid_range=(-1.0, 1.0),
            )

        # ==========================================================
        # 12. Return sign persistence
        #
        # Measures how often consecutive returns keep the same sign.
        # ==========================================================

        return_sign = pd.Series(np.sign(close_return))

        same_return_direction = (return_sign != 0) & (
            return_sign == return_sign.shift(1)
        )

        self._add_feature(
            df,
            "ReturnDirectionPersistence",
            same_return_direction.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        for window in (5, 10):
            persistence = (
                same_return_direction.astype(float)
                .rolling(
                    window=window,
                    min_periods=2,
                )
                .mean()
            )

            self._add_feature(
                df,
                f"ReturnDirectionPersistence{window}",
                persistence,
                normalized=True,
            )

        # ==========================================================
        # 13. Candle body direction persistence
        # ==========================================================

        candle_direction = pd.Series(
            np.sign(c - o),
            index=df.index,
            dtype="float64",
        )

        same_candle_direction = (candle_direction != 0) & (
            candle_direction == candle_direction.shift(1)
        )

        self._add_feature(
            df,
            "SameCandleDirection",
            same_candle_direction.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 14. Range expansion / contraction streak
        #
        # Detailed expansion features come in Iteration 7,
        # but simple sequence information belongs here.
        # ==========================================================

        candle_range = h - l
        prev_range = candle_range.shift(1)

        expanding_range = candle_range > prev_range

        contracting_range = candle_range < prev_range

        self._add_feature(
            df,
            "RangeExpansionStreak",
            utils.consecutive_true_count(expanding_range),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "RangeContractionStreak",
            utils.consecutive_true_count(contracting_range),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 15. Body expansion / contraction streak
        # ==========================================================

        abs_body = (c - o).abs()
        prev_abs_body = abs_body.shift(1)

        expanding_body = abs_body > prev_abs_body

        contracting_body = abs_body < prev_abs_body

        self._add_feature(
            df,
            "BodyExpansionStreak",
            utils.consecutive_true_count(expanding_body),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BodyContractionStreak",
            utils.consecutive_true_count(contracting_body),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 16. Consecutive closes above previous midpoint
        # ==========================================================

        prev_midpoint = (prev_h + prev_l) / 2.0

        close_above_prev_mid = c > prev_midpoint

        close_below_prev_mid = c < prev_midpoint

        self._add_feature(
            df,
            "CloseAbovePrevMidStreak",
            utils.consecutive_true_count(close_above_prev_mid),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "CloseBelowPrevMidStreak",
            utils.consecutive_true_count(close_below_prev_mid),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 17. Higher close + bullish candle sequence
        # ==========================================================

        strong_up_sequence = higher_close & bullish

        strong_down_sequence = lower_close & bearish

        self._add_feature(
            df,
            "StrongUpSequenceStreak",
            utils.consecutive_true_count(strong_up_sequence),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "StrongDownSequenceStreak",
            utils.consecutive_true_count(strong_down_sequence),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 18. Monotonic close sequence over fixed windows
        #
        # 1 means every close within the trailing window increased
        # or decreased sequentially.
        # ==========================================================

        for window in (3, 5):
            required_moves = window - 1

            higher_count = (
                higher_close.astype(int)
                .rolling(
                    required_moves,
                    min_periods=required_moves,
                )
                .sum()
            )

            lower_count = (
                lower_close.astype(int)
                .rolling(
                    required_moves,
                    min_periods=required_moves,
                )
                .sum()
            )

            monotonic_up = higher_count == required_moves

            monotonic_down = lower_count == required_moves

            self._add_feature(
                df,
                f"MonotonicUp{window}",
                monotonic_up.astype(np.int8),
                dtype="int8",
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                f"MonotonicDown{window}",
                monotonic_down.astype(np.int8),
                dtype="int8",
                valid_range=(0, 1),
            )

        return df


