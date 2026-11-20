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
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Constants
###############################################################################

EPS = 1.0e-10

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
    int_dtype: str = "int16"
    strict_range_validation: bool = False
    feature_prefix: str = "CONS"
    fluctuation_range: float = 0.1

    directional_windows: tuple[int, ...] = (3, 5, 10)
    persistence_windows: tuple[int, ...] = (3, 5)
    monotonic_windows: tuple[int, ...] = (3, 5)

    neutral_body_ratio: float = 0.001

    def __post_init__(self) -> None:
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

        try:
            int_dtype = np.dtype(self.int_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError(
                "int_dtype must identify a NumPy signed integer dtype."
            ) from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        if int_dtype.itemsize < np.dtype("int16").itemsize:
            raise ValueError(
                "int_dtype must be at least int16 to avoid streak-counter overflow."
            )
        object.__setattr__(self, "int_dtype", int_dtype.name)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )
        for name in (
            "directional_windows",
            "persistence_windows",
            "monotonic_windows",
        ):
            windows = validate_windows(name, getattr(self, name))
            if name != "directional_windows" and windows[0] < 2:
                raise ValueError(f"{name} values must be at least 2.")
            object.__setattr__(self, name, windows)

###############################################################################
# Internal Cache
###############################################################################

@dataclass(slots=True)
class CandleConsecutiveCache:
    """
    Internal reusable candle-state cache.
    """

    ###########################################################################
    # Candle geometry
    ###########################################################################

    body_ratio: pd.Series

    ###########################################################################
    # Candle direction
    ###########################################################################

    bullish: pd.Series

    bearish: pd.Series

    neutral: pd.Series

    higher_high: pd.Series
    lower_high: pd.Series
    higher_low: pd.Series
    lower_low: pd.Series
    higher_candle: pd.Series
    lower_candle: pd.Series

    higher_close: pd.Series
    lower_close: pd.Series

    higher_open: pd.Series
    lower_open: pd.Series

    expanding_range: pd.Series
    contracting_range: pd.Series

    expanding_body: pd.Series
    contracting_body: pd.Series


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
            feature_prefix=self._config.feature_prefix,
        )
        
        super().__init__(
            metadata=metadata,
            configuration=self._config
        )


    ###########################################################################
    # Cache
    ###########################################################################

    def _build_cache(
        self,
        external_cache: SharedFeatureCache,
    ) -> CandleConsecutiveCache:

        cfg = self._config

        fluctuation_range_coefficient = cfg.fluctuation_range

        o = external_cache.open
        c = external_cache.close
        h = external_cache.high
        l = external_cache.low  # noqa: E741
        final = external_cache.final

        previous_h = external_cache.previous_high
        previous_l = external_cache.previous_low
        previous_c = external_cache.previous_close
        previous_o = external_cache.previous_open

        #######################################################################
        # Candle geometry
        #######################################################################

        body = (c - o)
        candle_range = (h - l).clip(lower=EPS)
        
        body_abs = body.abs()
        
        previous_body = body_abs.shift(1)
        previous_range = candle_range.shift(1)
        
        body_ratio = body / (fluctuation_range_coefficient * final)

        #######################################################################
        # Direction
        #######################################################################

        neutral = (
            abs(body_ratio)
            <= cfg.neutral_body_ratio
        )

        bullish = (
            (c > o)
            &
            (~neutral)
        )

        bearish = (
            (c < o)
            &
            (~neutral)
        )

        #######################################################################
        # Structural comparison with previous candle
        #######################################################################

        higher_high = h > previous_h
        lower_high = h < previous_h
        higher_low = l > previous_l
        lower_low = l < previous_l
        higher_candle = l > previous_h
        lower_candle = h < previous_l

        higher_close = c > previous_c
        lower_close = c < previous_c

        higher_open = o > previous_o
        lower_open = o < previous_o
        
        #######################################################################
        # Range_Body expansion / contraction
        #######################################################################
        
        expanding_range = (candle_range > previous_range)
        contracting_range = (candle_range < previous_range)
        
        expanding_body = (body_abs > previous_body)
        contracting_body = (body_abs < previous_body)

        #######################################################################
        # Cache
        #######################################################################

        return CandleConsecutiveCache(
            body_ratio=body_ratio,
            bullish=bullish,
            bearish=bearish,
            neutral=neutral,
            higher_high=higher_high,
            lower_high=lower_high,
            higher_low=higher_low,
            lower_low=lower_low,
            higher_candle=higher_candle,
            lower_candle=lower_candle,
            higher_close=higher_close,
            lower_close=lower_close,
            higher_open=higher_open,
            lower_open=lower_open,
            expanding_range=expanding_range,
            contracting_range=contracting_range,
            expanding_body=expanding_body,
            contracting_body=contracting_body,
        )

    ####################################################################
    # public API
    ####################################################################

    @staticmethod
    def _binary_state(
        condition: pd.Series,
        *required: pd.Series,
    ) -> pd.Series:
        """Return numeric 0/1 while retaining unavailable observations."""
        valid = pd.Series(True, index=condition.index)
        for series in required:
            valid &= series.notna()
        return condition.astype(np.float32).where(valid)

    @staticmethod
    def _all_states(*states: pd.Series) -> pd.Series:
        """Combine binary states without interpreting missing values as false."""
        matrix = pd.concat(states, axis=1)
        return matrix.eq(1.0).all(axis=1).astype(np.float32).where(
            matrix.notna().all(axis=1)
        )

    @staticmethod
    def _state_run_length(state: pd.Series) -> pd.Series:
        """Count consecutive true states and preserve warm-up missingness."""
        return utils.consecutive_true_count(state.eq(1.0)).astype(np.float32).where(
            state.notna()
        )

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

        internal_cache = self._build_cache(external_cache)

        #######################################################################
        # Feature generation iterations
        #######################################################################

        # data = self._bullish_bearish_streak_features(data, external_cache, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._hh_ll_structural_features(data, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._body_range_expansion_contraction_features(data, external_cache, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._return_consecutive_features(data, external_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._directional_persistence_features(data)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._reversal_exhaustion_features(data, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        data = self._multi_window_consecutive_features(data, internal_cache)
        # data = self.flush_feature_batch(data, continue_batch=True)
        #
        # data = self._intelligence_composite_features(data)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Active Streak Return
    ###########################################################################

    @staticmethod
    def _streak_return(
        final: pd.Series,
        streak_length: pd.Series,
    ) -> pd.Series:
        """
        Calculate cumulative price return over the currently active streak.

        For streak length n:

            return =
                final[t] / final[t - n] - 1

        A streak of zero returns 0.
        """

        final_values = final.to_numpy(
            dtype=np.float32
        )

        streak_values = streak_length.to_numpy(
            dtype=np.int32
        )

        output = np.zeros(
            len(final_values),
            dtype=np.float32,
        )

        for i in range(len(final_values)):

            length = np.abs(streak_values[i])

            if length <= 0:

                output[i] = 0.0
                continue

            start = i - length

            if start < 0:

                output[i] = np.nan
                continue

            start_price = final_values[start]

            current_price = final_values[i]

            if (
                np.isnan(start_price)
                or np.isnan(current_price)
                or start_price == 0.0
            ):

                output[i] = np.nan

            else:

                output[i] = (
                    current_price
                    /
                    start_price
                    -
                    1.0
                )

        return pd.Series(
            output,
            index=final.index,
            dtype=np.float32,
        )

    ###########################################################################
    # Active Streak Body Strength
    ###########################################################################

    @staticmethod
    def _streak_mean(
        values: pd.Series,
        streak_length: pd.Series,
    ) -> pd.Series:
        """
        Calculate the mean of `values` over the currently active streak.
        """

        value_array = values.to_numpy(
            dtype=np.float32
        )

        streak_array = streak_length.to_numpy(
            dtype=np.int32
        )

        output = np.zeros(
            len(value_array),
            dtype=np.float32,
        )

        for i in range(len(value_array)):

            length = np.abs(streak_array[i])

            if length <= 0:

                output[i] = 0.0
                continue

            start = i - length + 1

            if start < 0:

                output[i] = np.nan
                continue

            window = value_array[
                start:i + 1
            ]

            if np.all(
                np.isnan(window)
            ):

                output[i] = np.nan

            else:

                output[i] = np.nanmean(
                    window
                )

        return pd.Series(
            output,
            index=values.index,
            dtype=np.float32,
        )

    ###########################################################################
    # Rolling Boolean Ratio
    ###########################################################################

    @staticmethod
    def _rolling_ratio(
        condition: pd.Series,
        window: int,
        *,
        min_periods: int | None = None,
    ) -> pd.Series:
        """
        Calculate the fraction of True observations over a rolling window.

        Output range
        ------------
        [0, 1]
        """

        return (
            condition
            .astype(np.float32)
            .rolling(
                window=window,
                min_periods=window if min_periods is None else min_periods,
            )
            .mean()
        )

    ###########################################################################
    # Signed Rolling Balance
    ###########################################################################

    @staticmethod
    def _rolling_balance(
        positive: pd.Series,
        negative: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Rolling balance between positive and negative states.

        Returns
        -------
        pd.Series

            +1 = completely positive window
             0 = balanced / neutral
            -1 = completely negative window
        """

        positive_ratio = (
            positive
            .astype(np.float32)
            .rolling(
                window=window,
                min_periods=window,
            )
            .mean()
        )

        negative_ratio = (
            negative
            .astype(np.float32)
            .rolling(
                window=window,
                min_periods=window,
            )
            .mean()
        )

        return (
            positive_ratio
            -
            negative_ratio
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

    ####################################################################
    # Iteration 2
    #
    # Bullish Bearish Streak Features
    ####################################################################

    def _bullish_bearish_streak_features(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: CandleConsecutiveCache,
    ) -> pd.DataFrame:

        # ==========================================================
        # 1. Bullish / bearish candle streak
        # ==========================================================

        bullish = internal_cache.bullish
        bearish = internal_cache.bearish

        bullish_streak = utils.consecutive_true_count(bullish)
        bearish_streak = utils.consecutive_true_count(bearish)

        # ==========================================================
        # 2. Net directional streak
        #
        # Positive = bullish streak
        # Negative = bearish streak
        # ==========================================================

        signed_streak = bullish_streak - bearish_streak

        self._add_feature(
            df,
            "BullishBearishStreak",
            signed_streak,
            dtype=self._config.int_dtype,
        )

        #######################################################################
        # 3. Streak cumulative returns
        #######################################################################

        signed_candle_streak_return = self._streak_return(
            external_cache.final,
            signed_streak,
        )

        self._add_feature(
            df,
            "BullishBearishStreakReturn",
            signed_candle_streak_return,
            dtype=self._config.float_dtype,
        )

        #######################################################################
        # 4. Average return per streak candle
        #######################################################################

        signed_candle_streak_length = (
            abs(signed_streak)
            .replace(
                0,
                np.nan,
            )
        )

        signed_avg_return = (
            signed_candle_streak_return
            /
            signed_candle_streak_length
        ).fillna(0.0)

        self._add_feature(
            df,
            "BullishBearishStreakAvgReturn",
            signed_avg_return,
            dtype=self._config.float_dtype,
        )

        #######################################################################
        # Streak body strength
        #######################################################################

        signed_body_strength = self._streak_mean(
            internal_cache.body_ratio,
            signed_streak,
        )

        self._add_feature(
            df,
            "SignedBodyStrength",
            signed_body_strength,
            dtype=self._config.float_dtype,
        )

        return df

    ###############################################################################
    # Iteration 3
    #
    # Higher-High / Lower-Low Structural Sequences
    ###############################################################################

    def _hh_ll_structural_features(
        self,
        df: pd.DataFrame,
        internal_cache: CandleConsecutiveCache,
    ) -> pd.DataFrame:

        #######################################################################
        # Structural comparison with previous candle
        #######################################################################

        higher_high = internal_cache.higher_high
        lower_high = internal_cache.lower_high
        
        higher_low = internal_cache.higher_low
        lower_low = internal_cache.lower_low
        
        higher_candle = internal_cache.higher_candle
        lower_candle = internal_cache.lower_candle
        
        higher_close = internal_cache.higher_close
        lower_close = internal_cache.lower_close
        
        higher_open = internal_cache.higher_open
        lower_open = internal_cache.lower_open

        # ==========================================================
        # 1. Higher / lower close sequences
        # ==========================================================

        signed_higher_close_streak = (
                utils.consecutive_true_count(higher_close) -
                utils.consecutive_true_count(lower_close)
        )
        
        self._add_feature(
            df,
            "SignedHigherCloseStreak",
            signed_higher_close_streak,
            dtype=self._config.int_dtype,
        )

        # ==========================================================
        # 2. Higher / lower high sequences
        # ==========================================================

        signed_higher_high_streak = (
                utils.consecutive_true_count(higher_high) -
                utils.consecutive_true_count(lower_high)
        )

        self._add_feature(
            df,
            "SignedHigherHighStreak",
            signed_higher_high_streak,
            dtype=self._config.int_dtype,
        )

        # ==========================================================
        # 3. Higher / lower low sequences
        # ==========================================================

        signed_higher_low_streak = (
                utils.consecutive_true_count(higher_low) -
                utils.consecutive_true_count(lower_low)
        )

        self._add_feature(
            df,
            "SignedHigherLowStreak",
            signed_higher_low_streak,
            dtype=self._config.int_dtype,
        )

        # ==========================================================
        # 4. Higher / lower open sequences
        # ==========================================================

        signed_higher_open_streak = (
                utils.consecutive_true_count(higher_open) -
                utils.consecutive_true_count(lower_open)
        )

        self._add_feature(
            df,
            "SignedHigherOpenStreak",
            signed_higher_open_streak,
            dtype=self._config.int_dtype,
        )
        
        # ==========================================================
        # 4. Higher / lower candle sequences
        # ==========================================================

        signed_higher_candle_streak = (
                utils.consecutive_true_count(higher_candle) -
                utils.consecutive_true_count(lower_candle)
        )

        self._add_feature(
            df,
            "SignedHigherCandleStreak",
            signed_higher_candle_streak,
            dtype=self._config.int_dtype,
        )

        # ==========================================================
        # 7. Market structure sequence
        #
        # Signed structural streak
        #
        # Positive = bullish structure persistence
        # Negative = bearish structure persistence
        #
        # Higher high + higher low:
        # classical short-term rising structure
        #
        # Lower high + lower low:
        # classical falling structure
        # ==========================================================

        rising_structure = (higher_high & higher_low)
        falling_structure = (lower_high & lower_low)

        singed_rising_structure = (
                rising_structure.astype(self._config.int_dtype) - 
                falling_structure.astype(self._config.int_dtype)
        )

        singed_rising_structure_streak = (
                utils.consecutive_true_count(rising_structure) -
                utils.consecutive_true_count(falling_structure)
        )
        
        self._add_feature(
            df,
            "SignedRisingStructure",
            singed_rising_structure,
            dtype=self._config.int_dtype,
        )

        self._add_feature(
            df,
            "SignedRisingStructureStreak",
            singed_rising_structure_streak,
            dtype=self._config.int_dtype,
        )

        # ==========================================================
        # 10. Higher close + bullish candle sequence
        # ==========================================================

        bullish = internal_cache.bullish
        bearish = internal_cache.bearish

        strong_up_sequence = (higher_close & bullish )
        strong_down_sequence = (lower_close & bearish)

        signed_strong_up_sequence_streak = (
                utils.consecutive_true_count(strong_up_sequence) -
                utils.consecutive_true_count(strong_down_sequence)
        )

        self._add_feature(
            df,
            "SignedStrongUpSequenceStreak",
            signed_strong_up_sequence_streak,
            dtype=self._config.int_dtype,
        )

        return df

    ###############################################################################
    # Iteration 4
    #
    # Body / Range Expansion and Contraction Sequences
    ###############################################################################

    def _body_range_expansion_contraction_features(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
        internal_cache: CandleConsecutiveCache,
    ) -> pd.DataFrame:

        c = external_cache.close
        h = external_cache.high
        l = external_cache.low  # noqa: E741
        
        # ==========================================================
        # 1. Range expansion / contraction streak
        # ==========================================================
        
        expanding_range = internal_cache.expanding_range
        contracting_range = internal_cache.contracting_range

        range_expansion_streak = utils.consecutive_true_count(expanding_range)
        range_contraction_streak = utils.consecutive_true_count(contracting_range)

        range_expansion_state = range_expansion_streak - range_contraction_streak

        self._add_feature(
            df,
            "SignedRangeExpansionStreak",
            range_expansion_state,
            dtype=self._config.int_dtype,
        )

        # ==========================================================
        # 2. Body expansion / contraction streak
        # ==========================================================
        
        expanding_body = internal_cache.expanding_body
        contracting_body = internal_cache.contracting_body

        body_expansion_streak = utils.consecutive_true_count(expanding_body)
        body_contraction_streak = utils.consecutive_true_count(contracting_body)

        body_expansion_state = body_expansion_streak - body_contraction_streak

        self._add_feature(
            df,
            "SignedBodyExpansionStreak",
            body_expansion_state,
            dtype=self._config.int_dtype,
        )

        # ==========================================================
        # 3. Consecutive closes above previous midpoint
        # ==========================================================

        midpoint = (h + l) / 2
        prev_midpoint = midpoint.shift(1)

        close_above_prev_mid = ( c > prev_midpoint )
        close_below_prev_mid = ( c < prev_midpoint)

        close_above_prev_mid_streak = utils.consecutive_true_count(close_above_prev_mid)
        close_below_prev_mid_streak = utils.consecutive_true_count(close_below_prev_mid)

        signed_close_above_mid_streak = close_above_prev_mid_streak - close_below_prev_mid_streak

        self._add_feature(
            df,
            "SignedCloseAbovePrevMidStreak",
            signed_close_above_mid_streak,
            dtype=self._config.int_dtype,
        )

        return df

    ###############################################################################
    # Iteration 5
    #
    # Directional Persistence and Streak Strength
    ###############################################################################

    def _directional_persistence_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        #######################################################################
        # 1. Signed directional persistence
        #
        # +1 -> strong bullish persistence
        # -1 -> strong bearish persistence
        ########################################################################

        bullish_bearish_streak = self._get_feature(df, "BullishBearishStreak")

        signed_structure_streak = self._get_feature(df, "SignedRisingStructureStreak")

        bullish_bearish_streak_norm = utils.signed_tanh(
            bullish_bearish_streak, 3
        )

        signed_structure_norm = utils.signed_tanh(
            signed_structure_streak, 3
        )

        bullish_bearish_persistence = (
            0.5 * bullish_bearish_streak_norm
            +
            0.5 * signed_structure_norm
        )

        self._add_feature(
            df,
            "BullishBearishPersistence",
            bullish_bearish_persistence,
            dtype=self._config.float_dtype,
        )

        #######################################################################
        # Bullish/Bearish streak strength
        #######################################################################

        bullish_bearish_streak_return = self._get_feature(df, "BullishBearishStreakReturn")

        bullish_bearish_body_strength = self._get_feature(df, "SignedBodyStrength")

        bullish_bearish_return_strength = utils.squash_signed(bullish_bearish_streak_return, 20)

        bullish_streak_strength = (
            0.40 * bullish_bearish_streak_norm
            +
            0.30 * bullish_bearish_body_strength.clip(
                lower=-1.0,
                upper=1.0,
            )
            +
            0.30 * bullish_bearish_return_strength.clip(
                lower=-1.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "BullishBearishStreakStrength",
            bullish_streak_strength,
            dtype=self._config.float_dtype,
        )

        return df

    ###############################################################################
    # Iteration 6
    #
    # Reversal and Exhaustion Features
    ###############################################################################

    def _reversal_exhaustion_features(
        self,
        df: pd.DataFrame,
        internal_cache: CandleConsecutiveCache,
    ) -> pd.DataFrame:

        bullish = internal_cache.bullish
        bearish = internal_cache.bearish
        #######################################################################
        # Reversal events
        #######################################################################

        bullish_to_bearish_reversal = (
            bearish
            &
            bullish.shift(1, fill_value=False)
        ).astype(
            dtype=self._config.int_dtype
        )
        
        bearish_to_bullish_reversal = (
            bullish
            &
            bearish.shift(1, fill_value=False)
        ).astype(
            dtype=self._config.int_dtype
        )

        signed_bullish_to_bearish_reversal = bullish_to_bearish_reversal - bearish_to_bullish_reversal

        self._add_feature(
            df,
            "BullishToBearishReversal",
            signed_bullish_to_bearish_reversal,
            dtype=self._config.int_dtype,
        )

        #######################################################################
        # Bullish exhaustion
        #######################################################################
        
        bullish_bearish_streak = self._get_feature(df, "BullishBearishStreak")
        bullish_length_component = utils.signed_tanh(
            bullish_bearish_streak, 3
        )

        bullish_structure_streak = self._get_feature(df, "SignedRisingStructureStreak")
        bullish_structure_norm = utils.signed_tanh(bullish_structure_streak, 3)
        
        body_contracting = internal_cache.contracting_body
        range_contracting = internal_cache.contracting_range

        bullish_structure_weakening = (
            1.0
            -
            abs(bullish_structure_norm)
        )
        
        candle_sign = np.sign(bullish_bearish_streak)

        bullish_exhaustion = (
            0.40 * bullish_length_component
            +
            0.20 * body_contracting * candle_sign
            +
            0.20 * range_contracting * candle_sign
            +
            0.20 * bullish_structure_weakening
        )

        bullish_exhaustion = (
            bullish_exhaustion
            * (bullish + bearish).astype(np.float32)
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "BullishExhaustion",
            bullish_exhaustion,
            dtype=self._config.float_dtype,
        )

        return df

    #######################################################################
    # Iteration 7 — Multi-Window Consecutive Behavior
    #######################################################################

    def _multi_window_consecutive_features(
        self,
        df: pd.DataFrame,
        internal_cache: CandleConsecutiveCache,
    ) -> pd.DataFrame:

        # ==========================================================
        # Recent directional proportions
        #
        # These often contain more information than the raw streak.
        # ==========================================================

        for window in self._config.directional_windows:

            ###################################################################
            # Bullish / bearish candle fractions
            ###################################################################

            bullish_fraction = self._rolling_ratio(
                internal_cache.bullish,
                window=window,
                min_periods=1,
            )

            self._add_feature(
                df,
                f"BullishFraction{window}",
                bullish_fraction,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            bearish_fraction = self._rolling_ratio(
                internal_cache.bearish,
                window=window,
                min_periods=1,
            )

            self._add_feature(
                df,
                f"BearishFraction{window}",
                bearish_fraction,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            # ==========================================================
            # Candle Directional balance
            #
            # Range:
            # -1 = fully bearish
            # +1 = fully bullish
            # ==========================================================

            candle_balance = (
                bullish_fraction
                -
                bearish_fraction
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                f"DirectionalBalance{window}",
                candle_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Higher / lower close ratios
            ###################################################################

            higher_close_fraction = self._rolling_ratio(
                internal_cache.higher_close,
                window=window,
            )

            self._add_feature(
                df,
                f"HigherCloseFraction{window}",
                higher_close_fraction,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            lower_close_fraction = self._rolling_ratio(
                internal_cache.lower_close,
                window=window,
            )

            self._add_feature(
                df,
                f"LowerCloseFraction{window}",
                lower_close_fraction,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            ###################################################################
            # Close direction balance
            ###################################################################

            close_balance = (
                higher_close_fraction
                -
                lower_close_fraction
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                f"CloseBalance{window}",
                close_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Bullish / bearish structural ratios
            ###################################################################

            bullish_structure = internal_cache.higher_high & internal_cache.higher_low
            bearish_structure = internal_cache.lower_high & internal_cache.lower_low

            bullish_structure_ratio = self._rolling_ratio(
                bullish_structure,
                window,
            )

            bearish_structure_ratio = self._rolling_ratio(
                bearish_structure,
                window,
            )

            self._add_feature(
                df,
                f"BullishStructureRatio{window}",
                bullish_structure_ratio,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            self._add_feature(
                df,
                f"BearishStructureRatio{window}",
                bearish_structure_ratio,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            ###################################################################
            # Structural balance
            ###################################################################

            structure_balance = (
                bullish_structure_ratio
                -
                bearish_structure_ratio
            ).clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df,
                f"StructureBalance{window}",
                structure_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # High structure balance
            ###################################################################

            high_balance = self._rolling_balance(
                positive=internal_cache.higher_high,
                negative=internal_cache.lower_high,
                window=window,
            )

            self._add_feature(
                df,
                f"HighStructureBalance{window}",
                high_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Low structure balance
            ###################################################################

            low_balance = self._rolling_balance(
                positive=internal_cache.higher_low,
                negative=internal_cache.lower_low,
                window=window,
            )

            self._add_feature(
                df,
                f"LowStructureBalance{window}",
                low_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Body expansion balance
            ###################################################################

            body_expansion_balance = self._rolling_balance(
                positive=internal_cache.expanding_body,
                negative=internal_cache.contracting_body,
                window=window,
            )

            self._add_feature(
                df,
                f"BodyExpansionBalance{window}",
                body_expansion_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            ###################################################################
            # Range expansion balance
            ###################################################################

            range_expansion_balance = self._rolling_balance(
                positive=internal_cache.expanding_range,
                negative=internal_cache.contracting_range,
                window=window,
            )

            self._add_feature(
                df,
                f"RangeExpansionBalance{window}",
                range_expansion_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )
            
        #######################################################################
        # Multi-window directional agreement
        #######################################################################

        df = self.flush_feature_batch(df, continue_batch=True)

        direction_columns = [
            f"DirectionalBalance{window}"
            for window in self._config.directional_windows
        ]

        direction_matrix = self._get_features(df, direction_columns)

        #######################################################################
        # Average directional state
        #######################################################################

        multi_window_direction = (
            direction_matrix.mean(
                axis=1
            )
            .clip(
                lower=-1.0,
                upper=1.0,
            )
            .astype(
                np.float32
            )
        )

        self._add_feature(
            df,
            "MultiWindowDirection",
            multi_window_direction,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # Directional consistency
        #######################################################################

        direction_abs_mean = (
            direction_matrix
            .abs()
            .mean(axis=1)
        )

        direction_mean_abs = (
            direction_matrix
            .mean(axis=1)
            .abs()
        )

        directional_agreement = (
            direction_mean_abs
            /
            direction_abs_mean.replace(
                0.0,
                np.nan,
            )
        ).fillna(
            0.0
        )

        self._add_feature(
            df,
            "MultiWindowDirectionAgreement",
            directional_agreement.clip(
                lower=0.0,
                upper=1.0,
            ),
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 8
    #
    # Consecutive-Candle Intelligence / Composite Features
    ###############################################################################

    def _intelligence_composite_features(
            self,
            df: pd.DataFrame,
    ) -> pd.DataFrame:
        
        #######################################################################
        # 1. Net streak strength
        #######################################################################

        bullish_streak_strength = self._get_feature(df, "BullishStreakStrength")
        bearish_streak_strength = self._get_feature(df, "BearishStreakStrength")
        
        streak_strength = (
            bullish_streak_strength
            -
            bearish_streak_strength
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveStreakStrength",
            streak_strength,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # 2. Directional consensus
        #######################################################################

        multi_window_direction = self._get_feature(df, "MultiWindowDirection")

        multi_window_agreement = self._get_feature(df, "MultiWindowDirectionAgreement")

        directional_persistence = self._get_feature(df, "DirectionalPersistence")

        directional_consensus = (
            0.45 * directional_persistence
            +
            0.30 * streak_strength
            +
            0.25 * multi_window_direction
        )

        directional_consensus = (
            directional_consensus
            *
            (
                0.5
                +
                0.5 * multi_window_agreement
            )
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveDirectionalConsensus",
            directional_consensus,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # 3. Structural confirmation
        #######################################################################

        structure_columns = [
            f"StructureBalance{window}"
            for window in self._config.directional_windows
        ]

        multi_window_structure_balance = self._get_features(df, structure_columns)
        
        multi_structure = multi_window_structure_balance.mean(axis=1)

        structural_persistence = self._get_feature(df, "StructuralPersistence")
        
        structural_confirmation = (
            0.60 * structural_persistence
            +
            0.40 * multi_structure
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveStructuralConfirmation",
            structural_confirmation,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )
        
        #######################################################################
        # 4. Expansion pressure
        #######################################################################

        body_expansion_columns = [
            f"BodyExpansionBalance{window}"
            for window in self._config.directional_windows
        ]

        range_expansion_columns = [
            f"RangeExpansionBalance{window}"
            for window in self._config.directional_windows
        ]
        
        multi_window_body_expansion_balance = self._get_features(df, body_expansion_columns)
        multi_window_range_expansion_balance = self._get_features(df, range_expansion_columns)

        body_expansion_context = multi_window_body_expansion_balance.mean(axis=1)
        range_expansion_context = multi_window_range_expansion_balance.mean(axis=1)

        signed_body_expansion_streak = self._get_feature(df, "SignedBodyExpansionStreak")
        
        current_body_state = utils.signed_tanh(
            signed_body_expansion_streak,
            3
        )

        signed_range_expansion_streak = self._get_feature(df, "SignedRangeExpansionStreak")

        current_range_state = utils.signed_tanh(
            signed_range_expansion_streak,
            3
        )

        expansion_pressure = (
            0.30 * current_body_state
            +
            0.30 * current_range_state
            +
            0.20 * body_expansion_context
            +
            0.20 * range_expansion_context
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveExpansionPressure",
            expansion_pressure,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # 5. Exhaustion pressure
        #
        # Positive -> bearish side more exhausted
        # Negative -> bullish side more exhausted
        #######################################################################

        bullish_exhaustion = self._get_feature(df, "BullishExhaustion")
        bearish_exhaustion = self._get_feature(df, "BearishExhaustion")

        exhaustion_pressure = (
            bearish_exhaustion
            -
            bullish_exhaustion
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveExhaustionPressure",
            exhaustion_pressure,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # 6. Reversal potential
        #######################################################################

        reversal_pressure = self._get_feature(df, "ReversalPressure")

        reversal_potential = (
            0.60 * reversal_pressure
            +
            0.40 * exhaustion_pressure
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveReversalPotential",
            reversal_potential,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # 7. Consecutive trend quality
        #######################################################################

        directional_abs = (
            directional_consensus.abs()
        )

        structural_abs = (
            structural_confirmation.abs()
        )

        directional_structure_agreement = pd.Series(
            np.sign(
                directional_consensus
            )
            ==
            np.sign(
                structural_confirmation
            )
        ).astype(
            np.float32
        )

        trend_quality = (
            0.35 * directional_abs
            +
            0.30 * structural_abs
            +
            0.20 * multi_window_agreement
            +
            0.15 * directional_structure_agreement
        )

        trend_quality = trend_quality.clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveTrendQuality",
            trend_quality,
            dtype=self._config.float_dtype,
            valid_range=(0.0, 1.0),
        )

        #######################################################################
        # 8. Directional conviction
        #######################################################################

        directional_conviction = (
            directional_consensus
            *
            trend_quality
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ConsecutiveDirectionalConviction",
            directional_conviction,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # 9. Overall consecutive-candle composite score
        #######################################################################

        composite_score = (
            0.30 * directional_conviction
            +
            0.25 * structural_confirmation
            +
            0.15 * expansion_pressure
            +
            0.15 * reversal_pressure
            +
            0.15 * exhaustion_pressure
        )

        composite_score = np.tanh(
            composite_score
        )

        self._add_feature(
            df,
            "ConsecutiveCompositeScore",
            composite_score,
            dtype=self._config.float_dtype,
        )

        return df
        

    ####################################################################
    # Iteration 9
    #
    # Consecutive-Return Features
    ####################################################################

    def _return_consecutive_features(
        self,
        df: pd.DataFrame,
        external_cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        # ==========================================================
        # 1. Close return
        # ==========================================================

        close_return = external_cache.close_returns

        positive_return = self._binary_state(close_return > 0, close_return)
        negative_return = self._binary_state(close_return < 0, close_return)

        self._add_feature(
            df,
            "PositiveReturnStreak",
            self._state_run_length(positive_return),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "NegativeReturnStreak",
            self._state_run_length(negative_return),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 2. Return sign persistence
        #
        # Measures how often consecutive returns keep the same sign.
        # ==========================================================

        return_sign = pd.Series(np.sign(close_return))

        previous_return_sign = return_sign.shift(1)

        same_return_direction = self._binary_state(
            (return_sign != 0) & (return_sign == previous_return_sign),
            return_sign,
            previous_return_sign,
        )

        self._add_feature(
            df,
            "ReturnDirectionPersistence",
            same_return_direction,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        for window in self._config.persistence_windows:
            persistence = (
                same_return_direction.rolling(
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

        return df
