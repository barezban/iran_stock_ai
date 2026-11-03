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

    directional_windows: tuple[int, ...] = (3, 5, 10)
    persistence_windows: tuple[int, ...] = (3, 5)
    monotonic_windows: tuple[int, ...] = (3, 5)

    neutral_body_ratio: float = 0.05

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

    midpoint: pd.Series

    ###########################################################################
    # Candle direction
    ###########################################################################

    bullish: pd.Series

    bearish: pd.Series

    neutral: pd.Series

    ###########################################################################
    # Structural states
    ###########################################################################

    higher_high: pd.Series

    lower_high: pd.Series

    higher_low: pd.Series

    lower_low: pd.Series

    higher_close: pd.Series

    lower_close: pd.Series

    equal_close: pd.Series

    body_expanding: pd.Series

    body_contracting: pd.Series

    range_expanding: pd.Series

    range_contracting: pd.Series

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

        open_ = external_cache.open

        high = external_cache.high

        low = external_cache.low

        close = external_cache.close

        midpoint = (high + low) / 2

        #######################################################################
        # Candle geometry
        #######################################################################

        body = (close - open_)

        body_abs = body.abs()

        candle_range = (high - low).clip(lower=EPS)

        body_ratio = (body_abs / candle_range)

        #######################################################################
        # Direction
        #######################################################################

        neutral = (
            body_ratio
            <= cfg.neutral_body_ratio
        )

        bullish = (
            (close > open_)
            &
            (~neutral)
        )

        bearish = (
            (close < open_)
            &
            (~neutral)
        )

        #######################################################################
        # Structural comparison with previous candle
        #######################################################################

        previous_high = high.shift(1)
        previous_low = low.shift(1)
        previous_close = close.shift(1)
        previous_body = body_abs.shift(1)
        previous_range = candle_range.shift(1)

        higher_high = (high > previous_high).astype(np.float64).where(
            previous_high.notna()
        )

        lower_high = (high < previous_high).astype(np.float64).where(
            previous_high.notna()
        )

        higher_low = (low > previous_low).astype(np.float64).where(
            previous_low.notna()
        )

        lower_low = (low < previous_low).astype(np.float64).where(
            previous_low.notna()
        )

        higher_close = (close > previous_close).astype(np.float64).where(
            previous_close.notna()
        )

        lower_close = (close < previous_close).astype(np.float64).where(
            previous_close.notna()
        )

        equal_close = (close == previous_close).astype(np.float64).where(
            previous_close.notna()
        )

        body_expanding = (body_abs > previous_body).astype(np.float64).where(
            previous_body.notna()
        )

        body_contracting = (body_abs < previous_body).astype(np.float64).where(
            previous_body.notna()
        )

        range_expanding = (candle_range > previous_range).astype(np.float64).where(
            previous_range.notna()
        )

        range_contracting = (candle_range < previous_range).astype(np.float64).where(
            previous_range.notna()
        )

        #######################################################################
        # Cache
        #######################################################################

        return CandleConsecutiveCache(
            body_ratio=body_ratio,
            midpoint=midpoint,
            bullish=bullish,
            bearish=bearish,
            neutral=neutral,
            higher_high=higher_high,
            lower_high=lower_high,
            higher_low=higher_low,
            lower_low=lower_low,
            higher_close=higher_close,
            lower_close=lower_close,
            equal_close=equal_close,
            body_expanding=body_expanding,
            body_contracting=body_contracting,
            range_expanding=range_expanding,
            range_contracting=range_contracting,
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
        return condition.astype(np.float64).where(valid)

    @staticmethod
    def _all_states(*states: pd.Series) -> pd.Series:
        """Combine binary states without interpreting missing values as false."""
        matrix = pd.concat(states, axis=1)
        return matrix.eq(1.0).all(axis=1).astype(np.float64).where(
            matrix.notna().all(axis=1)
        )

    @staticmethod
    def _state_run_length(state: pd.Series) -> pd.Series:
        """Count consecutive true states and preserve warm-up missingness."""
        return utils.consecutive_true_count(state.eq(1.0)).astype(np.float64).where(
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

        data = self._bullish_bearish_streak_features(data, external_cache, internal_cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        data = self._hh_ll_structural_features(data, external_cache, internal_cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        data = self._body_range_expansion_contraction_features(data, external_cache, internal_cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        data = self._return_consecutive_features(data, external_cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        data = self._directional_persistence_features(data)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        data = self._reversal_exhaustion_features(data, internal_cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        data = self._multi_window_consecutive_features(data, internal_cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        data = self._intelligence_composite_features(data)

        data = self.finalize_frame(data, source_columns)
        public_names = self._public_feature_names()
        public_columns = [
            self._feature_column_name(name)
            for name in public_names
            if self._feature_column_name(name) in data
        ]
        generated = set(self.generated_features)
        internal_columns = [
            column for column in data.columns
            if column in generated and column not in public_columns
        ]
        if internal_columns:
            data = data.drop(columns=internal_columns)
        self.generated_features = public_columns
        return data

    def _public_feature_names(self) -> tuple[str, ...]:
        """Return the stable, compact public consecutive-feature schema."""
        names = [
            "HigherClose", "LowerClose", "EqualClose",
            "HigherCloseStreak", "LowerCloseStreak",
            "HigherHigh", "LowerHigh", "HigherHighStreak", "LowerHighStreak",
            "HigherLow", "LowerLow", "HigherLowStreak", "LowerLowStreak",
            "HigherOpenStreak", "LowerOpenStreak",
            "BullishStreak", "BearishStreak", "SignedCandleStreak",
            "RisingStructure", "FallingStructure",
            "RisingStructureStreak", "FallingStructureStreak",
            "BullishPriceConfirmation", "BearishPriceConfirmation",
            "PositiveReturnStreak", "NegativeReturnStreak",
        ]
        for window in self._config.directional_windows:
            names.extend(
                (
                    f"BullishFraction{window}",
                    f"BearishFraction{window}",
                    f"HigherCloseFraction{window}",
                    f"LowerCloseFraction{window}",
                )
            )
        names.extend(
            f"DirectionalBalance{window}"
            for window in self._config.directional_windows
        )
        names.append("ReturnDirectionPersistence")
        names.extend(
            f"ReturnDirectionPersistence{window}"
            for window in self._config.persistence_windows
        )
        names.extend(
            (
                "SameCandleDirection",
                "RangeExpansionStreak", "RangeContractionStreak",
                "BodyExpansionStreak", "BodyContractionStreak",
                "CloseAbovePrevMidStreak", "CloseBelowPrevMidStreak",
                "StrongUpSequenceStreak", "StrongDownSequenceStreak",
            )
        )
        for window in self._config.monotonic_windows:
            names.extend((f"MonotonicUp{window}", f"MonotonicDown{window}"))
        return tuple(names)


    ###########################################################################
    # Active Streak Return
    ###########################################################################

    @staticmethod
    def _streak_return(
        close: pd.Series,
        streak_length: pd.Series,
    ) -> pd.Series:
        """
        Calculate cumulative price return over the currently active streak.

        For streak length n:

            return =
                close[t] / close[t - n] - 1

        A streak of zero returns 0.
        """

        close_values = close.to_numpy(
            dtype=np.float64
        )

        streak_values = streak_length.to_numpy(
            dtype=np.int32
        )

        output = np.zeros(
            len(close_values),
            dtype=np.float64,
        )

        for i in range(len(close_values)):

            length = streak_values[i]

            if length <= 0:

                output[i] = 0.0
                continue

            start = i - length

            if start < 0:

                output[i] = np.nan
                continue

            start_price = close_values[start]

            current_price = close_values[i]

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
            index=close.index,
            dtype=np.float64,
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
            dtype=np.float64
        )

        streak_array = streak_length.to_numpy(
            dtype=np.int32
        )

        output = np.zeros(
            len(value_array),
            dtype=np.float64,
        )

        for i in range(len(value_array)):

            length = streak_array[i]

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
            dtype=np.float64,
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
            .astype(np.float64)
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
            .astype(np.float64)
            .rolling(
                window=window,
                min_periods=window,
            )
            .mean()
        )

        negative_ratio = (
            negative
            .astype(np.float64)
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

        self._add_feature(
            df,
            "BullishStreak",
            bullish_streak,
            dtype=self._config.int_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BearishStreak",
            bearish_streak,
            dtype=self._config.int_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 2. Net directional streak
        #
        # Positive = bullish streak
        # Negative = bearish streak
        # ==========================================================

        signed_streak = bullish_streak - bearish_streak

        self._add_feature(
            df,
            "SignedCandleStreak",
            signed_streak,
            dtype=self._config.int_dtype,
        )

        #######################################################################
        # 3. Streak cumulative returns
        #######################################################################

        bullish_streak_return = self._streak_return(
            external_cache.close,
            bullish_streak,
        )

        bearish_streak_return = self._streak_return(
            external_cache.close,
            bearish_streak,
        )

        self._add_feature(
            df,
            "BullishStreakReturn",
            bullish_streak_return,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BearishStreakReturn",
            bearish_streak_return,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        #######################################################################
        # 4. Average return per streak candle
        #######################################################################

        bullish_length = (
            bullish_streak
            .replace(
                0,
                np.nan,
            )
        )

        bearish_length = (
            bearish_streak
            .replace(
                0,
                np.nan,
            )
        )

        bullish_avg_return = (
            bullish_streak_return
            /
            bullish_length
        ).fillna(0.0)

        bearish_avg_return = (
            bearish_streak_return
            /
            bearish_length
        ).fillna(0.0)

        self._add_feature(
            df,
            "BullishStreakAvgReturn",
            bullish_avg_return,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BearishStreakAvgReturn",
            bearish_avg_return,
            dtype=self._config.float_dtype,
        )

        #######################################################################
        # Streak body strength
        #######################################################################

        bullish_body_strength = self._streak_mean(
            internal_cache.body_ratio,
            bullish_streak,
        )

        bearish_body_strength = self._streak_mean(
            internal_cache.body_ratio,
            bearish_streak,
        )

        self._add_feature(
            df,
            "BullishBodyStrength",
            bullish_body_strength,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BearishBodyStrength",
            bearish_body_strength,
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
        external_cache: SharedFeatureCache,
        internal_cache: CandleConsecutiveCache,
    ) -> pd.DataFrame:

        o = external_cache.open
        c = external_cache.close

        prev_o = external_cache.previous_open

        # ==========================================================
        # 1. Higher / lower close sequences
        # ==========================================================

        higher_close = internal_cache.higher_close
        lower_close = internal_cache.lower_close
        equal_close = internal_cache.equal_close

        self._add_feature(
            df,
            "HigherClose",
            higher_close,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerClose",
            lower_close,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "EqualClose",
            equal_close,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherCloseStreak",
            self._state_run_length(higher_close),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerCloseStreak",
            self._state_run_length(lower_close),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 2. Higher / lower high sequences
        # ==========================================================

        higher_high = internal_cache.higher_high
        lower_high = internal_cache.lower_high

        self._add_feature(
            df,
            "HigherHigh",
            higher_high,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerHigh",
            lower_high,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherHighStreak",
            self._state_run_length(higher_high),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerHighStreak",
            self._state_run_length(lower_high),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 3. Higher / lower low sequences
        # ==========================================================

        higher_low = internal_cache.higher_low
        lower_low = internal_cache.lower_low

        self._add_feature(
            df,
            "HigherLow",
            higher_low,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerLow",
            lower_low,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherLowStreak",
            self._state_run_length(higher_low),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerLowStreak",
            self._state_run_length(lower_low),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 4. Higher / lower open sequences
        # ==========================================================

        higher_open = self._binary_state(o > prev_o, o, prev_o)
        lower_open = self._binary_state(o < prev_o, o, prev_o)

        self._add_feature(
            df,
            "HigherOpenStreak",
            self._state_run_length(higher_open),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "LowerOpenStreak",
            self._state_run_length(lower_open),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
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

        rising_structure = self._all_states(higher_high, higher_low)

        falling_structure = self._all_states(lower_high, lower_low)

        self._add_feature(
            df,
            "RisingStructure",
            rising_structure,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "FallingStructure",
            falling_structure,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        bullish_structure_streak = self._state_run_length(rising_structure)
        bearish_structure_streak = self._state_run_length(falling_structure)

        self._add_feature(
            df,
            "RisingStructureStreak",
            bullish_structure_streak,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "FallingStructureStreak",
            bearish_structure_streak,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        #######################################################################
        # Signed structural streak
        #
        # Positive = bullish structure persistence
        # Negative = bearish structure persistence
        #######################################################################

        signed_structure_streak = (
            bullish_structure_streak
            -
            bearish_structure_streak
        )

        self._add_feature(
            df,
            "SignedStructureStreak",
            signed_structure_streak,
            dtype=self._config.float_dtype,
        )

        # ==========================================================
        # 8. Close + high directional agreement
        # ==========================================================

        bullish_confirmation = self._all_states(higher_close, higher_high)

        bearish_confirmation = self._all_states(lower_close, lower_low)

        self._add_feature(
            df,
            "BullishPriceConfirmation",
            bullish_confirmation,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishPriceConfirmation",
            bearish_confirmation,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 9. Candle body direction persistence
        # ==========================================================

        candle_direction = pd.Series(
            np.sign(c - o),
            index=df.index,
            dtype="float64",
        )

        previous_candle_direction = candle_direction.shift(1)

        same_candle_direction = self._binary_state(
            (candle_direction != 0) & (candle_direction == previous_candle_direction),
            candle_direction,
            previous_candle_direction,
        )

        self._add_feature(
            df,
            "SameCandleDirection",
            same_candle_direction,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 10. Higher close + bullish candle sequence
        # ==========================================================

        strong_up_sequence = self._all_states(
            higher_close, internal_cache.bullish.astype(np.float64)
        )

        strong_down_sequence = self._all_states(
            lower_close, internal_cache.bearish.astype(np.float64)
        )

        self._add_feature(
            df,
            "StrongUpSequenceStreak",
            self._state_run_length(strong_up_sequence),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "StrongDownSequenceStreak",
            self._state_run_length(strong_down_sequence),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 11. Monotonic close sequence over configured windows
        #
        # 1 means every close within the trailing window increased
        # or decreased sequentially.
        # ==========================================================

        for window in self._config.monotonic_windows:
            required_moves = window - 1

            higher_count = higher_close.rolling(
                required_moves,
                min_periods=required_moves,
            ).sum()

            lower_count = lower_close.rolling(
                required_moves,
                min_periods=required_moves,
            ).sum()

            monotonic_up = self._binary_state(
                higher_count == required_moves, higher_count
            )

            monotonic_down = self._binary_state(
                lower_count == required_moves, lower_count
            )

            self._add_feature(
                df,
                f"MonotonicUp{window}",
                monotonic_up,
                dtype=self._config.float_dtype,
                normalized=True,
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                f"MonotonicDown{window}",
                monotonic_down,
                dtype=self._config.float_dtype,
                normalized=True,
                valid_range=(0, 1),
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

        # ==========================================================
        # 1. Range expansion / contraction streak
        # ==========================================================

        expanding_range = internal_cache.range_expanding

        contracting_range = internal_cache.range_contracting

        range_expansion_streak = self._state_run_length(expanding_range)

        range_contraction_streak = self._state_run_length(contracting_range)

        range_expansion_state = range_expansion_streak - range_contraction_streak

        self._add_feature(
            df,
            "RangeExpansionStreak",
            range_expansion_streak,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "RangeContractionStreak",
            range_contraction_streak,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "SignedRangeExpansionStreak",
            range_expansion_state,
            dtype=self._config.float_dtype,
        )

        # ==========================================================
        # 2. Body expansion / contraction streak
        # ==========================================================

        expanding_body = internal_cache.body_expanding

        contracting_body = internal_cache.body_contracting

        body_expansion_streak = self._state_run_length(expanding_body)

        body_contraction_streak = self._state_run_length(contracting_body)

        body_expansion_state = body_expansion_streak - body_contraction_streak

        self._add_feature(
            df,
            "BodyExpansionStreak",
            body_expansion_streak,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BodyContractionStreak",
            body_contraction_streak,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "SignedBodyExpansionStreak",
            body_expansion_state,
            dtype=self._config.float_dtype,
        )

        # ==========================================================
        # 3. Consecutive closes above previous midpoint
        # ==========================================================

        prev_midpoint = internal_cache.midpoint.shift(1)

        close_above_prev_mid = self._binary_state(
            c > prev_midpoint, c, prev_midpoint
        )

        close_below_prev_mid = self._binary_state(
            c < prev_midpoint, c, prev_midpoint
        )

        self._add_feature(
            df,
            "CloseAbovePrevMidStreak",
            self._state_run_length(close_above_prev_mid),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "CloseBelowPrevMidStreak",
            self._state_run_length(close_below_prev_mid),
            dtype=self._config.float_dtype,
            valid_range=(0, None),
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

        bullish_streak = self._get_feature(df, "BullishStreak")

        bearish_streak = self._get_feature(df, "BearishStreak")

        bullish_structure_streak = self._get_feature(df, "RisingStructureStreak")

        bearish_structure_streak = self._get_feature(df, "FallingStructureStreak")

        bullish_streak_norm = utils.signed_tanh(
            bullish_streak, 3
        )

        bearish_streak_norm = utils.signed_tanh(
            bearish_streak, 3
        )

        bullish_structure_norm = utils.signed_tanh(
            bullish_structure_streak, 3
        )

        bearish_structure_norm = utils.signed_tanh(
            bearish_structure_streak, 3
        )

        bullish_persistence = (
            0.5 * bullish_streak_norm
            +
            0.5 * bullish_structure_norm
        )

        bearish_persistence = (
            0.5 * bearish_streak_norm
            +
            0.5 * bearish_structure_norm
        )

        self._add_feature(
            df,
            "BullishPersistence",
            bullish_persistence,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "BearishPersistence",
            bearish_persistence,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        directional_persistence = (
            bullish_persistence
            -
            bearish_persistence
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "DirectionalPersistence",
            directional_persistence,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )

        structural_persistence = (bullish_structure_norm - bearish_structure_norm).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "StructuralPersistence",
            structural_persistence,
            dtype=self._config.float_dtype,
            valid_range=(-1.0, 1.0),
        )

        #######################################################################
        # Bullish streak strength
        #######################################################################

        bullish_streak_return = self._get_feature(df, "BullishStreakReturn")

        bullish_body_strength = self._get_feature(df, "BullishBodyStrength")

        bullish_return_strength = utils.squash_signed(bullish_streak_return, 20)

        bullish_streak_strength = (
            0.40 * bullish_streak_norm
            +
            0.30 * bullish_body_strength.clip(
                lower=0.0,
                upper=1.0,
            )
            +
            0.30 * bullish_return_strength.clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "BullishStreakStrength",
            bullish_streak_strength,
            dtype=self._config.float_dtype,
        )

        #######################################################################
        # Bearish streak strength
        #######################################################################

        bearish_streak_return = self._get_feature(df, "BearishStreakReturn")

        bearish_body_strength = self._get_feature(df, "BearishBodyStrength")

        bearish_return_strength = utils.squash_signed(bearish_streak_return, 20)

        bearish_streak_strength = (
            0.40 * bearish_streak_norm
            +
            0.30 * bearish_body_strength.clip(
                lower=0.0,
                upper=1.0,
            )
            +
            0.30 * bearish_return_strength.clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df,
            "BearishStreakStrength",
            bearish_streak_strength,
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
        )

        self._add_feature(
            df,
            "BullishToBearishReversal",
            bullish_to_bearish_reversal,
            dtype=self._config.int_dtype,
        )

        bearish_to_bullish_reversal = (
            bullish
            &
            bearish.shift(1, fill_value=False)
        )

        self._add_feature(
            df,
            "BearishToBearishReversal",
            bearish_to_bullish_reversal,
            dtype=self._config.int_dtype,
        )
        
        #######################################################################
        # Ended streak lengths
        #######################################################################

        bullish_streak = self._get_feature(df, "BullishStreak")
        bearish_streak = self._get_feature(df, "BearishStreak")
        
        ended_bullish_streak = (
            bullish_streak
            .shift(1)
            .where(
                bullish_to_bearish_reversal,
                0,
            )
            .fillna(0)
            .astype(np.int32)
        )

        self._add_feature(
            df,
            "EndedBullishStreak",
            ended_bullish_streak,
            dtype=self._config.int_dtype,
        )

        ended_bearish_streak = (
            bearish_streak
            .shift(1)
            .where(
                bearish_to_bullish_reversal,
                0,
            )
            .fillna(0)
            .astype(np.int32)
        )

        self._add_feature(
            df,
            "EndedBearishStreak",
            ended_bearish_streak,
            dtype=self._config.int_dtype,
        )

        #######################################################################
        # Bullish exhaustion
        #######################################################################

        bullish_structure_streak = self._get_feature(df, "RisingStructureStreak")
        bullish_structure_norm = utils.signed_tanh(bullish_structure_streak, 3)

        body_contracting = internal_cache.body_contracting

        range_contracting = internal_cache.range_contracting

        bullish_length_component = utils.signed_tanh(
            bullish_streak, 3
        )

        bullish_structure_weakening = (
            1.0
            -
            bullish_structure_norm
        )

        bullish_exhaustion = (
            0.40 * bullish_length_component
            +
            0.20 * body_contracting
            +
            0.20 * range_contracting
            +
            0.20 * bullish_structure_weakening
        )

        bullish_exhaustion = (
            bullish_exhaustion
            * bullish.astype(np.float64)
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "BullishExhaustion",
            bullish_exhaustion,
            dtype=self._config.float_dtype,
        )

        #######################################################################
        # Bearish exhaustion
        #######################################################################

        bearish_structure_streak = self._get_feature(df, "FallingStructureStreak")
        bearish_structure_norm = utils.signed_tanh(bearish_structure_streak, 3)

        bearish_length_component = utils.signed_tanh(
            bearish_streak, 3
        )

        bearish_structure_weakening = (
            1.0
            -
            bearish_structure_norm
        )

        bearish_exhaustion = (
            0.40 * bearish_length_component
            +
            0.20 * body_contracting
            +
            0.20 * range_contracting
            +
            0.20 * bearish_structure_weakening
        )

        bearish_exhaustion = (
            bearish_exhaustion
            * bearish.astype(np.float64)
        ).clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "BearishExhaustion",
            bearish_exhaustion,
            dtype=self._config.float_dtype,
        )

        #######################################################################
        # Reversal pressure
        #######################################################################

        bullish_reversal_strength = (
            bearish_to_bullish_reversal.astype(np.float64)
            *
            (
                0.5
                +
                0.5
                * utils.signed_tanh(
                    ended_bearish_streak, 3
                )
            )
        )

        bearish_reversal_strength = (
            bullish_to_bearish_reversal.astype(np.float64)
            *
            (
                0.5
                +
                0.5
                * utils.signed_tanh(
                    ended_bullish_streak, 3
                )
            )
        )

        reversal_pressure = (
            bullish_reversal_strength
            -
            bearish_reversal_strength
        ).clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "ReversalPressure",
            reversal_pressure,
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

            bullish_structure = self._get_feature(df, "RisingStructure")
            
            bullish_structure_ratio = self._rolling_ratio(
                bullish_structure,
                window,
            )

            bearish_structure = self._get_feature(df, "FallingStructure")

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
                positive=internal_cache.body_expanding,
                negative=internal_cache.body_contracting,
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
                positive=internal_cache.range_expanding,
                negative=internal_cache.range_contracting,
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
            np.float64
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
