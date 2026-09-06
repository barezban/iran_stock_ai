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
    validate_positive_integer,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class GapConfig:
    """
    Configuration for GapFeatures.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    strict_range_validation: bool = False
    feature_prefix: str = "GAP"

    frequency_window: int = 5
    frequency_min_periods: int = 1
    short_mean_window: int = 5
    short_mean_min_periods: int = 2
    long_mean_window: int = 20
    long_mean_min_periods: int = 5
    zscore_window: int = 20
    zscore_min_periods: int = 5
    abnormality_window: int = 20
    abnormality_min_periods: int = 5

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

        window_pairs = (
            ("frequency", self.frequency_window, self.frequency_min_periods),
            ("short_mean", self.short_mean_window, self.short_mean_min_periods),
            ("long_mean", self.long_mean_window, self.long_mean_min_periods),
            ("zscore", self.zscore_window, self.zscore_min_periods),
            (
                "abnormality",
                self.abnormality_window,
                self.abnormality_min_periods,
            ),
        )
        for name, window, min_periods in window_pairs:
            validated_window = validate_positive_integer(f"{name}_window", window)
            validated_minimum = validate_positive_integer(
                f"{name}_min_periods", min_periods
            )
            if validated_minimum > validated_window:
                raise ValueError(
                    f"{name}_min_periods must be at most {name}_window."
                )
        if self.short_mean_window >= self.long_mean_window:
            raise ValueError(
                "short_mean_window must be less than long_mean_window."
            )
        if self.zscore_min_periods < 2:
            raise ValueError("zscore_min_periods must be at least 2.")

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

###############################################################################
# Feature Generator
###############################################################################

class GapFeatures(BaseFeatureGenerator):
    """
    Generate price-gap features.

    A price gap describes the relationship between the current
    candle and the previous candle.

    Features include:
        - open gap relative to previous close
        - full gap above/below previous candle
        - gap size normalized by price
        - gap size normalized by previous range
        - gap direction
        - gap fill percentage
        - gap rejection
        - gap continuation
        - multi-day gap behavior
        - gap frequency
        - gap z-score

    Notes
    -----
    Only present and historical information is used.
    No future information is introduced.
    """

    def __init__(
            self,
            config: GapConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, GapConfig)
        
        metadata = FeatureMetadata(
            name="GapFeatures",
            category="gap",
            description="Gap feature generator.",
            feature_prefix=self._config.feature_prefix,
        )
        
        super().__init__(
            metadata=metadata, 
            configuration=self._config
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

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._gap_features(data, external_cache)
        data = self.flush_feature_batch(data, continue_batch=True)

        data = self._gap_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ####################################################################
    # Gap features: 32 columns across 23 feature groups
    ####################################################################

    def _gap_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        h = cache.high
        c = cache.close
        o = cache.open
        l = cache.low  # noqa: E741

        prev_h = cache.previous_high
        prev_l = cache.previous_low
        prev_c = cache.previous_close

        prev_range = prev_h - prev_l

        safe_prev_close = prev_c.replace(0, np.nan)
        safe_prev_range = prev_range.replace(0, np.nan)

        ################################################################
        # 1. Basic opening gap
        #
        # Positive:
        # today's open above yesterday's close.
        #
        # Negative:
        # today's open below yesterday's close.
        # ################################################################

        open_gap = o - prev_c

        open_gap_pct = open_gap / safe_prev_close

        self._add_feature(
            df,
            "OpenGap",
            open_gap,
        )

        self._add_feature(
            df,
            "OpenGapPct",
            open_gap_pct,
            valid_range=(-1.0, None),
        )

        self._add_feature(
            df,
            "AbsOpenGapPct",
            open_gap_pct.abs(),
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 2. Gap direction
        # ==========================================================

        gap_up = self._binary_state(open_gap > 0, open_gap)
        gap_down = self._binary_state(open_gap < 0, open_gap)

        self._add_feature(
            df,
            "GapUp",
            gap_up,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "GapDown",
            gap_down,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 3. Gap relative to previous candle range
        #
        # Useful because a 2% gap may be huge for a low-volatility
        # stock but insignificant for a highly volatile stock.
        # ==========================================================

        self._add_feature(
            df,
            "OpenGapVsPrevRange",
            open_gap / safe_prev_range,
        )

        self._add_feature(
            df,
            "AbsOpenGapVsPrevRange",
            open_gap.abs() / safe_prev_range,
            valid_range=(0.0, None),
        )

        ################################################################
        # 4. True / full gap
        #
        # Full gap up:
        # today's LOW > yesterday's HIGH
        #
        # Full gap down:
        # today's HIGH < yesterday's LOW
        ################################################################

        full_gap_up = self._binary_state(l > prev_h, l, prev_h)
        full_gap_down = self._binary_state(h < prev_l, h, prev_l)

        self._add_feature(
            df=df,
            name="FullGapUp",
            values=full_gap_up,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        self._add_feature(
            df=df,
            name="FullGapDown",
            values=full_gap_down,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 5. Full gap magnitude
        # ==========================================================

        gap_above_prev_high = (l - prev_h).clip(lower=0)

        gap_below_prev_low = (prev_l - h).clip(lower=0)

        self._add_feature(
            df,
            "FullGapUpPct",
            gap_above_prev_high / safe_prev_close,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "FullGapDownPct",
            gap_below_prev_low / safe_prev_close,
            valid_range=(0.0, None),
        )

        ################################################################
        # 6. Opening location relative to previous candle
        #
        # 0   = at previous low
        # 1   = at previous high
        # >1  = above previous high
        # <0  = below previous low
        # ################################################################

        self._add_feature(
            df=df,
            name="OpenVsPrevRangeLocation",
            values= (o - prev_l) / safe_prev_range
        )

        # ==========================================================
        # 7. Close location relative to previous candle
        # ==========================================================

        self._add_feature(
            df=df,
            name="CloseVsPrevRangeLocation",
            values=(c - prev_l) / safe_prev_range,
        )

        # ==========================================================
        # 8. Gap fill
        #
        # Gap-up example:
        #
        # Prev close = 100
        # Today open = 105
        #
        # If today's low reaches 102.5:
        # 50% of the opening gap was filled.
        #
        # Gap-down uses today's high analogously.
        # ==========================================================

        gap_abs = open_gap.abs().replace(
            0,
            np.nan,
        )

        gap_up_fill = (o - l) / gap_abs

        gap_down_fill = (h - o) / gap_abs

        gap_fill = pd.Series(
            np.nan,
            index=df.index,
            dtype="float64",
        )

        gap_fill.loc[open_gap > 0] = gap_up_fill.loc[open_gap > 0]

        gap_fill.loc[open_gap < 0] = gap_down_fill.loc[open_gap < 0]

        # 0 = no fill
        # 1 = fully filled
        # >1 has no additional meaning for this feature,
        # so clip it.
        gap_fill = gap_fill.clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "GapFillPct",
            gap_fill,
            normalized=True,
        )

        # ==========================================================
        # 9. Gap remained open
        #
        # 1 means the price never returned to previous close
        # during the current candle.
        # ==========================================================

        gap_up_unfilled = (open_gap > 0) & (l > prev_c)

        gap_down_unfilled = (open_gap < 0) & (h < prev_c)

        gap_unfilled = self._binary_state(
            gap_up_unfilled | gap_down_unfilled, open_gap, l, h, prev_c
        )

        self._add_feature(
            df,
            "GapUnfilled",
            gap_unfilled,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 10. Gap fully filled
        # ==========================================================

        gap_up_filled = (open_gap > 0) & (l <= prev_c)

        gap_down_filled = (open_gap < 0) & (h >= prev_c)

        gap_fully_filled = self._binary_state(
            gap_up_filled | gap_down_filled, open_gap, l, h, prev_c
        )

        self._add_feature(
            df,
            "GapFullyFilled",
            gap_fully_filled,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        ################################################################
        # 11. Gap continuation
        #
        # Did the candle close farther in the direction of the gap?
        #
        # Gap up:
        # close > open
        #
        # Gap down:
        # close < open
        ################################################################

        candle_return = c - o

        close_gap_continuation = self._binary_state((
            ((open_gap > 0) & (candle_return > 0)) | ((open_gap < 0) & (candle_return < 0))
        ), open_gap, candle_return)

        self._add_feature(
            df=df,
            name="CloseGapContinuation",
            values=close_gap_continuation,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 12. Gap rejection
        #
        # Gap exists, but candle closes in the opposite direction.
        # ==========================================================

        gap_rejection = self._binary_state((
            ((open_gap > 0) & (candle_return < 0)) | ((open_gap < 0) & (candle_return > 0))
        ), open_gap, candle_return)

        self._add_feature(
            df=df,
            name="GapRejection",
            values=gap_rejection,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 13. Signed gap continuation strength
        #
        # Example:
        #
        # positive gap + bullish intraday move -> positive
        # negative gap + bearish intraday move -> positive
        #
        # negative values indicate rejection.
        # ==========================================================

        intraday_return = (c - o) / o.replace(0, np.nan)

        gap_sign = np.sign(open_gap)

        continuation_strength = gap_sign * intraday_return

        self._add_feature(
            df,
            "GapContinuationStrength",
            continuation_strength,
        )

        # ==========================================================
        # 14. Close relative to previous close
        #
        # Useful for distinguishing:
        #
        # gap up + strong close
        # gap up + complete reversal
        # ==========================================================

        close_vs_prev_close = (c - prev_c) / safe_prev_close

        self._add_feature(
            df,
            "CloseVsPrevClose",
            close_vs_prev_close,
        )

        # ==========================================================
        # 15. Gap retention
        #
        # How much of the initial opening gap survives by close?
        #
        # Example:
        #
        # prev close = 100
        # open       = 105
        # close      = 104
        #
        # retention = 4 / 5 = 0.8
        # ==========================================================

        gap_retention = (c - prev_c) / open_gap.replace(0, np.nan)

        self._add_feature(
            df,
            "GapRetention",
            gap_retention,
        )

        # ==========================================================
        # 16. Same-direction consecutive gaps
        # ==========================================================

        gap_direction = pd.Series(
            np.sign(open_gap),
            index=df.index,
        )

        previous_gap_direction = gap_direction.shift(1)

        same_gap_direction = self._binary_state(
            (gap_direction != 0) & (gap_direction == previous_gap_direction),
            gap_direction,
            previous_gap_direction,
        )

        self._add_feature(
            df,
            "ConsecutiveSameDirectionGap",
            same_gap_direction,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 17. Gap reversal relative to previous day's gap
        # ==========================================================

        gap_direction_reversal = self._binary_state((
            (gap_direction != 0)
            & (previous_gap_direction != 0)
            & (gap_direction != previous_gap_direction)
        ), gap_direction, previous_gap_direction)

        self._add_feature(
            df,
            "GapDirectionReversal",
            gap_direction_reversal,
            dtype=self._config.float_dtype,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 18. Rolling gap frequency
        # ==========================================================

        has_gap = self._binary_state(open_gap.abs() > 0, open_gap)

        gap_up_float = gap_up

        gap_down_float = gap_down

        self._add_feature(
            df,
            f"GapFrequency{self._config.frequency_window}",
            has_gap.rolling(
                self._config.frequency_window,
                min_periods=self._config.frequency_min_periods,
            ).mean(),
            normalized=True,
        )

        self._add_feature(
            df,
            f"GapUpFrequency{self._config.frequency_window}",
            gap_up_float.rolling(
                self._config.frequency_window,
                min_periods=self._config.frequency_min_periods,
            ).mean(),
            normalized=True,
        )

        self._add_feature(
            df,
            f"GapDownFrequency{self._config.frequency_window}",
            gap_down_float.rolling(
                self._config.frequency_window,
                min_periods=self._config.frequency_min_periods,
            ).mean(),
            normalized=True,
        )

        # ==========================================================
        # 19. Rolling mean absolute gap
        # ==========================================================

        abs_gap_pct = open_gap_pct.abs()

        self._add_feature(
            df,
            f"MeanAbsGapPct{self._config.short_mean_window}",
            abs_gap_pct.rolling(
                self._config.short_mean_window,
                min_periods=self._config.short_mean_min_periods,
            ).mean(),
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            f"MeanAbsGapPct{self._config.long_mean_window}",
            abs_gap_pct.rolling(
                self._config.long_mean_window,
                min_periods=self._config.long_mean_min_periods,
            ).mean(),
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 20. Gap size relative to recent gaps
        # ==========================================================

        rolling_gap_mean = open_gap_pct.rolling(
            self._config.zscore_window,
            min_periods=self._config.zscore_min_periods,
        ).mean()

        rolling_gap_std = open_gap_pct.rolling(
            self._config.zscore_window,
            min_periods=self._config.zscore_min_periods,
        ).std(ddof=0)

        gap_zscore = (open_gap_pct - rolling_gap_mean) / rolling_gap_std.replace(
            0, np.nan
        )

        self._add_feature(
            df,
            f"GapZScore{self._config.zscore_window}",
            gap_zscore,
        )

        # ==========================================================
        # 21. Absolute gap abnormality
        # ==========================================================

        rolling_abs_gap = abs_gap_pct.rolling(
            self._config.abnormality_window,
            min_periods=self._config.abnormality_min_periods,
        ).mean()

        gap_abnormality = abs_gap_pct / rolling_abs_gap.replace(0, np.nan)

        self._add_feature(
            df,
            f"GapAbnormality{self._config.abnormality_window}",
            gap_abnormality,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 22. Gap versus candle body
        # ==========================================================

        body = (c - o).abs()

        gap_vs_body = open_gap.abs() / body.replace(0, np.nan)

        self._add_feature(
            df,
            "GapVsBody",
            gap_vs_body,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 23. Gap versus current candle range
        # ==========================================================

        current_range = (h - l).replace(0, np.nan)

        self._add_feature(
            df,
            "GapVsCurrentRange",
            open_gap.abs() / current_range,
            valid_range=(0.0, None),
        )

        return df


    def _gap_intelligence(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate a single composite gap signal score.

        The score combines:
            - Direction (bullish/bearish)
            - Magnitude (size of gap relative to price)
            - Fill percentage (less fill = stronger signal)
            - Intraday continuation (move in gap direction)

        Returns:
            pd.DataFrame: df with added 'GapSignalScore' column.
        """
        # Retrieve required features
        open_gap_pct = self._get_feature(df, "OpenGapPct")
        gap_continuation = self._get_feature(df, "GapContinuationStrength")
        gap_fill = self._get_feature(df, "GapFillPct")

        # Initialize score with 0.0 (neutral)
        score = pd.Series(0.0, index=df.index, dtype=np.float64)

        # Only compute where a gap exists
        valid = open_gap_pct.notna() & (open_gap_pct != 0.0)
        if valid.any():
            direction = np.sign(open_gap_pct.loc[valid])           # +1 or -1
            magnitude = np.abs(open_gap_pct.loc[valid])            # size
            fill_penalty = 1.0 - gap_fill.loc[valid].fillna(0.0)   # unfilled = higher
            cont_boost = 1.0 + np.abs(gap_continuation.loc[valid].fillna(0.0))

            raw = direction * magnitude * fill_penalty * cont_boost
            score.loc[valid] = np.tanh(raw * 2.0)  # scale factor to keep reasonable range

        self._add_feature(
            df=df,
            name="GapSignalScore",
            values=score,
            normalized=True,
            valid_range=(-1.0, 1.0)
        )

        return df
