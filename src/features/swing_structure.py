from __future__ import annotations

from dataclasses import dataclass

from typing import Literal, Optional

import numpy as np
import pandas as pd

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .causality import confirmed_pivot

from .configuration import (
    SUPPORTED_FLOAT_DTYPES,
    resolve_feature_config,
    validate_common_config,
    validate_non_negative_float,
    validate_non_blank,
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class SwingStructureConfig:
    """
    Configuration for SwingStructureFeatures.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    strict_range_validation: bool = False
    feature_prefix: str = "SS"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    swing_windows: tuple[int, ...] = (3, 5, 10, 20)
    range_pattern_windows: tuple[int, ...] = (4, 7)
    double_pattern_tolerance: float = 0.02

    # Advanced features parameters
    amplitude_atr_window: int = 14
    swing_frequency_windows: tuple[int, ...] = (10, 20)
    trendline_swing_count: int = 3
    acceleration_short_swings: int = 3
    acceleration_long_swings: int = 5

    def __post_init__(self) -> None:
        validate_common_config(self)
        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")
        try:
            float_dtype = np.dtype(self.float_dtype).name
        except TypeError as cause:
            raise TypeError(
                "float_dtype must identify a NumPy floating dtype."
            ) from cause
        if float_dtype not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        object.__setattr__(
            self,
            "swing_windows",
            validate_windows("swing_windows", getattr(self, "swing_windows")),
        )
        object.__setattr__(
            self,
            "range_pattern_windows",
            validate_windows(
                "range_pattern_windows",
                self.range_pattern_windows,
            ),
        )
        double_pattern_tolerance = validate_non_negative_float(
            "double_pattern_tolerance",
            self.double_pattern_tolerance,
        )
        if double_pattern_tolerance > 1.0:
            raise ValueError("double_pattern_tolerance must be at most 1.0.")
        object.__setattr__(
            self,
            "double_pattern_tolerance",
            double_pattern_tolerance,
        )

###############################################################################
# Feature Generator
###############################################################################

class SwingStructureFeatures(BaseFeatureGenerator):
    """
    Production-quality swin structure feature generator.
    Generate causal swing and market-structure features.

    Feature families
    ----------------
    - inside / outside bars
    - higher-high / lower-low structural states
    - causally confirmed pivot highs / lows
    - trailing high breakouts / low breakdowns
    - bars since latest swing high / low
    - distance to latest swing high / low
    - higher swing highs / lower swing highs
    - higher swing lows / lower swing lows
    - structural trend state
    - structure-break features
    - swing amplitude
    - swing position
    - swing age
    - compression / expansion structure
    - local double-top / double-bottom proximity
    - NR4 / NR7 narrow-range patterns


    Causality
    ---------
    Classical centered fractal pivots require future candles and
    therefore introduce leakage if assigned to their original pivot
    timestamp.

    A symmetric pivot candidate is emitted only on the candle where its right
    neighborhood has become fully observable. Its original price level is
    retained for downstream structure calculations. Separate trailing breakout
    features describe current highs/lows crossing prior rolling boundaries.

    No future observations are used.

    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
        self,
        config: SwingStructureConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, SwingStructureConfig)
        
        metadata = FeatureMetadata(
            name="SwingStructureFeatures",
            category="swing structure",
            description="Swing Structure feature generator.",
            feature_prefix=self._config.feature_prefix,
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
        # Feature generation
        #######################################################################

        data = self._swing_features(data, external_cache)
        data = self.flush_feature_batch(data, continue_batch=True)

        data = self._swing_advanced_features(data, external_cache)
        data = self.flush_feature_batch(data, continue_batch=True)

        data = self._swing_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ####################################################################
    # Utility Functions
    ####################################################################

    @staticmethod
    def _pivot(
        series: pd.Series,
        window: int,
        mode: Literal["high", "low"],
    ) -> pd.Series:
        """
        Detect confirmed pivot highs or lows without look-ahead leakage.

        Parameters
        ----------
        series : price series
        window : bars on each side of the candidate pivot
        mode   : "high" or "low"

        Notes
        -----
        A candidate at ``t - window`` is emitted at row ``t``, only after all
        right-side observations needed for confirmation have occurred. The
        signal is therefore safe for decisions made at row ``t``.
        """
        return confirmed_pivot(series, window, mode)

    @staticmethod
    def _available_flag(
        condition: pd.Series,
        available: pd.Series,
    ) -> pd.Series:
        """Return a numeric event flag while preserving unavailable history."""
        return condition.astype(np.float64).where(available.astype(bool))

    @staticmethod
    def _ordered_swing_range(
        swing_high: pd.Series,
        swing_low: pd.Series,
    ) -> pd.Series:
        """Return a positive active swing range or missing for invalid pairs."""
        raw_range = swing_high - swing_low
        return raw_range.where(
            swing_high.notna() & swing_low.notna() & raw_range.gt(0.0)
        )

    ####################################################################
    # Swing Structure Features
    ####################################################################

    def _swing_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate causal swing and market-structure features.

        Feature families
        ----------------
        - inside / outside bars
        - higher-high / lower-low structural states
        - causally confirmed pivot highs / lows
        - trailing high breakouts / low breakdowns
        - bars since latest swing high / low
        - distance to latest swing high / low
        - higher swing highs / lower swing highs
        - higher swing lows / lower swing lows
        - structural trend state
        - structure-break features
        - swing amplitude
        - swing position
        - swing age
        - compression / expansion structure
        - local double-top / double-bottom proximity
        - NR4 / NR7 narrow-range patterns

        Causality
        ---------
        Classical centered fractal pivots require future candles and
        therefore introduce leakage if assigned to their original pivot
        timestamp.

        A symmetric pivot candidate is emitted only on the candle where its
        right neighborhood has become fully observable. Its original price
        level is retained for downstream structure calculations. Separate
        trailing breakout features describe current highs/lows crossing prior
        rolling boundaries.

        No future observations are used.
        """

        o = cache.open
        h = cache.high
        l = cache.low  # noqa: E741
        c = cache.close

        prev_h = cache.previous_high
        prev_l = cache.previous_low

        safe_close = cache.safe_close

        candle_range = h - l
        safe_candle_range = candle_range.replace(0, np.nan)

        # ==========================================================
        # 1. Inside / outside bars
        # ==========================================================

        inside_bar = (h <= prev_h) & (l >= prev_l)

        outside_bar = (h > prev_h) & (l < prev_l)

        previous_bar_available = prev_h.notna() & prev_l.notna()

        self._add_feature(
            df,
            "InsideBar",
            self._available_flag(inside_bar, previous_bar_available),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "OutsideBar",
            self._available_flag(outside_bar, previous_bar_available),
            valid_range=(0, 1),
        )

        # ==========================================================
        # 2. Bullish / bearish outside bars
        # ==========================================================

        bullish_outside = outside_bar & (c > o)

        bearish_outside = outside_bar & (c < o)

        self._add_feature(
            df,
            "BullishOutsideBar",
            self._available_flag(bullish_outside, previous_bar_available),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishOutsideBar",
            self._available_flag(bearish_outside, previous_bar_available),
            valid_range=(0, 1),
        )

        # ==========================================================
        # 3. Inside-bar streak
        # ==========================================================

        inside_streak = utils.consecutive_true_count(inside_bar)
        inside_streak = inside_streak.astype(np.float64).where(previous_bar_available)

        self._add_feature(
            df,
            "InsideBarStreak",
            inside_streak,
            valid_range=(0, None),
        )

        # ==========================================================
        # 4. Structural candle classification
        #
        # +2 = HH + HL
        # +1 = HH only
        #  0 = mixed / unchanged
        # -1 = LL only
        # -2 = LH + LL
        # ==========================================================

        higher_high = h > prev_h
        lower_high = h < prev_h

        higher_low = l > prev_l
        lower_low = l < prev_l

        structure_state = pd.Series(
            np.nan,
            index=df.index,
            dtype=np.float64,
        )

        bullish_structure = higher_high & higher_low
        bearish_structure = lower_high & lower_low

        # A higher high accompanied by a lower low is an outside bar, not an
        # unambiguously bullish or bearish structure.  Keep such mixed candles
        # neutral instead of allowing sequential assignments to overwrite one
        # another.  The one-sided states apply only when the opposite endpoint
        # is unchanged.
        higher_high_only = higher_high & ~(higher_low | lower_low)
        lower_low_only = lower_low & ~(higher_high | lower_high)

        structure_state.loc[previous_bar_available] = 0.0
        structure_state.loc[bullish_structure & previous_bar_available] = 2
        structure_state.loc[higher_high_only & previous_bar_available] = 1
        structure_state.loc[lower_low_only & previous_bar_available] = -1
        structure_state.loc[bearish_structure & previous_bar_available] = -2

        self._add_feature(
            df,
            "StructureState",
            structure_state,
            valid_range=(-2, 2),
        )

        # ==========================================================
        # 5. Structural persistence
        # ==========================================================

        positive_structure = structure_state > 0

        negative_structure = structure_state < 0

        positive_streak = utils.consecutive_true_count(positive_structure)
        positive_streak = positive_streak.astype(np.float64).where(
            previous_bar_available
        )
        negative_streak = utils.consecutive_true_count(negative_structure)
        negative_streak = negative_streak.astype(np.float64).where(
            previous_bar_available
        )

        self._add_feature(
            df,
            "PositiveStructureStreak",
            positive_streak,
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "NegativeStructureStreak",
            negative_streak,
            valid_range=(0, None),
        )

        # ==========================================================
        # 6. Confirmed pivots and trailing boundary breaks
        #
        # Multiple sensitivities are useful.
        # ==========================================================

        swing_windows = self._config.swing_windows

        pivot_high_flags: dict[int, pd.Series] = {}
        pivot_low_flags: dict[int, pd.Series] = {}
        detected_pivot_high_prices: dict[int, pd.Series] = {}
        detected_pivot_low_prices: dict[int, pd.Series] = {}

        for window in swing_windows:
            prior_high = (
                h.shift(1)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .max()
            )

            prior_low = (
                l.shift(1)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .min()
            )

            high_breakout = h > prior_high
            low_breakdown = l < prior_low
            trailing_boundary_available = prior_high.notna() & prior_low.notna()

            # Symmetric pivots are emitted on their confirmation candle.  The
            # corresponding level belongs to the candidate ``window`` bars in
            # the past, so retain that price rather than the confirmation-bar
            # High/Low for all downstream swing-level calculations.
            pivot_high = self._pivot(h, window, "high").astype(bool)
            pivot_low = self._pivot(l, window, "low").astype(bool)
            detected_pivot_high = h.shift(window).where(pivot_high)
            detected_pivot_low = l.shift(window).where(pivot_low)
            pivot_available = pd.Series(
                np.arange(len(df)) >= 2 * window,
                index=df.index,
            )

            pivot_high_flags[window] = pivot_high
            pivot_low_flags[window] = pivot_low
            detected_pivot_high_prices[window] = detected_pivot_high
            detected_pivot_low_prices[window] = detected_pivot_low

            self._add_feature(
                df,
                "PivotHigh",
                self._available_flag(pivot_high, pivot_available),
                postfix=str(window),
                valid_range=(0, 1),
            )

            # Preserve the configurable-prefix API used by early pipelines;
            # the canonical SS_* schema intentionally uses PivotHigh/PivotLow.
            if self._config.feature_prefix != "SS":
                self._add_feature(
                    df,
                    "SwingHigh",
                    self._available_flag(pivot_high, pivot_available),
                    postfix=str(window),
                    valid_range=(0, 1),
                )

            self._add_feature(
                df,
                "PivotLow",
                self._available_flag(pivot_low, pivot_available),
                postfix=str(window),
                valid_range=(0, 1),
            )

            if self._config.feature_prefix != "SS":
                self._add_feature(
                    df,
                    "SwingLow",
                    self._available_flag(pivot_low, pivot_available),
                    postfix=str(window),
                    valid_range=(0, 1),
                )

            self._add_feature(
                df,
                "TrailingHighBreakout",
                self._available_flag(high_breakout, trailing_boundary_available),
                postfix=str(window),
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "TrailingLowBreakdown",
                self._available_flag(low_breakdown, trailing_boundary_available),
                postfix=str(window),
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "PivotHighPrice",
                detected_pivot_high,
                postfix=str(window)
            )

            self._add_feature(
                df,
                "PivotLowPrice",
                detected_pivot_low,
                postfix=str(window)
            )

            # ------------------------------------------------------
            # Break magnitude
            # ------------------------------------------------------

            high_breakout_pct = (
                (h - prior_high) / prior_high.replace(0, np.nan)
            ).where(high_breakout)

            low_breakdown_pct = (
                (prior_low - l) / prior_low.replace(0, np.nan)
            ).where(low_breakdown)

            self._add_feature(
                df,
                "TrailingHighBreakoutPct",
                high_breakout_pct,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            self._add_feature(
                df,
                "TrailingLowBreakdownPct",
                low_breakdown_pct,
                postfix=str(window),
                valid_range=(0.0, None),
            )

        # ==========================================================
        # 7. Latest significant swing levels
        #
        # Use the first configured swing window as the primary local swing.
        # ``SwingStructureConfig`` validates and normalizes this sequence, so
        # this block remains compatible with custom configurations such as
        # ``swing_windows=(2,)`` or ``swing_windows=(2, 4)``.
        # ==========================================================

        primary_window = swing_windows[0]

        swing_high = pivot_high_flags[primary_window]

        swing_low = pivot_low_flags[primary_window]

        # Price at each detected swing.
        detected_high_price = detected_pivot_high_prices[primary_window]

        detected_low_price = detected_pivot_low_prices[primary_window]

        # Most recently known swing levels.
        latest_swing_high = detected_high_price.ffill()

        latest_swing_low = detected_low_price.ffill()

        # ----------------------------------------------------------
        # Important:
        #
        # Current candle can itself establish a new swing. For
        # "distance to previous swing" we therefore shift by one.
        # ----------------------------------------------------------

        previous_swing_high = latest_swing_high.shift(1)

        previous_swing_low = latest_swing_low.shift(1)

        # ==========================================================
        # 8. Distance to latest previous swing high
        # ==========================================================

        distance_to_swing_high = (previous_swing_high - c) / safe_close

        distance_to_swing_low = (c - previous_swing_low) / safe_close

        self._add_feature(
            df,
            "DistanceToLastSwingHigh",
            distance_to_swing_high,
        )

        self._add_feature(
            df,
            "DistanceToLastSwingLow",
            distance_to_swing_low,
        )

        # ==========================================================
        # 9. Position between most recent swings
        # ==========================================================

        latest_swing_range = self._ordered_swing_range(
            previous_swing_high,
            previous_swing_low,
        )

        swing_position = (c - previous_swing_low) / latest_swing_range.replace(
            0,
            np.nan,
        )

        # Do not clip because price may legitimately break
        # outside the previous swing interval.
        self._add_feature(
            df,
            "LastSwingRangePosition",
            swing_position,
        )

        # ==========================================================
        # 10. Swing range relative to price
        # ==========================================================

        self._add_feature(
            df,
            "LastSwingRangePct",
            latest_swing_range / safe_close,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 11. Bars since swing high / low
        # ==========================================================

        bars_since_high = utils.bars_since_event(swing_high)

        bars_since_low = utils.bars_since_event(swing_low)

        self._add_feature(
            df,
            "BarsSinceSwingHigh",
            bars_since_high,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "BarsSinceSwingLow",
            bars_since_low,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 12. Which swing happened most recently?
        #
        # +1 = most recent event was swing low
        # -1 = most recent event was swing high
        #  0 = same/unknown
        #
        # A recent swing low can be relevant for bullish-entry
        # detection.
        # ==========================================================

        recent_swing_direction = pd.Series(
            np.nan,
            index=df.index,
            dtype=np.float64,
        )

        swing_direction_available = bars_since_high.notna() & bars_since_low.notna()
        recent_swing_direction.loc[swing_direction_available] = 0.0

        recent_swing_direction.loc[bars_since_low < bars_since_high] = 1

        recent_swing_direction.loc[bars_since_high < bars_since_low] = -1

        self._add_feature(
            df,
            "RecentSwingDirection",
            recent_swing_direction,
            valid_range=(-1, 1),
        )

        # ==========================================================
        # 13. Relative swing age
        # ==========================================================

        swing_age_sum = (bars_since_high + bars_since_low).replace(0, np.nan)

        relative_swing_age = (bars_since_low - bars_since_high) / swing_age_sum

        self._add_feature(
            df,
            "RelativeSwingAge",
            relative_swing_age,
            valid_range=(-1.0, 1.0),
        )

        # ==========================================================
        # 14. Higher/lower swing highs
        #
        # Compare each newly detected swing with the prior detected
        # swing level.
        # ==========================================================

        prior_detected_swing_high = detected_high_price.ffill().shift(1)

        prior_detected_swing_low = detected_low_price.ffill().shift(1)

        higher_swing_high = swing_high & (
            detected_high_price > prior_detected_swing_high
        )

        lower_swing_high = swing_high & (
            detected_high_price < prior_detected_swing_high
        )

        higher_swing_low = swing_low & (
            detected_low_price > prior_detected_swing_low
        )

        lower_swing_low = swing_low & (
            detected_low_price < prior_detected_swing_low
        )

        swing_high_comparison_available = prior_detected_swing_high.notna()
        swing_low_comparison_available = prior_detected_swing_low.notna()

        self._add_feature(
            df,
            "HigherSwingHigh",
            self._available_flag(
                higher_swing_high,
                swing_high_comparison_available,
            ),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerSwingHigh",
            self._available_flag(
                lower_swing_high,
                swing_high_comparison_available,
            ),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherSwingLow",
            self._available_flag(
                higher_swing_low,
                swing_low_comparison_available,
            ),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerSwingLow",
            self._available_flag(
                lower_swing_low,
                swing_low_comparison_available,
            ),
            valid_range=(0, 1),
        )

        # ==========================================================
        # 15. Break of structure
        #
        # Close breaking previous established swing high / low.
        # ==========================================================

        bullish_bos = c > previous_swing_high

        bearish_bos = c < previous_swing_low

        self._add_feature(
            df,
            "BullishBreakOfStructure",
            self._available_flag(bullish_bos, previous_swing_high.notna()),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishBreakOfStructure",
            self._available_flag(bearish_bos, previous_swing_low.notna()),
            valid_range=(0, 1),
        )

        # ==========================================================
        # 16. Break-of-structure magnitude
        # ==========================================================

        bullish_bos_strength = (
            (c - previous_swing_high)
            / previous_swing_high.replace(
                0,
                np.nan,
            )
        ).clip(lower=0)

        bearish_bos_strength = (
            (previous_swing_low - c)
            / previous_swing_low.replace(
                0,
                np.nan,
            )
        ).clip(lower=0)

        self._add_feature(
            df,
            "BullishBOSStrength",
            bullish_bos_strength,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "BearishBOSStrength",
            bearish_bos_strength,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 17. Swing rejection
        #
        # Price trades beyond previous swing but closes back inside.
        # ==========================================================

        swing_high_rejection = (h > previous_swing_high) & (c <= previous_swing_high)

        swing_low_rejection = (l < previous_swing_low) & (c >= previous_swing_low)

        self._add_feature(
            df,
            "SwingHighRejection",
            self._available_flag(
                swing_high_rejection,
                previous_swing_high.notna(),
            ),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "SwingLowRejection",
            self._available_flag(
                swing_low_rejection,
                previous_swing_low.notna(),
            ),
            valid_range=(0, 1),
        )

        # ==========================================================
        # 18. Swing rejection strength
        # ==========================================================

        high_rejection_strength = ((h - c) / safe_candle_range).where(
            swing_high_rejection
        )

        low_rejection_strength = ((c - l) / safe_candle_range).where(
            swing_low_rejection
        )

        self._add_feature(
            df,
            "SwingHighRejectionStrength",
            high_rejection_strength,
            normalized=True,
        )

        self._add_feature(
            df,
            "SwingLowRejectionStrength",
            low_rejection_strength,
            normalized=True,
        )

        # ==========================================================
        # 19. Double-top / double-bottom proximity
        #
        # Continuous proximity is preferable to only binary flags.
        # ==========================================================

        high_proximity = (
            h - prior_detected_swing_high
        ).abs() / prior_detected_swing_high.replace(
            0,
            np.nan,
        )

        low_proximity = (
            l - prior_detected_swing_low
        ).abs() / prior_detected_swing_low.replace(
            0,
            np.nan,
        )

        self._add_feature(
            df,
            "PriorSwingHighProximity",
            high_proximity,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "PriorSwingLowProximity",
            low_proximity,
            valid_range=(0.0, None),
        )

        # Binary versions at the configured relative-price tolerance.
        potential_double_top = (
            high_proximity <= self._config.double_pattern_tolerance
        )

        potential_double_bottom = (
            low_proximity <= self._config.double_pattern_tolerance
        )

        self._add_feature(
            df,
            "PotentialDoubleTop",
            self._available_flag(potential_double_top, high_proximity.notna()),
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "PotentialDoubleBottom",
            self._available_flag(potential_double_bottom, low_proximity.notna()),
            valid_range=(0, 1),
        )

        # ==========================================================
        # 20. Narrow-range patterns NR4 / NR7
        #
        # Today's range is smallest in previous N candles including
        # today.
        # ==========================================================

        for window in self._config.range_pattern_windows:
            rolling_min_range = candle_range.rolling(
                window=window,
                min_periods=window,
            ).min()

            narrow_range = candle_range <= rolling_min_range

            self._add_feature(
                df,
                "NR",
                self._available_flag(narrow_range, rolling_min_range.notna()),
                postfix=str(window),
                valid_range=(0, 1),
            )

        # ==========================================================
        # 21. Wide-range bar
        #
        # Largest range in trailing window.
        # ==========================================================

        for window in self._config.range_pattern_windows:
            rolling_max_range = candle_range.rolling(
                window=window,
                min_periods=window,
            ).max()

            wide_range = candle_range >= rolling_max_range

            self._add_feature(
                df,
                "WideRange",
                self._available_flag(wide_range, rolling_max_range.notna()),
                postfix=str(window),
                valid_range=(0, 1),
            )

        # ==========================================================
        # 22. Inside-bar compression depth
        #
        # Measures current range relative to parent candle.
        # ==========================================================

        inside_range_ratio = (
            candle_range
            / candle_range.shift(1).replace(
                0,
                np.nan,
            )
        ).where(inside_bar)

        self._add_feature(
            df,
            "InsideBarRangeRatio",
            inside_range_ratio,
            valid_range=(0.0, 1.0),
        )

        # ==========================================================
        # 23. Outside-bar expansion magnitude
        # ==========================================================

        outside_range_ratio = (
            candle_range
            / candle_range.shift(1).replace(
                0,
                np.nan,
            )
        ).where(outside_bar)

        self._add_feature(
            df,
            "OutsideBarRangeRatio",
            outside_range_ratio,
            valid_range=(1.0, None),
        )

        # ==========================================================
        # 24. Swing asymmetry
        #
        # Compare distance to resistance vs support.
        #
        # -1 -> very close to support
        # +1 -> very close to resistance
        # ==========================================================

        up_distance = (previous_swing_high - c).abs()

        down_distance = (c - previous_swing_low).abs()

        total_distance = (up_distance + down_distance).replace(0, np.nan)

        swing_asymmetry = (down_distance - up_distance) / total_distance
        swing_asymmetry = swing_asymmetry.where(latest_swing_range.notna())

        self._add_feature(
            df,
            "SwingAsymmetry",
            swing_asymmetry,
            valid_range=(-1.0, 1.0),
        )

        # ==========================================================
        # 25. Structural recovery setup
        #
        # Recent swing low + price above midpoint of latest swing
        # range + no bearish BOS.
        # ==========================================================

        recovery_setup = (
            (recent_swing_direction == 1) & (swing_position > 0.5) & (~bearish_bos)
        )
        recovery_available = (
            recent_swing_direction.notna()
            & swing_position.notna()
            & previous_swing_low.notna()
        )

        self._add_feature(
            df,
            "StructuralRecoverySetup",
            self._available_flag(recovery_setup, recovery_available),
            valid_range=(0, 1),
        )

        # ==========================================================
        # 26. Structural deterioration setup
        # ==========================================================

        deterioration_setup = (
            (recent_swing_direction == -1) & (swing_position < 0.5) & (~bullish_bos)
        )
        deterioration_available = (
            recent_swing_direction.notna()
            & swing_position.notna()
            & previous_swing_high.notna()
        )

        self._add_feature(
            df,
            "StructuralDeteriorationSetup",
            self._available_flag(deterioration_setup, deterioration_available),
            valid_range=(0, 1),
        )

        return df

    def _swing_advanced_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache
    ) -> pd.DataFrame:
        """
        Generate advanced swing structure features:
            - SwingAmplitudeATR: average swing amplitude normalized by ATR.
            - SwingFrequency: number of swing points in rolling windows.
            - SwingTrendlineBreak: break of trendline through recent swing highs/lows.
            - SwingSlopeAcceleration: slope difference between short/long swing sequences.
            - SwingSymmetryRatio: last up‑swing vs down‑swing height ratio.
        """
        config = self._config
        primary_window = config.swing_windows[0]

        # 1. Compute ATR if not already available (self-contained)
        atr_window = config.amplitude_atr_window
        atr = cache.true_range.ewm(alpha=1.0 / atr_window, adjust=False).mean()
        atr_safe = atr.abs() + EPS

        # 2. Get confirmed swing flags and prices for the primary window
        swing_high = self._get_feature(
            df, "PivotHigh", postfix=str(primary_window)
        ).astype(bool)
        swing_low = self._get_feature(
            df, "PivotLow", postfix=str(primary_window)
        ).astype(bool)
        high_price = self._get_feature(
            df, "PivotHighPrice", postfix=str(primary_window)
        )
        low_price = self._get_feature(df, "PivotLowPrice", postfix=str(primary_window))

        # Helper to get last N swing points (price, index)
        def last_swings(flag_series, price_series, count):
            """Return list of (index, price) for the last `count` True events."""
            indices = flag_series.index[flag_series].tolist()
            if len(indices) < count:
                return []
            # Get the last `count` indices and their corresponding prices
            selected = indices[-count:]
            return [(idx, price_series.loc[idx]) for idx in selected]

        # 3. SwingAmplitudeATR
        # We'll compute amplitude for each swing pair (up and down) and average over the last N swings.
        # We need to detect swing sequences: up swing = low to high, down swing = high to low.
        # We'll collect all swing points in chronological order, then compute heights.
        # Iterate through flags to build sequence of (type, index, price)
        # We can do a single pass over the DataFrame.
        # Simpler: use the flags to get indices and prices, then sort.
        high_indices = df.index[swing_high].tolist()
        low_indices = df.index[swing_low].tolist()
        # Combine into list of (index, type, price)
        events = []
        for idx in high_indices:
            events.append((idx, "high", high_price.loc[idx]))
        for idx in low_indices:
            events.append((idx, "low", low_price.loc[idx]))
        events.sort(key=lambda x: x[0])  # sort by index

        # Build sequence of swings: from low to high (up) and high to low (down)
        # We'll store amplitudes of up and down swings separately
        up_amplitudes = []
        down_amplitudes = []
        if len(events) >= 2:
            # We need alternating types. If first is high, we discard until we get a low.
            # But simpler: we can extract consecutive pairs.
            for i in range(len(events) - 1):
                if events[i][1] == "low" and events[i + 1][1] == "high":
                    up_amp = events[i + 1][2] - events[i][2]
                    up_amplitudes.append(up_amp)
                elif events[i][1] == "high" and events[i + 1][1] == "low":
                    down_amp = events[i][2] - events[i + 1][2]
                    down_amplitudes.append(down_amp)

        # Average amplitude of last N swings (both up and down combined, or separately)
        # We'll use all swings: combine up and down, take average of last N.
        all_amps = up_amplitudes + down_amplitudes
        # We need to keep order; but we just want average of last N.
        if all_amps:
            avg_amp = np.mean(
                all_amps[-config.trendline_swing_count :]
            )  # using trendline_swing_count as proxy
        else:
            avg_amp = np.nan
        amplitude_atr = avg_amp / atr_safe
        self._add_feature(
            df,
            "SwingAmplitudeATR",
            amplitude_atr,
            postfix=str(primary_window),
            valid_range=(0.0, None),
        )

        # 4. SwingFrequency: count of swing points in rolling time windows
        swing_event = (swing_high | swing_low).astype(np.float64)
        for window in config.swing_frequency_windows:
            freq = swing_event.rolling(window, min_periods=1).sum()
            self._add_feature(
                df, "SwingFrequency", freq, postfix=str(window)
            )

        # 5. SwingTrendlineBreak: linear trendline through last N swing highs/lows
        # For bullish break: close above descending trendline through swing highs.
        # For bearish break: close below ascending trendline through swing lows.
        # We'll use the last config.trendline_swing_count swings of each type.

        # we can implement inside a for loop over rows, but we'll write a helper that uses a rolling apply?
        # Given time, we can implement a simplified version using a loop over rows (not vectorized, but acceptable).
        # We'll compute for each row by looking back at swing points.

        # We'll implement using a loop to avoid complexity, but we can also cache the list of swing points.
        # Given the number of rows (e.g., 1000-5000), it's fine.
        # We'll compute two series: bullish_trendline_break and bearish_trendline_break.

        # We'll store in lists and then create series.
        bullish_break = np.full(len(df), np.nan, dtype=np.float64)
        bearish_break = np.full(len(df), np.nan, dtype=np.float64)

        # Get arrays for speed
        close = cache.close.to_numpy()
        high_price_arr = high_price.to_numpy()
        low_price_arr = low_price.to_numpy()
        swing_high_arr = swing_high.to_numpy()
        swing_low_arr = swing_low.to_numpy()

        # We need to collect swing points up to current row.
        # We'll iterate over rows (i from 0 to len-1)
        high_indices = []
        high_prices = []
        low_indices = []
        low_prices = []
        for i in range(len(df)):
            # Update swing points if current row is a swing
            if swing_high_arr[i]:
                high_indices.append(i)
                high_prices.append(high_price_arr[i])
            if swing_low_arr[i]:
                low_indices.append(i)
                low_prices.append(low_price_arr[i])

            # Keep only last N
            if len(high_indices) > config.trendline_swing_count:
                high_indices = high_indices[-config.trendline_swing_count :]
                high_prices = high_prices[-config.trendline_swing_count :]
            if len(low_indices) > config.trendline_swing_count:
                low_indices = low_indices[-config.trendline_swing_count :]
                low_prices = low_prices[-config.trendline_swing_count :]

            # Compute bullish break if enough high points
            if len(high_indices) >= 2:
                x = np.array(high_indices)
                y = np.array(high_prices)
                # Fit line
                A = np.vstack([x, np.ones(len(x))]).T
                slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
                projected = slope * i + intercept
                if close[i] > projected:
                    bullish_break[i] = 1.0
                else:
                    bullish_break[i] = 0.0

            # Compute bearish break if enough low points
            if len(low_indices) >= 2:
                x = np.array(low_indices)
                y = np.array(low_prices)
                A = np.vstack([x, np.ones(len(x))]).T
                slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
                projected = slope * i + intercept
                if close[i] < projected:
                    bearish_break[i] = 1.0
                else:
                    bearish_break[i] = 0.0

        self._add_feature(
            df,
            "BullishTrendlineBreak",
            pd.Series(bullish_break, index=df.index),
            valid_range=(0, 1),
        )
        self._add_feature(
            df,
            "BearishTrendlineBreak",
            pd.Series(bearish_break, index=df.index),
            valid_range=(0, 1),
        )

        # 6. SwingSlopeAcceleration: compare slope of short vs long swing sequences
        # Use regression on last N swing highs (and lows) for short and long windows.
        # We'll compute slope for each type and window.
        for swing_type, price_series, flag_series in [
            ("high", high_price, swing_high),
            ("low", low_price, swing_low),
        ]:
            # For each row, we need to compute slope of last n swings.
            # We'll use a similar rolling approach: maintain list of recent swing indices and prices.
            # To avoid excessive recomputation, we can compute slopes using formula for linear regression given points.
            # We'll loop over rows again.
            short_n = config.acceleration_short_swings
            long_n = config.acceleration_long_swings
            slope_short = np.full(len(df), np.nan, dtype=np.float64)
            slope_long = np.full(len(df), np.nan, dtype=np.float64)
            # We'll maintain rolling lists for each type
            indices_list = []
            prices_list = []
            for i in range(len(df)):
                if flag_series.iloc[i]:
                    indices_list.append(i)
                    prices_list.append(price_series.iloc[i])
                    if len(indices_list) > long_n:
                        indices_list.pop(0)
                        prices_list.pop(0)
                # For short slope
                if len(indices_list) >= short_n:
                    x = np.array(indices_list[-short_n:])
                    y = np.array(prices_list[-short_n:])
                    A = np.vstack([x, np.ones(len(x))]).T
                    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
                    slope_short[i] = slope
                if len(indices_list) >= long_n:
                    x = np.array(indices_list[-long_n:])
                    y = np.array(prices_list[-long_n:])
                    A = np.vstack([x, np.ones(len(x))]).T
                    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
                    slope_long[i] = slope
            accel = slope_short - slope_long
            self._add_feature(
                df,
                f"Swing{swing_type.capitalize()}SlopeAcceleration",
                pd.Series(accel, index=df.index),
                postfix=f"{short_n}_{long_n}",
            )

        # 7. SwingSymmetryRatio: ratio of last up-swing height to last down-swing height
        # We need the last completed up and down swings.
        # Using events list built earlier, we can extract the last up and down.
        # We'll compute for each row by scanning events up to that row.
        # We'll produce a single ratio series.
        symmetry_ratio = np.full(len(df), np.nan, dtype=np.float64)
        # We'll iterate over rows again, maintaining last up and down amplitudes.
        # We'll store amplitudes as we go.
        # We can use the events list; but we need to recompute for each row.
        # We'll do it in one pass: when we see a low-high pair, we record up amplitude; high-low pair for down.
        # We'll keep the latest up and down amplitudes.
        # Then at each row, if both are available, compute ratio.
        # We'll keep last_up_amp and last_down_amp.
        last_up_amp = np.nan
        last_down_amp = np.nan
        # We need to know the sequence: we can look at events as they appear.
        # We'll store a list of swing points in order with type.
        swing_points = []  # list of (type, price)
        for i in range(len(df)):
            if swing_high_arr[i]:
                # If there is a previous low, we have an up swing
                if swing_points and swing_points[-1][0] == "low":
                    last_up_amp = high_price_arr[i] - swing_points[-1][1]
                swing_points.append(("high", high_price_arr[i]))
            if swing_low_arr[i]:
                # If there is a previous high, we have a down swing
                if swing_points and swing_points[-1][0] == "high":
                    last_down_amp = swing_points[-1][1] - low_price_arr[i]
                swing_points.append(("low", low_price_arr[i]))
            # Keep only last few to avoid memory issues (but not necessary)
            if len(swing_points) > 100:
                swing_points = swing_points[-50:]

            # Compute ratio if both available and last_down_amp > 0
            if (
                not np.isnan(last_up_amp)
                and not np.isnan(last_down_amp)
                and last_down_amp > 0
            ):
                symmetry_ratio[i] = last_up_amp / last_down_amp
            else:
                symmetry_ratio[i] = np.nan

        self._add_feature(
            df,
            "SwingSymmetryRatio",
            pd.Series(symmetry_ratio, index=df.index),
            valid_range=(0.0, None),
        )

        return df

    def _swing_intelligence(
            self,
            df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate a composite swing-structure signal score.

        The score combines:
            - Net break of structure strength (bullish - bearish)
            - Recent swing direction weighted by swing recency
            - Net rejection strength (support vs resistance)
            - Structural persistence (fraction of bullish vs bearish structure)

        Returns:
            pd.DataFrame: df with added 'SwingSignalScore' column.
        """
        # Retrieve required features
        bullish_bos = self._get_feature(df, "BullishBOSStrength").astype(np.float64)
        bearish_bos = self._get_feature(df, "BearishBOSStrength").astype(np.float64)
        recent_dir = self._get_feature(df, "RecentSwingDirection").astype(np.float64)
        rel_age = self._get_feature(df, "RelativeSwingAge").astype(np.float64)
        low_rej = self._get_feature(df, "SwingLowRejectionStrength").astype(np.float64)
        high_rej = self._get_feature(df, "SwingHighRejectionStrength").astype(
            np.float64
        )
        structure_state = self._get_feature(df, "StructureState").astype(np.float64)

        # 1. Net break of structure
        bos_net = bullish_bos - bearish_bos

        # 2. Recent swing score: direction * (1 - abs(rel_age))? Actually we want to weight by recency:
        # If one swing is much more recent, abs(rel_age) is large, so multiply by that.
        recent_swing_score = recent_dir * abs(rel_age)

        # 3. Net rejection
        rejection_net = low_rej - high_rej

        # 4. Structural persistence: fraction of bullish vs bearish states over last 5 bars
        # We compute rolling mean of structure_state > 0 and < 0
        window = 5
        bullish_struct = (structure_state > 0).astype(np.float64)
        bearish_struct = (structure_state < 0).astype(np.float64)
        bullish_frac = bullish_struct.rolling(window, min_periods=window).mean()
        bearish_frac = bearish_struct.rolling(window, min_periods=window).mean()
        structural_persist = bullish_frac - bearish_frac

        # Combine components with weights
        signal = (
            0.30 * bos_net
            + 0.25 * recent_swing_score
            + 0.25 * rejection_net
            + 0.20 * structural_persist
        )

        # Bound to [-1, 1] using tanh
        signal = np.tanh(signal)
        signal = pd.Series(signal, index=df.index, dtype=np.float64)

        # Only keep where all required components are available
        required = pd.concat(
            [bos_net, recent_swing_score, rejection_net, structural_persist], axis=1
        )
        signal = signal.where(required.notna().all(axis=1))

        self._add_feature(
            df=df,
            name="SwingSignalScore",
            values=signal,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )
        return df
