from __future__ import annotations

from dataclasses import dataclass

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
from .causality import confirmed_pivot
from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_windows,
)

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
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = False

    ###########################################################################
    # Rolling windows
    ###########################################################################

    swing_windows: tuple[int, ...] = (3, 5, 10, 20)

    def __post_init__(self) -> None:
        validate_common_config(self)

        object.__setattr__(
            self,
            "swing_windows",
            validate_windows("swing_windows", getattr(self, "swing_windows")),
        )

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class SwingStructureCache:
    """
    Frequently reused series in SwingStructureFeatures.
    """
    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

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
    - trailing swing highs / lows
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

    Here a swing high at time t means:

        High[t] >= maximum High over the previous N bars

    using only information available at time t.

    Likewise for swing lows.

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
            version="1.0.0",
            description="Swing Structure feature generator.",
            feature_prefix="SwingStructure",
            tags=[
                "swing structure",
                "market structure",
            ],
            feature_names=[]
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
        
        data = df.copy() if self._config.copy else df
        
        # Reset metadata for this transformation.
        self._reset_feature_tracking()

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._swing_features(data)

        self._finalize_feature_tracking()

        return data

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(
        df: pd.DataFrame,
    ) -> None:
        required = (
            OPEN,
            HIGH,
            LOW,
            CLOSE,
        )

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
        df: pd.DataFrame,
    ) -> SwingStructureCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return SwingStructureCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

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
    def _boolean_streak(
        condition: pd.Series,
    ) -> pd.Series:
        """
        Vectorized consecutive-True counter.

        Example
        -------
        False, True, True, False, True

        ->
        0, 1, 2, 0, 1
        """

        condition = condition.fillna(False).astype(bool)

        groups = (~condition).cumsum()

        return condition.astype("int32").groupby(groups).cumsum()

    @staticmethod
    def _bars_since_event(
        event: pd.Series,
    ) -> pd.Series:
        """
        Number of bars elapsed since the most recent True event.

        Example
        -------
        event:
            False False True False False True False

        result:
            NaN NaN 0 1 2 0 1

        This implementation is fully causal.
        """

        event = event.fillna(False).astype(bool)

        positions = np.arange(
            len(event),
            dtype="float64",
        )

        event_positions = np.where(
            event.to_numpy(),
            positions,
            np.nan,
        )

        last_event = pd.Series(
            event_positions,
            index=event.index,
        ).ffill()

        result = (
            pd.Series(
                positions,
                index=event.index,
            )
            - last_event
        )

        return result

    ####################################################################
    # Swing Structure Features
    ####################################################################

    def _swing_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate causal swing and market-structure features.

        Feature families
        ----------------
        - inside / outside bars
        - higher-high / lower-low structural states
        - trailing swing highs / lows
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

        Here a swing high at time t means:

            High[t] >= maximum High over the previous N bars

        using only information available at time t.

        Likewise for swing lows.

        No future observations are used.
        """

        o = df[OPEN].astype("float64")
        h = df[HIGH].astype("float64")
        l = df[LOW].astype("float64")
        c = df[CLOSE].astype("float64")

        prev_h = h.shift(1)
        prev_l = l.shift(1)
        prev_c = c.shift(1)

        safe_close = c.replace(0, np.nan)

        candle_range = h - l
        safe_candle_range = candle_range.replace(0, np.nan)

        # ==========================================================
        # 1. Inside / outside bars
        # ==========================================================

        inside_bar = (h <= prev_h) & (l >= prev_l)

        outside_bar = (h > prev_h) & (l < prev_l)

        self._add_feature(
            df,
            "InsideBar",
            inside_bar.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "OutsideBar",
            outside_bar.astype(np.int8),
            dtype="int8",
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
            bullish_outside.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishOutsideBar",
            bearish_outside.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 3. Inside-bar streak
        # ==========================================================

        inside_streak = self._boolean_streak(inside_bar)

        self._add_feature(
            df,
            "InsideBarStreak",
            inside_streak,
            dtype="int16",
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
            0,
            index=df.index,
            dtype="int8",
        )

        structure_state.loc[higher_high & higher_low] = 2

        structure_state.loc[higher_high & ~higher_low] = 1

        structure_state.loc[lower_low & ~lower_high] = -1

        structure_state.loc[lower_high & lower_low] = -2

        self._add_feature(
            df,
            "StructureState",
            structure_state,
            dtype="int8",
            valid_range=(-2, 2),
        )

        # ==========================================================
        # 5. Structural persistence
        # ==========================================================

        positive_structure = structure_state > 0

        negative_structure = structure_state < 0

        self._add_feature(
            df,
            "PositiveStructureStreak",
            self._boolean_streak(positive_structure),
            dtype="int16",
            valid_range=(0, None),
        )

        self._add_feature(
            df,
            "NegativeStructureStreak",
            self._boolean_streak(negative_structure),
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 6. Causal swing highs / lows
        #
        # Multiple sensitivities are useful.
        # ==========================================================

        swing_windows = self._config.swing_windows

        swing_high_flags: dict[int, pd.Series] = {}
        swing_low_flags: dict[int, pd.Series] = {}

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

            swing_high = h > prior_high

            swing_low = l < prior_low

            swing_high_flags[window] = swing_high

            swing_low_flags[window] = swing_low

            self._add_feature(
                df,
                "SwingHigh",
                swing_high.astype(np.int8),
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "SwingLow",
                swing_low.astype(np.int8),
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            # ------------------------------------------------------
            # Break magnitude
            # ------------------------------------------------------

            swing_high_break = (h - prior_high) / prior_high.replace(0, np.nan)

            swing_low_break = (prior_low - l) / prior_low.replace(0, np.nan)

            self._add_feature(
                df,
                "SwingHighBreakPct",
                swing_high_break,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "SwingLowBreakPct",
                swing_low_break,
                postfix=str(window),
            )

        # ==========================================================
        # 7. Latest significant swing levels
        #
        # Use the 5-bar definition as the primary local swing.
        # ==========================================================

        primary_window = 5

        swing_high = swing_high_flags[primary_window]

        swing_low = swing_low_flags[primary_window]

        # Price at each detected swing.
        detected_high_price = h.where(swing_high)

        detected_low_price = l.where(swing_low)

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

        latest_swing_range = previous_swing_high - previous_swing_low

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
            latest_swing_range.abs() / safe_close,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 11. Bars since swing high / low
        # ==========================================================

        bars_since_high = self._bars_since_event(swing_high)

        bars_since_low = self._bars_since_event(swing_low)

        self._add_feature(
            df,
            "BarsSinceSwingHigh",
            bars_since_high,
            dtype="float32",
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "BarsSinceSwingLow",
            bars_since_low,
            dtype="float32",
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
            0,
            index=df.index,
            dtype="int8",
        )

        recent_swing_direction.loc[bars_since_low < bars_since_high] = 1

        recent_swing_direction.loc[bars_since_high < bars_since_low] = -1

        self._add_feature(
            df,
            "RecentSwingDirection",
            recent_swing_direction,
            dtype="int8",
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

        higher_swing_high = swing_high & (h > prior_detected_swing_high)

        lower_swing_high = swing_high & (h < prior_detected_swing_high)

        higher_swing_low = swing_low & (l > prior_detected_swing_low)

        lower_swing_low = swing_low & (l < prior_detected_swing_low)

        self._add_feature(
            df,
            "HigherSwingHigh",
            higher_swing_high.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerSwingHigh",
            lower_swing_high.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "HigherSwingLow",
            higher_swing_low.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "LowerSwingLow",
            lower_swing_low.astype(np.int8),
            dtype="int8",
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
            bullish_bos.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishBreakOfStructure",
            bearish_bos.astype(np.int8),
            dtype="int8",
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
            swing_high_rejection.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "SwingLowRejection",
            swing_low_rejection.astype(np.int8),
            dtype="int8",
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

        # Binary versions at a 2% tolerance.
        potential_double_top = high_proximity <= 0.02

        potential_double_bottom = low_proximity <= 0.02

        self._add_feature(
            df,
            "PotentialDoubleTop",
            potential_double_top.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "PotentialDoubleBottom",
            potential_double_bottom.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 20. Narrow-range patterns NR4 / NR7
        #
        # Today's range is smallest in previous N candles including
        # today.
        # ==========================================================

        for window in (4, 7):
            rolling_min_range = candle_range.rolling(
                window=window,
                min_periods=window,
            ).min()

            narrow_range = candle_range <= rolling_min_range

            self._add_feature(
                df,
                "NR",
                narrow_range.astype(np.int8),
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

        # ==========================================================
        # 21. Wide-range bar
        #
        # Largest range in trailing window.
        # ==========================================================

        for window in (4, 7):
            rolling_max_range = candle_range.rolling(
                window=window,
                min_periods=window,
            ).max()

            wide_range = candle_range >= rolling_max_range

            self._add_feature(
                df,
                "WideRange",
                wide_range.astype(np.int8),
                postfix=str(window),
                dtype="int8",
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

        self._add_feature(
            df,
            "StructuralRecoverySetup",
            recovery_setup.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 26. Structural deterioration setup
        # ==========================================================

        deterioration_setup = (
            (recent_swing_direction == -1) & (swing_position < 0.5) & (~bullish_bos)
        )

        self._add_feature(
            df,
            "StructuralDeteriorationSetup",
            deterioration_setup.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        return df
