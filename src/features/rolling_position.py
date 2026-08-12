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

from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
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
class RollingPositionConfig:
    """
    Configuration for Rolling-Position feature generatror.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = False

    ###########################################################################
    # Rolling windows
    ###########################################################################

    position_windows: tuple[int, ...] = (5, 10, 20, 50)

    ###########################################################################
    # Thresholds
    ###########################################################################

    def __post_init__(self) -> None:
        validate_common_config(self)

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class RollingPositionCache:
    """
    Frequently reused series in RollingPositionFeatures.
    """

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class RollingPositionFeatures(BaseFeatureGenerator):
    """
    Production-quality rolling position feature generator.

    Generate rolling price-position and local-context features.

    These features describe where the current price is located
    relative to recent highs, lows, ranges, and its own recent
    statistical distribution.

    Feature families
    ----------------
    - distance to rolling highs/lows
    - position inside rolling high-low range
    - drawdown from recent high
    - rally from recent low
    - previous-window breakout distance
    - breakout / breakdown indicators
    - rolling close percentile rank
    - rolling z-score
    - distance from rolling median / mean
    - proximity to support / resistance
    - range compression location
    - multi-window position agreement

        Notes
    -----
    Both inclusive and previous-only rolling windows are used.

    Inclusive windows:
        Include the current candle and describe current location
        inside the recent structure.

    Previous-only windows:
        Shift the rolling statistics by one candle and therefore
        answer questions such as:
            "Did today's close break above the PRIOR 20-day high?"

    This distinction is important and prevents incorrectly defining
    a breakout against a rolling high that already includes today.

    No future information is used.
    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
            self,
            config: RollingPositionConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, RollingPositionConfig)
        
        metadata = FeatureMetadata(

            name="RollingPositionFeatures",
            category="rolling-position ",
            version="1.0.0",
            description="Rolling position  feature generator.",
            feature_prefix="Roll",
            tags=[
                "rolling-position",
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
        # Feature generation iterations
        #######################################################################

        data = self._rolling_position_features(data)

        data = self._inclusive_rolling_position_features(data)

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
    ) -> RollingPositionCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open_ = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return RollingPositionCache(
            open=open_,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    ####################################################################
    # Rolling Position Features: 14 * position_windows
    ####################################################################

    def _rolling_position_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        close = df[CLOSE].astype("float64")
        high = df[HIGH].astype("float64")
        low = df[LOW].astype("float64")

        safe_close = close.replace(0, np.nan)

        for window in self._config.position_windows:

            rolling_high = high.rolling(window).max().shift(1)

            rolling_low = low.rolling(window).min().shift(1)

            rolling_mean = close.rolling(window).mean().shift(1)

            rolling_std = close.rolling(window).std().shift(1)

            rolling_median = close.rolling(window).median().shift(1)

            rolling_range = rolling_high - rolling_low

            safe_range = rolling_range.replace(0, np.nan)

            # ======================================================
            # 8. Previous-high breakout distance
            #
            # Positive -> close above prior rolling high.
            # Negative -> still below prior high.
            # ======================================================

            breakout_distance = (close - rolling_high) / rolling_high.replace(0, np.nan)

            self._add_feature(
                df,
                "BreakoutDistance",
                breakout_distance,
                postfix=str(window),
            )

            # ======================================================
            # 9. Previous-low breakdown distance
            #
            # Positive magnitude means price is below the previous
            # rolling low.
            # ======================================================

            breakdown_distance = (rolling_low - close) / rolling_low.replace(0, np.nan)

            self._add_feature(
                df,
                "BreakdownDistance",
                breakdown_distance,
                postfix=str(window),
            )

            # ======================================================
            # 10. Breakout indicator
            # ======================================================

            breakout = close > rolling_high

            breakdown = close < rolling_low

            self._add_feature(
                df,
                "Breakout",
                breakout,
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "Breakdown",
                breakdown,
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            # ======================================================
            # 11. High/low touch using intraday extremes
            #
            # These differ from close breakouts.
            # ======================================================

            high_break = high > rolling_high

            low_break = low < rolling_low

            self._add_feature(
                df,
                "HighBreak",
                high_break,
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "LowBreak",
                low_break,
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            # ======================================================
            # 12. Failed breakout
            #
            # Intraday high exceeds previous resistance,
            # but close returns below it.
            # ======================================================

            failed_breakout = (high > rolling_high) & (close <= rolling_high)

            failed_breakdown = (low < rolling_low) & (close >= rolling_low)

            self._add_feature(
                df,
                "FailedBreakout",
                failed_breakout,
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "FailedBreakdown",
                failed_breakdown,
                postfix=str(window),
                dtype="int8",
                valid_range=(0, 1),
            )

            # ======================================================
            # 13. Breakout strength normalized by prior range
            # ======================================================

            breakout_strength = (close - rolling_high) / safe_range

            breakdown_strength = (rolling_low - close) / safe_range

            self._add_feature(
                df,
                "BreakoutStrength",
                breakout_strength,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "BreakdownStrength",
                breakdown_strength,
                postfix=str(window),
            )

            ############################################################
            # Position
            ############################################################

            position = (close - rolling_low) / (rolling_range + EPS)

            self._add_feature(
                df=df,
                name= "Position",
                values= position,
                postfix=str(window)
            )

            ############################################################
            # Mean
            ############################################################

            self._add_feature(
                df=df,
                name= "DistanceToMean",
                values= (close - rolling_mean) / (rolling_mean + EPS),
                postfix=str(window)
            )

            ############################################################
            # Z-score
            ############################################################

            zscore = (close - rolling_mean) / (rolling_std + EPS)

            self._add_feature(
                df=df,
                name= "ZScore",
                values= zscore,
                postfix=str(window)
            )

            ############################################################
            # Percentile Rank
            ############################################################

            self._add_feature(
                df=df,
                name= "Percentile",
                values= close.rolling(window).rank(pct=True),
                postfix=str(window)
            )

            ############################################################
            # High Rank
            ############################################################

            self._add_feature(
                df=df,
                name= "HighRank",
                values= rolling_high.rank(pct=True),
                postfix=str(window)
            )

            ############################################################
            # Low Rank
            ############################################################

            self._add_feature(
                df=df,
                name= "LowRank",
                values= rolling_low.rank(pct=True),
                postfix=str(window)
            )

            ############################################################
            # Relative Range Width
            ############################################################

            self._add_feature(
                df=df,
                name= "RangeWidth",
                values= (rolling_range / (rolling_mean + EPS)).astype(np.float32),
                postfix=str(window)
            )

            ############################################################
            # Price Compression
            ############################################################

            self._add_feature(
                df=df,
                name= "Compression",
                values= rolling_std / (rolling_mean + EPS),
                postfix=str(window)
            )

            ############################################################
            # Breakout Strength
            ############################################################

            self._add_feature(
                df=df,
                name= "BreakoutStrength",
                values= position * zscore,
                postfix=str(window)
            )

            ############################################################
            # Pullback Strength
            ############################################################

            self._add_feature(
                df=df,
                name= "PullbackStrength",
                values=(1.0 - position) * (-zscore),
                postfix=str(window)
            )


        return df


    def _inclusive_rolling_position_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        c = df[CLOSE].astype("float64")
        h = df[HIGH].astype("float64")
        l = df[LOW].astype("float64")

        safe_close = c.replace(0, np.nan)

        # Keep values for cross-window features.
        range_positions: dict[int, pd.Series] = {}
        drawdowns: dict[int, pd.Series] = {}
        rallies: dict[int, pd.Series] = {}

        for window in self._config.position_windows:

            ############################################################
            # Inclusive rolling extrema
            ############################################################

            rolling_high = h.rolling(
                window=window,
                min_periods=window,
            ).max()

            rolling_low = l.rolling(
                window=window,
                min_periods=window,
            ).min()

            rolling_range = rolling_high - rolling_low

            safe_range = rolling_range.replace(
                0,
                np.nan,
            )

            # ======================================================
            # 1. Position inside recent range
            #
            # 0 -> at recent low
            # 1 -> at recent high
            # ======================================================

            range_position = (c - rolling_low) / safe_range

            range_positions[window] = range_position

            self._add_feature(
                df,
                "RangePosition",
                range_position,
                postfix=str(window),
                normalized=True,
            )

            # ======================================================
            # 2. Distance to recent high
            # ======================================================

            distance_to_high = (rolling_high - c) / safe_close

            self._add_feature(
                df,
                "DistanceToHigh",
                distance_to_high,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            # ======================================================
            # 3. Distance above recent low
            # ======================================================

            distance_from_low = (c - rolling_low) / safe_close

            self._add_feature(
                df,
                "DistanceFromLow",
                distance_from_low,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            # ======================================================
            # 4. Drawdown from rolling high
            #
            # Positive representation:
            #
            # 0.10 means current close is 10% below recent high.
            # ======================================================

            drawdown = (rolling_high - c) / rolling_high.replace(0, np.nan)

            drawdowns[window] = drawdown

            self._add_feature(
                df,
                "DrawdownFromHigh",
                drawdown,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            # ======================================================
            # 5. Rally from rolling low
            #
            # 0.20 means current close is 20% above recent low.
            # ======================================================

            rally = (c - rolling_low) / rolling_low.replace(0, np.nan)

            rallies[window] = rally

            self._add_feature(
                df,
                "RallyFromLow",
                rally,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            # ======================================================
            # 6. Distance from rolling midpoint
            # ======================================================

            midpoint = (rolling_high + rolling_low) / 2.0

            midpoint_distance = (c - midpoint) / safe_range

            self._add_feature(
                df,
                "RangeMidDistance",
                midpoint_distance,
                postfix=str(window),
                valid_range=(-0.5, 0.5),
            )

            # ======================================================
            # 7. Proximity to high / resistance
            #
            # 1 = at recent high
            # 0 = at recent low
            #
            # Equivalent to range position but retained as semantic
            # support/resistance context for later feature grouping.
            # ======================================================

            high_proximity = 1.0 - distance_to_high

            # Do not force this into [0, 1], because percentage
            # distance and range location are different quantities.

            self._add_feature(
                df,
                "HighProximity",
                high_proximity,
                postfix=str(window),
            )

        # ==========================================================
        # Cross-window relationships
        # ==========================================================

        pos5 = range_positions[5]
        pos10 = range_positions[10]
        pos20 = range_positions[20]
        pos50 = range_positions[50]

        # ==========================================================
        # 23. Position acceleration
        #
        # Positive:
        # price relatively stronger in short window than long window.
        # ==========================================================

        self._add_feature(
            df,
            "RangePositionDiff_5_20",
            pos5 - pos20,
            valid_range=(-1.0, 1.0),
        )

        self._add_feature(
            df,
            "RangePositionDiff_10_50",
            pos10 - pos50,
            valid_range=(-1.0, 1.0),
        )

        # ==========================================================
        # 23. Position acceleration
        #
        # Positive:
        # price relatively stronger in short window than long window.
        # ==========================================================

        self._add_feature(
            df,
            "RangePositionDiff_5_20",
            pos5 - pos20,
            valid_range=(-1.0, 1.0),
        )

        self._add_feature(
            df,
            "RangePositionDiff_10_50",
            pos10 - pos50,
            valid_range=(-1.0, 1.0),
        )

        # ==========================================================
        # 23. Position acceleration
        #
        # Positive:
        # price relatively stronger in short window than long window.
        # ==========================================================

        self._add_feature(
            df,
            "RangePositionDiff_5_20",
            pos5 - pos20,
            valid_range=(-1.0, 1.0),
        )

        self._add_feature(
            df,
            "RangePositionDiff_10_50",
            pos10 - pos50,
            valid_range=(-1.0, 1.0),
        )

        # ==========================================================
        # 25. Range-position dispersion
        #
        # Low dispersion:
        # similar position across several time horizons.
        #
        # High dispersion:
        # short-term and long-term structures disagree.
        # ==========================================================

        position_matrix = pd.concat(
            [
                pos5,
                pos10,
                pos20,
                pos50,
            ],
            axis=1,
        )

        position_dispersion = position_matrix.std(
            axis=1,
            ddof=0,
        )

        self._add_feature(
            df,
            "RangePositionDispersion",
            position_dispersion,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 26. Drawdown structure across horizons
        # ==========================================================

        self._add_feature(
            df,
            "DrawdownDiff_5_20",
            drawdowns[5] - drawdowns[20],
        )

        self._add_feature(
            df,
            "DrawdownDiff_20_50",
            drawdowns[20] - drawdowns[50],
        )

        # ==========================================================
        # 27. Rally structure across horizons
        # ==========================================================

        self._add_feature(
            df,
            "RallyDiff_5_20",
            rallies[5] - rallies[20],
        )

        # ==========================================================
        # 27. Rally structure across horizons
        # ==========================================================

        self._add_feature(
            df,
            "RallyDiff_5_20",
            rallies[5] - rallies[20],
        )

        # ==========================================================
        # 29. Local exhaustion score
        #
        # Short-term weakness while still near the top of a longer
        # range can describe deterioration after an extended rise.
        # ==========================================================

        exhaustion_score = (1.0 - pos5) * pos50

        self._add_feature(
            df,
            "LocalExhaustionScore",
            exhaustion_score,
            normalized=True,
        )
        
        return df

