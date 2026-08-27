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
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "ROL"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    position_windows: tuple[int, ...] = (5, 10, 20, 50)

    ###########################################################################
    # Thresholds
    ###########################################################################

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
            raise TypeError("int_dtype must identify a NumPy integer dtype.") from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        object.__setattr__(self, "int_dtype", int_dtype.name)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )
        windows = validate_windows("position_windows", self.position_windows)
        if any(window < 2 for window in windows):
            raise ValueError(
                "position_windows must contain values greater than or equal to 2."
            )
        object.__setattr__(self, "position_windows", windows)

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
            description="Rolling position feature generator.",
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
        # Feature generation iterations
        #######################################################################

        data = self._rolling_position_features(data, external_cache)
        data = self._inclusive_rolling_position_features(data, external_cache)

        return self.finalize_frame(data, source_columns)

    ####################################################################
    # Rolling Position Features: 14 * position_windows
    ####################################################################

    def _rolling_position_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        close = cache.close
        high = cache.high
        low = cache.low

        for window in self._config.position_windows:

            rolling_high = high.rolling(window).max().shift(1)

            rolling_low = low.rolling(window).min().shift(1)

            rolling_mean = close.rolling(window).mean().shift(1)

            rolling_std = close.rolling(window).std().shift(1)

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

            high_level_available = rolling_high.notna()
            low_level_available = rolling_low.notna()

            breakout = (close > rolling_high).astype(float).where(
                high_level_available
            )

            breakdown = (close < rolling_low).astype(float).where(
                low_level_available
            )

            self._add_feature(
                df,
                "Breakout",
                breakout,
                postfix=str(window),
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "Breakdown",
                breakdown,
                postfix=str(window),
                valid_range=(0, 1),
            )

            # ======================================================
            # 11. High/low touch using intraday extremes
            #
            # These differ from close breakouts.
            # ======================================================

            high_break = (high > rolling_high).astype(float).where(
                high_level_available
            )

            low_break = (low < rolling_low).astype(float).where(
                low_level_available
            )

            self._add_feature(
                df,
                "HighBreak",
                high_break,
                postfix=str(window),
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "LowBreak",
                low_break,
                postfix=str(window),
                valid_range=(0, 1),
            )

            # ======================================================
            # 12. Failed breakout
            #
            # Intraday high exceeds previous resistance,
            # but close returns below it.
            # ======================================================

            failed_breakout = (
                (high > rolling_high) & (close <= rolling_high)
            ).astype(float).where(high_level_available)

            failed_breakdown = (
                (low < rolling_low) & (close >= rolling_low)
            ).astype(float).where(low_level_available)

            self._add_feature(
                df,
                "FailedBreakout",
                failed_breakout,
                postfix=str(window),
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "FailedBreakdown",
                failed_breakdown,
                postfix=str(window),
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
            # Position relative to the prior-only rolling range. Values outside
            # [0, 1] identify breakouts beyond that historical structure.
            ############################################################

            position = (close - rolling_low) / (rolling_range + EPS)

            self._add_feature(
                df=df,
                name="PriorRangePosition",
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
                values=rolling_high.rolling(
                    window=window,
                    min_periods=window,
                ).rank(pct=True),
                postfix=str(window)
            )

            ############################################################
            # Low Rank
            ############################################################

            self._add_feature(
                df=df,
                name= "LowRank",
                values=rolling_low.rolling(
                    window=window,
                    min_periods=window,
                ).rank(pct=True),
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
                name= "PositionZScoreStrength",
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
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        c = cache.close
        h = cache.high
        l = cache.low  # noqa: E741

        safe_close = cache.safe_close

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

        # ==========================================================
        # 23. Position acceleration
        #
        # Positive:
        # price relatively stronger in short window than long window.
        # ==========================================================

        windows = tuple(self._config.position_windows)
        short_window = windows[0]
        long_window = windows[-1]
        window_pairs = [
            (fast, slow)
            for fast in windows
            for slow in windows
            if fast < slow
        ]

        for fast_window, slow_window in window_pairs:
            self._add_feature(
                df,
                f"RangePositionDiff_{fast_window}_{slow_window}",
                range_positions[fast_window] - range_positions[slow_window],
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
            [range_positions[window] for window in windows],
            axis=1,
        )

        position_dispersion = position_matrix.std(
            axis=1,
            ddof=0,
        ).where(position_matrix.notna().all(axis=1))

        self._add_feature(
            df,
            "RangePositionDispersion",
            position_dispersion,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 26. Drawdown structure across horizons
        # ==========================================================

        for fast_window, slow_window in window_pairs:
            self._add_feature(
                df,
                f"DrawdownDiff_{fast_window}_{slow_window}",
                drawdowns[fast_window] - drawdowns[slow_window],
            )

        # ==========================================================
        # 27. Rally structure across horizons
        # ==========================================================

        for fast_window, slow_window in window_pairs:
            self._add_feature(
                df,
                f"RallyDiff_{fast_window}_{slow_window}",
                rallies[fast_window] - rallies[slow_window],
            )

        # ==========================================================
        # 29. Local exhaustion score
        #
        # Short-term weakness while still near the top of a longer
        # range can describe deterioration after an extended rise.
        # ==========================================================

        exhaustion_score = (1.0 - range_positions[short_window]) * range_positions[long_window]

        self._add_feature(
            df,
            "LocalExhaustionScore",
            exhaustion_score,
            normalized=True,
        )
        
        return df
