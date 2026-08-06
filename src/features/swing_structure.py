from __future__ import annotations

from dataclasses import dataclass, field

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
class SwingStructureConfig:
    """
    Configuration for SwingStructureFeatures.
    """

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    swing_windows: tuple[int, ...] = (3, 5, 7)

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

    This class computes multiple groups of swing structure
    features, including:
                    | Category       | Features                            |
                | -------------- | ----------------------------------- |
                | Position       | Position in rolling range           |
                | Distance       | Distance to high, low, mean, median |
                | Statistics     | Z-score, Percentile                 |
                | Ranking        | HighRank, LowRank                   |
                | Extremes       | NewHigh, NewLow                     |
                | Proximity      | NearHigh, NearLow                   |
                | Close Extremes | HighestClose, LowestClose           |
                | Compression    | RangeWidth, Compression             |
                | Composite      | BreakoutStrength, PullbackStrength  |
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

        if not self.enabled:
            return df

        self._validate(df)

        cache = self._build_cache(df)

        #######################################################################
        # Feature generation
        #######################################################################

        self._swing_structure_features(df)

        # if self._config.fillna:
        #     # df = self._fill_missing(df)

        return df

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

    ####################################################################
    # Swing Structure Features
    ####################################################################

    def _swing_structure_features(
        self,
        df: pd.DataFrame,
    ) -> None:

        high = df[HIGH]
        low = df[LOW]
        close = df[CLOSE]

        ###############################################################
        # Classical Candle Structure
        ###############################################################

        prev_high = high.shift(1)
        prev_low = low.shift(1)

        self.add_feature(
            df=df,
            name="InsideBar",
            values=pd.Series(
                ((high <= prev_high) & (low >= prev_low)).astype(np.int8),
                index=df.index,
            ),
        )

        self.add_feature(
            df=df,
            name="OutsideBar",
            values=pd.Series(
                ((high >= prev_high) & (low <= prev_low)).astype(np.int8),
                index=df.index,
            ),
        )

        ###############################################################
        # NR4
        ###############################################################

        rng = high - low

        self.add_feature(
            df=df,
            name="NR4",
            values=pd.Series(
                (rng == rng.rolling(4).min()).astype(np.int8), 
                index=df.index
            ),
        )

        ###############################################################
        # NR7
        ###############################################################

        self.add_feature(
            df=df,
            name="NR7",
            values=pd.Series(
                (rng == rng.rolling(7).min()).astype(np.int8), 
                index=df.index
            ),
        )

        ###############################################################
        # Wide Range
        ###############################################################

        self.add_feature(
            df=df,
            name="WR4",
            values=pd.Series(
                (rng == rng.rolling(4).max()).astype(np.int8), 
                index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name="WR7",
            values=pd.Series(
                (rng == rng.rolling(7).max()).astype(np.int8), 
                index=df.index
            ),
        )

        ###############################################################
        # Swing Windows
        ###############################################################

        for window in self._config.swing_windows:

            ###########################################################
            # Pivot High / Low
            ###########################################################

            pivot_high = self._pivot(
                high,
                window,
                "high",
            )

            pivot_low = self._pivot(
                low,
                window,
                "low",
            )

            self.add_feature(
                df=df,
                name="PivotHigh",
                values=pd.Series(pivot_high, index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="PivotLow",
                values=pd.Series(pivot_low, index=df.index),
                postfix=str(window),
            )

            ###########################################################
            # Previous Pivot Values
            ###########################################################

            # The signal is stamped on its confirmation row, while the level
            # belongs to the candidate observed ``w`` bars earlier.
            last_high = high.shift(window).where(pivot_high == 1).ffill()

            last_low = low.shift(window).where(pivot_low == 1).ffill()

            prev_pivot_high = last_high.shift(1)
            prev_pivot_low = last_low.shift(1)

            ###########################################################
            # HH / LH
            ###########################################################

            self.add_feature(
                df=df,
                name="HigherHigh",
                values=pd.Series(
                    ((pivot_high == 1) & (last_high > prev_pivot_high)).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="LowerHigh",
                values=pd.Series(
                    ((pivot_high == 1) & (last_high < prev_pivot_high)).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            ###########################################################
            # HL / LL
            ###########################################################

            self.add_feature(
                df=df,
                name="HigherLow",
                values=pd.Series(
                    ((pivot_low == 1) & (last_low > prev_pivot_low)).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="LowerLow",
                values=pd.Series(
                    ((pivot_low == 1) & (last_low < prev_pivot_low)).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            ###########################################################
            # Swing Amplitude
            ###########################################################

            self.add_feature(
                df=df,
                name="SwingAmplitude",
                values=pd.Series(
                    (last_high - last_low) / (close + EPS), index=df.index
                ),
                postfix=str(window),
            )

            ###########################################################
            # Swing Position
            ###########################################################

            self.add_feature(
                df=df,
                name="SwingPosition",
                values=pd.Series(
                    (close - last_low) / (last_high - last_low + EPS), index=df.index
                ),
                postfix=str(window),
            )

            ###########################################################
            # Break of Structure
            ###########################################################

            self.add_feature(
                df=df,
                name="BreakStructureUp",
                values=pd.Series(
                    (close > prev_pivot_high).astype(np.int8), index=df.index
                ),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="BreakStructureDown",
                values=pd.Series(
                    (close < prev_pivot_low).astype(np.int8), index=df.index
                ),
                postfix=str(window),
            )

            ###########################################################
            # Change of Character
            ###########################################################
            self.flush_feature_batch(df, continue_batch=True)

            break_structure_up = self.get_feature(df, "BreakStructureUp", str(window))
            break_structure_down = self.get_feature(df, "BreakStructureDown", str(window))

            self.add_feature(
                df=df,
                name="CHoCH",
                values=pd.Series(
                    (
                        break_structure_up
                        & (last_low < prev_pivot_low)
                        | break_structure_down
                        & (last_high > prev_pivot_high)
                    ).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            ###########################################################
            # Market Structure Shift
            ###########################################################
            
            self.flush_feature_batch(df, continue_batch=True)

            cHoCH = self.get_feature(df, "CHoCH", str(window))

            self.add_feature(
                df=df,
                name="MSS",
                values=pd.Series(
                    (
                        cHoCH
                        & (close.diff().abs() > rng.rolling(10).mean())
                    ).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            ###########################################################
            # Distance to Swing Levels
            ###########################################################

            self.add_feature(
                df=df,
                name="DistanceSwingHigh",
                values=pd.Series((last_high - close) / (close + EPS), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="DistanceSwingLow",
                values=pd.Series((close - last_low) / (close + EPS), index=df.index),
                postfix=str(window),
            )

            ###########################################################
            # Swing Compression
            ###########################################################

            swing_amplitude = self.get_feature(df, "SwingAmplitude", str(window))

            rolling_amp = swing_amplitude.rolling(20).mean()

            self.add_feature(
                df=df,
                name="SwingCompression",
                values=pd.Series(
                    swing_amplitude / (rolling_amp + EPS),
                    index=df.index,
                ),
                postfix=str(window),
            )

            ###########################################################
            # Pivot Density
            ###########################################################

            self.add_feature(
                df=df,
                name="PivotDensity",
                values=pd.Series(
                    (pivot_high + pivot_low).rolling(20).sum(), index=df.index
                ),
                postfix=str(window),
            )