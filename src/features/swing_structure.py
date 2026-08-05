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
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        self._validate(df)
        
        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._swing_structure_features(data)

        if self._config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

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
    ) -> pd.DataFrame:
        high = df[HIGH]
        low = df[LOW]
        close = df[CLOSE]

        feature_prefix = self._config.feature_prefix
        prefix = f"{feature_prefix}_"

        ###############################################################
        # Classical Candle Structure
        ###############################################################

        prev_high = high.shift(1)
        prev_low = low.shift(1)

        self.add_feature(
            df=df,
            name=f"{prefix}InsideBar",
            values=pd.Series(
                ((high <= prev_high) & (low >= prev_low)).astype(np.int8),
                index=df.index,
            ),
        )

        self.add_feature(
            df=df,
            name=f"{prefix}OutsideBar",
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
            name=f"{prefix}NR4",
            values=pd.Series(
                (rng == rng.rolling(4).min()).astype(np.int8), index=df.index
            ),
        )

        ###############################################################
        # NR7
        ###############################################################

        self.add_feature(
            df=df,
            name=f"{prefix}NR7",
            values=pd.Series(
                (rng == rng.rolling(7).min()).astype(np.int8), index=df.index
            ),
        )

        ###############################################################
        # Wide Range
        ###############################################################

        self.add_feature(
            df=df,
            name=f"{prefix}WR4",
            values=pd.Series(
                (rng == rng.rolling(4).max()).astype(np.int8), index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name=f"{prefix}WR7",
            values=pd.Series(
                (rng == rng.rolling(7).max()).astype(np.int8), index=df.index
            ),
        )

        ###############################################################
        # Swing Windows
        ###############################################################

        for w in self._config.swing_windows:

            ###########################################################
            # Pivot High / Low
            ###########################################################

            pivot_high = self._pivot(
                high,
                w,
                "high",
            )

            pivot_low = self._pivot(
                low,
                w,
                "low",
            )

            self.add_feature(
                df=df,
                name=prefix + f"PivotHigh_W{w}",
                values=pd.Series(pivot_high, index=df.index),
            )

            self.add_feature(
                df=df,
                name=prefix + f"PivotLow_W{w}",
                values=pd.Series(pivot_low, index=df.index),
            )

            ###########################################################
            # Previous Pivot Values
            ###########################################################

            # The signal is stamped on its confirmation row, while the level
            # belongs to the candidate observed ``w`` bars earlier.
            last_high = high.shift(w).where(pivot_high == 1).ffill()

            last_low = low.shift(w).where(pivot_low == 1).ffill()

            prev_pivot_high = last_high.shift(1)
            prev_pivot_low = last_low.shift(1)

            ###########################################################
            # HH / LH
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"HigherHigh_W{w}",
                values=pd.Series(
                    ((pivot_high == 1) & (last_high > prev_pivot_high)).astype(np.int8),
                    index=df.index,
                ),
            )

            self.add_feature(
                df=df,
                name=prefix + f"LowerHigh_W{w}",
                values=pd.Series(
                    ((pivot_high == 1) & (last_high < prev_pivot_high)).astype(np.int8),
                    index=df.index,
                ),
            )

            ###########################################################
            # HL / LL
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"HigherLow_W{w}",
                values=pd.Series(
                    ((pivot_low == 1) & (last_low > prev_pivot_low)).astype(np.int8),
                    index=df.index,
                ),
            )

            self.add_feature(
                df=df,
                name=prefix + f"LowerLow_W{w}",
                values=pd.Series(
                    ((pivot_low == 1) & (last_low < prev_pivot_low)).astype(np.int8),
                    index=df.index,
                ),
            )

            ###########################################################
            # Swing Amplitude
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"SwingAmplitude_W{w}",
                values=pd.Series(
                    (last_high - last_low) / (close + EPS), index=df.index
                ),
            )

            ###########################################################
            # Swing Position
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"SwingPosition_W{w}",
                values=pd.Series(
                    (close - last_low) / (last_high - last_low + EPS), index=df.index
                ),
            )

            ###########################################################
            # Break of Structure
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"BreakStructureUp_W{w}",
                values=pd.Series(
                    (close > prev_pivot_high).astype(np.int8), index=df.index
                ),
            )

            self.add_feature(
                df=df,
                name=prefix + f"BreakStructureDown_W{w}",
                values=pd.Series(
                    (close < prev_pivot_low).astype(np.int8), index=df.index
                ),
            )

            ###########################################################
            # Change of Character
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"CHoCH_W{w}",
                values=pd.Series(
                    (
                        df[prefix + f"BreakStructureUp_W{w}"]
                        & (last_low < prev_pivot_low)
                        | df[prefix + f"BreakStructureDown_W{w}"]
                        & (last_high > prev_pivot_high)
                    ).astype(np.int8),
                    index=df.index,
                ),
            )

            ###########################################################
            # Market Structure Shift
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"MSS_W{w}",
                values=pd.Series(
                    (
                        df[prefix + f"CHoCH_W{w}"]
                        & (close.diff().abs() > rng.rolling(10).mean())
                    ).astype(np.int8),
                    index=df.index,
                ),
            )

            ###########################################################
            # Distance to Swing Levels
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"DistanceSwingHigh_W{w}",
                values=pd.Series((last_high - close) / (close + EPS), index=df.index),
            )

            self.add_feature(
                df=df,
                name=prefix + f"DistanceSwingLow_W{w}",
                values=pd.Series((close - last_low) / (close + EPS), index=df.index),
            )

            ###########################################################
            # Swing Compression
            ###########################################################

            rolling_amp = df[prefix + f"SwingAmplitude_W{w}"].rolling(20).mean()

            self.add_feature(
                df=df,
                name=prefix + f"SwingCompression_W{w}",
                values=pd.Series(
                    df[prefix + f"SwingAmplitude_W{w}"] / (rolling_amp + EPS),
                    index=df.index,
                ),
            )

            ###########################################################
            # Pivot Density
            ###########################################################

            self.add_feature(
                df=df,
                name=prefix + f"PivotDensity_W{w}",
                values=pd.Series(
                    (pivot_high + pivot_low).rolling(20).sum(), index=df.index
                ),
            )

        return df
