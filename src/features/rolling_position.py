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
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    position_windows: tuple[int, ...] = (5, 10, 20)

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

    This class computes multiple groups of rolling position
    features, including:

    - rolling position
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

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._rolling_position_features(data)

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
    ) -> RollingPositionCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return RollingPositionCache(
            open=open,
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
        feature_prefix = self._config.feature_prefix
        prefix = feature_prefix + "_"

        close = df[CLOSE]

        high = df[HIGH]

        low = df[LOW]

        for window in self._config.position_windows:

            ############################################################
            # Rolling extrema
            ############################################################

            rolling_high = high.rolling(window).max().shift(1)

            rolling_low = low.rolling(window).min().shift(1)

            rolling_mean = close.rolling(window).mean().shift(1)

            rolling_std = close.rolling(window).std().shift(1)

            rolling_median = close.rolling(window).median().shift(1)

            rolling_range = rolling_high - rolling_low

            ############################################################
            # Position
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"Position_{window}",
                values= (close - rolling_low) / (rolling_range + EPS)
            )

            ############################################################
            # Mean
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"DistanceToMean_{window}",
                values= (close - rolling_mean) / (rolling_mean + EPS)
            )

            ############################################################
            # Z-score
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"ZScore_{window}",
                values= (close - rolling_mean) / (rolling_std + EPS)
            )

            ############################################################
            # Percentile Rank
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"Percentile_{window}",
                values= close.rolling(window).rank(pct=True)
            )

            ############################################################
            # High Rank
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"HighRank_{window}",
                values= rolling_high.rank(pct=True)
            )

            ############################################################
            # Low Rank
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"LowRank_{window}",
                values= rolling_low.rank(pct=True)
            )

            ############################################################
            # New High
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"NewHigh_{window}",
                values= (close > rolling_high).astype(np.int8)
            )

            ############################################################
            # New Low
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"NewLow_{window}",
                values= (close < rolling_low).astype(np.int8)
            )

            ############################################################
            # Highest Close
            ############################################################

            highest_close = close.rolling(window).max()

            lowest_close = close.rolling(window).min()

            self.add_feature(
                df=df,
                name= prefix + f"HighestClose_{window}",
                values= (close >= highest_close).astype(np.int8)
            )

            self.add_feature(
                df=df,
                name= prefix + f"LowestClose_{window}",
                values= (close <= lowest_close).astype(np.int8)
            )

            ############################################################
            # Relative Range Width
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"RangeWidth_{window}",
                values= (rolling_range / (rolling_mean + EPS)).astype(np.float32)
            )

            ############################################################
            # Price Compression
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"Compression_{window}",
                values= rolling_std / (rolling_mean + EPS)
            )

            ############################################################
            # Breakout Strength
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"BreakoutStrength_{window}",
                values= df[prefix + f"Position_{window}"] * df[prefix + f"ZScore_{window}"]
            )

            ############################################################
            # Pullback Strength
            ############################################################

            self.add_feature(
                df=df,
                name= prefix + f"PullbackStrength_{window}",
                values=(1.0 - df[prefix + f"Position_{window}"])
                * (-df[prefix + f"ZScore_{window}"]),
            )

        return df
