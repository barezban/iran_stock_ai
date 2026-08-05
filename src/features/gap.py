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
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

@dataclass(frozen=True, slots=True)
class GapConfig:
    """
    Configuration for GapFeatures.
    """

    enabled: bool = True

    copy: bool = True

    fillna: bool = False

    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    ###########################################################################
    # Thresholds
    ###########################################################################

    feature_prefix: str = "Gap"

    def __post_init__(self) -> None:
        validate_common_config(self)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class GapCache:
    """
    Frequently reused series in GapFeatures.
    """

    open: pd.Series

    high: pd.Series

    low: pd.Series

    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class GapFeatures(BaseFeatureGenerator):
    """
    Production-quality gap feature generator.

    This class computes multiple groups of gap
    features, including:

    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
            self,
            config: GapConfig | None = None,
    ) -> None:
        self._config = resolve_feature_config(config, GapConfig)
        metadata = FeatureMetadata(

            name="GapFeatures",

            category="gap",

            version="1.0.0",

            description="Gap feature generator.",

            feature_prefix=self._config.feature_prefix,

            tags=[
                "gap feature",
            ],
        )
        
        super().__init__(metadata, configuration=self._config)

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
        data = df.copy() if self._config.copy else df

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._gap_features(data)

        if self._config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
            df: pd.DataFrame,
    ) -> GapCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return GapCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    ####################################################################
    # Gap Features: 12
    ####################################################################

    def _gap_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        prefix = self._config.feature_prefix
        h = df[HIGH]
        c = df[CLOSE]
        o = df[OPEN]
        l = df[LOW]  # noqa: E741

        prev_close = c.shift(1)
        prev_high = h.shift(1)
        prev_low = l.shift(1)

        gap = o - prev_close

        gap_abs = gap.abs()

        ################################################################
        # Basic Gap
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_GapPercent",
            values= gap / (prev_close + EPS)
        )

        ################################################################
        # Full Gap
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_FullGapUp",
            values= (l > prev_high).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_FullGapDown",
            values= (h < prev_low).astype(np.int8)
        )

        ################################################################
        # Opening Position
        ################################################################

        prev_range = prev_high - prev_low

        self.add_feature(
            df=df,
            name=f"{prefix}_OpeningStrength",
            values= (o - prev_low) / (prev_range + EPS)
        )

        ################################################################
        # Continuation
        ################################################################

        candle_return = c - o

        close_gap_continuation = (
            ((gap > 0) & (candle_return > 0)) | ((gap < 0) & (candle_return < 0))
        ).astype(np.int8)
        self.add_feature(
            df=df,
            name=f"{prefix}_CloseGapContinuation",
            values=close_gap_continuation
        )

        gap_reversal = (
            ((gap > 0) & (candle_return < 0)) | ((gap < 0) & (candle_return > 0))
        ).astype(np.int8)
        self.add_feature(
            df=df,
            name=f"{prefix}_GapReversal",
            values=gap_reversal
        )

        ################################################################
        # ATR Normalization
        ################################################################

        tr = (h - l).rolling(14).mean()

        self.add_feature(
            df=df,
            name=f"{prefix}_GapSizeATR",
            values= gap_abs / (tr + EPS)
        )

        ################################################################
        # Gap vs Today's Range
        ################################################################

        today_range = h - l

        self.add_feature(
            df=df,
            name=f"{prefix}_GapVsTodayRange",
            values= gap_abs / (today_range + EPS)
        )

        ################################################################
        # Consecutive Gaps
        ################################################################

        gap_up = (gap > 0).astype(np.int8)

        gap_down = (gap < 0).astype(np.int8)

        self.add_feature(
            df=df,
            name=f"{prefix}_ConsecutiveGapUp",
            values= gap_up.groupby((gap_up == 0).cumsum()).cumsum()
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ConsecutiveGapDown",
            values= gap_down.groupby((gap_down == 0).cumsum()).cumsum()
        )

        ################################################################
        # Rolling Gap Statistics
        ################################################################

        rolling_gap = gap_abs.rolling(20).mean()

        rolling_std = gap_abs.rolling(20).std()

        self.add_feature(
            df=df,
            name=f"{prefix}_GapCompression",
            values= gap_abs / (rolling_gap + EPS)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LargeGap",
            values= (gap_abs > (rolling_gap + rolling_std)).astype(np.int8)
        )

        return df
