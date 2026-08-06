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

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class PriceActionConfig:
    """
    Configuration for PriceActionFeatures.
    """
    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Thresholds
    ###########################################################################

    dojiLike_bodyToRange_ratio: float = 0.1

    def __post_init__(self) -> None:
        validate_common_config(self)

        if not 0.0 < self.dojiLike_bodyToRange_ratio < 1.0:
            raise ValueError("dojiLike_bodyToRange_ratio must be between zero and one.")


###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class PriceActionCache:
    """
    Frequently reused series in PriceActionFeatures.
    """

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class PriceActionFeatures(BaseFeatureGenerator):
    """
    Production-quality price action feature generator.

    This class computes multiple groups of price action
    features, including:

    """

    def __init__(
            self,
            config: PriceActionConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, PriceActionConfig)
        
        metadata = FeatureMetadata(
            name="PriceActionFeatures",
            category="price_action",
            version="1.0.0",
            description="Price action feature generator.",
            feature_prefix="Price",
            tags=[
                "price",
                "candlestick",
                "geometry",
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

        self._candle_geometry(df)

        # if self._config.fillna:
        #     data = self._fill_missing(data)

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
    ) -> PriceActionCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return PriceActionCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    ####################################################################
    # Candle Geometry: 26
    ####################################################################

    def _candle_geometry(
        self,
        df: pd.DataFrame,
    ) -> None:

        o = df[OPEN]
        h = df[HIGH]
        l = df[LOW]  # noqa: E741
        c = df[CLOSE]

        ################################################################
        # Basic Geometry
        ################################################################

        body = c - o

        abs_body = body.abs()

        candle_range = h - l

        upper_shadow = h - pd.Series(np.maximum(o, c))

        lower_shadow = pd.Series(np.minimum(o, c)) - l

        ################################################################
        # Basic
        ################################################################

        self.add_feature(
            df=df,
            name="Body",
            values=body
        )

        self.add_feature(
            df=df,
            name="AbsBody",
            values=abs_body
        )

        self.add_feature(
            df=df,
            name="Range",
            values=candle_range
        )

        self.add_feature(
            df=df,
            name="UpperShadow",
            values=upper_shadow
        )

        self.add_feature(
            df=df,
            name="LowerShadow",
            values=lower_shadow
        )

        ################################################################
        # Direction
        ################################################################

        self.add_feature(
            df=df,
            name="Bullish",
            values=(body > 0).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name="Bearish",
            values=(body < 0).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name="DojiLike",
            values=(abs_body < candle_range * self._config.dojiLike_bodyToRange_ratio).astype(np.int8)
        )

        ################################################################
        # Ratios
        ################################################################

        rng = candle_range + EPS

        self.add_feature(
            df=df,
            name="BodyRatio",
            values=(abs_body / rng)
        )

        self.add_feature(
            df=df,
            name="UpperRatio",
            values=(upper_shadow / rng)
        )

        self.add_feature(
            df=df,
            name="LowerRatio",
            values=(lower_shadow / rng)
        )

        self.add_feature(
            df=df,
            name="ShadowRatio",
            values=(upper_shadow + lower_shadow) / rng
        )

        ################################################################
        # Body Position
        ################################################################

        midpoint = (h + l) / 2

        self.add_feature(
            df=df,
            name="MidPoint",
            values=midpoint
        )

        self.add_feature(
            df=df,
            name="CloseAboveMid",
            values=(c > midpoint).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name="OpenAboveMid",
            values=(o > midpoint).astype(np.int8)
        )

        ################################################################
        # Relative Position
        ################################################################

        self.add_feature(
            df=df,
            name="CloseLocation",
            values=(c - l) / rng
        )

        self.add_feature(
            df=df,
            name="OpenLocation",
            values=(o - l) / rng
        )

        self.add_feature(
            df=df,
            name="BodyCenterLocation",
            values=((o + c) / 2 - l) / rng
        )

        ################################################################
        # Shadow Dominance
        ################################################################

        self.add_feature(
            df=df,
            name="UpperDominant",
            values=(upper_shadow > lower_shadow).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name="LowerDominant",
            values=(lower_shadow > upper_shadow).astype(np.int8)
        )

        ################################################################
        # Marubozu
        ################################################################

        marubozu_score = (
            1.0
            - (
                upper_shadow +
                lower_shadow
            ) / rng
        ).clip(0, 1)

        self.add_feature(
            df=df,
            name="MarubozuScore",
            values=marubozu_score
        )

        ################################################################
        # Symmetry
        ################################################################

        shadow_symmetry = (
            1
            - np.abs(
                upper_shadow -
                lower_shadow
            )
            /
            (
                upper_shadow +
                lower_shadow +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name="ShadowSymmetry",
            values=pd.Series(shadow_symmetry)
        )

        ################################################################
        # Wick Balance
        ################################################################

        wick_balance = (
            upper_shadow -
            lower_shadow
        ) / rng

        self.add_feature(
            df=df,
            name="WickBalance",
            values=wick_balance
        )

        ################################################################
        # Candle Compression
        ################################################################

        rolling_range = (
            candle_range
            .rolling(20)
            .mean()
        )

        range_compression = (
            candle_range
            /
            (
                rolling_range +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name="RangeCompression",
            values=range_compression
        )

        ################################################################
        # Body Compression
        ################################################################

        rolling_body = (
            abs_body
            .rolling(20)
            .mean()
        )

        body_compression = (
            abs_body
            /
            (
                rolling_body +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name="BodyCompression",
            values=body_compression
        )

        ################################################################
        # Shadow Compression
        ################################################################

        shadow = (
            upper_shadow +
            lower_shadow
        )

        rolling_shadow = (
            shadow
            .rolling(20)
            .mean()
        )

        shadow_compression = (
            shadow
            /
            (
                rolling_shadow +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name="ShadowCompression",
            values=shadow_compression
        )