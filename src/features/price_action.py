from __future__ import annotations

from dataclasses import dataclass, field

from typing import Optional, Union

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
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

NumericLike = Union[
    pd.Series,
    np.ndarray,
]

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
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = (False,)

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

    This class computes candle geometry features.
    """

    def __init__(
            self,
            config: PriceActionConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, PriceActionConfig)
        
        metadata = FeatureMetadata(
            name=self.__class__.__name__,
            category="Price Action",
            version="1.0.0",
            description="Price action feature generator.",
            feature_prefix="PA",
            tags=[
                "price",
                "candlestick",
                "geometry",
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

        self._validate(data)

        # Reset metadata for this transformation.
        self._reset_feature_tracking()

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._candle_geometry(data)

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
    ) -> PriceActionCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open_ = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return PriceActionCache(
            open=open_,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Candle Geometry: 26
    ####################################################################

    def _candle_geometry(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        o = df[OPEN].astype("float64")
        h = df[HIGH].astype("float64")
        l = df[LOW].astype("float64")  # noqa: E741
        c = df[CLOSE].astype("float64")

        ################################################################
        # Basic Geometry
        ################################################################

        body = c - o
        abs_body = body.abs()

        candle_range = h - l

        upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)

        lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l

        total_shadow = upper_shadow + lower_shadow

        midpoint = (h + l) / 2.0

        ################################################################
        # Basic
        ################################################################

        self._add_feature(
            df=df,
            name="Body",
            values=body
        )

        self._add_feature(
            df=df,
            name="AbsBody",
            values=abs_body
        )

        self._add_feature(
            df=df,
            name="Range",
            values=candle_range
        )

        self._add_feature(
            df=df,
            name="UpperShadow",
            values=upper_shadow
        )

        self._add_feature(
            df=df,
            name="LowerShadow",
            values=lower_shadow
        )

        ################################################################
        # Direction
        ################################################################

        self._add_feature(
            df=df,
            name="Bullish",
            values=(body > 0).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1)
        )

        self._add_feature(
            df=df,
            name="Bearish",
            values=(body < 0).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df=df,
            name="DojiLike",
            values=(abs_body < candle_range * self._config.dojiLike_bodyToRange_ratio).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        ################################################################
        # Ratios
        ################################################################

        rng = candle_range + EPS

        self._add_feature(
            df=df,
            name="AbsBodyRatio",
            values=(abs_body / rng),
            normalized=True
        )

        self._add_feature(
            df=df,
            name="BodyRatio",
            values=(body / rng),
            normalized=True
        )

        self._add_feature(
            df=df,
            name="UpperShadowRatio",
            values=(upper_shadow / rng),
            normalized=True
        )

        self._add_feature(
            df=df,
            name="LowerShadowRatio",
            values=(lower_shadow / rng),
            normalized=True
        )

        self._add_feature(
            df=df,
            name="ShadowRatio",
            values=total_shadow / rng,
            normalized=True
        )

        ################################################################
        # Body Position
        ################################################################

        self._add_feature(
            df=df,
            name="MidPoint",
            values=midpoint,
        )

        self._add_feature(
            df=df,
            name="CloseAboveMid",
            values=(c > midpoint).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df=df,
            name="OpenAboveMid",
            values=(o > midpoint).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        ################################################################
        # Relative Position
        ################################################################

        self._add_feature(
            df=df,
            name="CloseLocation",
            values=(c - l) / rng,
            normalized=True
        )

        self._add_feature(
            df=df,
            name="OpenLocation",
            values=(o - l) / rng,
            normalized=True
        )

        self._add_feature(
            df=df,
            name="BodyCenterLocation",
            values=((o + c) / 2.0 - l) / rng,
            normalized=True
        )

        # ========================================================
        # Relative-to-price features
        #
        # Important when training one model across hundreds
        # of stocks with very different absolute price levels.
        # ========================================================

        safe_close = c.replace(0, np.nan)

        self._add_feature(
            df,
            "BodyPctClose",
            body / safe_close,
        )

        self._add_feature(
            df,
            "AbsBodyPctClose",
            abs_body / safe_close,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "RangePctClose",
            candle_range / safe_close,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "UpperShadowPctClose",
            upper_shadow / safe_close,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "LowerShadowPctClose",
            lower_shadow / safe_close,
            valid_range=(0.0, None),
        )

        ################################################################
        # Shadow Dominance
        ################################################################

        self._add_feature(
            df=df,
            name="UpperShadowDominant",
            values=(upper_shadow > lower_shadow).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df=df,
            name="LowerShadowDominant",
            values=(lower_shadow > upper_shadow).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        ################################################################
        # Marubozu
        ################################################################

        self._add_feature(
            df=df,
            name="MarubozuScore",
            values=1.0 - (total_shadow / rng),
            normalized=True
        )

        ################################################################
        # Symmetry
        ################################################################

        shadow_symmetry = (
            1 - np.abs(upper_shadow - lower_shadow) /
            total_shadow.replace(0, np.nan)
        )

        self._add_feature(
            df=df,
            name="ShadowSymmetry",
            values=shadow_symmetry,
            normalized=True
        )

        ################################################################
        # Wick Balance
        ################################################################

        self._add_feature(
            df=df,
            name="WickBalance",
            values=(upper_shadow - lower_shadow) / rng,
            valid_range=(-1.0, 1.0),
        )

        ################################################################
        # Candle Compression
        ################################################################

        rolling_range = (
            candle_range
            .rolling(window=20, min_periods=5)
            .mean()
        )

        self._add_feature(
            df=df,
            name="RangeVsMean20",
            values=candle_range / (rolling_range + EPS ),
            valid_range=(0.0, None),
        )

        ################################################################
        # Body Compression
        ################################################################

        rolling_body = (
            abs_body
            .rolling(window=20, min_periods=5)
            .mean()
        )

        self._add_feature(
            df=df,
            name="BodyVsMean20",
            values=abs_body / (rolling_body + EPS),
            valid_range=(0, None),
        )

        ################################################################
        # Shadow Compression
        ################################################################

        rolling_shadow = (
            total_shadow
            .rolling(window=20, min_periods=5)
            .mean()
        )

        self._add_feature(
            df=df,
            name="ShadowVsMean20",
            values= total_shadow / (rolling_shadow + EPS),
            valid_range=(0.0, None),
        )

        return df