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
    validate_positive_integer,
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
class PriceActionConfig:
    """
    Configuration for PriceActionFeatures.
    """
    enabled: bool = True
    copy: bool = True
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "PA"

    ###########################################################################
    # Thresholds
    ###########################################################################

    doji_like_body_to_range_ratio: float = 0.1
    compression_window: int = 20
    compression_min_periods: int = 5

    def __post_init__(self) -> None:
        validate_common_config(self)

        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")

        try:
            float_dtype = np.dtype(self.float_dtype)
        except TypeError as cause:
            raise TypeError(
                "float_dtype must identify a NumPy floating dtype."
            ) from cause
        if float_dtype.name not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype.name)

        try:
            int_dtype = np.dtype(self.int_dtype)
        except TypeError as cause:
            raise TypeError(
                "int_dtype must identify a NumPy integer dtype."
            ) from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        object.__setattr__(self, "int_dtype", int_dtype.name)

        object.__setattr__(
            self,
            "compression_window",
            validate_positive_integer("compression_window", self.compression_window),
        )
        object.__setattr__(
            self,
            "compression_min_periods",
            validate_positive_integer(
                "compression_min_periods",
                self.compression_min_periods,
            ),
        )
        if self.compression_min_periods > self.compression_window:
            raise ValueError(
                "compression_min_periods cannot exceed compression_window."
            )

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        if not 0.0 < self.doji_like_body_to_range_ratio < 1.0:
            raise ValueError(
                "doji_like_body_to_range_ratio must be between zero and one."
            )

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
            version="2.0.0",
            description="Price action feature generator.",
            feature_prefix=self._config.feature_prefix,
            tags=[
                "price",
                "candlestick",
                "geometry",
            ]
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

        data = self._candle_geometry(data, external_cache)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Validation
    ###########################################################################

    ####################################################################
    # Candle Geometry: 32
    ####################################################################

    def _candle_geometry(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        o = cache.open
        h = cache.high
        l = cache.low  # noqa: E741
        c = cache.close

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
            values=abs_body,
            valid_range=(0.0, None)
        )

        self._add_feature(
            df=df,
            name="Range",
            values=candle_range,
            valid_range=(0.0, None)
        )

        self._add_feature(
            df=df,
            name="UpperShadow",
            values=upper_shadow,
            valid_range=(0.0, None)
        )

        self._add_feature(
            df=df,
            name="LowerShadow",
            values=lower_shadow,
            valid_range=(0.0, None)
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
            values=(
                abs_body
                <= candle_range * self._config.doji_like_body_to_range_ratio
            ).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        ################################################################
        # Ratios
        ################################################################

        # Range-normalized candle geometry is undefined when High == Low.
        # Preserve that information as missingness rather than manufacturing
        # directional locations or a perfect marubozu score via epsilon division.
        safe_range = candle_range.replace(0.0, np.nan)

        self._add_feature(
            df=df,
            name="AbsBodyRatio",
            values=(abs_body / safe_range),
            normalized=True,
            valid_range=(0, 1.0),
        )

        self._add_feature(
            df=df,
            name="BodyRatio",
            values=(body / safe_range),
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="UpperShadowRatio",
            values=(upper_shadow / safe_range),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="LowerShadowRatio",
            values=(lower_shadow / safe_range),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="ShadowRatio",
            values=total_shadow / safe_range,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ################################################################
        # Body Position
        ################################################################

        self._add_feature(
            df=df,
            name="Midpoint",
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
            values=(c - l) / safe_range,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="OpenLocation",
            values=(o - l) / safe_range,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="BodyCenterLocation",
            values=((o + c) / 2.0 - l) / safe_range,
            normalized=True,
            valid_range=(0.0, 1.0),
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
            values=1.0 - (total_shadow / safe_range),
            normalized=True,
            valid_range=(0.0, 1.0),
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
            values=(upper_shadow - lower_shadow) / safe_range,
            valid_range=(-1.0, 1.0),
        )

        ################################################################
        # Candle Compression
        ################################################################

        rolling_range = (
            candle_range
            .rolling(
                window=self._config.compression_window,
                min_periods=self._config.compression_min_periods,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name=f"RangeVsMean{self._config.compression_window}",
            values=candle_range / (rolling_range + EPS ),
            valid_range=(0.0, None),
        )

        ################################################################
        # Body Compression
        ################################################################

        rolling_body = (
            abs_body
            .rolling(
                window=self._config.compression_window,
                min_periods=self._config.compression_min_periods,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name=f"BodyVsMean{self._config.compression_window}",
            values=abs_body / (rolling_body + EPS),
            valid_range=(0, None),
        )

        ################################################################
        # Shadow Compression
        ################################################################

        rolling_shadow = (
            total_shadow
            .rolling(
                window=self._config.compression_window,
                min_periods=self._config.compression_min_periods,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name=f"ShadowVsMean{self._config.compression_window}",
            values= total_shadow / (rolling_shadow + EPS),
            valid_range=(0.0, None),
        )

        return df
