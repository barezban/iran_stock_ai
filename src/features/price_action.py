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
        self._metadata.feature_names = []

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._candle_geometry(data)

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
    # Central feature creation helper
    ####################################################################

    def _add_feature(
        self,
        df: pd.DataFrame,
        name: str,
        values: NumericLike,
        *,
        dtype: Optional[str] = None,
        normalized: bool = False,
        valid_range: Optional[
            tuple[Optional[float], Optional[float]]
        ] = None,
        allow_existing: bool = False,
    ) -> None:
        """
        Add a feature to the DataFrame in a controlled manner.

        Parameters
        ----------
        df:
            Target DataFrame.

        name:
            Name of the new feature.

        values:
            Feature values. Maybe a Series or NumPy array.

        dtype:
            Explicit dtype.

            If None:
                boolean / integer-like -> int8
                continuous numeric     -> float32

        normalized:
            Whether this feature is conceptually normalized.

            When True and `valid_range` is None,
            the default expected range is [0, 1].

        valid_range:
            Optional expected range:

                (minimum, maximum)

            Examples:
                (0.0, 1.0)
                (-1.0, 1.0)
                (0.0, None)

        allow_existing:
            If False, attempting to overwrite an existing
            column raises an exception.

        Returns
        -------
        None

        Notes
        -----
        This method mutates `df` intentionally.
        """

        # --------------------------------------------------------
        # 1. Validate name
        # --------------------------------------------------------

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Feature name must be a non-empty string."
            )

        # --------------------------------------------------------
        # 2. Prevent accidental overwrite
        # --------------------------------------------------------

        if (
            name in df.columns
            and not allow_existing
        ):
            raise ValueError(
                f"Feature '{name}' already exists "
                f"in DataFrame."
            )

        if (
            name in self._metadata.feature_names and not allow_existing
        ):
            raise ValueError(
                f"Feature '{name}' has already been "
                f"generated in this transformation."
            )

        # --------------------------------------------------------
        # 3. Convert input into a Series with matching index
        # --------------------------------------------------------

        if isinstance(values, pd.Series):
            series = values.reindex(df.index)

        else:
            values_array = np.asarray(values)

            if len(values_array) != len(df):
                raise ValueError(
                    f"Feature '{name}' length "
                    f"({len(values_array)}) does not match "
                    f"DataFrame length ({len(df)})."
                )

            series = pd.Series(
                values_array,
                index=df.index,
                name=name,
            )

        # --------------------------------------------------------
        # 4. Ensure numeric values
        # --------------------------------------------------------

        if not pd.api.types.is_numeric_dtype(series):
            try:
                series = pd.to_numeric(
                    series,
                    errors="raise",
                )
            except Exception as exc:
                raise TypeError(
                    f"Feature '{name}' must contain "
                    f"numeric values."
                ) from exc

        # --------------------------------------------------------
        # 5. Replace +/- infinity with NaN
        # --------------------------------------------------------

        series = series.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        # --------------------------------------------------------
        # 6. Choose dtype automatically
        # --------------------------------------------------------

        if dtype is None:
            if (
                pd.api.types.is_bool_dtype(series)
                or pd.api.types.is_integer_dtype(series)
            ):
                dtype = self._config.int_dtype
            else:
                dtype = self._config.float_dtype

        # --------------------------------------------------------
        # 7. Validate range
        # --------------------------------------------------------

        if normalized and valid_range is None:
            valid_range = (0.0, 1.0)

        if valid_range is not None:

            minimum, maximum = valid_range

            finite_values = series.dropna()

            if not finite_values.empty:

                below_min = (
                    minimum is not None
                    and (finite_values < minimum).any()
                )

                above_max = (
                    maximum is not None
                    and (finite_values > maximum).any()
                )

                if below_min or above_max:

                    observed_min = finite_values.min()
                    observed_max = finite_values.max()

                    message = (
                        f"Feature '{name}' is outside "
                        f"expected range "
                        f"{valid_range}. "
                        f"Observed range: "
                        f"[{observed_min}, {observed_max}]"
                    )

                    if self._config.strict_range_validation:
                        raise ValueError(message)

                    # Non-strict mode:
                    # clip only when both boundaries are meaningful.
                    lower = (
                        minimum
                        if minimum is not None
                        else -np.inf
                    )

                    upper = (
                        maximum
                        if maximum is not None
                        else np.inf
                    )

                    series = series.clip(
                        lower=lower,
                        upper=upper,
                    )

        # --------------------------------------------------------
        # 8. Cast to standardized dtype
        # --------------------------------------------------------

        try:
            series = series.astype(dtype)

        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Unable to cast feature '{name}' "
                f"to dtype '{dtype}'."
            ) from exc

        # --------------------------------------------------------
        # 9. Add feature
        # --------------------------------------------------------

        df[name] = series

        # --------------------------------------------------------
        # 10. Record metadata
        # --------------------------------------------------------

        if name not in self._metadata.feature_names:
            feature_name = self._metadata.feature_prefix + name
            self._metadata.feature_names.append(feature_name)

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