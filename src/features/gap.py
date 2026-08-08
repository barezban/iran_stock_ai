from __future__ import annotations

from dataclasses import dataclass, field

from typing import Literal, Optional, Union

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
class GapConfig:
    """
    Configuration for GapFeatures.
    """

    enabled: bool = True
    copy: bool = True
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = (False,)

    def __post_init__(self) -> None:
        validate_common_config(self)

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
    Generate price-gap features.

    A price gap describes the relationship between the current
    candle and the previous candle.

    Features include:
        - open gap relative to previous close
        - full gap above/below previous candle
        - gap size normalized by price
        - gap size normalized by previous range
        - gap direction
        - gap fill percentage
        - gap rejection
        - gap continuation
        - multi-day gap behavior
        - gap frequency
        - gap z-score

    Notes
    -----
    Only present and historical information is used.
    No future information is introduced.
    """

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
            feature_prefix="GAP",
            tags=[
                "gap feature",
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

        data = self._gap_features(data)

        return data

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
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
    ) -> GapCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open_ = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return GapCache(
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
    # Gap Features: 12
    ####################################################################

    def _gap_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        h = df[HIGH].astype("float64")
        c = df[CLOSE].astype("float64")
        o = df[OPEN].astype("float64")
        l = df[LOW].astype("float64")  # noqa: E741

        prev_o = c.shift(1)
        prev_h = h.shift(1)
        prev_l = l.shift(1)
        prev_c = c.shift(1)

        prev_range = prev_h - prev_l

        safe_prev_close = prev_c.replace(0, np.nan)
        safe_prev_range = prev_range.replace(0, np.nan)

        gap = o - prev_o

        gap_abs = gap.abs()

        ################################################################
        # 1. Basic opening gap
        #
        # Positive:
        # today's open above yesterday's close.
        #
        # Negative:
        # today's open below yesterday's close.
        # ################################################################

        open_gap = o - prev_c

        open_gap_pct = open_gap / safe_prev_close

        self._add_feature(
            df,
            "OpenGap",
            open_gap,
        )

        self._add_feature(
            df,
            "OpenGapPct",
            open_gap_pct,
        )

        self._add_feature(
            df,
            "AbsOpenGapPct",
            open_gap_pct.abs(),
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 2. Gap direction
        # ==========================================================

        self._add_feature(
            df,
            "GapUp",
            (open_gap > 0).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "GapDown",
            (open_gap < 0).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 3. Gap relative to previous candle range
        #
        # Useful because a 2% gap may be huge for a low-volatility
        # stock but insignificant for a highly volatile stock.
        # ==========================================================

        self._add_feature(
            df,
            "OpenGapVsPrevRange",
            open_gap / safe_prev_range,
        )

        self._add_feature(
            df,
            "AbsOpenGapVsPrevRange",
            open_gap.abs() / safe_prev_range,
            valid_range=(0.0, None),
        )

        ################################################################
        # 4. True / full gap
        #
        # Full gap up:
        # today's LOW > yesterday's HIGH
        #
        # Full gap down:
        # today's HIGH < yesterday's LOW
        ################################################################

        self._add_feature(
            df=df,
            name="FullGapUp",
            values= (l > prev_h).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df=df,
            name="FullGapDown",
            values= (h < prev_l).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 5. Full gap magnitude
        # ==========================================================

        gap_above_prev_high = (l - prev_h).clip(lower=0)

        gap_below_prev_low = (prev_l - h).clip(lower=0)

        self._add_feature(
            df,
            "FullGapUpPct",
            gap_above_prev_high / safe_prev_close,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "FullGapDownPct",
            gap_below_prev_low / safe_prev_close,
            valid_range=(0.0, None),
        )

        ################################################################
        # 6. Opening location relative to previous candle
        #
        # 0   = at previous low
        # 1   = at previous high
        # >1  = above previous high
        # <0  = below previous low
        # ################################################################

        self._add_feature(
            df=df,
            name="OpenVsPrevRangeLocation",
            values= (o - prev_l) / safe_prev_range
        )

        # ==========================================================
        # 7. Close location relative to previous candle
        # ==========================================================

        self._add_feature(
            df=df,
            name="CloseVsPrevRangeLocation",
            values=(c - prev_l) / safe_prev_range,
        )

        # ==========================================================
        # 8. Gap fill
        #
        # Gap-up example:
        #
        # Prev close = 100
        # Today open = 105
        #
        # If today's low reaches 102.5:
        # 50% of the opening gap was filled.
        #
        # Gap-down uses today's high analogously.
        # ==========================================================

        gap_abs = open_gap.abs().replace(
            0,
            np.nan,
        )

        gap_up_fill = (o - l) / gap_abs

        gap_down_fill = (h - o) / gap_abs

        gap_fill = pd.Series(
            np.nan,
            index=df.index,
            dtype="float64",
        )

        gap_fill.loc[open_gap > 0] = gap_up_fill.loc[open_gap > 0]

        gap_fill.loc[open_gap < 0] = gap_down_fill.loc[open_gap < 0]

        # 0 = no fill
        # 1 = fully filled
        # >1 has no additional meaning for this feature,
        # so clip it.
        gap_fill = gap_fill.clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df,
            "GapFillPct",
            gap_fill,
            normalized=True,
        )

        # ==========================================================
        # 9. Gap remained open
        #
        # 1 means the price never returned to previous close
        # during the current candle.
        # ==========================================================

        gap_up_unfilled = (open_gap > 0) & (l > prev_c)

        gap_down_unfilled = (open_gap < 0) & (h < prev_c)

        self._add_feature(
            df,
            "GapUnfilled",
            (gap_up_unfilled | gap_down_unfilled).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 10. Gap fully filled
        # ==========================================================

        gap_up_filled = (open_gap > 0) & (l <= prev_c)

        gap_down_filled = (open_gap < 0) & (h >= prev_c)

        self._add_feature(
            df,
            "GapFullyFilled",
            (gap_up_filled | gap_down_filled).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        ################################################################
        # 11. Gap continuation
        #
        # Did the candle close farther in the direction of the gap?
        #
        # Gap up:
        # close > open
        #
        # Gap down:
        # close < open
        ################################################################

        candle_return = c - o

        close_gap_continuation = (
            ((open_gap > 0) & (candle_return > 0)) | ((open_gap < 0) & (candle_return < 0))
        ).astype(np.int8)

        self._add_feature(
            df=df,
            name="CloseGapContinuation",
            values=close_gap_continuation,
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 12. Gap rejection
        #
        # Gap exists, but candle closes in the opposite direction.
        # ==========================================================

        gap_rejection = (
            ((open_gap > 0) & (candle_return < 0)) | ((open_gap < 0) & (candle_return > 0))
        ).astype(np.int8)

        self._add_feature(
            df=df,
            name="GapRejection",
            values=gap_rejection,
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 13. Signed gap continuation strength
        #
        # Example:
        #
        # positive gap + bullish intraday move -> positive
        # negative gap + bearish intraday move -> positive
        #
        # negative values indicate rejection.
        # ==========================================================

        intraday_return = (c - o) / o.replace(0, np.nan)

        gap_sign = np.sign(open_gap)

        continuation_strength = gap_sign * intraday_return

        self._add_feature(
            df,
            "GapContinuationStrength",
            continuation_strength,
        )

        # ==========================================================
        # 14. Close relative to previous close
        #
        # Useful for distinguishing:
        #
        # gap up + strong close
        # gap up + complete reversal
        # ==========================================================

        close_vs_prev_close = (c - prev_c) / safe_prev_close

        self._add_feature(
            df,
            "CloseVsPrevClose",
            close_vs_prev_close,
        )

        # ==========================================================
        # 15. Gap retention
        #
        # How much of the initial opening gap survives by close?
        #
        # Example:
        #
        # prev close = 100
        # open       = 105
        # close      = 104
        #
        # retention = 4 / 5 = 0.8
        # ==========================================================

        gap_retention = (c - prev_c) / open_gap.replace(0, np.nan)

        self._add_feature(
            df,
            "GapRetention",
            gap_retention,
        )

        # ==========================================================
        # 16. Same-direction consecutive gaps
        # ==========================================================

        gap_direction = pd.Series(
            np.sign(open_gap),
            index=df.index,
        )

        previous_gap_direction = gap_direction.shift(1)

        same_gap_direction = (gap_direction != 0) & (
            gap_direction == previous_gap_direction
        )

        self._add_feature(
            df,
            "ConsecutiveSameDirectionGap",
            same_gap_direction.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 17. Gap reversal relative to previous day's gap
        # ==========================================================

        gap_direction_reversal = (
            (gap_direction != 0)
            & (previous_gap_direction != 0)
            & (gap_direction != previous_gap_direction)
        )

        self._add_feature(
            df,
            "GapDirectionReversal",
            gap_direction_reversal.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 18. Rolling gap frequency
        # ==========================================================

        has_gap = (open_gap.abs() > 0).astype(float)

        gap_up_float = (open_gap > 0).astype(float)

        gap_down_float = (open_gap < 0).astype(float)

        self._add_feature(
            df,
            "GapFrequency5",
            has_gap.rolling(
                5,
                min_periods=1,
            ).mean(),
            normalized=True,
        )

        self._add_feature(
            df,
            "GapUpFrequency5",
            gap_up_float.rolling(
                5,
                min_periods=1,
            ).mean(),
            normalized=True,
        )

        self._add_feature(
            df,
            "GapDownFrequency5",
            gap_down_float.rolling(
                5,
                min_periods=1,
            ).mean(),
            normalized=True,
        )

        # ==========================================================
        # 19. Rolling mean absolute gap
        # ==========================================================

        abs_gap_pct = open_gap_pct.abs()

        self._add_feature(
            df,
            "MeanAbsGapPct5",
            abs_gap_pct.rolling(
                5,
                min_periods=2,
            ).mean(),
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "MeanAbsGapPct20",
            abs_gap_pct.rolling(
                20,
                min_periods=5,
            ).mean(),
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 20. Gap size relative to recent gaps
        # ==========================================================

        rolling_gap_mean = open_gap_pct.rolling(
            20,
            min_periods=5,
        ).mean()

        rolling_gap_std = open_gap_pct.rolling(
            20,
            min_periods=5,
        ).std(ddof=0)

        gap_zscore = (open_gap_pct - rolling_gap_mean) / rolling_gap_std.replace(
            0, np.nan
        )

        self._add_feature(
            df,
            "GapZScore20",
            gap_zscore,
        )

        # ==========================================================
        # 21. Absolute gap abnormality
        # ==========================================================

        rolling_abs_gap = abs_gap_pct.rolling(
            20,
            min_periods=5,
        ).mean()

        gap_abnormality = abs_gap_pct / rolling_abs_gap.replace(0, np.nan)

        self._add_feature(
            df,
            "GapAbnormality20",
            gap_abnormality,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 22. Gap versus candle body
        # ==========================================================

        body = (c - o).abs()

        gap_vs_body = open_gap.abs() / body.replace(0, np.nan)

        self._add_feature(
            df,
            "GapVsBody",
            gap_vs_body,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 23. Gap versus current candle range
        # ==========================================================

        current_range = (h - l).replace(0, np.nan)

        self._add_feature(
            df,
            "GapVsCurrentRange",
            open_gap.abs() / current_range,
            valid_range=(0.0, None),
        )

        return df
