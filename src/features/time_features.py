"""
===============================================================================
Time Features
===============================================================================

Temporal feature engineering for the Iranian stock market.

Design Goals
------------
1. Production quality
2. Fully vectorized
3. No look-ahead bias
4. Configuration driven
5. Compatible with FeaturePipeline

Iterations
----------
1. Infrastructure
2. Calendar Features
3. Cyclical Features
4. Trading History Features
5. Seasonal Features
6. Time Intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import re

import jdatetime
import numpy as np
import pandas as pd

from config.constants import JALALI_DATE_COLUMN

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_positive_integer,
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-12

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

JALALI_MONTHS = 12

JALALI_WEEKDAYS = 7

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class TimeFeaturesConfig:
    """Configuration for TimeFeatures."""

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Date column
    ###########################################################################

    date_column: str = JALALI_DATE_COLUMN

    ###########################################################################
    # Feature groups
    ###########################################################################

    include_calendar: bool = True
    include_cyclical: bool = True
    include_history: bool = True
    include_seasonality: bool = True
    trading_days_per_year: int = 245

    ###############################################################################
    # Seasonal configuration
    ###############################################################################

    boundary_window: int = 3

    def __post_init__(self) -> None:
        validate_common_config(self)
        for name in (
            "include_calendar",
            "include_cyclical",
            "include_history",
            "include_seasonality",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")

        object.__setattr__(
            self,
            "date_column",
            validate_non_blank("date_column", self.date_column),
        )

        validate_positive_integer("trading_days_per_year", self.trading_days_per_year)

        validate_positive_integer("boundary_window", self.boundary_window)

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class TimeCache:
    """
    Cached datetime components.

    All temporal features are derived from these cached values to avoid
    repeatedly accessing DatetimeIndex properties.
    """

    ###########################################################################
    # Original date strings
    ###########################################################################

    date: pd.Series

    ###########################################################################
    # Parsed Jalali objects
    ###########################################################################

    jalali: pd.Series

    ###########################################################################
    # Fast components
    ###########################################################################

    year: pd.Series
    month: pd.Series
    day: pd.Series

    ###########################################################################
    # Calendar fields
    ###########################################################################

    weekday: pd.Series
    day_of_year: pd.Series
    week_of_year: pd.Series
    quarter: pd.Series

    ###########################################################################
    # Calendar flags
    ###########################################################################

    is_month_start: pd.Series
    is_month_end: pd.Series
    is_quarter_start: pd.Series
    is_quarter_end: pd.Series

    ###########################################################################
    # Trading history
    ###########################################################################

    trading_day_index: pd.Series
    days_in_month: pd.Series
    days_in_year: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class TimeFeatures(BaseFeatureGenerator):
    """
    Production-quality temporal feature generator.
    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
        self,
        config: TimeFeaturesConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, TimeFeaturesConfig)
        
        feature_metadata = FeatureMetadata(
            name="TimeFeatures",
            category="time_features",
            version="1.0.0",
            description="Jalali calendar and trading-history feature generator.",
            feature_prefix="Time",
            tags=("calendar", "jalali", "seasonality"),
        )
        
        super().__init__(
            metadata=feature_metadata,
            configuration=self._config,
        )

    ###########################################################################
    # Public API
    ###########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """Generate all Time features."""
        
        if not self.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)
        
        self._validate(df)

        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        ###########################################################################
        # Feature generation iterations
        ###########################################################################

        if self._config.include_calendar:
            data = self._calendar_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_cyclical:
            data = self._cyclical_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_history:
            data = self._history_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_seasonality:
            data = self._seasonality_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        data = self._time_intelligence(data, cache)
        data = self.flush_feature_batch(data)

        if self._config.fillna:
            data.replace(
                [np.inf, -np.inf],
                np.nan,
                inplace=True,
            )

        return self.finalize_frame(data, source_columns)

    ###############################################################################
    # Validation
    ###############################################################################

    def _validate(
        self,
        df: pd.DataFrame,
    ) -> None:

        column = self._config.date_column

        if column not in df.columns:
            raise KeyError(f"Missing date column '{column}'.")

        date = df[column].astype("string")

        invalid = ~date.str.fullmatch(DATE_PATTERN.pattern)

        if invalid.any():
            first = date.loc[invalid].iloc[0]

            raise ValueError(f"Invalid Jalali date format: {first}")

    ###############################################################################
    # Cache Builder
    ###############################################################################

    def _build_cache(
        self,
        df: pd.DataFrame,
    ) -> TimeCache:
        column = self._config.date_column

        date = df[column].astype("string")

        ###########################################################################
        # Fast extraction
        ###########################################################################

        year = date.str[:4].astype(np.int16)

        month = date.str[5:7].astype(np.int8)

        day = date.str[8:10].astype(np.int8)

        ###########################################################################
        # Parse only once
        ###########################################################################

        jalali = date.map(self._parse_jalali)

        ###########################################################################
        # Calendar fields
        ###########################################################################

        weekday = jalali.map(lambda d: d.weekday()).astype(np.int8)

        day_of_year = jalali.map(lambda d: d.timetuple().tm_yday).astype(np.int16)

        week_of_year = (((day_of_year - 1) // 7) + 1).astype(np.int8)

        quarter = (((month - 1) // 3) + 1).astype(np.int8)

        ###########################################################################
        # Flags
        ###########################################################################

        is_month_start = day == 1

        is_month_end = jalali.map(
            lambda d: d.day == jdatetime.j_days_in_month[d.month - 1]
        )

        is_quarter_start = (day == 1) & month.isin([1, 4, 7, 10])

        is_quarter_end = is_month_end & month.isin([3, 6, 9, 12])

        ###########################################################################
        # Trading index
        ###########################################################################

        trading_day_index = pd.Series(
            np.arange(
                len(df),
                dtype=np.int32,
            ),
            index=df.index,
        )

        days_in_month = month.map(lambda m: jdatetime.j_days_in_month[m - 1]).astype(
            np.int8
        )

        ###############################################################################
        # Days in Jalali year
        ###############################################################################

        days_in_year = year.map(
            lambda y: (366 if jdatetime.date(int(y), 1, 1).isleap() else 365)
        ).astype(np.int16)

        ###########################################################################
        # Build cache
        ###########################################################################

        return TimeCache(
            date=date,
            jalali=jalali,
            year=year,
            month=month,
            day=day,
            weekday=weekday,
            day_of_year=day_of_year,
            week_of_year=week_of_year,
            quarter=quarter,
            is_month_start=is_month_start,
            is_month_end=is_month_end,
            is_quarter_start=is_quarter_start,
            is_quarter_end=is_quarter_end,
            trading_day_index=trading_day_index,
            days_in_month=days_in_month,
            days_in_year=days_in_year,
        )

    ###########################################################################
    # Utilities
    ###########################################################################

    @staticmethod
    def _normalize(
        series: pd.Series,
    ) -> pd.Series:
        """
        Min-max normalize to [0, 1].
        """

        minimum = series.expanding(min_periods=1).min()

        maximum = series.expanding(min_periods=1).max()

        return ((series - minimum) / (maximum - minimum + EPS)).astype(np.float32)

    @staticmethod
    def _fill_missing(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Replace infinities with NaN.
        """

        return df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    @staticmethod
    def _parse_jalali(
        date: str,
    ) -> jdatetime.date:
        """
        Parse yyyy-mm-dd string.
        """

        return jdatetime.date.fromisoformat(date)

    @staticmethod
    def _cyclical_encoding(
        values: pd.Series,
        period: int,
    ) -> tuple[pd.Series, pd.Series]:
        """
        Convert a periodic variable into its sine/cosine representation.

        Parameters
        ----------
        values
            Integer values in [0, period-1] or [1, period].

        period
            Cycle length.

        Returns
        -------
        (sin, cos)
        """

        angle = 2.0 * np.pi * values.astype(np.float32) / period

        return (
            np.sin(angle).astype(np.float32),
            np.cos(angle).astype(np.float32),
        )

    ###############################################################################
    # Iteration 2
    # Calendar Features
    ###############################################################################

    def _calendar_features(
        self,
        df: pd.DataFrame,
        cache: TimeCache,
    ) -> pd.DataFrame:
        """
        Generate Jalali calendar features.

        Produced Features
        -----------------
        JalaliMonth

        JalaliDayOfMonth

        JalaliDayOfWeek

        JalaliWeekOfYear

        IsMonthStart

        IsMonthEnd

        Notes
        -----
        All values are extracted from the cached Jalali calendar information.

        No additional parsing is performed.
        """

        ###########################################################################
        # Month
        ###########################################################################

        self.add_feature(
            df=df,
            name="JalaliMonth",
            values=pd.Series(cache.month.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Day of month
        ###########################################################################

        self.add_feature(
            df=df,
            name="JalaliDayOfMonth",
            values=pd.Series(cache.day.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Day of week
        #
        # Saturday = 0
        # ...
        # Friday = 6
        ###########################################################################

        self.add_feature(
            df=df,
            name="JalaliDayOfWeek",
            values=pd.Series(cache.weekday.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Week of year
        ###########################################################################

        self.add_feature(
            df=df,
            name="JalaliWeekOfYear",
            values=pd.Series(cache.week_of_year.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Month start
        ###########################################################################

        self.add_feature(
            df=df,
            name="IsMonthStart",
            values=pd.Series(cache.is_month_start.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Month end
        ###########################################################################

        self.add_feature(
            df=df,
            name="IsMonthEnd",
            values=pd.Series(cache.is_month_end.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Register feature names
        ###########################################################################

        self._feature_columns.extend(
            [
                "JalaliMonth",
                "JalaliDayOfMonth",
                "JalaliDayOfWeek",
                "JalaliWeekOfYear",
                "IsMonthStart",
                "IsMonthEnd",
            ]
        )

        return df

    ###############################################################################
    # Iteration 3
    # Cyclical Features
    ###############################################################################

    def _cyclical_features(
        self,
        df: pd.DataFrame,
        cache: TimeCache,
    ) -> pd.DataFrame:
        """
        Generate cyclical calendar encodings.

        Produced Features
        -----------------
        JalaliMonthSin

        JalaliMonthCos

        JalaliWeekdaySin

        JalaliWeekdayCos

        Notes
        -----
        Integer calendar variables imply artificial discontinuities
        (e.g. month 12 and month 1).

        Sine/Cosine encoding preserves the circular structure of the
        Jalali calendar.
        """

        ###########################################################################
        # Month
        ###########################################################################

        month_zero_based = cache.month - 1

        month_sin, month_cos = self._cyclical_encoding(
            month_zero_based,
            JALALI_MONTHS,
        )

        self.add_feature(
            df=df,
            name="JalaliMonthSin",
            values=pd.Series(month_sin, index=df.index),
        )

        self.add_feature(
            df=df,
            name="JalaliMonthCos",
            values=pd.Series(month_cos, index=df.index),
        )

        ###########################################################################
        # Weekday
        ###########################################################################

        weekday_sin, weekday_cos = self._cyclical_encoding(
            cache.weekday,
            JALALI_WEEKDAYS,
        )

        self.add_feature(
            df=df,
            name="JalaliWeekdaySin",
            values=pd.Series(weekday_sin, index=df.index),
        )

        self.add_feature(
            df=df,
            name="JalaliWeekdayCos",
            values=pd.Series(weekday_cos, index=df.index),
        )

        ###########################################################################
        # Register feature names
        ###########################################################################

        self._feature_columns.extend(
            [
                "JalaliMonthSin",
                "JalaliMonthCos",
                "JalaliWeekdaySin",
                "JalaliWeekdayCos",
            ]
        )

        return df

    ###############################################################################
    # Iteration 4
    # Trading History Features
    ###############################################################################

    def _history_features(
        self,
        df: pd.DataFrame,
        cache: TimeCache,
    ) -> pd.DataFrame:
        """
        Generate trading-history features.

        Features
        --------
        TradingDayIndex

        TradingProgress

        TradingProgressCentered

        YearsSinceListing

        Notes
        -----
        These features describe where the current observation lies
        within the lifetime of the stock rather than within the
        calendar year.
        """

        ###########################################################################
        # Trading Day Index
        ###########################################################################

        trading_index = cache.trading_day_index.astype(np.int32)

        self.add_feature(
            df=df,
            name="TradingDayIndex",
            values=pd.Series(trading_index, index=df.index),
        )

        ###########################################################################
        # Trading Progress
        ###########################################################################

        total_days = max(len(df) - 1, 1)

        progress = trading_index.astype(np.float32) / total_days

        self.add_feature(
            df=df,
            name="TradingProgress",
            values=pd.Series(progress.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Centered Progress
        ###########################################################################

        centered_progress = 2.0 * progress - 1.0

        self.add_feature(
            df=df,
            name="TradingProgressCentered",
            values=pd.Series(centered_progress.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Approximate Years Since Listing
        #
        # Iranian market has roughly 245 trading sessions per year.
        ###########################################################################

        years = trading_index.astype(np.float32) / self._config.trading_days_per_year

        self.add_feature(
            df=df,
            name="YearsSinceListing",
            values=pd.Series(years.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "TradingDayIndex",
                "TradingProgress",
                "TradingProgressCentered",
                "YearsSinceListing",
            ]
        )

        return df

    ###############################################################################
    # Iteration 5
    # Seasonal Features
    ###############################################################################

    def _seasonality_features(
        self,
        df: pd.DataFrame,
        cache: TimeCache,
    ) -> pd.DataFrame:
        """
        Generate Jalali seasonality features.

        Produced Features
        -----------------
        IsQuarterStart

        IsQuarterEnd

        NearMonthBoundary

        Notes
        -----
        These features capture recurring calendar regimes rather than
        raw calendar values.
        """

        ###########################################################################
        # Quarter start
        ###########################################################################

        self.add_feature(
            df=df,
            name="IsQuarterStart",
            values=pd.Series(cache.is_quarter_start.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Quarter end
        ###########################################################################

        self.add_feature(
            df=df,
            name="IsQuarterEnd",
            values=pd.Series(cache.is_quarter_end.astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Near month boundary
        ###########################################################################

        days_in_month = cache.days_in_month

        window = self._config.boundary_window

        near_start = cache.day <= window

        near_end = cache.day > (days_in_month - window)

        self.add_feature(
            df=df,
            name="NearMonthBoundary",
            values=pd.Series((near_start | near_end).astype(np.int8), index=df.index),
        )

        ###########################################################################
        # Register feature names
        ###########################################################################

        self._feature_columns.extend(
            [
                "IsQuarterStart",
                "IsQuarterEnd",
                "NearMonthBoundary",
            ]
        )

        return df

    ###############################################################################
    # Iteration 6
    # Time Intelligence
    ###############################################################################

    def _time_intelligence(
        self,
        df: pd.DataFrame,
        cache: TimeCache,
    ) -> pd.DataFrame:
        """
        Construct high-level temporal intelligence features.

        Produced Features
        -----------------
        MonthlyCycleProgress

        QuarterCycleProgress

        YearCycleProgress

        TradingLifecycle

        SeasonalTransitionScore
        """

        ###########################################################################
        # 1. Monthly Cycle Progress
        ###########################################################################

        monthly_progress = (cache.day.astype(np.float32) - 1.0) / (
            cache.days_in_month.astype(np.float32) - 1.0 + EPS
        )

        monthly_progress = monthly_progress.clip(0.0, 1.0)

        self.add_feature(
            df=df,
            name="MonthlyCycleProgress",
            values=pd.Series(monthly_progress.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 2. Quarter Cycle Progress
        ###########################################################################

        quarter_month = (cache.month - 1) % 3

        quarter_progress = (quarter_month.astype(np.float32) + monthly_progress) / 3.0

        quarter_progress = quarter_progress.clip(0.0, 1.0)

        self.add_feature(
            df=df,
            name="QuarterCycleProgress",
            values=pd.Series(quarter_progress.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 3. Year Cycle Progress
        ###########################################################################

        year_progress = (cache.day_of_year.astype(np.float32) - 1.0) / 365.0

        year_progress = year_progress.clip(0.0, 1.0)

        self.add_feature(
            df=df,
            name="YearCycleProgress",
            values=pd.Series(year_progress.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 4. Trading Lifecycle
        ###########################################################################

        df = self.flush_feature_batch(df, continue_batch=True)

        lifecycle = 2.0 * df["TradingProgress"] - 1.0

        lifecycle = lifecycle.clip(-1.0, 1.0)

        self.add_feature(
            df=df,
            name="TradingLifecycle",
            values=pd.Series(lifecycle.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 5. Seasonal Transition Score
        ###########################################################################

        transition = (
            0.40 * df["NearMonthBoundary"].astype(np.float32)
            + 0.30 * df["IsMonthStart"].astype(np.float32)
            + 0.30 * df["IsMonthEnd"].astype(np.float32)
        )

        transition = transition.clip(0.0, 1.0)

        transition = np.maximum(transition, df["IsQuarterStart"].astype(np.float32))

        transition = np.maximum(transition, df["IsQuarterEnd"].astype(np.float32))

        self.add_feature(
            df=df,
            name="SeasonalTransitionScore",
            values=pd.Series(transition.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "MonthlyCycleProgress",
                "QuarterCycleProgress",
                "YearCycleProgress",
                "TradingLifecycle",
                "SeasonalTransitionScore",
            ]
        )

        return df
