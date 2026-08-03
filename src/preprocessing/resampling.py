"""Financially correct and auditable OHLCV timeframe resampling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)

from .base import BasePreprocessor
from .exceptions import ResamplingError


RESAMPLING_REPORT_ATTR = "iran_stock_ai.resampling_report"
BarDatePolicy = Literal["last_observation", "period_end"]
OptionalColumnPolicy = Literal["last", "drop", "error"]


@dataclass(frozen=True, slots=True)
class OHLCVResamplerConfig:
    """Configuration for deterministic higher-timeframe candle construction.

    ``W-WED`` matches the usual final trading day of an Iranian market week.
    When no authoritative future trading calendar is supplied, completeness of
    the last period cannot be inferred safely; callers can include it or drop it
    explicitly with ``include_partial_final_period``.
    """

    frequency: str = "W-WED"
    date_column: str = DATE_COLUMN
    bar_date: BarDatePolicy = "last_observation"
    optional_columns: OptionalColumnPolicy = "last"
    min_observations: int = 1
    include_partial_final_period: bool = True

    def __post_init__(self) -> None:
        if not self.frequency.strip():
            raise ValueError("frequency cannot be blank.")
        try:
            offset = to_offset(self.frequency)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid resampling frequency: {self.frequency!r}.") from error
        rule = offset.rule_code
        if not (
            rule.startswith("W-")
            or rule == "ME"
            or rule.startswith("QE-")
            or rule.startswith("YE-")
        ):
            raise ValueError(
                "frequency must be an anchored weekly, month-end, quarter-end, "
                "or year-end frequency."
            )
        if not self.date_column.strip():
            raise ValueError("date_column cannot be blank.")
        if self.bar_date not in {"last_observation", "period_end"}:
            raise ValueError("bar_date must be 'last_observation' or 'period_end'.")
        if self.optional_columns not in {"last", "drop", "error"}:
            raise ValueError("optional_columns must be 'last', 'drop', or 'error'.")
        if self.min_observations <= 0:
            raise ValueError("min_observations must be positive.")
        object.__setattr__(self, "frequency", offset.freqstr)


@dataclass(frozen=True, slots=True)
class ResamplingReport:
    """Audit summary attached to each resampled DataFrame."""

    frequency: str
    input_rows: int
    candidate_periods: int
    output_rows: int
    periods_below_minimum: int
    partial_final_period_dropped: bool
    observations_per_bar: tuple[int, ...]


class OHLCVResampler(BasePreprocessor[pd.DataFrame, pd.DataFrame]):
    """Construct higher-timeframe OHLCV bars without mutating source history."""

    FINANCIAL_COLUMNS = (OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME, VALUE)
    LABEL_COLUMNS = (JALALI_DATE_COLUMN, WEEKDAY_COLUMN)

    def __init__(
        self,
        frequency: str | None = None,
        date_column: str | None = None,
        *,
        config: OHLCVResamplerConfig | None = None,
    ) -> None:
        if config is not None and (frequency is not None or date_column is not None):
            raise ValueError("Pass either config or frequency/date_column overrides.")
        self.config = config or OHLCVResamplerConfig(
            frequency=frequency or "W-WED",
            date_column=date_column or DATE_COLUMN,
        )
        # Compatibility attributes retained for existing callers.
        self.frequency = self.config.frequency
        self.date_column = self.config.date_column
        super().__init__(name="ohlcv_resampler", cache_config=asdict(self.config))

    def validate_input(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("OHLCVResampler requires a pandas DataFrame.")
        if data.empty:
            raise ResamplingError("Cannot resample an empty DataFrame.")
        required = {
            self.date_column,
            *self.FINANCIAL_COLUMNS,
            *self.LABEL_COLUMNS,
        }
        missing = sorted(required.difference(data.columns))
        if missing:
            raise ResamplingError(f"OHLCV resampling requires columns: {missing}.")
        if not data.columns.is_unique:
            raise ResamplingError("OHLCV input columns must be unique.")

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.validate_input(frame)
        data = frame.copy()
        try:
            data[self.date_column] = pd.to_datetime(
                data[self.date_column], errors="raise"
            )
        except (TypeError, ValueError) as error:
            raise ResamplingError("Resampling dates must be valid.") from error
        dates = data[self.date_column]
        if dates.isna().any():
            raise ResamplingError("Resampling dates cannot be missing.")
        if dates.duplicated().any():
            raise ResamplingError("Resampling dates must be unique.")
        for column in self.FINANCIAL_COLUMNS:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ResamplingError(f"Resampling column {column!r} must be numeric.")
        if not np.isfinite(data[list(self.FINANCIAL_COLUMNS)].to_numpy(float)).all():
            raise ResamplingError("OHLCV resampling values must be finite.")

        data = data.sort_values(self.date_column, kind="stable")
        core = {
            self.date_column,
            *self.FINANCIAL_COLUMNS,
            *self.LABEL_COLUMNS,
        }
        optional = [column for column in data.columns if column not in core]
        if optional and self.config.optional_columns == "error":
            raise ResamplingError(
                f"Optional columns require an explicit aggregation policy: {optional}."
            )

        grouped = list(
            data.groupby(
                pd.Grouper(key=self.date_column, freq=self.frequency),
                sort=True,
            )
        )
        candidate_periods = len(grouped)
        partial_dropped = False
        if grouped and not self.config.include_partial_final_period:
            grouped = grouped[:-1]
            partial_dropped = True

        rows: list[dict[str, object]] = []
        observations: list[int] = []
        below_minimum = 0
        for period_end, group in grouped:
            if len(group) < self.config.min_observations:
                below_minimum += 1
                continue
            row: dict[str, object] = {
                self.date_column: (
                    group[self.date_column].iloc[-1]
                    if self.config.bar_date == "last_observation"
                    else period_end
                ),
                JALALI_DATE_COLUMN: group[JALALI_DATE_COLUMN].iloc[-1],
                WEEKDAY_COLUMN: group[WEEKDAY_COLUMN].iloc[-1],
                OPEN: group[OPEN].iloc[0],
                HIGH: group[HIGH].max(),
                LOW: group[LOW].min(),
                CLOSE: group[CLOSE].iloc[-1],
                FINAL: group[FINAL].iloc[-1],
                VOLUME: group[VOLUME].sum(min_count=1),
                VALUE: group[VALUE].sum(min_count=1),
            }
            if self.config.optional_columns == "last":
                row.update({column: group[column].iloc[-1] for column in optional})
            rows.append(row)
            observations.append(len(group))

        if not rows:
            raise ResamplingError(
                "Resampling produced no bars under the configured period policy."
            )
        columns = [column for column in data.columns if column in rows[0]]
        result = pd.DataFrame(rows, columns=columns).reset_index(drop=True)
        result.attrs.update(frame.attrs)
        result.attrs[RESAMPLING_REPORT_ATTR] = ResamplingReport(
            frequency=self.frequency,
            input_rows=len(frame),
            candidate_periods=candidate_periods,
            output_rows=len(result),
            periods_below_minimum=below_minimum,
            partial_final_period_dropped=partial_dropped,
            observations_per_bar=tuple(observations),
        )
        return result
