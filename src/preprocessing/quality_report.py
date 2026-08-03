"""Structured, read-only market-data quality reporting and optional enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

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
from src.core.stock_data import StockData

from .exceptions import DataQualityError


QualitySeverity = Literal["warning", "error"]
QualityStatus = Literal["pass", "warning", "error"]
EnforcementLevel = Literal["never", "error", "warning"]


@dataclass(frozen=True, slots=True)
class DataQualityConfig:
    """Thresholds controlling quality classification and bounded diagnostics."""

    required_columns: tuple[str, ...] = StockData.REQUIRED_COLUMNS
    missing_warning_fraction: float = 0.01
    missing_error_fraction: float = 0.10
    zero_volume_is_error: bool = False
    check_price_bounds: bool = True
    max_examples: int = 5

    def __post_init__(self) -> None:
        if not self.required_columns:
            raise ValueError("required_columns cannot be empty.")
        if any(not isinstance(column, str) or not column.strip() for column in self.required_columns):
            raise ValueError("required_columns must contain non-blank strings.")
        if len(set(self.required_columns)) != len(self.required_columns):
            raise ValueError("required_columns must be unique.")
        thresholds = (self.missing_warning_fraction, self.missing_error_fraction)
        if any(not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
            raise ValueError("Missing-value fractions must be finite and within [0, 1].")
        if self.missing_warning_fraction > self.missing_error_fraction:
            raise ValueError(
                "missing_warning_fraction cannot exceed missing_error_fraction."
            )
        if self.max_examples <= 0:
            raise ValueError("max_examples must be positive.")


@dataclass(frozen=True, slots=True)
class ColumnQuality:
    """Missing and non-finite counts for one observed column."""

    column: str
    dtype: str
    missing_count: int
    missing_fraction: float
    non_finite_count: int


@dataclass(frozen=True, slots=True)
class DataQualityIssue:
    """One actionable quality rule violation with bounded examples."""

    rule: str
    severity: QualitySeverity
    count: int
    fraction: float
    columns: tuple[str, ...]
    example_dates: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DataQualitySummary:
    """Immutable quality result suitable for logs, tests, and monitoring."""

    status: QualityStatus
    symbol: str | None
    source: Path | None
    row_count: int
    column_count: int
    start_date: pd.Timestamp | None
    end_date: pd.Timestamp | None
    missing_cells: int
    duplicate_rows: int
    duplicate_dates: int
    columns: tuple[ColumnQuality, ...]
    issues: tuple[DataQualityIssue, ...]

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues)


class DataQualityReport:
    """Generate quality summaries without modifying or rejecting source data.

    Use :meth:`enforce` when a caller intentionally wants quality status to act
    as a pipeline or deployment gate. Merely calling :meth:`summarize` is always
    observational.
    """

    def __init__(self, config: DataQualityConfig | None = None) -> None:
        self.config = config or DataQualityConfig()

    def summarize(
        self,
        frame: pd.DataFrame,
        *,
        symbol: str | None = None,
        source: Path | None = None,
    ) -> DataQualitySummary:
        """Return a bounded, structured assessment of one market-data frame."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("DataQualityReport requires a pandas DataFrame.")
        if symbol is not None and (not isinstance(symbol, str) or not symbol.strip()):
            raise ValueError("symbol must be non-blank when provided.")
        resolved_source = source.expanduser().resolve() if source is not None else None
        row_count = len(frame)
        issues: list[DataQualityIssue] = []
        duplicate_column_count = int(frame.columns.duplicated().sum())
        data = frame.loc[:, ~frame.columns.duplicated(keep="first")]
        if duplicate_column_count:
            duplicated_names = tuple(
                dict.fromkeys(
                    str(column)
                    for column in frame.columns[frame.columns.duplicated(keep=False)]
                )
            )
            issues.append(
                DataQualityIssue(
                    rule="duplicate_columns",
                    severity="error",
                    count=duplicate_column_count,
                    fraction=duplicate_column_count / len(frame.columns),
                    columns=duplicated_names,
                    example_dates=(),
                )
            )
        if row_count == 0:
            issues.append(
                DataQualityIssue(
                    rule="empty_frame",
                    severity="error",
                    count=1,
                    fraction=1.0,
                    columns=(),
                    example_dates=(),
                )
            )

        missing_required = tuple(
            column for column in self.config.required_columns if column not in data
        )
        if missing_required:
            issues.append(
                DataQualityIssue(
                    rule="missing_required_columns",
                    severity="error",
                    count=len(missing_required),
                    fraction=len(missing_required) / len(self.config.required_columns),
                    columns=missing_required,
                    example_dates=(),
                )
            )

        parsed_dates, invalid_date_mask = self._dates(data)
        if invalid_date_mask.any():
            issues.append(
                self._issue(
                    "invalid_or_missing_date",
                    "error",
                    invalid_date_mask,
                    data,
                    (DATE_COLUMN,),
                )
            )
        valid_dates = parsed_dates.dropna()
        start_date = pd.Timestamp(valid_dates.min()) if not valid_dates.empty else None
        end_date = pd.Timestamp(valid_dates.max()) if not valid_dates.empty else None

        duplicate_rows = int(frame.duplicated().sum())
        if duplicate_rows:
            issues.append(
                self._issue(
                    "duplicate_rows",
                    "warning",
                    frame.duplicated(keep=False),
                    data,
                    tuple(str(column) for column in data.columns),
                )
            )
        duplicate_date_mask = parsed_dates.notna() & parsed_dates.duplicated(keep=False)
        duplicate_dates = int(parsed_dates.loc[duplicate_date_mask].nunique())
        if duplicate_dates:
            issues.append(
                self._issue(
                    "duplicate_dates",
                    "error",
                    duplicate_date_mask,
                    data,
                    (DATE_COLUMN,),
                    count=duplicate_dates,
                )
            )
        if len(valid_dates) > 1 and not valid_dates.is_monotonic_increasing:
            descending = parsed_dates.diff().lt(pd.Timedelta(0)).fillna(False)
            issues.append(
                self._issue(
                    "non_monotonic_dates",
                    "error",
                    descending,
                    data,
                    (DATE_COLUMN,),
                )
            )

        column_quality: list[ColumnQuality] = []
        for column in data.columns:
            series = data[column]
            missing_count = int(series.isna().sum())
            fraction = missing_count / row_count if row_count else 0.0
            non_finite_count = 0
            if pd.api.types.is_numeric_dtype(series):
                numeric = series.to_numpy(dtype=float, na_value=np.nan)
                non_finite_count = int((~np.isfinite(numeric) & ~np.isnan(numeric)).sum())
            column_quality.append(
                ColumnQuality(
                    column=str(column),
                    dtype=str(series.dtype),
                    missing_count=missing_count,
                    missing_fraction=fraction,
                    non_finite_count=non_finite_count,
                )
            )
            if missing_count and fraction >= self.config.missing_warning_fraction:
                severity: QualitySeverity = (
                    "error"
                    if fraction >= self.config.missing_error_fraction
                    else "warning"
                )
                issues.append(
                    self._issue(
                        "missing_values",
                        severity,
                        series.isna(),
                        data,
                        (str(column),),
                    )
                )
            if non_finite_count:
                finite_mask = pd.Series(
                    ~np.isfinite(series.to_numpy(dtype=float, na_value=np.nan))
                    & ~np.isnan(series.to_numpy(dtype=float, na_value=np.nan)),
                    index=frame.index,
                )
                issues.append(
                    self._issue(
                        "non_finite_values",
                        "error",
                        finite_mask,
                        data,
                        (str(column),),
                    )
                )

        self._financial_issues(data, issues)
        status: QualityStatus = (
            "error"
            if any(issue.severity == "error" for issue in issues)
            else "warning"
            if issues
            else "pass"
        )
        return DataQualitySummary(
            status=status,
            symbol=symbol.strip() if symbol is not None else None,
            source=resolved_source,
            row_count=row_count,
            column_count=len(frame.columns),
            start_date=start_date,
            end_date=end_date,
            missing_cells=int(data.isna().sum().sum()),
            duplicate_rows=duplicate_rows,
            duplicate_dates=duplicate_dates,
            columns=tuple(column_quality),
            issues=tuple(issues),
        )

    def summarize_stock(self, stock: StockData) -> DataQualitySummary:
        """Summarize a validated stock while retaining its source identity."""
        if not isinstance(stock, StockData):
            raise TypeError("summarize_stock requires StockData.")
        source = stock.provenance.source_path if stock.provenance else None
        return self.summarize(stock.data, symbol=stock.symbol, source=source)

    def enforce(
        self,
        frame: pd.DataFrame,
        *,
        fail_on: EnforcementLevel = "error",
        symbol: str | None = None,
        source: Path | None = None,
    ) -> DataQualitySummary:
        """Raise only when the explicitly selected severity gate is reached."""
        if fail_on not in {"never", "error", "warning"}:
            raise ValueError("fail_on must be 'never', 'error', or 'warning'.")
        report = self.summarize(frame, symbol=symbol, source=source)
        should_fail = fail_on != "never" and (
            report.status == "error"
            or (fail_on == "warning" and report.status == "warning")
        )
        if should_fail:
            identity = f" for symbol {report.symbol!r}" if report.symbol else ""
            raise DataQualityError(
                f"Data quality enforcement failed{identity}: status={report.status}, "
                f"errors={report.error_count}, warnings={report.warning_count}.",
                report=report,
            )
        return report

    def _dates(self, frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        if DATE_COLUMN not in frame:
            empty = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
            return empty, pd.Series(False, index=frame.index, dtype=bool)
        parsed = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
        return parsed, parsed.isna()

    def _financial_issues(
        self,
        frame: pd.DataFrame,
        issues: list[DataQualityIssue],
    ) -> None:
        if VOLUME in frame:
            negative = frame[VOLUME].lt(0).fillna(False)
            zero = frame[VOLUME].eq(0).fillna(False)
            if negative.any():
                issues.append(self._issue("negative_volume", "error", negative, frame, (VOLUME,)))
            if zero.any():
                severity: QualitySeverity = "error" if self.config.zero_volume_is_error else "warning"
                issues.append(self._issue("zero_volume", severity, zero, frame, (VOLUME,)))
        if VALUE in frame:
            negative_value = frame[VALUE].lt(0).fillna(False)
            if negative_value.any():
                issues.append(self._issue("negative_value", "error", negative_value, frame, (VALUE,)))
        price_columns = (OPEN, HIGH, LOW, CLOSE)
        if self.config.check_price_bounds and all(column in frame for column in price_columns):
            rules = (
                ("high_below_low", frame[HIGH] < frame[LOW]),
                ("high_below_open", frame[HIGH] < frame[OPEN]),
                ("high_below_close", frame[HIGH] < frame[CLOSE]),
                ("low_above_open", frame[LOW] > frame[OPEN]),
                ("low_above_close", frame[LOW] > frame[CLOSE]),
            )
            for rule, mask in rules:
                normalized = mask.fillna(False)
                if normalized.any():
                    issues.append(self._issue(rule, "error", normalized, frame, price_columns))

    def _issue(
        self,
        rule: str,
        severity: QualitySeverity,
        mask: pd.Series,
        frame: pd.DataFrame,
        columns: tuple[str, ...],
        *,
        count: int | None = None,
    ) -> DataQualityIssue:
        normalized = mask.reindex(frame.index, fill_value=False).fillna(False).astype(bool)
        dates = frame[DATE_COLUMN] if DATE_COLUMN in frame else pd.Series(frame.index, index=frame.index)
        examples = tuple(str(value) for value in dates.loc[normalized].iloc[: self.config.max_examples])
        issue_count = int(normalized.sum()) if count is None else count
        fraction = issue_count / len(frame) if len(frame) else 0.0
        return DataQualityIssue(
            rule=rule,
            severity=severity,
            count=issue_count,
            fraction=fraction,
            columns=columns,
            example_dates=examples,
        )
