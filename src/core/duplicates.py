"""Deterministic duplicate trading-date resolution shared by ingestion stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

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

from .exceptions import DataValidationError, DuplicateDateError


DuplicateDatePolicy = Literal[
    "error",
    "keep_first",
    "keep_last",
    "aggregate_ohlcv",
]
OptionalColumnPolicy = Literal["last", "drop", "error"]
DUPLICATE_RESOLUTION_REPORT_ATTR = "iran_stock_ai.duplicate_resolution_report"


@dataclass(frozen=True, slots=True)
class DuplicateResolutionConfig:
    """Policy for resolving multiple source rows for one Gregorian date.

    The ``keep_*`` policies use original source-row order. Financial aggregation
    uses first Open, maximum High, minimum Low, last Close/Final, and sums Value
    and Volume. Jalali date and weekday labels must agree within each group.
    """

    policy: DuplicateDatePolicy = "error"
    date_column: str = DATE_COLUMN
    optional_column_policy: OptionalColumnPolicy = "last"

    def __post_init__(self) -> None:
        if self.policy not in {
            "error",
            "keep_first",
            "keep_last",
            "aggregate_ohlcv",
        }:
            raise ValueError(f"Unsupported duplicate-date policy: {self.policy!r}.")
        if not isinstance(self.date_column, str) or not self.date_column.strip():
            raise ValueError("date_column must be a non-blank string.")
        if self.optional_column_policy not in {"last", "drop", "error"}:
            raise ValueError(
                "optional_column_policy must be 'last', 'drop', or 'error'."
            )


@dataclass(frozen=True, slots=True)
class DuplicateResolutionReport:
    """Audit summary attached to a frame after duplicate-date processing."""

    policy: DuplicateDatePolicy
    duplicate_dates: tuple[str, ...]
    duplicate_groups: int
    duplicate_rows: int
    conflicting_groups: int
    rows_removed: int


def resolve_duplicate_dates(
    frame: pd.DataFrame,
    config: DuplicateResolutionConfig | None = None,
) -> tuple[pd.DataFrame, DuplicateResolutionReport]:
    """Return a chronologically sorted frame with duplicates resolved explicitly."""
    settings = config or DuplicateResolutionConfig()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Duplicate resolution requires a pandas DataFrame.")
    if settings.date_column not in frame:
        raise DataValidationError(
            f"Duplicate resolution requires column {settings.date_column!r}."
        )

    result = frame.copy()
    try:
        result[settings.date_column] = pd.to_datetime(
            result[settings.date_column], errors="raise"
        )
    except (TypeError, ValueError) as error:
        raise DataValidationError("Gregorian Date values must be valid.") from error
    if result[settings.date_column].isna().any():
        raise DataValidationError("Gregorian Date cannot contain missing values.")

    # Mergesort/stable sort retains source order within equal-date groups, making
    # first/last selection reproducible even when the source is not chronological.
    result = result.sort_values(settings.date_column, kind="stable")
    duplicate_mask = result.duplicated(settings.date_column, keep=False)
    duplicate_frame = result.loc[duplicate_mask]
    duplicate_dates = tuple(
        timestamp.isoformat()
        for timestamp in duplicate_frame[settings.date_column].drop_duplicates()
    )
    duplicate_groups = len(duplicate_dates)
    duplicate_rows = int(duplicate_mask.sum())
    conflicting_groups = sum(
        int(len(group.drop_duplicates()) > 1)
        for _, group in duplicate_frame.groupby(
            settings.date_column, sort=False, dropna=False
        )
    )

    if duplicate_groups and settings.policy == "error":
        raise DuplicateDateError(
            "Duplicate Gregorian Date values found; configure an explicit "
            f"resolution policy. Dates: {list(duplicate_dates)}.",
            duplicate_dates=duplicate_dates,
        )
    if settings.policy in {"keep_first", "keep_last"}:
        if settings.policy == "keep_first":
            resolved = result.drop_duplicates(settings.date_column, keep="first")
        else:
            resolved = result.drop_duplicates(settings.date_column, keep="last")
    elif settings.policy == "aggregate_ohlcv" and duplicate_groups:
        resolved = _aggregate_ohlcv(result, settings)
    else:
        resolved = result

    resolved = resolved.reset_index(drop=True)
    report = DuplicateResolutionReport(
        policy=settings.policy,
        duplicate_dates=duplicate_dates,
        duplicate_groups=duplicate_groups,
        duplicate_rows=duplicate_rows,
        conflicting_groups=conflicting_groups,
        rows_removed=len(frame) - len(resolved),
    )
    resolved.attrs.update(frame.attrs)
    resolved.attrs[DUPLICATE_RESOLUTION_REPORT_ATTR] = report
    return resolved, report


def _aggregate_ohlcv(
    frame: pd.DataFrame,
    config: DuplicateResolutionConfig,
) -> pd.DataFrame:
    required = {
        config.date_column,
        JALALI_DATE_COLUMN,
        WEEKDAY_COLUMN,
        VALUE,
        VOLUME,
        OPEN,
        HIGH,
        LOW,
        CLOSE,
        FINAL,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise DuplicateDateError(
            f"OHLCV aggregation requires columns: {missing}."
        )
    optional = [column for column in frame.columns if column not in required]
    if optional and config.optional_column_policy == "error":
        raise DuplicateDateError(
            "OHLCV aggregation encountered optional columns without an explicit "
            f"retention rule: {optional}."
        )

    rows: list[dict[str, object]] = []
    for date, group in frame.groupby(config.date_column, sort=False, dropna=False):
        row: dict[str, object] = {config.date_column: date}
        for label_column in (JALALI_DATE_COLUMN, WEEKDAY_COLUMN):
            values = group[label_column].dropna().drop_duplicates()
            if len(values) > 1:
                date_iso = pd.to_datetime(cast(Any, date)).isoformat()
                raise DuplicateDateError(
                    f"Conflicting {label_column!r} values for Gregorian date "
                    f"{date_iso}.",
                    duplicate_dates=(date_iso,),
                )
            row[label_column] = values.iloc[0] if len(values) else pd.NA

        row.update(
            {
                OPEN: group[OPEN].iloc[0],
                HIGH: group[HIGH].max(skipna=True),
                LOW: group[LOW].min(skipna=True),
                CLOSE: group[CLOSE].iloc[-1],
                FINAL: group[FINAL].iloc[-1],
                VOLUME: group[VOLUME].sum(min_count=1),
                VALUE: group[VALUE].sum(min_count=1),
            }
        )
        if config.optional_column_policy == "last":
            row.update({column: group[column].iloc[-1] for column in optional})
        rows.append(row)

    # Restore the source schema order, excluding deliberately dropped columns.
    columns = [column for column in frame.columns if column in rows[0]]
    return pd.DataFrame(rows, columns=columns)
