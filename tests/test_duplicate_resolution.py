"""Focused tests for deterministic duplicate-date resolution."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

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
from src.core.duplicates import (
    DUPLICATE_RESOLUTION_REPORT_ATTR,
    DuplicateResolutionConfig,
    resolve_duplicate_dates,
)
from src.core.exceptions import DuplicateDateError
from src.loaders import CSVLoader, CSVLoaderConfig
from src.preprocessing.cleaning import DataCleaner


def _duplicates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-02", "2025-01-01", "2025-01-01"],
            JALALI_DATE_COLUMN: ["1403-10-13", "1403-10-12", "1403-10-12"],
            WEEKDAY_COLUMN: ["Thursday", "Wednesday", "Wednesday"],
            VALUE: [300.0, 100.0, 200.0],
            VOLUME: [30.0, 10.0, 20.0],
            OPEN: [30.0, 10.0, 11.0],
            HIGH: [35.0, 15.0, 16.0],
            LOW: [28.0, 8.0, 9.0],
            CLOSE: [34.0, 14.0, 15.0],
            FINAL: [33.0, 13.0, 14.0],
            "SourceFlag": ["single", "first", "last"],
        }
    )


def test_cleaner_sorts_stably_without_silently_removing_rows() -> None:
    frame = _duplicates()
    result = DataCleaner().transform_frame(frame)

    assert len(result) == len(frame)
    assert result.loc[:1, "SourceFlag"].tolist() == ["first", "last"]


def test_default_policy_rejects_duplicate_dates_with_context() -> None:
    with pytest.raises(DuplicateDateError, match="explicit resolution") as captured:
        resolve_duplicate_dates(_duplicates())

    assert captured.value.duplicate_dates == ("2025-01-01T00:00:00",)


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("keep_first", "first"), ("keep_last", "last")],
)
def test_keep_policies_use_original_source_order(
    policy: str,
    expected: str,
) -> None:
    original = _duplicates()
    result, report = resolve_duplicate_dates(
        original,
        DuplicateResolutionConfig(policy=policy),  # type: ignore[arg-type]
    )

    assert result.iloc[0]["SourceFlag"] == expected
    assert report.duplicate_groups == 1
    assert report.duplicate_rows == 2
    assert report.conflicting_groups == 1
    assert report.rows_removed == 1
    assert result.attrs[DUPLICATE_RESOLUTION_REPORT_ATTR] == report
    assert len(original) == 3


def test_financial_aggregation_has_explicit_ohlcv_semantics() -> None:
    result, _ = resolve_duplicate_dates(
        _duplicates(),
        DuplicateResolutionConfig(policy="aggregate_ohlcv"),
    )
    row = result.iloc[0]

    assert row[OPEN] == 10.0
    assert row[HIGH] == 16.0
    assert row[LOW] == 8.0
    assert row[CLOSE] == 15.0
    assert row[FINAL] == 14.0
    assert row[VOLUME] == 30.0
    assert row[VALUE] == 300.0
    assert row["SourceFlag"] == "last"


def test_aggregation_rejects_conflicting_calendar_labels() -> None:
    frame = _duplicates()
    frame.loc[2, WEEKDAY_COLUMN] = "Tuesday"

    with pytest.raises(DuplicateDateError, match="Conflicting 'Weekday'"):
        resolve_duplicate_dates(
            frame,
            DuplicateResolutionConfig(policy="aggregate_ohlcv"),
        )


def test_optional_columns_can_be_dropped_or_rejected() -> None:
    dropped, _ = resolve_duplicate_dates(
        _duplicates(),
        DuplicateResolutionConfig(
            policy="aggregate_ohlcv", optional_column_policy="drop"
        ),
    )
    assert "SourceFlag" not in dropped

    with pytest.raises(DuplicateDateError, match="optional columns"):
        resolve_duplicate_dates(
            _duplicates(),
            DuplicateResolutionConfig(
                policy="aggregate_ohlcv", optional_column_policy="error"
            ),
        )


def test_csv_loader_resolves_before_validated_stock_construction(
    tmp_path: Path,
) -> None:
    path = tmp_path / "TEST.csv"
    _duplicates().to_csv(path, index=False)

    with pytest.raises(DuplicateDateError):
        CSVLoader().load(path)

    stock = CSVLoader(
        CSVLoaderConfig(
            duplicate_resolution=DuplicateResolutionConfig(policy="keep_last")
        )
    ).load(path)

    assert stock.row_count == 2
    report = stock.data.attrs[DUPLICATE_RESOLUTION_REPORT_ATTR]
    assert report.policy == "keep_last"
    assert report.rows_removed == 1


def test_duplicate_configuration_is_validated() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        DuplicateResolutionConfig(policy="guess")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DuplicateResolutionConfig"):
        CSVLoaderConfig(duplicate_resolution="keep_last")  # type: ignore[arg-type]
