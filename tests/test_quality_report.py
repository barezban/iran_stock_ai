"""Tests for structured and explicitly enforced data-quality reporting."""

from __future__ import annotations

import pandas as pd
import pytest

from config.constants import (
    CLOSE, DATE_COLUMN, FINAL, HIGH, JALALI_DATE_COLUMN, LOW, OPEN, VALUE,
    VOLUME, WEEKDAY_COLUMN,
)
from src.preprocessing.exceptions import DataQualityError
from src.preprocessing.quality_report import DataQualityConfig, DataQualityReport


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
            JALALI_DATE_COLUMN: ["1403-10-12", "1403-10-13", "1403-10-14"],
            WEEKDAY_COLUMN: ["Wednesday", "Thursday", "Friday"],
            VALUE: [1_000.0, 1_100.0, 1_200.0],
            VOLUME: [100.0, 110.0, 120.0],
            OPEN: [10.0, 11.0, 12.0],
            HIGH: [12.0, 13.0, 14.0],
            LOW: [9.0, 10.0, 11.0],
            CLOSE: [11.0, 12.0, 13.0],
            FINAL: [10.5, 11.5, 12.5],
        }
    )


def test_clean_frame_produces_typed_pass_summary_without_mutation() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    summary = DataQualityReport().summarize(frame, symbol="FOLD")

    assert summary.status == "pass"
    assert summary.symbol == "FOLD"
    assert summary.row_count == 3
    assert summary.column_count == 10
    assert summary.start_date == pd.Timestamp("2025-01-01")
    assert summary.end_date == pd.Timestamp("2025-01-03")
    assert summary.issues == ()
    pd.testing.assert_frame_equal(frame, original)


def test_report_distinguishes_duplicate_rows_from_duplicate_dates() -> None:
    frame = _frame()
    same_date = frame.iloc[[1]].copy()
    same_date[CLOSE] = 12.5
    frame = pd.concat([frame, same_date], ignore_index=True)

    summary = DataQualityReport().summarize(frame)

    assert summary.duplicate_rows == 0
    assert summary.duplicate_dates == 1
    assert summary.status == "error"
    duplicate_issue = next(issue for issue in summary.issues if issue.rule == "duplicate_dates")
    assert duplicate_issue.count == 1
    assert len(duplicate_issue.example_dates) == 2


def test_missing_thresholds_and_examples_are_bounded() -> None:
    frame = _frame()
    frame.loc[[0, 1], JALALI_DATE_COLUMN] = None
    reporter = DataQualityReport(
        DataQualityConfig(
            missing_warning_fraction=0.2,
            missing_error_fraction=0.5,
            max_examples=1,
        )
    )
    summary = reporter.summarize(frame)

    issue = next(issue for issue in summary.issues if issue.rule == "missing_values")
    assert issue.severity == "error"
    assert issue.count == 2
    assert len(issue.example_dates) == 1
    column = next(item for item in summary.columns if item.column == JALALI_DATE_COLUMN)
    assert column.missing_count == 2


def test_financial_warnings_and_errors_are_separate() -> None:
    frame = _frame()
    frame.loc[0, VOLUME] = 0
    frame.loc[1, HIGH] = frame.loc[1, CLOSE] - 1
    summary = DataQualityReport().summarize(frame)

    assert summary.status == "error"
    assert any(issue.rule == "zero_volume" and issue.severity == "warning" for issue in summary.issues)
    assert any(issue.rule == "high_below_close" and issue.severity == "error" for issue in summary.issues)


def test_reporting_is_observational_and_enforcement_is_explicit() -> None:
    frame = _frame()
    frame.loc[0, VOLUME] = 0
    reporter = DataQualityReport()

    assert reporter.summarize(frame).status == "warning"
    assert reporter.enforce(frame, fail_on="error").status == "warning"
    with pytest.raises(DataQualityError) as captured:
        reporter.enforce(frame, fail_on="warning", symbol="FOLD")
    assert captured.value.report.status == "warning"
    assert "FOLD" in str(captured.value)


def test_missing_schema_and_invalid_dates_are_reported_without_crashing() -> None:
    frame = pd.DataFrame({DATE_COLUMN: ["bad-date"], CLOSE: [1.0]})
    summary = DataQualityReport().summarize(frame)

    rules = {issue.rule for issue in summary.issues}
    assert "missing_required_columns" in rules
    assert "invalid_or_missing_date" in rules
    assert summary.start_date is None


def test_empty_frames_and_duplicate_columns_are_explicit_errors() -> None:
    empty = _frame().iloc[0:0]
    assert "empty_frame" in {
        issue.rule for issue in DataQualityReport().summarize(empty).issues
    }

    duplicate_columns = _frame()
    duplicate_columns.columns = [
        DATE_COLUMN,
        JALALI_DATE_COLUMN,
        WEEKDAY_COLUMN,
        VALUE,
        VOLUME,
        OPEN,
        HIGH,
        LOW,
        CLOSE,
        CLOSE,
    ]
    summary = DataQualityReport().summarize(duplicate_columns)
    assert summary.status == "error"
    assert "duplicate_columns" in {issue.rule for issue in summary.issues}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"required_columns": ()},
        {"missing_warning_fraction": -0.1},
        {"missing_warning_fraction": 0.5, "missing_error_fraction": 0.1},
        {"max_examples": 0},
    ],
)
def test_quality_configuration_is_validated(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        DataQualityConfig(**kwargs)  # type: ignore[arg-type]
