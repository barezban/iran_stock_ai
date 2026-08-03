"""Tests for authoritative, non-fabricating trading-calendar alignment."""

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
from src.core.exceptions import DataValidationError
from src.core.stock_data import StockData
from src.loaders import CSVLoader
from src.preprocessing.alignment import (
    CALENDAR_ALIGNMENT_REPORT_ATTR,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    CalendarAlignmentReport,
    TradingCalendarAligner,
    TradingCalendarConfig,
)
from src.preprocessing.exceptions import CalendarAlignmentError


SESSIONS = tuple(pd.date_range("2025-01-01", periods=5, freq="D"))


def _frame(dates: list[str]) -> pd.DataFrame:
    size = len(dates)
    return pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: [f"1403-10-{12 + index:02d}" for index in range(size)],
            WEEKDAY_COLUMN: ["Day"] * size,
            VALUE: [1_000.0 + index for index in range(size)],
            VOLUME: [100.0 + index for index in range(size)],
            OPEN: [100.0 + index for index in range(size)],
            HIGH: [110.0 + index for index in range(size)],
            LOW: [90.0 + index for index in range(size)],
            CLOSE: [105.0 + index for index in range(size)],
            FINAL: [104.0 + index for index in range(size)],
        }
    )


def _load(tmp_path: Path, symbol: str, dates: list[str]) -> StockData:
    source = tmp_path / f"{symbol}.csv"
    _frame(dates).to_csv(source, index=False, encoding="utf-8-sig")
    return CSVLoader().load(source)


def test_alignment_uses_same_calendar_without_fabricating_market_values(
    tmp_path: Path,
) -> None:
    first = _load(tmp_path, "A", ["2025-01-01", "2025-01-03", "2025-01-05"])
    second = _load(tmp_path, "B", ["2025-01-03", "2025-01-04"])
    aligner = TradingCalendarAligner(TradingCalendarConfig(sessions=SESSIONS))

    result = aligner.fit_transform({"A": first, "B": second})

    expected_dates = list(pd.DatetimeIndex(SESSIONS))
    assert result["A"].data[DATE_COLUMN].tolist() == expected_dates
    assert result["B"].data[DATE_COLUMN].tolist() == expected_dates
    assert result["A"].data[IS_OBSERVED].tolist() == [True, False, True, False, True]
    assert result["A"].data[IS_MISSING_OBSERVATION].tolist() == [
        False,
        True,
        False,
        True,
        False,
    ]
    assert result["B"].data[IS_LISTED].tolist() == [False, False, True, True, True]
    assert result["B"].data[IS_MISSING_OBSERVATION].tolist() == [
        False,
        False,
        False,
        False,
        True,
    ]
    missing = result["A"].data.loc[~result["A"].data[IS_OBSERVED]]
    assert missing[[OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME, VALUE]].isna().all().all()
    assert result["A"].allow_missing_prices
    assert result["A"].provenance is first.provenance
    assert result["B"].provenance is second.provenance


def test_alignment_report_distinguishes_listing_and_missing_sessions(
    tmp_path: Path,
) -> None:
    stock = _load(tmp_path, "A", ["2025-01-03", "2025-01-05"])

    result = TradingCalendarAligner(
        TradingCalendarConfig(sessions=SESSIONS, calendar_name="TSE-official")
    ).transform({"A": stock})["A"]

    report = result.data.attrs[CALENDAR_ALIGNMENT_REPORT_ATTR]
    assert isinstance(report, CalendarAlignmentReport)
    assert report.calendar_name == "TSE-official"
    assert report.listing_date == pd.Timestamp("2025-01-03")
    assert report.observed_sessions == 2
    assert report.pre_listing_sessions == 2
    assert report.missing_observations == 1


def test_as_of_cutoff_truncates_future_rows_and_sessions(tmp_path: Path) -> None:
    stock = _load(
        tmp_path,
        "A",
        ["2025-01-01", "2025-01-03", "2025-01-05"],
    )
    config = TradingCalendarConfig(
        sessions=SESSIONS,
        as_of_date="2025-01-03",
        truncate_after_as_of=True,
    )

    result = TradingCalendarAligner(config).transform({"A": stock})["A"]

    assert result.end_date == pd.Timestamp("2025-01-03")
    report = result.data.attrs[CALENDAR_ALIGNMENT_REPORT_ATTR]
    assert report.truncated_observations == 1
    assert report.calendar_sessions == 3


def test_strict_cutoff_rejects_future_observations(tmp_path: Path) -> None:
    stock = _load(tmp_path, "A", ["2025-01-01", "2025-01-05"])
    aligner = TradingCalendarAligner(
        TradingCalendarConfig(
            sessions=SESSIONS,
            as_of_date="2025-01-03",
            truncate_after_as_of=False,
        )
    )

    with pytest.raises(CalendarAlignmentError, match="after as_of_date"):
        aligner.transform({"A": stock})


def test_observations_outside_authoritative_calendar_are_rejected(
    tmp_path: Path,
) -> None:
    stock = _load(tmp_path, "A", ["2025-01-01", "2025-01-06"])

    with pytest.raises(CalendarAlignmentError, match="outside calendar"):
        TradingCalendarAligner(
            TradingCalendarConfig(sessions=SESSIONS)
        ).transform({"A": stock})


def test_dictionary_keys_must_match_unique_normalized_symbols(tmp_path: Path) -> None:
    stock = _load(tmp_path, "A", ["2025-01-01"])
    aligner = TradingCalendarAligner(TradingCalendarConfig(sessions=SESSIONS))

    with pytest.raises(CalendarAlignmentError, match="does not match"):
        aligner.transform({"B": stock})
    with pytest.raises(CalendarAlignmentError, match="Duplicate normalized"):
        aligner.transform({"A": stock, " a ": StockData(" a ", stock.data)})


def test_stock_data_allows_only_complete_missing_price_rows() -> None:
    frame = _frame(["2025-01-01", "2025-01-02"])
    frame.loc[1, [OPEN, HIGH, LOW, CLOSE, FINAL]] = float("nan")

    aligned = StockData("A", frame, allow_missing_prices=True)

    assert aligned.allow_missing_prices
    partial = frame.copy()
    partial.loc[1, OPEN] = 100.0
    with pytest.raises(DataValidationError, match="entirely"):
        StockData("A", partial, allow_missing_prices=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sessions": ()},
        {"sessions": ("2025-01-02", "2025-01-01")},
        {"sessions": ("2025-01-01", "2025-01-01")},
        {"sessions": ("2025-01-01",), "calendar_name": " "},
        {"sessions": ("2025-01-02",), "as_of_date": "2025-01-01"},
    ],
)
def test_calendar_configuration_is_validated(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TradingCalendarConfig(**kwargs)  # type: ignore[arg-type]
