"""Tests for validated stock history and domain exception boundaries."""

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
from src.loaders.csv_loader import CSVLoader
from src.loaders.validator import DataValidator


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01", "2025-01-02"],
            JALALI_DATE_COLUMN: ["1403-10-12", "1403-10-13"],
            WEEKDAY_COLUMN: ["Wednesday", "Thursday"],
            VALUE: [1_000_000, 1_200_000],
            VOLUME: [10_000, 11_000],
            OPEN: [100.0, 105.0],
            HIGH: [110.0, 115.0],
            LOW: [95.0, 100.0],
            CLOSE: [105.0, 112.0],
            FINAL: [104.0, 111.0],
        }
    )


def test_stock_data_normalizes_symbol_and_gregorian_dates() -> None:
    source = _frame()

    stock = StockData(symbol="  FOLD  ", data=source)

    assert stock.symbol == "FOLD"
    assert pd.api.types.is_datetime64_any_dtype(stock.data[DATE_COLUMN])
    assert source[DATE_COLUMN].dtype == object
    assert stock.start_date == pd.Timestamp("2025-01-01")
    assert stock.end_date == pd.Timestamp("2025-01-02")
    assert stock.row_count == 2


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda frame: frame.drop(columns=[FINAL]), "Missing required"),
        (lambda frame: frame.iloc[::-1], "sorted"),
        (
            lambda frame: frame.assign(**{DATE_COLUMN: ["2025-01-01"] * 2}),
            "unique",
        ),
        (lambda frame: frame.assign(**{OPEN: ["bad", "data"]}), "numeric"),
        (lambda frame: frame.assign(**{HIGH: [90.0, 115.0]}), "High"),
        (lambda frame: frame.assign(**{LOW: [120.0, 100.0]}), "Low"),
        (lambda frame: frame.assign(**{VOLUME: [-1, 1]}), "cannot be negative"),
    ],
)
def test_stock_data_rejects_invalid_market_history(mutate, message: str) -> None:
    with pytest.raises(DataValidationError, match=message):
        StockData(symbol="FOLD", data=mutate(_frame()))


def test_stock_data_rejects_blank_symbol() -> None:
    with pytest.raises(DataValidationError, match="symbol"):
        StockData(symbol=" ", data=_frame())


def test_final_price_may_differ_from_intraday_high_low_bounds() -> None:
    frame = _frame().assign(**{FINAL: [116.0, 94.0]})

    stock = StockData(symbol="FOLD", data=frame)

    assert stock.data[FINAL].tolist() == [116.0, 94.0]


def test_loader_validator_allows_unsorted_raw_input_before_loader_sort() -> None:
    unsorted = _frame().iloc[::-1]

    assert DataValidator.validate(unsorted)


def test_csv_loader_returns_sorted_validated_stock_data(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    _frame().iloc[::-1].to_csv(path, index=False)

    stock = CSVLoader().load(path)

    assert isinstance(stock, StockData)
    assert stock.symbol == "FOLD"
    assert stock.data[DATE_COLUMN].is_monotonic_increasing


def test_loader_validator_raises_domain_error() -> None:
    with pytest.raises(DataValidationError, match="Missing required"):
        DataValidator.validate(pd.DataFrame({DATE_COLUMN: ["2025-01-01"]}))
