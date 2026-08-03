"""Tests for explicit, contextual financial validation."""

from __future__ import annotations

import subprocess
import sys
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
from src.core.stock_data import StockData
from src.loaders import CSVLoader, CSVLoaderConfig
from src.preprocessing.exceptions import FinancialDataValidationError
from src.preprocessing.validation import (
    FinancialDataValidator,
    FinancialValidationConfig,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01", "2025-01-02"],
            JALALI_DATE_COLUMN: ["1403-10-12", "1403-10-13"],
            WEEKDAY_COLUMN: ["Wednesday", "Thursday"],
            VALUE: [1_000_000.0, 1_200_000.0],
            VOLUME: [10_000.0, 11_000.0],
            OPEN: [100.0, 105.0],
            HIGH: [110.0, 115.0],
            LOW: [95.0, 100.0],
            CLOSE: [105.0, 112.0],
            FINAL: [104.0, 111.0],
        }
    )


def _load(
    tmp_path: Path,
    frame: pd.DataFrame,
    *,
    enforce_price_bounds: bool,
) -> StockData:
    source = tmp_path / "FOLD.csv"
    frame.to_csv(source, index=False, encoding="utf-8-sig")
    return CSVLoader(
        CSVLoaderConfig(enforce_price_bounds=enforce_price_bounds)
    ).load(source)


def test_validator_inherits_relaxed_ingestion_policy(tmp_path: Path) -> None:
    frame = _frame()
    frame.loc[0, HIGH] = frame.loc[0, CLOSE] - 1
    stock = _load(tmp_path, frame, enforce_price_bounds=False)

    result = FinancialDataValidator().fit_transform(stock)

    assert result.symbol == "FOLD"
    assert result.provenance is stock.provenance


def test_strict_override_reports_rule_symbol_source_and_example_date(
    tmp_path: Path,
) -> None:
    frame = _frame()
    frame.loc[0, HIGH] = frame.loc[0, CLOSE] - 1
    stock = _load(tmp_path, frame, enforce_price_bounds=False)
    validator = FinancialDataValidator(
        FinancialValidationConfig(enforce_price_bounds=True)
    )

    with pytest.raises(
        FinancialDataValidationError,
        match="high_below_close",
    ) as captured:
        validator.transform(stock)

    error = captured.value
    assert error.symbol == "FOLD"
    assert error.source == (tmp_path / "FOLD.csv").resolve()
    assert len(error.violations) == 1
    assert error.violations[0].rule == "high_below_close"
    assert error.violations[0].count == 1
    assert "2025-01-01" in error.violations[0].example_dates[0]


def test_standalone_frame_validation_is_strict_by_default() -> None:
    frame = _frame()
    frame.loc[0, LOW] = frame.loc[0, OPEN] + 1

    with pytest.raises(FinancialDataValidationError) as captured:
        FinancialDataValidator().transform_frame(frame)

    assert captured.value.symbol is None
    assert captured.value.source is None
    assert {item.rule for item in captured.value.violations} == {
        "low_above_open"
    }


def test_validator_detects_non_finite_volume(tmp_path: Path) -> None:
    frame = _frame()
    frame.loc[0, VOLUME] = float("nan")
    stock = _load(tmp_path, frame, enforce_price_bounds=True)

    with pytest.raises(FinancialDataValidationError) as captured:
        FinancialDataValidator().transform(stock)

    assert captured.value.violations[0].rule == "non_finite_ohlcv"


def test_validation_rules_can_be_explicitly_disabled() -> None:
    frame = _frame()
    frame.loc[0, VOLUME] = -1
    validator = FinancialDataValidator(
        FinancialValidationConfig(
            enforce_price_bounds=False,
            require_finite_ohlcv=False,
            enforce_nonnegative_volume=False,
        )
    )

    result = validator.transform_frame(frame)

    assert result is frame


def test_validation_config_rejects_unbounded_error_examples() -> None:
    with pytest.raises(ValueError, match="max_error_examples"):
        FinancialValidationConfig(max_error_examples=0)


def test_validation_cannot_be_disabled_by_python_optimization() -> None:
    project_root = Path(__file__).resolve().parent.parent
    script = """
import pandas as pd
from src.preprocessing.exceptions import FinancialDataValidationError
from src.preprocessing.validation import FinancialDataValidator

frame = pd.DataFrame({
    'Date': ['2025-01-01'],
    'Open': [100.0], 'High': [90.0], 'Low': [95.0],
    'Close': [105.0], 'Final': [104.0], 'Volume': [1000.0],
})
try:
    FinancialDataValidator().transform_frame(frame)
except FinancialDataValidationError:
    raise SystemExit(0)
raise SystemExit(1)
"""

    completed = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
