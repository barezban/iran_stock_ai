"""Tests for validated market-context CSV ingestion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config.constants import DATE_COLUMN
from src.loaders import (
    MarketDataValidationError,
    MarketLoader,
    MarketLoaderConfig,
    SourceAccessError,
    SourceTooLargeError,
)


def _frame(config: MarketLoaderConfig | None = None) -> pd.DataFrame:
    config = config or MarketLoaderConfig()
    return pd.DataFrame(
        {
            config.date_column: ["2025-01-02", "2025-01-01"],
            config.market_close_column: [2_100_000.0, 2_000_000.0],
            config.equal_weight_column: [700_000.0, 690_000.0],
            config.advance_count_column: [310.0, 300.0],
            config.decline_count_column: [220.0, 230.0],
            config.up_volume_column: [1_200_000.0, 1_000_000.0],
            config.down_volume_column: [900_000.0, 950_000.0],
            config.market_turnover_column: [5_000_000_000.0, 4_800_000_000.0],
            config.money_flow_column: [120_000_000.0, -50_000_000.0],
            "RegimeLabel": [1, 0],
        }
    )


def test_market_loader_validates_sorts_and_preserves_optional_columns(
    tmp_path: Path,
) -> None:
    path = tmp_path / "market.csv"
    _frame().to_csv(path, index=False, encoding="utf-8-sig")

    result = MarketLoader().load(path)

    assert pd.api.types.is_datetime64_any_dtype(result[DATE_COLUMN])
    assert result[DATE_COLUMN].is_monotonic_increasing
    assert result[DATE_COLUMN].is_unique
    assert "RegimeLabel" in result
    assert result["MoneyFlow"].iloc[0] < 0


def test_custom_market_schema_and_delimiter_are_supported(tmp_path: Path) -> None:
    config = MarketLoaderConfig(
        date_column="TradingDate",
        market_close_column="IndexClose",
        delimiter=";",
    )
    path = tmp_path / "market.csv"
    _frame(config).to_csv(path, index=False, sep=";")

    result = MarketLoader(config).load(path)

    assert config.date_column in result
    assert config.market_close_column in result
    assert result[config.market_close_column].iloc[-1] == pytest.approx(2_100_000)


def test_missing_schema_has_source_context(tmp_path: Path) -> None:
    path = tmp_path / "market.csv"
    pd.DataFrame({DATE_COLUMN: ["2025-01-01"]}).to_csv(path, index=False)

    with pytest.raises(MarketDataValidationError, match=str(path)) as captured:
        MarketLoader().load(path)

    assert isinstance(captured.value.__cause__, MarketDataValidationError)


def test_duplicate_market_dates_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "market.csv"
    frame = _frame()
    frame[DATE_COLUMN] = "2025-01-01"
    frame.to_csv(path, index=False)

    with pytest.raises(MarketDataValidationError, match="dates must be unique"):
        MarketLoader().load(path)


def test_invalid_market_dates_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "market.csv"
    frame = _frame()
    frame.loc[0, DATE_COLUMN] = "not-a-date"
    frame.to_csv(path, index=False)

    with pytest.raises(MarketDataValidationError, match="dates must be valid"):
        MarketLoader().load(path)


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("TEDPIX_Close", -1.0, "TEDPIX close"),
        ("EqualWeight_Close", 0.0, "Equal-weight close"),
        ("AdvanceCount", -1.0, "cannot be negative"),
        ("MarketTurnover", -1.0, "cannot be negative"),
        ("MoneyFlow", float("inf"), "must be finite"),
    ],
)
def test_market_domain_invariants_are_enforced(
    tmp_path: Path,
    column: str,
    value: float,
    message: str,
) -> None:
    path = tmp_path / "market.csv"
    frame = _frame()
    frame.loc[0, column] = value
    frame.to_csv(path, index=False)

    with pytest.raises(MarketDataValidationError, match=message):
        MarketLoader().load(path)


def test_market_source_safety_checks(tmp_path: Path) -> None:
    with pytest.raises(SourceAccessError, match="does not exist"):
        MarketLoader().load(tmp_path / "missing.csv")
    with pytest.raises(SourceAccessError, match="not a file"):
        MarketLoader().load(tmp_path)
    wrong_extension = tmp_path / "market.txt"
    wrong_extension.write_text("content", encoding="utf-8")
    with pytest.raises(SourceAccessError, match="must use '.csv'"):
        MarketLoader().load(wrong_extension)


def test_market_size_limit_is_enforced(tmp_path: Path) -> None:
    path = tmp_path / "market.csv"
    path.write_text("larger than ten bytes", encoding="utf-8")

    with pytest.raises(SourceTooLargeError, match="configured maximum"):
        MarketLoader(MarketLoaderConfig(max_file_size_bytes=10)).load(path)


def test_market_configuration_rejects_duplicate_columns() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        MarketLoaderConfig(market_close_column="EqualWeight_Close")
