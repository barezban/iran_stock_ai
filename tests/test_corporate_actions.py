"""Tests for point-in-time-safe corporate-action adjustment."""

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
from src.loaders import CSVLoader
from src.preprocessing.adjustment import (
    CORPORATE_ACTION_REPORT_ATTR,
    PRICE_ADJUSTMENT_FACTOR,
    VALUE_ADJUSTMENT_FACTOR,
    VOLUME_ADJUSTMENT_FACTOR,
    CorporateAction,
    CorporateActionAdjuster,
    CorporateActionConfig,
    CorporateActionReport,
)
from src.preprocessing.exceptions import CorporateActionError


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2025-01-01", periods=4, freq="D"),
            JALALI_DATE_COLUMN: [
                "1403-10-12",
                "1403-10-13",
                "1403-10-14",
                "1403-10-15",
            ],
            WEEKDAY_COLUMN: ["Wednesday", "Thursday", "Friday", "Saturday"],
            VALUE: [1_000.0, 2_000.0, 3_000.0, 4_000.0],
            VOLUME: [100.0, 200.0, 300.0, 400.0],
            OPEN: [100.0, 110.0, 60.0, 70.0],
            HIGH: [110.0, 120.0, 70.0, 80.0],
            LOW: [90.0, 100.0, 50.0, 60.0],
            CLOSE: [105.0, 115.0, 65.0, 75.0],
            FINAL: [104.0, 114.0, 64.0, 74.0],
        }
    )


def _stock(tmp_path: Path):
    source = tmp_path / "FOLD.csv"
    _frame().to_csv(source, index=False, encoding="utf-8-sig")
    return CSVLoader().load(source)


def _action(
    *,
    action_id: str = "split-1",
    effective_date: str = "2025-01-03",
    announced_at: str = "2025-01-02",
    price_factor: float = 0.5,
    volume_factor: float = 2.0,
    value_factor: float = 1.0,
    symbol: str = "FOLD",
) -> CorporateAction:
    return CorporateAction(
        action_id=action_id,
        symbol=symbol,
        action_type="split",
        announced_at=announced_at,
        effective_date=effective_date,
        price_factor=price_factor,
        volume_factor=volume_factor,
        value_factor=value_factor,
    )


def test_backward_adjustment_applies_only_before_effective_date(
    tmp_path: Path,
) -> None:
    stock = _stock(tmp_path)
    original = stock.data.copy(deep=True)
    adjuster = CorporateActionAdjuster(
        CorporateActionConfig(actions=(_action(),), as_of_date="2025-01-04")
    )

    result = adjuster.fit_transform(stock)

    assert result.data[CLOSE].tolist() == [52.5, 57.5, 65.0, 75.0]
    assert result.data[VOLUME].tolist() == [200.0, 400.0, 300.0, 400.0]
    assert result.data[VALUE].tolist() == original[VALUE].tolist()
    assert result.data[PRICE_ADJUSTMENT_FACTOR].tolist() == [0.5, 0.5, 1.0, 1.0]
    assert result.data[VOLUME_ADJUSTMENT_FACTOR].tolist() == [2.0, 2.0, 1.0, 1.0]
    assert result.data[VALUE_ADJUSTMENT_FACTOR].tolist() == [1.0] * 4
    assert result.symbol == stock.symbol
    assert result.provenance is stock.provenance
    pd.testing.assert_frame_equal(stock.data, original)


def test_multiple_actions_produce_cumulative_factors(tmp_path: Path) -> None:
    stock = _stock(tmp_path)
    actions = (
        _action(),
        _action(
            action_id="dividend-2",
            announced_at="2025-01-03",
            effective_date="2025-01-04",
            price_factor=0.8,
            volume_factor=1.0,
        ),
    )

    result = CorporateActionAdjuster(
        CorporateActionConfig(actions=actions, as_of_date="2025-01-04")
    ).transform(stock)

    assert result.data[PRICE_ADJUSTMENT_FACTOR].tolist() == [0.4, 0.4, 0.8, 1.0]
    assert result.data[CLOSE].tolist() == [42.0, 46.0, 52.0, 75.0]
    report = result.data.attrs[CORPORATE_ACTION_REPORT_ATTR]
    assert isinstance(report, CorporateActionReport)
    assert report.applied_action_ids == ("split-1", "dividend-2")
    assert report.ignored_action_ids == ()
    assert report.adjusted_rows == 3


def test_future_effective_action_is_excluded_by_as_of_cutoff(tmp_path: Path) -> None:
    stock = _stock(tmp_path)
    adjuster = CorporateActionAdjuster(
        CorporateActionConfig(actions=(_action(),), as_of_date="2025-01-02")
    )

    result = adjuster.transform(stock)

    assert result.data[CLOSE].tolist() == stock.data[CLOSE].tolist()
    report = result.data.attrs[CORPORATE_ACTION_REPORT_ATTR]
    assert report.applied_action_ids == ()
    assert report.ignored_action_ids == ("split-1",)
    assert report.adjusted_rows == 0


def test_adjustment_rejects_symbol_mismatch_and_reapplication(tmp_path: Path) -> None:
    stock = _stock(tmp_path)
    mismatched = CorporateActionAdjuster(
        CorporateActionConfig(
            actions=(_action(symbol="OTHER"),),
            as_of_date="2025-01-04",
        )
    )
    with pytest.raises(CorporateActionError, match="do not match"):
        mismatched.transform(stock)

    adjuster = CorporateActionAdjuster(
        CorporateActionConfig(actions=(_action(),), as_of_date="2025-01-04")
    )
    adjusted = adjuster.transform(stock)
    with pytest.raises(CorporateActionError, match="not idempotent"):
        adjuster.transform(adjusted)


def test_strict_symbol_matching_requires_stock_container() -> None:
    adjuster = CorporateActionAdjuster(
        CorporateActionConfig(actions=(_action(),), as_of_date="2025-01-04")
    )

    with pytest.raises(CorporateActionError, match="StockData"):
        adjuster.transform_frame(_frame())


def test_no_actions_is_a_provenance_preserving_noop(tmp_path: Path) -> None:
    stock = _stock(tmp_path)

    result = CorporateActionAdjuster().transform(stock)

    pd.testing.assert_frame_equal(result.data, stock.data)
    assert result is not stock
    assert result.provenance is stock.provenance


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action_id": ""},
        {"symbol": " "},
        {"action_type": "unknown"},
        {"announced_at": "2025-01-04", "effective_date": "2025-01-03"},
        {"price_factor": 0.0},
        {"volume_factor": float("inf")},
        {"value_factor": -1.0},
    ],
)
def test_action_validation_rejects_invalid_events(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CorporateAction(
            action_id=kwargs.get("action_id", "action"),  # type: ignore[arg-type]
            symbol=kwargs.get("symbol", "FOLD"),  # type: ignore[arg-type]
            action_type=kwargs.get("action_type", "split"),  # type: ignore[arg-type]
            announced_at=kwargs.get("announced_at", "2025-01-01"),  # type: ignore[arg-type]
            effective_date=kwargs.get("effective_date", "2025-01-02"),  # type: ignore[arg-type]
            price_factor=kwargs.get("price_factor", 0.5),  # type: ignore[arg-type]
            volume_factor=kwargs.get("volume_factor", 2.0),  # type: ignore[arg-type]
            value_factor=kwargs.get("value_factor", 1.0),  # type: ignore[arg-type]
        )


def test_config_requires_cutoff_and_unique_action_ids() -> None:
    action = _action()
    with pytest.raises(ValueError, match="as_of_date"):
        CorporateActionConfig(actions=(action,))
    with pytest.raises(ValueError, match="unique"):
        CorporateActionConfig(
            actions=(action, action),
            as_of_date="2025-01-04",
        )
