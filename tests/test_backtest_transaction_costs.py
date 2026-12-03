"""Focused tests for effective-dated portfolio transaction costs."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pandas as pd
import pytest

from src.backtest import (
    TransactionCostConfig,
    TransactionExecutionEvent,
    TransactionCostModel,
    TransactionCostRequest,
    TransactionCostSchedule,
    TransactionCostScheduleError,
    TransactionSide,
)


def _schedule(**overrides) -> TransactionCostSchedule:
    values = {
        "name": "explicit_test_schedule",
        "effective_from": "2020-01-01",
        "buy_brokerage_bps": 10.0,
        "sell_brokerage_bps": 12.0,
        "buy_exchange_fee_bps": 2.0,
        "sell_exchange_fee_bps": 3.0,
        "buy_tax_bps": 0.0,
        "sell_tax_bps": 50.0,
        "buy_slippage_bps": 5.0,
        "sell_slippage_bps": 7.0,
        "minimum_brokerage": 0.0,
    }
    values.update(overrides)
    return TransactionCostSchedule(**values)


def _request(
    *,
    transaction_id: str = "fill-1",
    side: TransactionSide = TransactionSide.BUY,
    execution_date: str = "2024-01-10",
    price: float = 100.0,
    quantity: float = 1_000.0,
    currency: str = "IRR",
    execution_event: TransactionExecutionEvent | str = (
        TransactionExecutionEvent.GENERIC
    ),
) -> TransactionCostRequest:
    return TransactionCostRequest(
        transaction_id=transaction_id,
        execution_date=execution_date,
        side=side,
        reference_price=price,
        quantity=quantity,
        currency=currency,
        execution_event=execution_event,
    )


def test_buy_costs_use_adverse_slippage_and_execution_notional() -> None:
    model = TransactionCostModel(
        TransactionCostConfig(schedules=(_schedule(),))
    )

    result = model.calculate(_request())

    assert result.schedule_name == "explicit_test_schedule"
    assert result.charged is True
    assert result.execution_price == pytest.approx(100.05)
    assert result.reference_notional == pytest.approx(100_000.0)
    assert result.execution_notional == pytest.approx(100_050.0)
    assert result.brokerage == pytest.approx(100.05)
    assert result.exchange_fees == pytest.approx(20.01)
    assert result.taxes == 0.0
    assert result.slippage_cost == pytest.approx(50.0)
    assert result.explicit_cost == pytest.approx(120.06)
    assert result.total_cost == pytest.approx(170.06)
    assert result.effective_cost_bps == pytest.approx(17.006)
    assert result.net_cash_flow == pytest.approx(-100_170.06)


def test_sell_costs_apply_sell_side_tax_and_adverse_slippage() -> None:
    model = TransactionCostModel(
        TransactionCostConfig(schedules=(_schedule(),))
    )

    result = model.calculate(_request(side=TransactionSide.SELL))

    assert result.execution_price == pytest.approx(99.93)
    assert result.execution_notional == pytest.approx(99_930.0)
    assert result.brokerage == pytest.approx(119.916)
    assert result.exchange_fees == pytest.approx(29.979)
    assert result.taxes == pytest.approx(499.65)
    assert result.slippage_cost == pytest.approx(70.0)
    assert result.explicit_cost == pytest.approx(649.545)
    assert result.total_cost == pytest.approx(719.545)
    assert result.net_cash_flow == pytest.approx(99_280.455)


def test_sell_slippage_is_selected_by_execution_event() -> None:
    schedule = _schedule(
        stop_loss_sell_slippage_bps=25.0,
        take_profit_sell_slippage_bps=0.0,
        timeout_sell_slippage_bps=9.0,
        delayed_exit_sell_slippage_bps=40.0,
    )
    model = TransactionCostModel(TransactionCostConfig(schedules=(schedule,)))

    observed = {
        event: model.calculate(
            _request(side=TransactionSide.SELL, execution_event=event)
        ).slippage_bps
        for event in (
            TransactionExecutionEvent.STOP_LOSS,
            TransactionExecutionEvent.TAKE_PROFIT,
            TransactionExecutionEvent.TIMEOUT_CLOSE,
            TransactionExecutionEvent.DELAYED_EXIT,
        )
    }

    assert observed == {
        TransactionExecutionEvent.STOP_LOSS: 25.0,
        TransactionExecutionEvent.TAKE_PROFIT: 0.0,
        TransactionExecutionEvent.TIMEOUT_CLOSE: 9.0,
        TransactionExecutionEvent.DELAYED_EXIT: 40.0,
    }


def test_minimum_brokerage_is_applied_per_transaction() -> None:
    model = TransactionCostModel(
        TransactionCostConfig(
            schedules=(_schedule(minimum_brokerage=500.0),)
        )
    )

    result = model.calculate(_request(price=10.0, quantity=10.0))

    assert result.brokerage == 500.0
    assert result.exchange_fees == pytest.approx(0.02001)
    assert result.total_cost == pytest.approx(500.07001)


def test_schedule_resolution_uses_inclusive_effective_date_boundaries() -> None:
    historical = _schedule(
        name="historical",
        effective_from="2020-01-01",
        effective_to="2022-12-31",
        buy_brokerage_bps=5.0,
    )
    current = _schedule(name="current", effective_from="2023-01-01")
    model = TransactionCostModel(
        TransactionCostConfig(schedules=(historical, current))
    )

    assert model.resolve_schedule("2022-12-31").name == "historical"
    assert model.resolve_schedule("2023-01-01").name == "current"
    assert model.calculate(
        _request(execution_date="2022-12-31")
    ).brokerage_bps == 5.0


def test_schedule_gap_and_uncovered_history_fail_explicitly() -> None:
    first = _schedule(
        name="first",
        effective_from="2020-01-01",
        effective_to="2021-12-31",
    )
    second = _schedule(name="second", effective_from="2023-01-01")
    model = TransactionCostModel(
        TransactionCostConfig(schedules=(first, second))
    )

    with pytest.raises(TransactionCostScheduleError, match="No.*covers"):
        model.resolve_schedule("2019-12-31")
    with pytest.raises(TransactionCostScheduleError, match="No.*covers"):
        model.resolve_schedule("2022-06-01")


def test_side_charge_flags_disable_all_costs_including_slippage() -> None:
    model = TransactionCostModel(
        TransactionCostConfig(
            schedules=(_schedule(),),
            charge_entry_costs=False,
            charge_exit_costs=True,
        )
    )

    result = model.calculate(_request())

    assert result.charged is False
    assert result.execution_price == 100.0
    assert result.total_cost == 0.0
    assert result.net_cash_flow == -100_000.0
    assert result.brokerage_bps == 0.0
    assert result.slippage_bps == 0.0


def test_batch_preserves_order_and_reconciles_cash_flows() -> None:
    model = TransactionCostModel(
        TransactionCostConfig(schedules=(_schedule(),))
    )
    requests = (
        _request(transaction_id="buy", side=TransactionSide.BUY),
        _request(transaction_id="sell", side=TransactionSide.SELL),
    )

    result = model.calculate_many(requests)

    assert tuple(
        value.request.transaction_id for value in result.transactions
    ) == ("buy", "sell")
    assert result.reference_turnover == 200_000.0
    assert result.total_cost == pytest.approx(
        sum(value.total_cost for value in result.transactions)
    )
    assert result.net_cash_flow == pytest.approx(
        sum(value.net_cash_flow for value in result.transactions)
    )
    assert len(result.data_fingerprint) == 64


@pytest.mark.parametrize(
    "factory",
    (
        lambda: _request(price=0.0),
        lambda: _request(quantity=-1.0),
        lambda: _request(execution_date="2024-01-01 12:00"),
        lambda: _request(execution_date="2024-01-01T00:00:00+03:30"),
        lambda: _request(currency="rial"),
    ),
)
def test_request_validation_rejects_ambiguous_execution_facts(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()


def test_model_rejects_currency_mismatch_and_duplicate_batch_ids() -> None:
    model = TransactionCostModel(
        TransactionCostConfig(schedules=(_schedule(),)),
        currency="IRR",
    )
    with pytest.raises(ValueError, match="currency"):
        model.calculate(_request(currency="USD"))
    with pytest.raises(ValueError, match="unique"):
        model.calculate_many((_request(), _request(side=TransactionSide.SELL)))


def test_result_is_immutable_reproducible_and_detects_tampering() -> None:
    model = TransactionCostModel(
        TransactionCostConfig(schedules=(_schedule(),))
    )
    request = _request()
    first = model.calculate(request)
    second = model.calculate(request)

    assert first == second
    assert first.data_fingerprint == second.data_fingerprint
    assert len(first.schedule_fingerprint) == 64
    with pytest.raises(FrozenInstanceError):
        first.total_cost = 0.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="total_cost"):
        replace(first, total_cost=first.total_cost + 1.0)


def test_request_normalizes_side_date_and_currency() -> None:
    request = TransactionCostRequest(
        transaction_id=" fill ",
        execution_date="2024-01-01",
        side="sell",
        reference_price=1.0,
        quantity=1.0,
        currency="irr",
    )

    assert request.transaction_id == "fill"
    assert request.execution_date == pd.Timestamp("2024-01-01")
    assert request.side is TransactionSide.SELL
    assert request.currency == "IRR"
