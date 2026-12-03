"""Tests for cash, cost-basis, P&L, reservation, and action accounting."""

from __future__ import annotations

from hashlib import sha256

import pytest

from src.backtest import (
    BacktestConfig,
    CashReservation,
    CorporateActionEvent,
    CorporateActionKind,
    ExecutionFill,
    ExecutionOrder,
    ExecutionOrderKind,
    InsufficientCashError,
    LedgerError,
    LedgerEventKind,
    PortfolioConfig,
    PortfolioLedger,
    PortfolioLedgerSnapshot,
    PositionAccountingError,
    TransactionCostConfig,
    TransactionCostModel,
    TransactionCostRequest,
    TransactionCostSchedule,
    TransactionSide,
)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _config(
    *,
    initial_capital: float = 100_000.0,
    minimum_cash_reserve: float = 0.0,
) -> BacktestConfig:
    return BacktestConfig(
        horizons=(5,),
        portfolio=PortfolioConfig(
            initial_capital=initial_capital,
            minimum_cash_reserve=minimum_cash_reserve,
        ),
        transaction_costs=TransactionCostConfig(
            schedules=(
                TransactionCostSchedule(
                    name="ledger-test",
                    buy_brokerage_bps=10.0,
                    sell_brokerage_bps=10.0,
                    sell_tax_bps=0.0,
                    buy_slippage_bps=0.0,
                    sell_slippage_bps=0.0,
                ),
            )
        ),
    )


def _fill(
    config: BacktestConfig,
    marker: str,
    *,
    side: TransactionSide,
    date: str,
    price: float,
    quantity: float,
    cohort_id: str = "cohort-A",
) -> ExecutionFill:
    is_buy = side is TransactionSide.BUY
    order = ExecutionOrder(
        order_id=_digest(f"order-{marker}"),
        symbol="A",
        cohort_id=cohort_id,
        kind=ExecutionOrderKind.ENTRY if is_buy else ExecutionOrderKind.EXIT,
        side=side,
        created_date="2025-01-01" if is_buy else date,
        earliest_execution_date=date,
        requested_quantity=quantity,
        price_column="Open" if is_buy else "Close",
        time_to_live_sessions=1 if is_buy else 21,
        currency="IRR",
        source_fingerprint=_digest(f"source-{marker}"),
    )
    fill_id = _digest(f"fill-{marker}")
    costs = TransactionCostModel(config.transaction_costs).calculate(
        TransactionCostRequest(
            transaction_id=fill_id,
            execution_date=date,
            side=side,
            reference_price=price,
            quantity=quantity,
            currency="IRR",
        )
    )
    return ExecutionFill(
        fill_id=fill_id,
        order=order,
        execution_date=date,
        quantity=quantity,
        reference_price=price,
        volume_participation=0.01,
        value_participation=0.01,
        costs=costs,
        constraint_fingerprint=_digest(f"constraint-{marker}"),
    )


def _action(
    marker: str,
    *,
    kind: CorporateActionKind,
    date: str = "2025-01-03",
    split_factor: float = 1.0,
    cash_per_share: float = 0.0,
    tax_rate: float = 0.0,
    apply: bool = True,
    reflected: bool = False,
) -> CorporateActionEvent:
    return CorporateActionEvent(
        action_id=_digest(f"action-{marker}"),
        effective_date=date,
        symbol="A",
        kind=kind,
        source_fingerprint=_digest(f"action-source-{marker}"),
        split_factor=split_factor,
        cash_per_share=cash_per_share,
        withholding_tax_rate=tax_rate,
        apply_to_ledger=apply,
        already_reflected_in_prices=reflected,
    )


def test_initial_snapshot_reconciles_cash_equity_and_zero_pnl() -> None:
    ledger = PortfolioLedger(_config())

    snapshot = ledger.snapshot("2025-01-01", {})

    assert snapshot.cash == 100_000.0
    assert snapshot.reserved_cash == 0.0
    assert snapshot.available_cash == 100_000.0
    assert snapshot.equity == 100_000.0
    assert snapshot.total_pnl == 0.0
    assert snapshot.positions == ()
    assert snapshot.event_count == 0


def test_cash_reservation_is_unavailable_but_remains_in_total_equity() -> None:
    ledger = PortfolioLedger(_config())
    order_id = _digest("pending-order")

    reservation = ledger.reserve_cash(
        order_id,
        5_000.0,
        "2025-01-01",
        source_fingerprint=_digest("reservation-source"),
    )
    reserved = ledger.snapshot("2025-01-01", {})
    released = ledger.release_cash(
        order_id,
        "2025-01-01",
        source_fingerprint=_digest("release-source"),
    )

    assert reservation.amount == 5_000.0
    assert reserved.cash == 100_000.0
    assert reserved.reserved_cash == 5_000.0
    assert reserved.available_cash == 95_000.0
    assert released == 5_000.0
    assert ledger.cash == 100_000.0
    assert ledger.reserved_cash == 0.0
    assert [event.kind for event in ledger.events] == [
        LedgerEventKind.CASH_RESERVED,
        LedgerEventKind.CASH_RELEASED,
    ]


def test_snapshot_reconciliation_avoids_large_float_subtraction() -> None:
    cash = 999_999_999.584117
    reserved = 999_999_999.5841169

    snapshot = PortfolioLedgerSnapshot(
        snapshot_date="2025-01-01",
        currency="IRR",
        initial_capital=cash,
        cash=cash,
        reserved_cash=reserved,
        available_cash=1.34623e-8,
        market_value=0.0,
        cost_basis=0.0,
        realized_pnl=0.0,
        unrealized_pnl=0.0,
        dividend_income=0.0,
        equity=cash,
        total_pnl=0.0,
        positions=(),
        reservations=(CashReservation(_digest("large-reservation"), reserved),),
        event_count=1,
        events_fingerprint=_digest("large-reservation-events"),
        configuration_fingerprint=_digest("large-reservation-config"),
    )

    assert snapshot.available_cash == 1.34623e-8


def test_entry_fill_consumes_reservation_and_capitalizes_all_entry_costs() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    fill = _fill(
        config,
        "entry",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    ledger.reserve_cash(
        fill.order.order_id,
        1_100.0,
        "2025-01-01",
        source_fingerprint=_digest("entry-reservation"),
    )

    position_id = ledger.apply_entry_fill(fill, horizon=5)
    snapshot = ledger.snapshot("2025-01-02", {"A": 100.0})

    assert snapshot.cash == pytest.approx(98_999.0)
    assert snapshot.reserved_cash == pytest.approx(99.0)
    assert snapshot.available_cash == pytest.approx(98_900.0)
    position = snapshot.positions[0]
    assert position.position_id == position_id
    assert position.quantity == 10.0
    assert position.cost_basis == pytest.approx(1_001.0)
    assert position.average_cost == pytest.approx(100.1)
    assert position.unrealized_pnl == pytest.approx(-1.0)
    assert snapshot.total_pnl == pytest.approx(-1.0)


def test_partial_exit_realizes_net_pnl_and_reduces_cost_basis_proportionally() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    entry = _fill(
        config,
        "entry-partial",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    position_id = ledger.apply_entry_fill(entry, horizon=5)
    exit_fill = _fill(
        config,
        "exit-partial",
        side=TransactionSide.SELL,
        date="2025-01-03",
        price=120.0,
        quantity=4.0,
    )

    realized = ledger.apply_exit_fill(exit_fill, position_id=position_id)
    snapshot = ledger.snapshot("2025-01-03", {"A": 120.0})

    assert realized == pytest.approx(79.12)
    assert snapshot.realized_pnl == pytest.approx(79.12)
    assert snapshot.cash == pytest.approx(99_478.52)
    position = snapshot.positions[0]
    assert position.quantity == 6.0
    assert position.cost_basis == pytest.approx(600.6)
    assert position.average_cost == pytest.approx(100.1)
    assert position.unrealized_pnl == pytest.approx(119.4)
    assert snapshot.total_pnl == pytest.approx(198.52)
    assert snapshot.total_pnl == pytest.approx(
        snapshot.realized_pnl
        + snapshot.unrealized_pnl
        + snapshot.dividend_income
    )


def test_full_exit_closes_position_and_preserves_realized_accounting() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    entry = _fill(
        config,
        "entry-close",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    position_id = ledger.apply_entry_fill(entry, horizon=5)
    exit_fill = _fill(
        config,
        "exit-close",
        side=TransactionSide.SELL,
        date="2025-01-03",
        price=110.0,
        quantity=10.0,
    )

    realized = ledger.apply_exit_fill(exit_fill, position_id=position_id)
    snapshot = ledger.snapshot("2025-01-03", {})

    assert realized == pytest.approx(97.9)
    assert snapshot.positions == ()
    assert snapshot.cost_basis == 0.0
    assert snapshot.unrealized_pnl == 0.0
    assert snapshot.realized_pnl == pytest.approx(97.9)
    assert snapshot.equity == pytest.approx(100_097.9)


def test_split_preserves_cost_basis_market_value_and_unrealized_pnl() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    entry = _fill(
        config,
        "entry-split",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    ledger.apply_entry_fill(entry, horizon=5)
    before = ledger.snapshot("2025-01-02", {"A": 100.0})

    ledger.apply_corporate_action(
        _action("split", kind=CorporateActionKind.SPLIT, split_factor=2.0)
    )
    after = ledger.snapshot("2025-01-03", {"A": 50.0})

    assert after.positions[0].quantity == 20.0
    assert after.positions[0].average_cost == pytest.approx(50.05)
    assert after.cost_basis == pytest.approx(before.cost_basis)
    assert after.market_value == pytest.approx(before.market_value)
    assert after.unrealized_pnl == pytest.approx(before.unrealized_pnl)


def test_cash_dividend_credits_net_cash_and_separate_dividend_income() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    entry = _fill(
        config,
        "entry-dividend",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    ledger.apply_entry_fill(entry, horizon=5)

    credited = ledger.apply_corporate_action(
        _action(
            "dividend",
            kind=CorporateActionKind.CASH_DIVIDEND,
            cash_per_share=2.0,
            tax_rate=0.10,
        )
    )
    snapshot = ledger.snapshot("2025-01-03", {"A": 100.0})

    assert credited == pytest.approx(18.0)
    assert snapshot.cash == pytest.approx(99_017.0)
    assert snapshot.dividend_income == pytest.approx(18.0)
    assert snapshot.total_pnl == pytest.approx(17.0)


def test_action_already_reflected_in_prices_is_audited_without_double_counting() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    entry = _fill(
        config,
        "entry-reflected",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    ledger.apply_entry_fill(entry, horizon=5)

    credited = ledger.apply_corporate_action(
        _action(
            "reflected",
            kind=CorporateActionKind.CASH_DIVIDEND,
            cash_per_share=2.0,
            apply=False,
            reflected=True,
        )
    )
    snapshot = ledger.snapshot("2025-01-03", {"A": 100.0})

    assert credited == 0.0
    assert snapshot.dividend_income == 0.0
    assert ledger.events[-1].kind is LedgerEventKind.CORPORATE_ACTION_REFLECTED


def test_insufficient_cash_and_minimum_reserve_reject_without_mutation() -> None:
    config = _config(initial_capital=1_000.0, minimum_cash_reserve=0.20)
    ledger = PortfolioLedger(config)

    with pytest.raises(InsufficientCashError):
        ledger.reserve_cash(
            _digest("too-large"),
            801.0,
            "2025-01-01",
            source_fingerprint=_digest("too-large-source"),
        )
    fill = _fill(
        config,
        "unaffordable",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    with pytest.raises(InsufficientCashError):
        ledger.apply_entry_fill(fill, horizon=5)

    assert ledger.cash == 1_000.0
    assert ledger.reserved_cash == 0.0
    assert ledger.events == ()


def test_duplicate_and_out_of_order_mutations_are_rejected() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    entry = _fill(
        config,
        "entry-duplicate",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    ledger.apply_entry_fill(entry, horizon=5)

    with pytest.raises(LedgerError, match="already applied"):
        ledger.apply_entry_fill(entry, horizon=5)
    with pytest.raises(LedgerError, match="chronologically"):
        ledger.reserve_cash(
            _digest("past-order"),
            1.0,
            "2025-01-01",
            source_fingerprint=_digest("past-source"),
        )


def test_exit_quantity_and_mark_coverage_are_strictly_validated() -> None:
    config = _config()
    ledger = PortfolioLedger(config)
    entry = _fill(
        config,
        "entry-validation",
        side=TransactionSide.BUY,
        date="2025-01-02",
        price=100.0,
        quantity=10.0,
    )
    position_id = ledger.apply_entry_fill(entry, horizon=5)
    oversized = _fill(
        config,
        "exit-oversized",
        side=TransactionSide.SELL,
        date="2025-01-03",
        price=110.0,
        quantity=11.0,
    )

    with pytest.raises(PositionAccountingError, match="exceeds"):
        ledger.apply_exit_fill(oversized, position_id=position_id)
    with pytest.raises(PositionAccountingError, match="missing"):
        ledger.snapshot("2025-01-03", {})


@pytest.mark.parametrize(
    "factory",
    (
        lambda: _action(
            "double",
            kind=CorporateActionKind.SPLIT,
            split_factor=2.0,
            apply=True,
            reflected=True,
        ),
        lambda: _action(
            "omitted",
            kind=CorporateActionKind.SPLIT,
            split_factor=2.0,
            apply=False,
            reflected=False,
        ),
        lambda: _action(
            "unit-split",
            kind=CorporateActionKind.SPLIT,
            split_factor=1.0,
        ),
        lambda: _action(
            "empty-dividend",
            kind=CorporateActionKind.CASH_DIVIDEND,
            cash_per_share=0.0,
        ),
    ),
)
def test_corporate_action_contract_prevents_omission_and_double_counting(factory) -> None:
    with pytest.raises(ValueError):
        factory()
