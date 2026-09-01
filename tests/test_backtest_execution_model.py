"""Tests for conservative pending-order constraints and execution."""

from __future__ import annotations

from hashlib import sha256

import pandas as pd
import pytest

from src.backtest import (
    HAS_CORPORATE_ACTION,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    IS_PRICE_ADJUSTED,
    IS_SUSPENDED,
    IS_TRADABLE,
    LOWER_PRICE_LIMIT,
    MARKET_PANEL_COLUMNS,
    SECTOR,
    SESSION_NUMBER,
    UPPER_PRICE_LIMIT,
    BacktestConfig,
    BacktestKey,
    BacktestMarketPanel,
    ConstraintReason,
    ExecutionConfig,
    ExecutionModel,
    ExecutionOrder,
    ExecutionOrderKind,
    ExecutionOrderStatus,
    LiquidityConfig,
    MarketDataReport,
    SymbolMarketCoverage,
    SessionExecutionRequest,
    TradingSessionCalendar,
    TransactionCostConfig,
    TransactionCostSchedule,
    TransactionSide,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.models.predictions import PredictionPartition


DATES = tuple(pd.date_range("2025-01-01", periods=4, freq="D"))


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _config(
    *,
    partial: bool = True,
    entry_ttl: int = 2,
    minimum_fill_fraction: float = 0.0,
    slippage_bps: float = 0.0,
    minimum_brokerage: float = 0.0,
) -> BacktestConfig:
    return BacktestConfig(
        horizons=(5,),
        execution=ExecutionConfig(
            allow_partial_fills=partial,
            entry_order_ttl_sessions=entry_ttl,
            maximum_exit_delay_sessions=1,
        ),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
            minimum_fill_fraction=minimum_fill_fraction,
        ),
        transaction_costs=TransactionCostConfig(
            schedules=(
                TransactionCostSchedule(
                    name="test",
                    buy_brokerage_bps=0.0,
                    sell_brokerage_bps=0.0,
                    sell_tax_bps=0.0,
                    buy_slippage_bps=slippage_bps,
                    sell_slippage_bps=slippage_bps,
                    minimum_brokerage=minimum_brokerage,
                ),
            )
        ),
    )


def _market(
    config: BacktestConfig,
    *,
    mutations: dict[pd.Timestamp, dict[str, object]] | None = None,
) -> BacktestMarketPanel:
    mutations = mutations or {}
    key = BacktestKey(
        config.strategy_name,
        5,
        PredictionPartition.TEST,
        (0,),
    )
    calendar = TradingSessionCalendar("TSE-test", DATES)
    rows: list[dict[str, object]] = []
    for ordinal, date in enumerate(DATES):
        row: dict[str, object] = {
            "Date": date,
            "Symbol": "A",
            SESSION_NUMBER: ordinal,
            "Open": 100.0,
            "High": 105.0,
            "Low": 95.0,
            "Close": 101.0,
            "Final": 100.5,
            "Volume": 1_000.0,
            "Value": 100_000.0,
            IS_TRADABLE: True,
            IS_SUSPENDED: False,
            IS_PRICE_ADJUSTED: True,
            HAS_CORPORATE_ACTION: False,
            LOWER_PRICE_LIMIT: 90.0,
            UPPER_PRICE_LIMIT: 110.0,
            SECTOR: "Sector",
            IS_OBSERVED: True,
            IS_LISTED: True,
            IS_MISSING_OBSERVATION: False,
        }
        row.update(mutations.get(date, {}))
        rows.append(row)
    values = pd.DataFrame(rows, columns=MARKET_PANEL_COLUMNS)
    for name in (IS_TRADABLE, IS_SUSPENDED, IS_PRICE_ADJUSTED, HAS_CORPORATE_ACTION):
        values[name] = values[name].astype("boolean")
    reference = ArtifactReference(
        artifact_id=_digest("processed-A"),
        stage=ArtifactStage.PROCESSED,
        name="A",
        manifest_path="processed/A/manifest.json",
        manifest_sha256=_digest("manifest-A"),
        schema_version="1",
    )
    coverage = SymbolMarketCoverage(
        symbol="A",
        reference=reference,
        listing_date=DATES[0],
        source_end_date=DATES[-1],
        calendar_sessions=len(DATES),
        observed_sessions=int(values[IS_OBSERVED].sum()),
        pre_listing_sessions=0,
        missing_observations=int(values[IS_MISSING_OBSERVATION].sum()),
        tradable_observations=int(values[IS_TRADABLE].sum()),
        suspended_observations=int(values[IS_SUSPENDED].sum()),
        corporate_action_observations=int(values[HAS_CORPORATE_ACTION].sum()),
    )
    report = MarketDataReport(
        key=key,
        calendar=calendar,
        coverage=(coverage,),
        rows=len(values),
        output_fingerprint=fingerprint(values),
    )
    return BacktestMarketPanel(
        key=key,
        values=values,
        calendar=calendar,
        source_references={"A": reference},
        report=report,
    )


def _order(
    config: BacktestConfig,
    marker: str,
    *,
    kind: ExecutionOrderKind = ExecutionOrderKind.ENTRY,
    quantity: float = 100.0,
    earliest: pd.Timestamp = DATES[2],
) -> ExecutionOrder:
    is_entry = kind is ExecutionOrderKind.ENTRY
    return ExecutionOrder(
        order_id=_digest(marker),
        symbol="A",
        cohort_id="cohort",
        kind=kind,
        side=TransactionSide.BUY if is_entry else TransactionSide.SELL,
        created_date=DATES[1],
        earliest_execution_date=earliest,
        requested_quantity=quantity,
        price_column=(
            config.execution.entry_price_column
            if is_entry
            else config.execution.exit_price_column
        ),
        time_to_live_sessions=(
            config.execution.entry_order_ttl_sessions
            if is_entry
            else config.execution.maximum_exit_delay_sessions + 1
        ),
        currency=config.portfolio.currency,
        source_fingerprint=_digest(f"source-{marker}"),
    )


def test_partial_fills_accumulate_and_remainder_expires_after_ttl() -> None:
    config = _config(entry_ttl=2)

    result = ExecutionModel(config).execute(
        (_order(config, "large", quantity=250.0),),
        _market(config),
    )

    state = result.orders[0]
    assert state.status is ExecutionOrderStatus.EXPIRED
    assert state.filled_quantity == 200.0
    assert state.remaining_quantity == 50.0
    assert state.attempt_count == 2
    assert [fill.quantity for fill in result.fills] == [100.0, 100.0]
    assert [attempt.status.value for attempt in result.attempts] == [
        "partial",
        "partial",
    ]
    assert result.report.filled_quantity == 200.0


def test_session_execution_attempts_only_the_explicit_current_date() -> None:
    config = _config(entry_ttl=2)
    order = _order(config, "session", quantity=250.0)

    result = ExecutionModel(config).execute_session(
        (SessionExecutionRequest(order, 250.0),),
        _market(config),
        DATES[2],
    )

    assert result.execution_date == DATES[2]
    assert len(result.attempts) == 1
    assert len(result.fills) == 1
    assert result.fills[0].quantity == 100.0
    assert result.attempts[0].status.value == "partial"


def test_suspension_blocks_then_pending_order_fills_on_reopening() -> None:
    config = _config(entry_ttl=2)
    market = _market(
        config,
        mutations={
            DATES[2]: {IS_TRADABLE: False, IS_SUSPENDED: True},
        },
    )

    result = ExecutionModel(config).execute(
        (_order(config, "suspended"),),
        market,
    )

    assert result.attempts[0].constraint_reason is ConstraintReason.SUSPENDED
    assert result.attempts[0].filled_quantity == 0.0
    assert result.fills[0].execution_date == DATES[3]
    assert result.orders[0].status is ExecutionOrderStatus.FILLED


@pytest.mark.parametrize(
    ("kind", "mutation", "expected_reason"),
    (
        (
            ExecutionOrderKind.ENTRY,
            {
                "Open": 110.0,
                "High": 110.0,
                "Low": 110.0,
                "Close": 110.0,
                "Final": 110.0,
            },
            ConstraintReason.LOCKED_UPPER_LIMIT_QUEUE,
        ),
        (
            ExecutionOrderKind.EXIT,
            {
                "Open": 90.0,
                "High": 90.0,
                "Low": 90.0,
                "Close": 90.0,
                "Final": 90.0,
            },
            ConstraintReason.LOCKED_LOWER_LIMIT_QUEUE,
        ),
    ),
)
def test_adverse_locked_price_limit_queues_never_fill(
    kind,
    mutation,
    expected_reason,
) -> None:
    config = _config(entry_ttl=1)
    market = _market(config, mutations={DATES[2]: mutation, DATES[3]: mutation})

    result = ExecutionModel(config).execute(
        (_order(config, f"locked-{kind.value}", kind=kind),),
        market,
    )

    assert result.fills == ()
    assert result.attempts[0].constraint_reason is expected_reason
    if kind is ExecutionOrderKind.ENTRY:
        assert result.orders[0].status is ExecutionOrderStatus.EXPIRED
    else:
        assert len(result.attempts) == 2


def test_daily_capacity_is_shared_and_exit_orders_receive_priority() -> None:
    config = _config(entry_ttl=1)
    entry = _order(config, "entry")
    exit_order = _order(
        config,
        "exit",
        kind=ExecutionOrderKind.EXIT,
        quantity=99.0,
    )

    result = ExecutionModel(config).execute((entry, exit_order), _market(config))

    assert len(result.fills) == 1
    assert result.fills[0].order.kind is ExecutionOrderKind.EXIT
    entry_attempt = next(
        value for value in result.attempts if value.order_id == entry.order_id
    )
    assert entry_attempt.constraint_reason is ConstraintReason.NO_PARTICIPATION_CAPACITY
    assert result.orders[0].status is ExecutionOrderStatus.EXPIRED


def test_partial_fill_policy_can_require_all_or_nothing_execution() -> None:
    config = _config(partial=False, entry_ttl=1)

    result = ExecutionModel(config).execute(
        (_order(config, "all-or-none", quantity=150.0),),
        _market(config),
    )

    assert result.fills == ()
    assert (
        result.attempts[0].constraint_reason
        is ConstraintReason.PARTIAL_FILL_DISABLED
    )
    assert result.orders[0].status is ExecutionOrderStatus.EXPIRED


def test_minimum_fill_fraction_rejects_economically_small_partial_fill() -> None:
    config = _config(entry_ttl=1, minimum_fill_fraction=0.75)

    result = ExecutionModel(config).execute(
        (_order(config, "minimum-fraction", quantity=200.0),),
        _market(config),
    )

    assert result.fills == ()
    assert (
        result.attempts[0].constraint_reason
        is ConstraintReason.BELOW_MINIMUM_FILL_FRACTION
    )


def test_slippage_that_would_cross_a_daily_limit_is_not_silently_clipped() -> None:
    config = _config(entry_ttl=1, slippage_bps=10.0)
    market = _market(
        config,
        mutations={
            DATES[2]: {
                "Open": 109.95,
                "High": 110.0,
                "Low": 105.0,
                "Close": 109.0,
                "Final": 109.0,
            }
        },
    )

    result = ExecutionModel(config).execute(
        (_order(config, "slippage-limit"),),
        market,
    )

    assert result.fills == ()
    assert (
        result.attempts[0].constraint_reason
        is ConstraintReason.SLIPPAGE_EXCEEDS_PRICE_LIMIT
    )


def test_participation_and_transaction_costs_are_reconciled() -> None:
    config = _config(entry_ttl=1)

    result = ExecutionModel(config).execute(
        (_order(config, "cost-lineage", quantity=50.0),),
        _market(config),
    )

    fill = result.fills[0]
    assert fill.volume_participation == pytest.approx(0.05)
    assert fill.value_participation == pytest.approx(0.05)
    assert fill.costs.request.transaction_id == fill.fill_id
    assert fill.costs.net_cash_flow == pytest.approx(-5_000.0)
    assert len(result.data_fingerprint) == 64


def test_sell_fill_is_rejected_when_minimum_cost_consumes_all_proceeds() -> None:
    config = _config(minimum_brokerage=500.0)

    result = ExecutionModel(config).execute(
        (
            _order(
                config,
                "uneconomic-exit",
                kind=ExecutionOrderKind.EXIT,
                quantity=1.0,
            ),
        ),
        _market(config),
    )

    assert result.fills == ()
    assert all(
        attempt.constraint_reason is ConstraintReason.TRANSACTION_COST_REJECTED
        for attempt in result.attempts
    )
    assert result.orders[0].status is ExecutionOrderStatus.EXPIRED
