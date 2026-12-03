"""Tests for causal fixed-horizon and independent optional exit policies."""

from __future__ import annotations

from dataclasses import replace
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
    RANK_REPLACEMENT_COLUMNS,
    SECTOR,
    SESSION_NUMBER,
    UPPER_PRICE_LIMIT,
    BacktestConfig,
    BacktestKey,
    BacktestMarketPanel,
    ExecutionConfig,
    ExecutionModel,
    ExecutionOrderKind,
    ExecutionOrderStatus,
    ExitPolicyConfig,
    ExitPolicyEngine,
    ExitPosition,
    ExitTrigger,
    LiquidityConfig,
    MarketDataReport,
    RankReplacementPanel,
    SymbolMarketCoverage,
    TradingSessionCalendar,
    TransactionCostConfig,
    TransactionCostSchedule,
    TransactionSide,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.models.predictions import PredictionPartition


DATES = tuple(pd.date_range("2025-01-01", periods=7, freq="D"))


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _config(exit_policy: ExitPolicyConfig | None = None) -> BacktestConfig:
    return BacktestConfig(
        horizons=(5,),
        exit_policy=exit_policy or ExitPolicyConfig(),
        execution=ExecutionConfig(maximum_exit_delay_sessions=2),
        liquidity=LiquidityConfig(
            lookback_sessions=3,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
        transaction_costs=TransactionCostConfig(
            schedules=(
                TransactionCostSchedule(
                    name="test",
                    buy_brokerage_bps=0.0,
                    sell_brokerage_bps=0.0,
                    sell_tax_bps=0.0,
                    buy_slippage_bps=0.0,
                    sell_slippage_bps=0.0,
                ),
            )
        ),
    )


def _market(
    config: BacktestConfig,
    *,
    final_prices: tuple[float, ...] = (100.0,) * 7,
    suspended_dates: tuple[pd.Timestamp, ...] = (),
    dates: tuple[pd.Timestamp, ...] = DATES,
    open_prices: tuple[float, ...] | None = None,
    high_prices: tuple[float, ...] | None = None,
    low_prices: tuple[float, ...] | None = None,
) -> BacktestMarketPanel:
    if len(final_prices) != len(dates):
        raise ValueError("final_prices must match dates.")
    key = BacktestKey(
        config.strategy_name,
        5,
        PredictionPartition.TEST,
        (0,),
    )
    calendar = TradingSessionCalendar("TSE-test", dates)
    rows: list[dict[str, object]] = []
    opens = final_prices if open_prices is None else open_prices
    highs = tuple(value + 2.0 for value in final_prices) if high_prices is None else high_prices
    lows = tuple(value - 2.0 for value in final_prices) if low_prices is None else low_prices
    if any(len(values) != len(dates) for values in (opens, highs, lows)):
        raise ValueError("OHLC inputs must match dates.")
    for ordinal, (date, final_price, open_price, high_price, low_price) in enumerate(
        zip(dates, final_prices, opens, highs, lows, strict=True)
    ):
        suspended = date in suspended_dates
        rows.append(
            {
                "Date": date,
                "Symbol": "A",
                SESSION_NUMBER: ordinal,
                "Open": open_price,
                "High": high_price,
                "Low": low_price,
                "Close": final_price,
                "Final": final_price,
                "Volume": 10_000.0,
                "Value": 1_000_000.0,
                IS_TRADABLE: not suspended,
                IS_SUSPENDED: suspended,
                IS_PRICE_ADJUSTED: True,
                HAS_CORPORATE_ACTION: False,
                LOWER_PRICE_LIMIT: 50.0,
                UPPER_PRICE_LIMIT: 150.0,
                SECTOR: "Sector",
                IS_OBSERVED: True,
                IS_LISTED: True,
                IS_MISSING_OBSERVATION: False,
            }
        )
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
        listing_date=dates[0],
        source_end_date=dates[-1],
        calendar_sessions=len(dates),
        observed_sessions=len(dates),
        pre_listing_sessions=0,
        missing_observations=0,
        tradable_observations=int(values[IS_TRADABLE].sum()),
        suspended_observations=int(values[IS_SUSPENDED].sum()),
        corporate_action_observations=0,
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


def _position(*, entry_date: pd.Timestamp = DATES[0]) -> ExitPosition:
    return ExitPosition(
        position_id=_digest("position-A"),
        symbol="A",
        cohort_id="cohort-A",
        entry_fill_id=_digest("entry-fill-A"),
        entry_date=entry_date,
        entry_price=100.0,
        quantity=10.0,
        horizon=5,
        currency="IRR",
        source_fingerprint=_digest("entry-source-A"),
    )


def _rankings(
    market: BacktestMarketPanel,
    ranks: tuple[int, ...],
    replacements: tuple[bool, ...],
) -> RankReplacementPanel:
    frame = pd.DataFrame(
        {
            "Date": market.calendar.sessions,
            "Symbol": ["A"] * len(market.calendar.sessions),
            "Rank": ranks,
            "ReplacementAvailable": replacements,
        },
        columns=RANK_REPLACEMENT_COLUMNS,
    )
    return RankReplacementPanel(
        key=market.key,
        values=frame,
        source_fingerprint=_digest("ranking-source"),
    )


def test_fixed_horizon_exits_on_final_tradable_holding_candle_close() -> None:
    config = _config()

    result = ExitPolicyEngine(config).generate((_position(),), _market(config))

    decision = result.decisions[0]
    assert decision.primary_trigger is ExitTrigger.FIXED_HORIZON
    assert decision.triggered_policies == (ExitTrigger.FIXED_HORIZON,)
    assert decision.observation_date == DATES[4]
    assert decision.holding_sessions == 5
    assert decision.created_after_close is False
    assert decision.order.created_date == DATES[4]
    assert decision.order.earliest_execution_date == DATES[4]
    assert decision.order.kind is ExecutionOrderKind.EXIT
    assert decision.order.side is TransactionSide.SELL


def test_fixed_horizon_clock_skips_suspended_sessions() -> None:
    config = _config()

    result = ExitPolicyEngine(config).generate(
        (_position(),),
        _market(config, suspended_dates=(DATES[2],)),
    )

    assert result.decisions[0].observation_date == DATES[5]
    assert result.decisions[0].holding_sessions == 5


@pytest.mark.parametrize(
    ("policy", "prices", "trigger", "observation", "after_close"),
    (
        (
            ExitPolicyConfig(profit_target_return=0.05),
            (101.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0),
            ExitTrigger.PROFIT_TARGET,
            DATES[1],
            False,
        ),
        (
            ExitPolicyConfig(stop_loss_return=0.05),
            (100.0, 94.0, 93.0, 92.0, 91.0, 90.0, 89.0),
            ExitTrigger.STOP_LOSS,
            DATES[1],
            False,
        ),
        (
            ExitPolicyConfig(trailing_stop_drawdown=0.08),
            (100.0, 110.0, 100.0, 99.0, 98.0, 97.0, 96.0),
            ExitTrigger.TRAILING_STOP,
            DATES[2],
            True,
        ),
    ),
)
def test_price_based_overlays_use_their_configured_market_event(
    policy,
    prices,
    trigger,
    observation,
    after_close,
) -> None:
    config = _config(policy)

    result = ExitPolicyEngine(config).generate(
        (_position(),),
        _market(config, final_prices=prices),
    )

    decision = result.decisions[0]
    assert decision.primary_trigger is trigger
    assert decision.observation_date == observation
    assert decision.created_after_close is after_close
    expected = observation + pd.Timedelta(days=1) if after_close else observation
    assert decision.order.earliest_execution_date == expected


def test_maximum_holding_is_independent_and_precommitted() -> None:
    config = _config(ExitPolicyConfig(maximum_holding_sessions=2))

    result = ExitPolicyEngine(config).generate((_position(),), _market(config))

    decision = result.decisions[0]
    assert decision.primary_trigger is ExitTrigger.MAXIMUM_HOLDING
    assert decision.triggered_policies == (ExitTrigger.MAXIMUM_HOLDING,)
    assert decision.observation_date == DATES[1]
    assert decision.created_after_close is False


def test_rank_replacement_requires_a_worse_rank_and_available_candidate() -> None:
    policy = ExitPolicyConfig(rank_replacement_max_rank=10)
    config = _config(policy)
    market = _market(config)
    rankings = _rankings(
        market,
        ranks=(5, 20, 20, 20, 20, 20, 20),
        replacements=(False, False, True, True, True, True, True),
    )

    result = ExitPolicyEngine(config).generate(
        (_position(),),
        market,
        rankings,
    )

    decision = result.decisions[0]
    assert decision.primary_trigger is ExitTrigger.RANK_REPLACEMENT
    assert decision.observation_date == DATES[2]
    assert decision.current_rank == 20
    assert decision.replacement_available is True
    assert decision.order.earliest_execution_date == DATES[3]


def test_intraday_barrier_precedes_after_close_trailing_stop() -> None:
    policy = ExitPolicyConfig(
        stop_loss_return=0.05,
        trailing_stop_drawdown=0.10,
    )
    config = _config(policy)

    result = ExitPolicyEngine(config).generate(
        (_position(),),
        _market(
            config,
            final_prices=(110.0, 94.0, 94.0, 94.0, 94.0, 94.0, 94.0),
        ),
    )

    decision = result.decisions[0]
    assert decision.primary_trigger is ExitTrigger.STOP_LOSS
    assert decision.triggered_policies == (ExitTrigger.STOP_LOSS,)
    assert decision.created_after_close is False


def test_intraday_target_is_executable_on_the_final_available_session() -> None:
    config = _config(ExitPolicyConfig(profit_target_return=0.05))
    dates = DATES[:2]
    market = _market(
        config,
        dates=dates,
        final_prices=(100.0, 106.0),
    )

    result = ExitPolicyEngine(config).generate((_position(),), market)

    assert result.decisions[0].primary_trigger is ExitTrigger.PROFIT_TARGET
    assert result.decisions[0].observation_date == dates[-1]
    assert result.decisions[0].order.earliest_execution_date == dates[-1]


def test_same_candle_stop_and_target_uses_conservative_stop_first_policy() -> None:
    config = _config(
        ExitPolicyConfig(profit_target_return=0.10, stop_loss_return=0.03)
    )
    market = _market(
        config,
        high_prices=(111.0,) + (102.0,) * 6,
        low_prices=(96.0,) + (98.0,) * 6,
    )

    decision = ExitPolicyEngine(config).generate((_position(),), market).decisions[0]

    assert decision.primary_trigger is ExitTrigger.STOP_LOSS
    assert decision.triggered_policies == (
        ExitTrigger.STOP_LOSS,
        ExitTrigger.PROFIT_TARGET,
    )
    assert decision.trigger_price == pytest.approx(97.0)
    assert decision.order.reference_price == pytest.approx(97.0)


def test_stop_gap_executes_from_the_adverse_open_not_the_stop_threshold() -> None:
    config = _config(ExitPolicyConfig(stop_loss_return=0.03))
    market = _market(
        config,
        final_prices=(91.0,) + (100.0,) * 6,
        open_prices=(90.0,) + (100.0,) * 6,
        high_prices=(94.0,) + (102.0,) * 6,
        low_prices=(89.0,) + (98.0,) * 6,
    )

    decision = ExitPolicyEngine(config).generate((_position(),), market).decisions[0]

    assert decision.primary_trigger is ExitTrigger.STOP_LOSS
    assert decision.trigger_price == pytest.approx(90.0)
    assert decision.order.reference_price == pytest.approx(90.0)


def test_generated_fixed_exit_order_integrates_with_execution_model() -> None:
    config = _config()
    market = _market(config)
    exits = ExitPolicyEngine(config).generate((_position(),), market)

    execution = ExecutionModel(config).execute(exits.orders, market)

    assert execution.report.order_count == 1
    assert execution.report.filled_orders == 1
    assert execution.orders[0].status is ExecutionOrderStatus.FILLED
    assert execution.fills[0].execution_date == DATES[4]
    assert execution.fills[0].order.side is TransactionSide.SELL


def test_rank_policy_rejects_missing_point_in_time_observation() -> None:
    config = _config(ExitPolicyConfig(rank_replacement_max_rank=10))
    market = _market(config)
    incomplete = _rankings(
        market,
        ranks=(5, 5, 5, 5, 5, 5, 5),
        replacements=(True,) * 7,
    )
    frame = incomplete.values.iloc[1:].reset_index(drop=True)
    incomplete = replace(incomplete, values=frame)

    with pytest.raises(DataValidationError, match="lacks"):
        ExitPolicyEngine(config).generate((_position(),), market, incomplete)


def test_future_market_mutation_does_not_change_an_earlier_exit_order() -> None:
    config = _config(ExitPolicyConfig(profit_target_return=0.05))
    baseline_market = _market(
        config,
        final_prices=(100.0, 106.0, 100.0, 100.0, 100.0, 100.0, 100.0),
    )
    mutated_market = _market(
        config,
        final_prices=(100.0, 106.0, 100.0, 100.0, 140.0, 130.0, 120.0),
    )

    baseline = ExitPolicyEngine(config).generate((_position(),), baseline_market)
    mutated = ExitPolicyEngine(config).generate((_position(),), mutated_market)

    assert baseline.decisions[0] == mutated.decisions[0]
    assert baseline.orders[0] == mutated.orders[0]
