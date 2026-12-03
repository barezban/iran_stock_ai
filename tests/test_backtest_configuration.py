"""Focused tests for realistic portfolio-backtest configuration policies."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from config.constants import FORECAST_HORIZONS
from config.paths import Paths
from config.settings import Settings
from src.backtest import (
    BacktestAcceptanceConfig,
    BacktestConfig,
    BacktestMetricsConfig,
    BenchmarkConfig,
    ExecutionConfig,
    ExitPolicyConfig,
    LiquidityConfig,
    PortfolioConfig,
    SignalPolicyConfig,
    TradingConstraintConfig,
    TransactionCostConfig,
    TransactionCostSchedule,
)
from src.core.provenance import configuration_fingerprint
from src.models.predictions import PredictionPartition


def test_default_backtest_configuration_is_complete_and_conservative() -> None:
    config = BacktestConfig()

    assert config.horizons == FORECAST_HORIZONS
    assert config.partition is PredictionPartition.TEST
    assert config.signal.candidate_count == 10
    assert config.signal.selection_count == 3
    assert config.signal.maximum_collision_examples == 20
    assert config.signal.forecast_score_epsilon == 1e-8
    assert config.execution.signal_availability == "after_close"
    assert config.execution.entry_policy == "next_session_open"
    assert config.execution.entry_lag == 1
    assert config.execution.entry_price_column == "Open"
    assert config.exit_policy.policy == "fixed_horizon"
    assert config.exit_policy.exit_timing == "holding_period_close"
    assert config.exit_policy.count_tradable_sessions_only is True
    assert config.exit_policy.allow_early_exit is False
    assert config.constraints.locked_limit_fill_policy == "no_fill"
    assert config.constraints.corporate_action_policy == "reject_unadjusted"
    assert config.liquidity.maximum_volume_participation == 0.10
    assert config.portfolio.cohort_allocation_policy == "equal_horizon_sleeves"
    assert config.metrics.annualization_policy == "observed_calendar"
    assert config.acceptance.allow_observed_ohlcv_proxy is False
    assert len(configuration_fingerprint(config)) == 64


def test_backtest_configuration_is_derived_from_application_settings(
    tmp_path,
) -> None:
    settings = Settings(
        forecast_horizons=(3, 7),
        top_k=8,
        buy_k=2,
        paths=Paths(project_root=tmp_path),
    )

    config = BacktestConfig.from_settings(settings)

    assert config.horizons == (3, 7)
    assert config.signal.candidate_count == 8
    assert config.signal.selection_count == 2
    assert config.portfolio.maximum_positions == 14
    assert config.execution.entry_order_ttl_sessions == 20
    assert config.execution.maximum_exit_delay_sessions == 20
    assert config.exit_policy.profit_target_return == 0.10
    assert config.exit_policy.stop_loss_return == 0.03
    assert config.exit_policy.trigger_price_column == "Close"
    assert config.exit_policy.same_candle_barrier_policy == "stop_first"


def test_configuration_is_immutable_and_deterministic() -> None:
    first = BacktestConfig()
    second = BacktestConfig()

    assert first == second
    assert configuration_fingerprint(first) == configuration_fingerprint(second)
    with pytest.raises(FrozenInstanceError):
        first.strategy_name = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "factory",
    (
        lambda: SignalPolicyConfig(candidate_count=2, selection_count=3),
        lambda: SignalPolicyConfig(minimum_return_probability=1.1),
        lambda: SignalPolicyConfig(maximum_quantile_width=-0.1),
        lambda: SignalPolicyConfig(maximum_collision_examples=0),
        lambda: SignalPolicyConfig(forecast_score_epsilon=0.0),
        lambda: SignalPolicyConfig(ranking_score_column="Score"),
        lambda: SignalPolicyConfig(oof_overlap_policy="latest_fold_per_date"),
        lambda: PortfolioConfig(initial_capital=0.0),
        lambda: PortfolioConfig(currency="RIAL"),
        lambda: PortfolioConfig(
            maximum_symbol_weight=0.4,
            maximum_sector_weight=0.3,
        ),
        lambda: PortfolioConfig(minimum_cash_reserve=1.0),
        lambda: ExecutionConfig(entry_policy="same_close"),  # type: ignore[arg-type]
        lambda: ExecutionConfig(entry_lag=2),
        lambda: ExecutionConfig(entry_price_column="Close"),
        lambda: ExecutionConfig(exit_price_column="Open"),
        lambda: LiquidityConfig(
            lookback_sessions=10,
            minimum_history_sessions=11,
        ),
        lambda: LiquidityConfig(maximum_volume_participation=0.0),
        lambda: TradingConstraintConfig(
            locked_limit_fill_policy="optimistic",
        ),
        lambda: TradingConstraintConfig(
            execution_metadata_policy="observed_ohlcv_proxy",
        ),
        lambda: TradingConstraintConfig(delay_unfilled_exits=False),
        lambda: ExitPolicyConfig(policy="rank_replacement"),  # type: ignore[arg-type]
        lambda: ExitPolicyConfig(allow_early_exit=True),
        lambda: BenchmarkConfig(price_column="Open"),
        lambda: BenchmarkConfig(include_transaction_costs=True),
        lambda: BenchmarkConfig(base_value=0.0),
        lambda: BenchmarkConfig(membership_lag_sessions=2),
        lambda: BenchmarkConfig(minimum_constituents=0),
        lambda: BenchmarkConfig(missing_price_policy="drop"),
        lambda: BacktestMetricsConfig(annualization_policy="fixed_252"),
        lambda: BacktestAcceptanceConfig(allow_observed_ohlcv_proxy=1),
    ),
)
def test_nested_configuration_rejects_unsupported_or_unsafe_values(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()


def test_transaction_cost_schedules_are_temporal_and_non_overlapping() -> None:
    config = TransactionCostConfig(
        schedules=(
            TransactionCostSchedule(
                name="historical",
                effective_from="2020-01-01",
                effective_to="2022-12-31",
            ),
            TransactionCostSchedule(
                name="current_assumption",
                effective_from="2023-01-01",
            ),
        )
    )

    assert config.schedules[0].effective_from.isoformat() == "2020-01-01T00:00:00"
    assert config.schedules[-1].effective_to is None
    assert config.schedules[-1].sell_tax_bps == 50.0
    assert config.schedules[-1].buy_tax_bps == 0.0
    assert config.schedules[-1].buy_slippage_bps == 10.0
    assert config.schedules[-1].sell_slippage_bps == 10.0


def test_exit_overlays_are_independent_and_configuration_driven() -> None:
    config = ExitPolicyConfig(
        profit_target_return=0.10,
        stop_loss_return=0.05,
        trailing_stop_drawdown=0.08,
        maximum_holding_sessions=20,
        rank_replacement_max_rank=10,
    )

    assert config.allow_early_exit is True
    assert config.enabled_policies == (
        "fixed_horizon",
        "profit_target",
        "stop_loss",
        "trailing_stop",
        "maximum_holding",
        "rank_replacement",
    )


@pytest.mark.parametrize(
    "factory",
    (
        lambda: ExitPolicyConfig(profit_target_return=0.0),
        lambda: ExitPolicyConfig(stop_loss_return=1.1),
        lambda: ExitPolicyConfig(trailing_stop_drawdown=-0.1),
        lambda: ExitPolicyConfig(maximum_holding_sessions=0),
        lambda: ExitPolicyConfig(rank_replacement_max_rank=0),
        lambda: ExitPolicyConfig(trigger_price_column="Open"),
        lambda: ExitPolicyConfig(rank_replacement_requires_candidate=False),
    ),
)
def test_exit_overlay_configuration_rejects_invalid_values(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()


@pytest.mark.parametrize(
    "schedules",
    (
        (
            TransactionCostSchedule(
                effective_from="2020-01-01",
                effective_to=None,
            ),
            TransactionCostSchedule(effective_from="2023-01-01"),
        ),
        (
            TransactionCostSchedule(
                effective_from="2020-01-01",
                effective_to="2023-01-02",
            ),
            TransactionCostSchedule(effective_from="2023-01-01"),
        ),
        (
            TransactionCostSchedule(effective_from="2023-01-01"),
            TransactionCostSchedule(effective_from="2020-01-01"),
        ),
    ),
)
def test_transaction_cost_configuration_rejects_invalid_intervals(
    schedules,
) -> None:
    with pytest.raises(ValueError):
        TransactionCostConfig(schedules=schedules)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: TransactionCostSchedule(buy_slippage_bps=10_000.0),
        lambda: TransactionCostSchedule(sell_slippage_bps=10_000.0),
        lambda: TransactionCostSchedule(
            buy_brokerage_bps=5_000.0,
            buy_exchange_fee_bps=5_000.0,
        ),
        lambda: TransactionCostSchedule(
            sell_brokerage_bps=5_000.0,
            sell_tax_bps=5_000.0,
        ),
    ),
)
def test_transaction_cost_schedule_rejects_impossible_rates(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_top_level_configuration_enforces_nested_consistency() -> None:
    with pytest.raises(ValueError, match="test OOF"):
        BacktestConfig(partition=PredictionPartition.VALIDATION)
    with pytest.raises(ValueError, match="maximum_positions"):
        BacktestConfig(
            signal=SignalPolicyConfig(selection_count=3),
            portfolio=PortfolioConfig(maximum_positions=2),
        )
    with pytest.raises(ValueError, match="maximum_median_time_to_peak"):
        BacktestConfig(
            horizons=(5,),
            signal=SignalPolicyConfig(maximum_median_time_to_peak=6.0),
        )
    with pytest.raises(TypeError, match="horizons"):
        BacktestConfig.from_settings(Settings(), horizons=(2,))


def test_settings_factory_accepts_explicit_nested_overrides(tmp_path) -> None:
    settings = Settings(paths=Paths(project_root=tmp_path))
    signal = SignalPolicyConfig(
        candidate_count=7,
        selection_count=2,
        minimum_return_probability=0.6,
    )
    portfolio = PortfolioConfig(maximum_positions=12)

    config = BacktestConfig.from_settings(
        settings,
        signal=signal,
        portfolio=portfolio,
    )

    assert config.signal is signal
    assert config.portfolio is portfolio
