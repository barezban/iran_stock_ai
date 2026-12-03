"""Tests for causal Stage-B/Stage-A signal selection and order intents."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pandas as pd
import pytest

from config.constants import TARGET_RELEVANCE
from src.backtest import (
    CREATED_AFTER_CLOSE,
    EARLIEST_EXECUTION_DATE,
    ExecutionConfig,
    ExecutionEvent,
    ExecutionModel,
    EventDrivenPortfolioSimulator,
    FORECAST_SCORE,
    FORECAST_UNCERTAINTY,
    HAS_CORPORATE_ACTION,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    IS_PRICE_ADJUSTED,
    IS_SUSPENDED,
    IS_TRADABLE,
    LOWER_PRICE_LIMIT,
    LiquidityConfig,
    MARKET_PANEL_COLUMNS,
    ORDER_INTENT_COLUMNS,
    PASS_DRAWDOWN_SAFETY,
    PASS_PESSIMISTIC_RETURN,
    PASS_QUANTILE_WIDTH,
    PASS_RETURN_PROBABILITY,
    PASS_TIME_TO_PEAK,
    PortfolioConfig,
    SECTOR,
    SELECTED,
    SELECTION_RANK,
    UPPER_PRICE_LIMIT,
    BacktestConfig,
    BacktestAnalyticsEngine,
    BacktestArtifactPayloads,
    BacktestCoordinator,
    BacktestInputBundle,
    BacktestKey,
    BacktestMetricsConfig,
    BacktestMarketPanel,
    BacktestSignalPanel,
    BacktestRunReference,
    BenchmarkEngine,
    DailySignalSummary,
    MarketDataReport,
    SignalBuilder,
    SignalBuildResult,
    SignalInputReport,
    SignalModelCoverage,
    SignalPolicyConfig,
    SymbolMarketCoverage,
    TradingSessionCalendar,
    candidate_columns,
    signal_prediction_columns,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.utils.progress import ProgressStatus
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.evaluation import DiagnosticContextFrame
from src.models import ModelFamily, ModelKey, ModelStage
from src.models.predictions import PredictionPartition
from src.targets import TargetConfig, TargetNameSchema


SIGNAL_DATE = pd.Timestamp("2025-01-02")
SYMBOLS = tuple(chr(ord("A") + index) for index in range(12))


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _config(**signal_overrides) -> BacktestConfig:
    signal_values = {
        "candidate_count": 10,
        "selection_count": 3,
        "minimum_return_probability": 0.60,
        "minimum_drawdown_safety_probability": 0.60,
        "minimum_pessimistic_return": 0.0,
        "maximum_quantile_width": 0.15,
        "maximum_median_time_to_peak": 4.0,
    }
    signal_values.update(signal_overrides)
    return BacktestConfig(
        horizons=(5,),
        signal=SignalPolicyConfig(**signal_values),
    )


def _signal_values(
    target_config: TargetConfig,
    *,
    conflicting_rank: bool = False,
    all_probabilities: float | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for rank, symbol in enumerate(SYMBOLS, start=1):
        return_probability = 0.90
        drawdown_safety = 0.90
        q10, q50, q90 = 0.02, 0.06, 0.10
        time_to_peak = 3.0
        if rank == 2:
            return_probability = 0.40
        elif rank == 3:
            drawdown_safety = 0.40
        elif rank == 4:
            q10, q50, q90 = -0.02, 0.03, 0.08
        elif rank == 5:
            q10, q50, q90 = 0.01, 0.10, 0.25
        elif rank == 6:
            time_to_peak = 5.0
        if all_probabilities is not None:
            return_probability = all_probabilities
            drawdown_safety = all_probabilities
        ranking_score = float(100 - rank)
        if conflicting_rank and rank == 2:
            ranking_score = 200.0
        row: dict[str, object] = {
            "Date": SIGNAL_DATE,
            "Symbol": symbol,
            "Horizon": 5,
            "Fold": 0,
            "Partition": "test",
        }
        for prefix, quantiles in (
            ("MaximumReturn", (q10, q50, q90)),
            ("MaximumDrawdown", (0.01, 0.03, 0.05)),
            ("TimeToPeak", (1.0, time_to_peak, 4.0 if time_to_peak <= 4 else 6.0)),
        ):
            for label, value in zip(("Q10", "Q50", "Q90"), quantiles, strict=True):
                row[f"{prefix}_Raw_{label}"] = value
                row[f"{prefix}_{label}"] = value
            row[f"{prefix}_QuantileProjected"] = False
        row.update(
            {
                "ReturnThreshold_RawProbability": return_probability,
                "ReturnThreshold_CalibratedProbability": return_probability,
                "DrawdownSafety_RawProbability": drawdown_safety,
                "DrawdownSafety_CalibratedProbability": drawdown_safety,
                "RankingScore": ranking_score,
                "Rank": rank,
            }
        )
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=(
            "Date",
            "Symbol",
            "Horizon",
            "Fold",
            "Partition",
            *signal_prediction_columns(target_config, 5),
        ),
    )


def _signal_panel(
    *,
    target_config: TargetConfig | None = None,
    conflicting_rank: bool = False,
    all_probabilities: float | None = None,
) -> BacktestSignalPanel:
    target_config = target_config or TargetConfig(horizons=(5,))
    target_columns = TargetNameSchema(target_config).for_horizon(5)
    key = BacktestKey("stage_a_b_top3", 5, PredictionPartition.TEST, (0,))
    values = _signal_values(
        target_config,
        conflicting_rank=conflicting_rank,
        all_probabilities=all_probabilities,
    )
    references: dict[ModelKey, ArtifactReference] = {}
    coverage: list[SignalModelCoverage] = []
    for target_name in target_columns.all:
        family = (
            ModelFamily.QUANTILE
            if target_name in target_columns.quantile_regression
            else ModelFamily.CLASSIFICATION
            if target_name in target_columns.classification
            else ModelFamily.RANKING
        )
        model_key = ModelKey(
            ModelStage.STAGE_B
            if target_name == TARGET_RELEVANCE
            else ModelStage.STAGE_A,
            family,
            target_name,
            5,
            0,
            quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
        )
        reference = _reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{model_key.name}",
            f"prediction-{model_key.name}",
        )
        references[model_key] = reference
        coverage.append(
            SignalModelCoverage(
                key=model_key,
                prediction_reference=reference,
                rows=len(values),
                dates=1,
                start_date=SIGNAL_DATE,
                end_date=SIGNAL_DATE,
                prediction_fingerprint=_digest(f"values-{model_key.name}"),
            )
        )
    report = SignalInputReport(
        key=key,
        model_coverage=tuple(coverage),
        rows=len(values),
        dates=1,
        symbols=SYMBOLS,
        start_date=SIGNAL_DATE,
        end_date=SIGNAL_DATE,
        target_configuration_fingerprint=_digest("target-config"),
        output_fingerprint=fingerprint(values),
    )
    evaluation = EvaluationRunReference(
        reference=_reference(
            ArtifactStage.EVALUATION,
            "model_evaluation:run",
            "evaluation",
        ),
        evaluation_fingerprint=_digest("evaluation-fingerprint"),
        acceptance_status=AcceptanceStatus.PASS,
    )
    return BacktestSignalPanel(
        key=key,
        values=values,
        target_config=target_config,
        evaluation_reference=evaluation,
        prediction_references=references,
        report=report,
    )


def _two_date_signal_panel() -> BacktestSignalPanel:
    base = _signal_panel()
    second = base.values.copy(deep=True)
    second["Date"] = pd.Timestamp("2025-01-03")
    values = pd.concat((base.values, second), ignore_index=True).sort_values(
        ["Date", "Symbol"],
        ignore_index=True,
    )
    coverage = tuple(
        replace(
            value,
            rows=len(values),
            dates=2,
            end_date=pd.Timestamp("2025-01-03"),
            prediction_fingerprint=_digest(
                f"two-date-{value.key.data_fingerprint}"
            ),
        )
        for value in base.report.model_coverage
    )
    report = replace(
        base.report,
        model_coverage=coverage,
        rows=len(values),
        dates=2,
        end_date=pd.Timestamp("2025-01-03"),
        output_fingerprint=fingerprint(values),
    )
    return replace(base, values=values, report=report)


def _mutate_market_after(
    market: BacktestMarketPanel,
    cutoff: pd.Timestamp,
) -> BacktestMarketPanel:
    values = market.values.copy(deep=True)
    mask = values["Date"].gt(cutoff)
    for name in (
        "Open",
        "High",
        "Low",
        "Close",
        "Final",
        LOWER_PRICE_LIMIT,
        UPPER_PRICE_LIMIT,
    ):
        values.loc[mask, name] *= 2.0
    values.loc[mask, "Value"] *= 2.0
    report = replace(
        market.report,
        output_fingerprint=fingerprint(values),
    )
    return replace(market, values=values, report=report)


def _market_panel(
    key: BacktestKey,
    *,
    sessions: tuple[str, ...] = ("2025-01-02", "2025-01-03"),
    missing_signal_symbol: str | None = None,
    future_price_multiplier: float = 1.0,
) -> BacktestMarketPanel:
    calendar = TradingSessionCalendar("TSE-test", sessions)
    rows: list[dict[str, object]] = []
    references: dict[str, ArtifactReference] = {}
    coverage: list[SymbolMarketCoverage] = []
    for symbol in SYMBOLS:
        reference = _reference(ArtifactStage.PROCESSED, symbol, f"processed-{symbol}")
        references[symbol] = reference
        observed_count = 0
        for ordinal, date in enumerate(calendar.sessions):
            observed = not (symbol == missing_signal_symbol and ordinal == 0)
            base = 100.0 * (future_price_multiplier if ordinal > 0 else 1.0)
            row: dict[str, object] = {
                "Date": date,
                "Symbol": symbol,
                "SessionNumber": ordinal,
                "Open": base if observed else float("nan"),
                "High": base + 2.0 if observed else float("nan"),
                "Low": base - 2.0 if observed else float("nan"),
                "Close": base + 0.5 if observed else float("nan"),
                "Final": base + 0.25 if observed else float("nan"),
                "Volume": 10_000.0 if observed else float("nan"),
                "Value": 1_000_000.0 if observed else float("nan"),
                IS_TRADABLE: True if observed else pd.NA,
                IS_SUSPENDED: False if observed else pd.NA,
                IS_PRICE_ADJUSTED: True if observed else pd.NA,
                HAS_CORPORATE_ACTION: False if observed else pd.NA,
                LOWER_PRICE_LIMIT: base - 10.0 if observed else float("nan"),
                UPPER_PRICE_LIMIT: base + 10.0 if observed else float("nan"),
                SECTOR: "Sector",
                IS_OBSERVED: observed,
                IS_LISTED: True,
                IS_MISSING_OBSERVATION: not observed,
            }
            rows.append(row)
            observed_count += int(observed)
        coverage.append(
            SymbolMarketCoverage(
                symbol=symbol,
                reference=reference,
                listing_date=calendar.start_date,
                source_end_date=calendar.end_date,
                calendar_sessions=len(calendar.sessions),
                observed_sessions=observed_count,
                pre_listing_sessions=0,
                missing_observations=len(calendar.sessions) - observed_count,
                tradable_observations=observed_count,
                suspended_observations=0,
                corporate_action_observations=0,
            )
        )
    values = pd.DataFrame(rows, columns=MARKET_PANEL_COLUMNS).sort_values(
        ["Date", "Symbol"], ignore_index=True
    )
    for name in (IS_TRADABLE, IS_SUSPENDED, IS_PRICE_ADJUSTED, HAS_CORPORATE_ACTION):
        values[name] = values[name].astype("boolean")
    report = MarketDataReport(
        key=key,
        calendar=calendar,
        coverage=tuple(coverage),
        rows=len(values),
        output_fingerprint=fingerprint(values),
    )
    return BacktestMarketPanel(key, values, calendar, references, report)


def test_builder_selects_top_10_filters_stage_a_and_emits_top_3() -> None:
    config = _config()
    signals = _signal_panel()
    market = _market_panel(signals.key)

    result = SignalBuilder(config).build(signals, market)

    assert tuple(result.candidates.columns) == candidate_columns(
        signals.target_config, 5
    )
    assert tuple(result.orders.columns) == ORDER_INTENT_COLUMNS
    assert result.candidates["Rank"].tolist() == list(range(1, 11))
    selected = result.candidates.loc[result.candidates[SELECTED]]
    assert selected["Symbol"].tolist() == ["A", "G", "H"]
    assert selected[SELECTION_RANK].tolist() == [1, 2, 3]
    assert result.orders["Symbol"].tolist() == ["A", "G", "H"]
    assert result.orders[EARLIEST_EXECUTION_DATE].eq("2025-01-03").all()
    assert result.orders[CREATED_AFTER_CLOSE].all()
    assert result.orders["EntryPolicy"].eq("next_session_open").all()
    assert result.orders["EntryPriceColumn"].eq("Open").all()
    assert result.orders["OrderStatus"].eq("pending").all()
    assert result.report.candidate_rows == 10
    assert result.report.selected_rows == 3
    assert isinstance(result.report.daily[0], DailySignalSummary)
    assert result.candidates.loc[0, FORECAST_UNCERTAINTY] == pytest.approx(0.08)
    assert result.candidates.loc[0, FORECAST_SCORE] == pytest.approx(
        0.06 / (0.08 + 1e-8)
    )


def test_selected_signal_orders_integrate_with_sized_entry_execution() -> None:
    config = replace(
        _config(),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
    )
    signals = _signal_panel()
    market = _market_panel(signals.key)
    built = SignalBuilder(config).build(signals, market)
    quantities = {
        str(order_id): 10.0 for order_id in built.orders["OrderId"]
    }

    result = ExecutionModel(config).execute_signal_entries(
        built,
        market,
        quantities,
    )

    assert result.report.order_count == 3
    assert result.report.filled_orders == 3
    assert tuple(fill.order.symbol for fill in result.fills) == ("A", "G", "H")


def test_event_simulator_supports_overlapping_cohorts_and_is_future_causal() -> None:
    config = replace(
        _config(),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
    )
    signal_panel = _two_date_signal_panel()
    market = _market_panel(
        signal_panel.key,
        sessions=tuple(
            pd.date_range("2025-01-02", periods=9, freq="D").strftime("%Y-%m-%d")
        ),
    )
    built = SignalBuilder(config).build(signal_panel, market)

    baseline = EventDrivenPortfolioSimulator(config).simulate(built, market)

    assert tuple(value.snapshot_date for value in baseline.snapshots) == tuple(
        market.calendar.sessions
    )
    overlap = next(
        value
        for value in baseline.snapshots
        if value.snapshot_date == pd.Timestamp("2025-01-04")
    )
    assert len(overlap.positions) == 6
    assert len({value.cohort_id for value in overlap.positions}) == 2
    assert tuple(value.event_date for value in baseline.ledger_events) == tuple(
        sorted(value.event_date for value in baseline.ledger_events)
    )
    assert all(
        attempt.execution_date >= order.earliest_execution_date
        for order in baseline.orders
        for attempt in baseline.attempts
        if attempt.order_id == order.order_id
    )

    cutoff = pd.Timestamp("2025-01-06")
    mutated = EventDrivenPortfolioSimulator(config).simulate(
        built,
        _mutate_market_after(market, cutoff),
    )
    assert tuple(
        value.data_fingerprint
        for value in baseline.orders
        if value.created_date <= cutoff
    ) == tuple(
        value.data_fingerprint
        for value in mutated.orders
        if value.created_date <= cutoff
    )
    assert tuple(
        value.data_fingerprint
        for value in baseline.snapshots
        if value.snapshot_date <= cutoff
    ) == tuple(
        value.data_fingerprint
        for value in mutated.snapshots
        if value.snapshot_date <= cutoff
    )


def test_event_simulator_reports_session_state_and_elapsed_time() -> None:
    config = replace(
        _config(),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
    )
    panel = _two_date_signal_panel()
    market = _market_panel(
        panel.key,
        sessions=tuple(
            pd.date_range("2025-01-02", periods=9, freq="D").strftime("%Y-%m-%d")
        ),
    )
    events = []

    class Reporter:
        def report(self, event):
            events.append(event)

    signals = SignalBuilder(config).build(panel, market)
    EventDrivenPortfolioSimulator(config, progress=Reporter()).simulate(signals, market)

    assert events[0].status is ProgressStatus.STARTED
    assert events[-1].status is ProgressStatus.COMPLETED
    assert events[-1].completed == len(market.calendar.sessions)
    assert events[-1].operation == "session=2025-01-10"
    assert "open_positions=" in events[-1].message
    assert "pending_orders=" in events[-1].message
    assert "fills=" in events[-1].message
    assert events[-1].elapsed_seconds >= 0.0


def test_expired_exit_is_reissued_until_the_symbol_becomes_tradable() -> None:
    config = replace(
        _config(),
        execution=ExecutionConfig(maximum_exit_delay_sessions=1),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
    )
    panel = _signal_panel()
    sessions = tuple(
        pd.date_range("2025-01-02", periods=10, freq="D").strftime("%Y-%m-%d")
    )
    market = _market_panel(panel.key, sessions=sessions)
    values = market.values.copy(deep=True)
    selected = values["Symbol"].isin(("A", "G", "H"))
    blocked_dates = values["Date"].isin(
        (pd.Timestamp("2025-01-07"), pd.Timestamp("2025-01-08"))
    )
    blocked = selected & blocked_dates
    for column in ("Open", "High", "Low", "Close", "Final"):
        values.loc[blocked, column] = 90.0
    values.loc[blocked, LOWER_PRICE_LIMIT] = 90.0
    values.loc[blocked, UPPER_PRICE_LIMIT] = 90.0
    market = replace(
        market,
        values=values,
        report=replace(market.report, output_fingerprint=fingerprint(values)),
    )
    signals = SignalBuilder(config).build(panel, market)

    result = EventDrivenPortfolioSimulator(config).simulate(signals, market)

    exit_orders = tuple(
        order for order in result.orders if order.kind.value == "exit"
    )
    successors = tuple(
        order
        for order in exit_orders
        if order.execution_event is ExecutionEvent.DELAYED_EXIT
    )
    assert len(exit_orders) == 6
    assert len(successors) == 3
    assert {order.created_date for order in successors} == {
        pd.Timestamp("2025-01-08")
    }
    assert {order.earliest_execution_date for order in successors} == {
        pd.Timestamp("2025-01-09")
    }
    assert all(order.reference_price is None for order in successors)
    assert result.report.final_open_positions == 0
    assert result.report.unresolved_exit_position_ids == ()
    assert any(
        fill.order.order_id in {order.order_id for order in successors}
        and fill.execution_date == pd.Timestamp("2025-01-09")
        for fill in result.fills
    )


def test_reissued_exit_requests_only_the_partial_remainder() -> None:
    config = replace(
        _config(),
        execution=ExecutionConfig(maximum_exit_delay_sessions=1),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
    )
    panel = _signal_panel()
    sessions = tuple(
        pd.date_range("2025-01-02", periods=10, freq="D").strftime("%Y-%m-%d")
    )
    market = _market_panel(panel.key, sessions=sessions)
    values = market.values.copy(deep=True)
    selected = values["Symbol"].isin(("A", "G", "H"))
    partial_dates = values["Date"].isin(
        (pd.Timestamp("2025-01-07"), pd.Timestamp("2025-01-08"))
    )
    partial = selected & partial_dates
    values.loc[partial, "Volume"] = 1_000.0
    values.loc[partial, "Value"] = 100_000.0
    market = replace(
        market,
        values=values,
        report=replace(market.report, output_fingerprint=fingerprint(values)),
    )
    signals = SignalBuilder(config).build(panel, market)

    result = EventDrivenPortfolioSimulator(config).simulate(signals, market)

    original = tuple(
        order
        for order in result.orders
        if order.kind.value == "exit"
        and order.execution_event is not ExecutionEvent.DELAYED_EXIT
    )
    successors = tuple(
        order
        for order in result.orders
        if order.kind.value == "exit"
        and order.execution_event is ExecutionEvent.DELAYED_EXIT
    )
    assert len(original) == len(successors) == 3
    by_cohort = {order.cohort_id: order for order in original}
    assert all(
        successor.requested_quantity
        < by_cohort[successor.cohort_id].requested_quantity
        for successor in successors
    )
    assert result.report.final_open_positions == 0


def test_event_simulator_does_not_activate_entries_beyond_position_cap() -> None:
    config = replace(
        _config(),
        portfolio=PortfolioConfig(maximum_positions=3),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
    )
    panel = _two_date_signal_panel()
    values = panel.values.copy(deep=True)
    second_date = values["Date"].max()
    second = values["Date"].eq(second_date)
    values.loc[second & values["Symbol"].eq("I"), "RankingScore"] = 300.0
    values.loc[second & values["Symbol"].eq("J"), "RankingScore"] = 200.0
    values.loc[second, "Rank"] = (
        values.loc[second, "RankingScore"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    panel = replace(
        panel,
        values=values,
        report=replace(panel.report, output_fingerprint=fingerprint(values)),
    )
    market = _market_panel(
        panel.key,
        sessions=tuple(
            pd.date_range("2025-01-02", periods=9, freq="D").strftime("%Y-%m-%d")
        ),
    )
    built = SignalBuilder(config).build(panel, market)

    result = EventDrivenPortfolioSimulator(config).simulate(built, market)

    assert max(
        len({position.symbol for position in snapshot.positions})
        for snapshot in result.snapshots
    ) <= config.portfolio.maximum_positions
    assert not any(
        order.symbol in {"I", "J"}
        for order in result.orders
        if order.created_date == second_date
    )
def test_backtest_analytics_cover_portfolio_trade_execution_capacity_and_slices() -> None:
    config = replace(
        _config(),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
        metrics=BacktestMetricsConfig(minimum_sessions=2),
    )
    signal_panel = _two_date_signal_panel()
    market = _market_panel(
        signal_panel.key,
        sessions=tuple(
            pd.date_range("2025-01-02", periods=9, freq="D").strftime("%Y-%m-%d")
        ),
    )
    signals = SignalBuilder(config).build(signal_panel, market)
    simulation = EventDrivenPortfolioSimulator(config).simulate(signals, market)
    benchmark = BenchmarkEngine(config).build(market)
    context_values = market.values.loc[:, ("Date", "Symbol", SECTOR)].copy()
    context_values["MarketRegime"] = context_values["Date"].map(
        lambda value: "Bull" if value <= pd.Timestamp("2025-01-06") else "Bear"
    )
    context_values = context_values.loc[
        :, ("Date", "Symbol", "MarketRegime", SECTOR)
    ]
    context = DiagnosticContextFrame(
        values=context_values,
        regime_column="MarketRegime",
        sector_column=SECTOR,
        source_reference=_reference(
            ArtifactStage.FEATURES,
            "market_context",
            "analytics-context",
        ),
    )

    result = BacktestAnalyticsEngine(config).evaluate(
        simulation,
        benchmark,
        market,
        context,
    )

    assert result.metrics.portfolio.sessions == 9
    assert result.metrics.trades.closed_trades == 6
    assert result.metrics.execution.orders == len(simulation.orders)
    assert result.metrics.execution.quantity_fill_rate is not None
    assert result.metrics.capacity.maximum_volume_participation is not None
    assert len(result.metrics.daily) == 9
    assert len(result.metrics.trade_records) == 6
    assert set(result.diagnostics.regime["Regime"]) == {"Bear", "Bull"}
    assert result.diagnostics.sector[SECTOR].tolist() == ["Sector"]
    assert result.diagnostics.sector["ClosedTrades"].iloc[0] == 6

    payloads = BacktestArtifactPayloads.from_results(simulation, result)
    assert len(payloads.daily_portfolio) == 9
    assert len(payloads.orders) == len(simulation.orders)
    assert len(payloads.fills) == len(simulation.fills)
    assert len(payloads.trades) == 6
    assert len(payloads.payload_fingerprints) == 8


def test_backtest_coordinator_runs_complete_workflow_and_releases_memory() -> None:
    config = replace(
        _config(),
        liquidity=LiquidityConfig(
            lookback_sessions=2,
            minimum_history_sessions=1,
            maximum_volume_participation=0.10,
            maximum_value_participation=0.10,
        ),
        metrics=BacktestMetricsConfig(minimum_sessions=2),
    )
    signal_panel = _two_date_signal_panel()
    market = _market_panel(
        signal_panel.key,
        sessions=tuple(
            pd.date_range("2025-01-02", periods=9, freq="D").strftime("%Y-%m-%d")
        ),
    )
    context_reference = _reference(
        ArtifactStage.FEATURES,
        "market_context",
        "coordinator-context",
    )
    context_values = market.values.loc[:, ("Date", "Symbol")].copy()
    context_values["MarketRegime"] = "Bull"
    context = DiagnosticContextFrame(
        values=context_values,
        regime_column="MarketRegime",
        source_reference=context_reference,
    )
    inputs = BacktestInputBundle(
        key=signal_panel.key,
        evaluation_reference=signal_panel.evaluation_reference,
        processed_market_references=market.source_references,
        diagnostic_context_reference=context_reference,
        configuration_fingerprint=configuration_fingerprint(config),
    )
    events: list[str] = []
    releases: list[str] = []
    coordinator_config = config

    class SignalReader:
        config = coordinator_config

        def read(self, received):
            assert received == inputs
            events.append("signal_input")
            return signal_panel

    class MarketReader:
        config = coordinator_config
        calendar = market.calendar

        def read(self, received):
            assert received == inputs
            events.append("market_input")
            return market

    class Builder:
        config = coordinator_config
        engine = SignalBuilder(config)

        def build(self, signals, market_panel):
            events.append("signal_build")
            return self.engine.build(signals, market_panel)

    class Benchmark:
        config = coordinator_config
        engine = BenchmarkEngine(config)

        def build_from_inputs(self, market_panel, received):
            events.append("benchmark")
            return self.engine.build_from_inputs(market_panel, received)

    class ContextLoader:
        def load(self, reference, *, regime_column, sector_column=None):
            assert reference == context_reference
            assert regime_column == "MarketRegime"
            assert sector_column is None
            events.append("context")
            return context

    class Simulator:
        config = coordinator_config
        engine = EventDrivenPortfolioSimulator(config)

        def simulate(self, signals, market_panel, **kwargs):
            events.append("simulation")
            return self.engine.simulate(signals, market_panel, **kwargs)

    class Analytics:
        config = coordinator_config
        engine = BacktestAnalyticsEngine(config)

        def evaluate(self, simulation, benchmark, market_panel, diagnostic_context):
            events.append("analytics")
            return self.engine.evaluate(
                simulation,
                benchmark,
                market_panel,
                diagnostic_context,
            )

    class Writer:
        def publish(
            self,
            received,
            simulation,
            analytics,
            *,
            code_version,
            acceptance=None,
        ):
            assert received == inputs
            assert code_version == "coordinator-v1"
            assert analytics.metrics.simulation_fingerprint == simulation.data_fingerprint
            assert acceptance is not None
            assert acceptance.simulation_fingerprint == simulation.data_fingerprint
            events.append("persistence")
            return BacktestRunReference(
                received.key,
                _reference(
                    ArtifactStage.BACKTEST,
                    received.key.artifact_name,
                    "coordinator-backtest",
                ),
                _digest("coordinator-run"),
            )

    coordinator = BacktestCoordinator(
        market.calendar,
        config,
        signal_reader=SignalReader(),
        market_reader=MarketReader(),
        signal_builder=Builder(),
        benchmark_engine=Benchmark(),
        context_loader=ContextLoader(),
        simulator=Simulator(),
        analytics_engine=Analytics(),
        artifact_writer=Writer(),
        memory_releaser=lambda: releases.append("released"),
    )

    reference = coordinator.run(inputs, code_version="coordinator-v1")

    assert reference.key == inputs.key
    assert events == [
        "signal_input",
        "market_input",
        "signal_build",
        "benchmark",
        "context",
        "simulation",
        "analytics",
        "persistence",
    ]
    assert releases == ["released"]
    assert coordinator.last_summary is not None
    assert coordinator.last_summary.reference == reference
    assert coordinator.last_summary.sessions == 9
    assert coordinator.last_summary.selected_entry_orders == 6
    assert coordinator.last_summary.closed_trades == 6


def test_builder_records_each_individual_risk_filter_decision() -> None:
    result = SignalBuilder(_config()).build(
        _signal_panel(),
        _market_panel(_signal_panel().key),
    )
    by_rank = result.candidates.set_index("Rank")

    assert not by_rank.loc[2, PASS_RETURN_PROBABILITY]
    assert not by_rank.loc[3, PASS_DRAWDOWN_SAFETY]
    assert not by_rank.loc[4, PASS_PESSIMISTIC_RETURN]
    assert not by_rank.loc[5, PASS_QUANTILE_WIDTH]
    assert not by_rank.loc[6, PASS_TIME_TO_PEAK]


def test_builder_never_reads_next_session_prices_when_creating_orders() -> None:
    config = _config()
    signals = _signal_panel()
    baseline = SignalBuilder(config).build(signals, _market_panel(signals.key))
    mutated = SignalBuilder(config).build(
        signals,
        _market_panel(signals.key, future_price_multiplier=50.0),
    )

    pd.testing.assert_frame_equal(baseline.candidates, mutated.candidates)
    pd.testing.assert_frame_equal(baseline.orders, mutated.orders)


def test_builder_allows_risk_filters_to_emit_no_orders() -> None:
    config = _config(
        minimum_return_probability=1.0,
        minimum_drawdown_safety_probability=1.0,
    )
    signals = _signal_panel(all_probabilities=0.5)

    result = SignalBuilder(config).build(signals, _market_panel(signals.key))

    assert not result.candidates[SELECTED].any()
    assert result.orders.empty
    assert tuple(result.orders.columns) == ORDER_INTENT_COLUMNS
    assert result.report.order_rows == 0


def test_builder_rejects_unobserved_signal_close_market_rows() -> None:
    signals = _signal_panel()
    market = _market_panel(signals.key, missing_signal_symbol="A")

    with pytest.raises(DataValidationError, match="observed, listed"):
        SignalBuilder(_config()).build(signals, market)


def test_builder_rejects_stage_b_rank_score_conflicts() -> None:
    signals = _signal_panel(conflicting_rank=True)

    with pytest.raises(DataValidationError, match="Rank conflicts"):
        SignalBuilder(_config()).build(signals, _market_panel(signals.key))


def test_builder_rejects_signal_dates_without_a_next_open_session() -> None:
    signals = _signal_panel()
    market = _market_panel(signals.key, sessions=("2025-01-02",))

    with pytest.raises(DataValidationError, match="no configured next-open"):
        SignalBuilder(_config()).build(signals, market)


def test_builder_rejects_target_execution_semantic_mismatch() -> None:
    signals = _signal_panel(target_config=TargetConfig(horizons=(5,), entry_lag=2))

    with pytest.raises(ArtifactContractError, match="entry semantics"):
        SignalBuilder(_config()).build(signals, _market_panel(signals.key))


def test_result_contract_recomputes_derived_signal_semantics() -> None:
    result = SignalBuilder(_config()).build(
        _signal_panel(),
        _market_panel(_signal_panel().key),
    )
    tampered = result.candidates.copy(deep=True)
    tampered.loc[0, "ExpectedReturn"] += 1.0
    report = replace(
        result.report,
        candidates_fingerprint=fingerprint(tampered),
    )

    with pytest.raises(DataValidationError, match="Derived candidate field"):
        SignalBuildResult(
            key=result.key,
            candidates=tampered,
            orders=result.orders,
            target_config=result.target_config,
            config=result.config,
            report=report,
        )
