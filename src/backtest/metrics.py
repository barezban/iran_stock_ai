"""Reconciled portfolio, trade, execution, and capacity analytics."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN, VALUE
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint

from .benchmark import BENCHMARK_RETURN, BenchmarkResult
from .configuration import BacktestConfig
from .contracts import BacktestKey
from .execution_model import ExecutionAttemptStatus, ExecutionOrderKind
from .market_data import IS_OBSERVED, SECTOR, BacktestMarketPanel
from .portfolio_simulator import PortfolioSimulationResult
from .position_tracker import LedgerEventKind


PORTFOLIO_RETURN = "PortfolioReturn"
ACTIVE_RETURN = "ActiveReturn"
DRAWDOWN = "Drawdown"
CASH_WEIGHT = "CashWeight"
GROSS_EXPOSURE = "GrossExposure"
NET_EXPOSURE = "NetExposure"
POSITION_COUNT = "PositionCount"
DAILY_TURNOVER = "DailyTurnover"
DAILY_TRANSACTION_COST = "DailyTransactionCost"
DAILY_PORTFOLIO_COLUMNS = (
    DATE_COLUMN,
    "Equity",
    PORTFOLIO_RETURN,
    BENCHMARK_RETURN,
    ACTIVE_RETURN,
    DRAWDOWN,
    CASH_WEIGHT,
    GROSS_EXPOSURE,
    NET_EXPOSURE,
    POSITION_COUNT,
    DAILY_TURNOVER,
    DAILY_TRANSACTION_COST,
)

TRADE_COLUMNS = (
    "PositionId",
    SYMBOL_COLUMN,
    SECTOR,
    "CohortId",
    "EntryDate",
    "ExitDate",
    "HoldingSessions",
    "EntryQuantity",
    "ExitQuantity",
    "CostBasis",
    "NetProceeds",
    "RealizedPnL",
    "TradeReturn",
    "ExplicitCosts",
    "SlippageCosts",
    "TotalCosts",
)

EXECUTION_REASON_COLUMNS = (
    "ConstraintReason",
    "AttemptCount",
    "AttemptFraction",
)


@dataclass(frozen=True, slots=True)
class PortfolioPerformanceMetrics:
    """Portfolio-level absolute and benchmark-relative performance."""

    sessions: int
    annualization_factor: float
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float | None
    sortino_ratio: float | None
    maximum_drawdown: float
    maximum_drawdown_duration: int
    calmar_ratio: float | None
    benchmark_total_return: float
    excess_total_return: float
    tracking_error: float
    information_ratio: float | None
    turnover: float
    average_cash_utilization: float
    maximum_symbol_weight: float
    maximum_sector_weight: float
    explicit_cost_drag: float
    slippage_drag: float
    total_cost_drag: float
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sessions, int)
            or isinstance(self.sessions, bool)
            or self.sessions < 2
        ):
            raise ValueError("sessions must be an integer of at least two.")
        values = {
            name: _finite(getattr(self, name), name)
            for name in (
                "annualization_factor",
                "total_return",
                "cagr",
                "annualized_volatility",
                "maximum_drawdown",
                "benchmark_total_return",
                "excess_total_return",
                "tracking_error",
                "turnover",
                "average_cash_utilization",
                "maximum_symbol_weight",
                "maximum_sector_weight",
                "explicit_cost_drag",
                "slippage_drag",
                "total_cost_drag",
            )
        }
        optional = {
            name: _optional_finite(getattr(self, name), name)
            for name in (
                "sharpe_ratio",
                "sortino_ratio",
                "calmar_ratio",
                "information_ratio",
            )
        }
        if values["annualization_factor"] <= 0.0:
            raise ValueError("annualization_factor must be positive.")
        for name in (
            "annualized_volatility",
            "maximum_drawdown",
            "tracking_error",
            "turnover",
            "average_cash_utilization",
            "maximum_symbol_weight",
            "maximum_sector_weight",
            "explicit_cost_drag",
            "slippage_drag",
            "total_cost_drag",
        ):
            if values[name] < 0.0:
                raise ValueError(f"{name} cannot be negative.")
        if any(
            values[name] > 1.0 + 1e-10
            for name in (
                "maximum_drawdown",
                "average_cash_utilization",
                "maximum_symbol_weight",
                "maximum_sector_weight",
            )
        ):
            raise ValueError("Bounded portfolio metrics cannot exceed one.")
        if (
            not isinstance(self.maximum_drawdown_duration, int)
            or isinstance(self.maximum_drawdown_duration, bool)
            or self.maximum_drawdown_duration < 0
        ):
            raise ValueError("maximum_drawdown_duration must be non-negative integer.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "sessions": self.sessions,
                    "values": values,
                    "optional": optional,
                    "drawdown_duration": self.maximum_drawdown_duration,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class TradePerformanceMetrics:
    """Round-trip statistics reconstructed from ledger fill lineage."""

    closed_trades: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int
    hit_rate: float | None
    profit_factor: float | None
    average_trade_return: float | None
    average_win: float | None
    average_loss: float | None
    average_holding_sessions: float | None
    realized_pnl: float
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        counts = {
            name: getattr(self, name)
            for name in (
                "closed_trades",
                "winning_trades",
                "losing_trades",
                "breakeven_trades",
            )
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        ) or sum(
            counts[name]
            for name in ("winning_trades", "losing_trades", "breakeven_trades")
        ) != counts["closed_trades"]:
            raise ValueError("Trade counts do not reconcile.")
        optional = {
            name: _optional_finite(getattr(self, name), name)
            for name in (
                "hit_rate",
                "profit_factor",
                "average_trade_return",
                "average_win",
                "average_loss",
                "average_holding_sessions",
            )
        }
        if optional["hit_rate"] is not None and not 0.0 <= optional["hit_rate"] <= 1.0:
            raise ValueError("hit_rate must be within [0, 1].")
        realized = _finite(self.realized_pnl, "realized_pnl")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint({"counts": counts, "optional": optional, "pnl": realized}),
        )


@dataclass(frozen=True, slots=True)
class ExecutionPerformanceMetrics:
    """Order completion, attempt outcomes, and delay statistics."""

    orders: int
    fills: int
    attempts: int
    fully_filled_orders: int
    partially_filled_orders: int
    unfilled_orders: int
    blocked_attempts: int
    partial_attempts: int
    requested_quantity: float
    filled_quantity: float
    quantity_fill_rate: float | None
    order_fill_rate: float | None
    cancellation_rate: float | None
    average_exit_delay_sessions: float | None
    maximum_exit_delay_sessions: int
    suspension_block_count: int
    limit_queue_block_count: int
    reason_counts: tuple[tuple[str, int], ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        count_names = (
            "orders",
            "fills",
            "attempts",
            "fully_filled_orders",
            "partially_filled_orders",
            "unfilled_orders",
            "blocked_attempts",
            "partial_attempts",
            "maximum_exit_delay_sessions",
            "suspension_block_count",
            "limit_queue_block_count",
        )
        counts = {name: getattr(self, name) for name in count_names}
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        ):
            raise ValueError("Execution counts must be non-negative integers.")
        if (
            self.fully_filled_orders
            + self.partially_filled_orders
            + self.unfilled_orders
            != self.orders
        ):
            raise ValueError("Order completion counts do not reconcile.")
        requested = _finite(self.requested_quantity, "requested_quantity")
        filled = _finite(self.filled_quantity, "filled_quantity")
        if requested < 0.0 or filled < 0.0 or filled > requested + 1e-8:
            raise ValueError("Execution quantities do not reconcile.")
        optional = {
            name: _optional_finite(getattr(self, name), name)
            for name in (
                "quantity_fill_rate",
                "order_fill_rate",
                "cancellation_rate",
                "average_exit_delay_sessions",
            )
        }
        for name in ("quantity_fill_rate", "order_fill_rate", "cancellation_rate"):
            if optional[name] is not None and not 0.0 <= optional[name] <= 1.0:
                raise ValueError(f"{name} must be within [0, 1].")
        reasons = tuple(self.reason_counts)
        if tuple(sorted(reasons)) != reasons or any(
            not isinstance(name, str)
            or not name
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count <= 0
            for name, count in reasons
        ):
            raise ValueError("reason_counts must be uniquely sorted and positive.")
        if sum(count for _, count in reasons) != self.attempts:
            raise ValueError("reason_counts do not cover every attempt.")
        object.__setattr__(self, "reason_counts", reasons)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "counts": counts,
                    "quantities": (requested, filled),
                    "optional": optional,
                    "reasons": reasons,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class CapacityMetrics:
    """Observed participation and market-value capacity diagnostics."""

    average_volume_participation: float | None
    p95_volume_participation: float | None
    maximum_volume_participation: float | None
    average_value_participation: float | None
    p95_value_participation: float | None
    maximum_value_participation: float | None
    peak_daily_traded_notional: float
    median_daily_market_capacity: float
    maximum_daily_capacity_utilization: float
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        optional = {
            name: _optional_finite(getattr(self, name), name)
            for name in (
                "average_volume_participation",
                "p95_volume_participation",
                "maximum_volume_participation",
                "average_value_participation",
                "p95_value_participation",
                "maximum_value_participation",
            )
        }
        if any(value is not None and not 0.0 <= value <= 1.0 for value in optional.values()):
            raise ValueError("Participation metrics must be within [0, 1].")
        values = {
            name: _finite(getattr(self, name), name)
            for name in (
                "peak_daily_traded_notional",
                "median_daily_market_capacity",
                "maximum_daily_capacity_utilization",
            )
        }
        if any(value < 0.0 for value in values.values()):
            raise ValueError("Capacity metrics cannot be negative.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint({"participation": optional, "capacity": values}),
        )


@dataclass(frozen=True, slots=True)
class BacktestMetricsResult:
    """All scalar metrics plus canonical daily and closed-trade tables."""

    key: BacktestKey
    portfolio: PortfolioPerformanceMetrics
    trades: TradePerformanceMetrics
    execution: ExecutionPerformanceMetrics
    capacity: CapacityMetrics
    daily: pd.DataFrame
    trade_records: pd.DataFrame
    execution_reasons: pd.DataFrame
    simulation_fingerprint: str
    benchmark_fingerprint: str
    market_fingerprint: str
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        for name, expected in (
            ("portfolio", PortfolioPerformanceMetrics),
            ("trades", TradePerformanceMetrics),
            ("execution", ExecutionPerformanceMetrics),
            ("capacity", CapacityMetrics),
        ):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} has an invalid metrics contract.")
        daily = _validated_table(self.daily, DAILY_PORTFOLIO_COLUMNS, allow_empty=False)
        trades = _validated_table(self.trade_records, TRADE_COLUMNS, allow_empty=True)
        reasons = _validated_table(
            self.execution_reasons,
            EXECUTION_REASON_COLUMNS,
            allow_empty=True,
        )
        if len(daily) != self.portfolio.sessions or len(trades) != self.trades.closed_trades:
            raise DataValidationError("Metric tables differ from scalar counts.")
        digests = {
            name: _digest(getattr(self, name), name)
            for name in (
                "simulation_fingerprint",
                "benchmark_fingerprint",
                "market_fingerprint",
                "configuration_fingerprint",
            )
        }
        object.__setattr__(self, "daily", daily)
        object.__setattr__(self, "trade_records", trades)
        object.__setattr__(self, "execution_reasons", reasons)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "metrics": tuple(
                        getattr(self, name).data_fingerprint
                        for name in ("portfolio", "trades", "execution", "capacity")
                    ),
                    "tables": tuple(
                        fingerprint(value) for value in (daily, trades, reasons)
                    ),
                    **digests,
                }
            ),
        )


class BacktestMetricsEngine:
    """Compute benchmark-relative metrics from immutable simulation outputs."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")

    def evaluate(
        self,
        simulation: PortfolioSimulationResult,
        benchmark: BenchmarkResult,
        market: BacktestMarketPanel,
    ) -> BacktestMetricsResult:
        """Calculate all scalar and tabular metrics with strict lineage checks."""
        self._validate_inputs(simulation, benchmark, market)
        annualization = self._annualization(market)
        trades = self._trade_records(simulation, market)
        daily = self._daily(simulation, benchmark, market)
        portfolio = self._portfolio_metrics(daily, simulation, market, annualization)
        trade_metrics = self._trade_metrics(trades)
        execution, reasons = self._execution_metrics(simulation, market)
        capacity = self._capacity_metrics(simulation, market)
        return BacktestMetricsResult(
            key=simulation.key,
            portfolio=portfolio,
            trades=trade_metrics,
            execution=execution,
            capacity=capacity,
            daily=daily,
            trade_records=trades,
            execution_reasons=reasons,
            simulation_fingerprint=simulation.data_fingerprint,
            benchmark_fingerprint=benchmark.data_fingerprint,
            market_fingerprint=market.data_fingerprint,
            configuration_fingerprint=configuration_fingerprint(self.config.metrics),
        )

    def _validate_inputs(
        self,
        simulation: PortfolioSimulationResult,
        benchmark: BenchmarkResult,
        market: BacktestMarketPanel,
    ) -> None:
        if not isinstance(simulation, PortfolioSimulationResult):
            raise TypeError("simulation must be PortfolioSimulationResult.")
        if not isinstance(benchmark, BenchmarkResult):
            raise TypeError("benchmark must be BenchmarkResult.")
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        if simulation.key != benchmark.key or simulation.key != market.key:
            raise ArtifactContractError("Simulation, benchmark and market keys differ.")
        dates = tuple(value.snapshot_date for value in simulation.snapshots)
        if dates != tuple(market.calendar.sessions) or not benchmark.values[
            DATE_COLUMN
        ].equals(pd.Series(market.calendar.index, name=DATE_COLUMN)):
            raise DataValidationError("Analytics inputs do not share the market calendar.")
        if len(dates) < self.config.metrics.minimum_sessions:
            raise DataValidationError(
                "Backtest has fewer sessions than metrics.minimum_sessions."
            )

    def _daily(
        self,
        simulation: PortfolioSimulationResult,
        benchmark: BenchmarkResult,
        market: BacktestMarketPanel,
    ) -> pd.DataFrame:
        equity = pd.Series(
            [value.equity for value in simulation.snapshots],
            dtype="float64",
        )
        returns = equity.pct_change(fill_method=None).fillna(0.0)
        benchmark_returns = benchmark.values[BENCHMARK_RETURN].reset_index(drop=True)
        running_peak = equity.cummax()
        drawdown = 1.0 - equity / running_peak
        notional_by_date: defaultdict[pd.Timestamp, float] = defaultdict(float)
        cost_by_date: defaultdict[pd.Timestamp, float] = defaultdict(float)
        for fill in simulation.fills:
            date = fill.execution_date
            notional_by_date[date] += fill.costs.reference_notional
            cost_by_date[date] += fill.costs.total_cost
        rows: list[dict[str, object]] = []
        for index, snapshot in enumerate(simulation.snapshots):
            date = snapshot.snapshot_date
            gross = snapshot.market_value / snapshot.equity
            rows.append(
                {
                    DATE_COLUMN: date,
                    "Equity": snapshot.equity,
                    PORTFOLIO_RETURN: float(returns.iloc[index]),
                    BENCHMARK_RETURN: float(benchmark_returns.iloc[index]),
                    ACTIVE_RETURN: float(
                        returns.iloc[index] - benchmark_returns.iloc[index]
                    ),
                    DRAWDOWN: float(drawdown.iloc[index]),
                    CASH_WEIGHT: snapshot.cash / snapshot.equity,
                    GROSS_EXPOSURE: gross,
                    NET_EXPOSURE: gross,
                    POSITION_COUNT: len(snapshot.positions),
                    DAILY_TURNOVER: notional_by_date[date] / snapshot.equity,
                    DAILY_TRANSACTION_COST: cost_by_date[date],
                }
            )
        return pd.DataFrame(rows, columns=DAILY_PORTFOLIO_COLUMNS).astype(
            {POSITION_COUNT: "int64"}
        )

    def _trade_records(
        self,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
    ) -> pd.DataFrame:
        fills = {value.fill_id: value for value in simulation.fills}
        entries: dict[str, object] = {}
        exits: defaultdict[str, list[object]] = defaultdict(list)
        for event in simulation.ledger_events:
            if event.position_id is None or event.fill_id is None:
                continue
            if event.kind is LedgerEventKind.ENTRY_FILL:
                entries[event.position_id] = event
            elif event.kind is LedgerEventKind.EXIT_FILL:
                exits[event.position_id].append(event)
        final_open = {
            value.position_id
            for value in simulation.snapshots[-1].positions
        }
        ordinal = {
            date: index for index, date in enumerate(market.calendar.sessions)
        }
        market_lookup = market.values.set_index([DATE_COLUMN, SYMBOL_COLUMN])
        rows: list[dict[str, object]] = []
        for position_id, entry_raw in sorted(entries.items()):
            if position_id in final_open or position_id not in exits:
                continue
            entry = entry_raw
            entry_fill = fills[entry.fill_id]
            exit_events = exits[position_id]
            exit_fills = [fills[value.fill_id] for value in exit_events]
            exit_date = max(value.execution_date for value in exit_fills)
            cost_basis = float(entry.cost_basis_delta)
            proceeds = sum(float(value.cash_delta) for value in exit_events)
            pnl = sum(float(value.realized_pnl_delta) for value in exit_events)
            all_fills = (entry_fill, *exit_fills)
            sector = str(
                market_lookup.loc[(entry_fill.execution_date, entry_fill.order.symbol), SECTOR]
            )
            rows.append(
                {
                    "PositionId": position_id,
                    SYMBOL_COLUMN: entry_fill.order.symbol,
                    SECTOR: sector,
                    "CohortId": entry_fill.order.cohort_id,
                    "EntryDate": entry_fill.execution_date,
                    "ExitDate": exit_date,
                    "HoldingSessions": ordinal[exit_date]
                    - ordinal[entry_fill.execution_date]
                    + 1,
                    "EntryQuantity": entry_fill.quantity,
                    "ExitQuantity": sum(value.quantity for value in exit_fills),
                    "CostBasis": cost_basis,
                    "NetProceeds": proceeds,
                    "RealizedPnL": pnl,
                    "TradeReturn": pnl / cost_basis,
                    "ExplicitCosts": sum(
                        value.costs.explicit_cost for value in all_fills
                    ),
                    "SlippageCosts": sum(
                        value.costs.slippage_cost for value in all_fills
                    ),
                    "TotalCosts": sum(value.costs.total_cost for value in all_fills),
                }
            )
        return pd.DataFrame(rows, columns=TRADE_COLUMNS).astype(
            {
                "HoldingSessions": "int64",
                "EntryQuantity": "float64",
                "ExitQuantity": "float64",
                "CostBasis": "float64",
                "NetProceeds": "float64",
                "RealizedPnL": "float64",
                "TradeReturn": "float64",
                "ExplicitCosts": "float64",
                "SlippageCosts": "float64",
                "TotalCosts": "float64",
            }
        )

    def _portfolio_metrics(
        self,
        daily: pd.DataFrame,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
        annualization: float,
    ) -> PortfolioPerformanceMetrics:
        returns = daily[PORTFOLIO_RETURN].to_numpy(dtype=np.float64)
        benchmark_returns = daily[BENCHMARK_RETURN].to_numpy(dtype=np.float64)
        active = returns - benchmark_returns
        periods = len(daily) - 1
        total_return = float(daily["Equity"].iloc[-1] / daily["Equity"].iloc[0] - 1.0)
        cagr = float((1.0 + total_return) ** (annualization / periods) - 1.0)
        volatility = _annualized_std(returns[1:], annualization)
        risk_free = (1.0 + self.config.metrics.annual_risk_free_rate) ** (
            1.0 / annualization
        ) - 1.0
        excess = returns[1:] - risk_free
        sharpe = _annualized_ratio(excess, annualization)
        downside = excess[excess < 0.0]
        sortino = _annualized_ratio(excess, annualization, denominator=downside)
        maximum_drawdown = float(daily[DRAWDOWN].max())
        calmar = None if maximum_drawdown <= 0.0 else cagr / maximum_drawdown
        benchmark_total = float(np.prod(1.0 + benchmark_returns) - 1.0)
        tracking = _annualized_std(active[1:], annualization)
        information = _annualized_ratio(active[1:], annualization)
        average_equity = float(daily["Equity"].mean())
        total_notional = sum(value.costs.reference_notional for value in simulation.fills)
        explicit = sum(value.costs.explicit_cost for value in simulation.fills)
        slippage = sum(value.costs.slippage_cost for value in simulation.fills)
        max_symbol, max_sector = self._concentration(simulation, market)
        return PortfolioPerformanceMetrics(
            sessions=len(daily),
            annualization_factor=annualization,
            total_return=total_return,
            cagr=cagr,
            annualized_volatility=volatility,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            maximum_drawdown=maximum_drawdown,
            maximum_drawdown_duration=_maximum_drawdown_duration(
                daily[DRAWDOWN].to_numpy(dtype=np.float64)
            ),
            calmar_ratio=calmar,
            benchmark_total_return=benchmark_total,
            excess_total_return=total_return - benchmark_total,
            tracking_error=tracking,
            information_ratio=information,
            turnover=total_notional / average_equity,
            average_cash_utilization=float(daily[GROSS_EXPOSURE].mean()),
            maximum_symbol_weight=max_symbol,
            maximum_sector_weight=max_sector,
            explicit_cost_drag=explicit / simulation.snapshots[0].initial_capital,
            slippage_drag=slippage / simulation.snapshots[0].initial_capital,
            total_cost_drag=(explicit + slippage)
            / simulation.snapshots[0].initial_capital,
        )

    @staticmethod
    def _trade_metrics(trades: pd.DataFrame) -> TradePerformanceMetrics:
        if trades.empty:
            return TradePerformanceMetrics(0, 0, 0, 0, None, None, None, None, None, None, 0.0)
        pnl = trades["RealizedPnL"]
        winners = pnl.gt(0.0)
        losers = pnl.lt(0.0)
        wins = float(pnl.loc[winners].sum())
        losses = float(-pnl.loc[losers].sum())
        return TradePerformanceMetrics(
            closed_trades=len(trades),
            winning_trades=int(winners.sum()),
            losing_trades=int(losers.sum()),
            breakeven_trades=int(pnl.eq(0.0).sum()),
            hit_rate=float(winners.mean()),
            profit_factor=None if losses == 0.0 else wins / losses,
            average_trade_return=float(trades["TradeReturn"].mean()),
            average_win=(
                None if not winners.any() else float(trades.loc[winners, "TradeReturn"].mean())
            ),
            average_loss=(
                None if not losers.any() else float(trades.loc[losers, "TradeReturn"].mean())
            ),
            average_holding_sessions=float(trades["HoldingSessions"].mean()),
            realized_pnl=float(pnl.sum()),
        )

    def _execution_metrics(
        self,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
    ) -> tuple[ExecutionPerformanceMetrics, pd.DataFrame]:
        filled_by_order: Counter[str] = Counter()
        for fill in simulation.fills:
            filled_by_order[fill.order.order_id] += fill.quantity
        full = partial = unfilled = 0
        for order in simulation.orders:
            quantity = filled_by_order[order.order_id]
            if math.isclose(quantity, order.requested_quantity, rel_tol=1e-9, abs_tol=1e-8):
                full += 1
            elif quantity > 0.0:
                partial += 1
            else:
                unfilled += 1
        reason_counts = Counter(value.constraint_reason.value for value in simulation.attempts)
        reasons = pd.DataFrame(
            [
                {
                    "ConstraintReason": name,
                    "AttemptCount": count,
                    "AttemptFraction": count / len(simulation.attempts),
                }
                for name, count in sorted(reason_counts.items())
            ],
            columns=EXECUTION_REASON_COLUMNS,
        ).astype({"AttemptCount": "int64", "AttemptFraction": "float64"})
        ordinals = {
            date: index for index, date in enumerate(market.calendar.sessions)
        }
        exit_delays = [
            ordinals[fill.execution_date] - ordinals[fill.order.earliest_execution_date]
            for fill in simulation.fills
            if fill.order.kind is ExecutionOrderKind.EXIT
        ]
        requested = sum(value.requested_quantity for value in simulation.orders)
        filled = sum(value.quantity for value in simulation.fills)
        blocked = sum(
            value.status is ExecutionAttemptStatus.BLOCKED
            for value in simulation.attempts
        )
        partial_attempts = sum(
            value.status is ExecutionAttemptStatus.PARTIAL
            for value in simulation.attempts
        )
        limit_reasons = {
            "locked_upper_limit_queue",
            "locked_lower_limit_queue",
            "price_outside_limits",
            "slippage_exceeds_price_limit",
        }
        metrics = ExecutionPerformanceMetrics(
            orders=len(simulation.orders),
            fills=len(simulation.fills),
            attempts=len(simulation.attempts),
            fully_filled_orders=full,
            partially_filled_orders=partial,
            unfilled_orders=unfilled,
            blocked_attempts=blocked,
            partial_attempts=partial_attempts,
            requested_quantity=requested,
            filled_quantity=filled,
            quantity_fill_rate=None if requested == 0.0 else filled / requested,
            order_fill_rate=None if not simulation.orders else full / len(simulation.orders),
            cancellation_rate=(
                None
                if not simulation.orders
                else (partial + unfilled) / len(simulation.orders)
            ),
            average_exit_delay_sessions=(
                None if not exit_delays else float(np.mean(exit_delays))
            ),
            maximum_exit_delay_sessions=max(exit_delays, default=0),
            suspension_block_count=reason_counts["suspended"],
            limit_queue_block_count=sum(reason_counts[value] for value in limit_reasons),
            reason_counts=tuple(sorted(reason_counts.items())),
        )
        return metrics, reasons

    def _capacity_metrics(
        self,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
    ) -> CapacityMetrics:
        volume = np.asarray(
            [value.volume_participation for value in simulation.fills],
            dtype=np.float64,
        )
        value = np.asarray(
            [value.value_participation for value in simulation.fills],
            dtype=np.float64,
        )
        daily_notional: defaultdict[pd.Timestamp, float] = defaultdict(float)
        for fill in simulation.fills:
            daily_notional[fill.execution_date] += fill.costs.reference_notional
        market_capacity = (
            market.values.loc[market.values[IS_OBSERVED]]
            .groupby(DATE_COLUMN, sort=False)[VALUE]
            .sum()
            * self.config.liquidity.maximum_value_participation
        )
        utilization = [
            daily_notional.get(pd.Timestamp(date), 0.0) / capacity
            for date, capacity in market_capacity.items()
            if capacity > 0.0
        ]
        return CapacityMetrics(
            average_volume_participation=_array_stat(volume, np.mean),
            p95_volume_participation=_array_stat(
                volume,
                lambda values: np.quantile(values, 0.95),
            ),
            maximum_volume_participation=_array_stat(volume, np.max),
            average_value_participation=_array_stat(value, np.mean),
            p95_value_participation=_array_stat(
                value,
                lambda values: np.quantile(values, 0.95),
            ),
            maximum_value_participation=_array_stat(value, np.max),
            peak_daily_traded_notional=max(daily_notional.values(), default=0.0),
            median_daily_market_capacity=float(market_capacity.median()),
            maximum_daily_capacity_utilization=max(utilization, default=0.0),
        )

    def _concentration(
        self,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
    ) -> tuple[float, float]:
        lookup = market.values.set_index([DATE_COLUMN, SYMBOL_COLUMN])
        maximum_symbol = 0.0
        maximum_sector = 0.0
        for snapshot in simulation.snapshots:
            if not snapshot.positions:
                continue
            symbols: Counter[str] = Counter()
            sectors: Counter[str] = Counter()
            for position in snapshot.positions:
                symbols[position.symbol] += position.market_value
                sector = str(
                    lookup.loc[(snapshot.snapshot_date, position.symbol), SECTOR]
                )
                sectors[sector] += position.market_value
            maximum_symbol = max(
                maximum_symbol,
                max(symbols.values()) / snapshot.equity,
            )
            maximum_sector = max(
                maximum_sector,
                max(sectors.values()) / snapshot.equity,
            )
        return maximum_symbol, maximum_sector

    @staticmethod
    def _annualization(market: BacktestMarketPanel) -> float:
        counts = pd.Series(market.calendar.index.year).value_counts()
        return float(counts.mean())


def _annualized_std(values: np.ndarray, annualization: float) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1) * math.sqrt(annualization))


def _annualized_ratio(
    values: np.ndarray,
    annualization: float,
    *,
    denominator: np.ndarray | None = None,
) -> float | None:
    denominator = values if denominator is None else denominator
    if len(values) == 0 or len(denominator) < 2:
        return None
    scale = float(np.std(denominator, ddof=1))
    if scale <= np.finfo(np.float64).eps:
        return None
    return float(np.mean(values) / scale * math.sqrt(annualization))


def _maximum_drawdown_duration(values: np.ndarray) -> int:
    longest = current = 0
    for value in values:
        if value > 0.0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _array_stat(
    values: np.ndarray,
    operation: object,
) -> float | None:
    if values.size == 0:
        return None
    return float(operation(values))  # type: ignore[operator]


def _validated_table(
    value: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    allow_empty: bool,
) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame) or (value.empty and not allow_empty):
        raise ValueError("Analytics table is missing required rows.")
    frame = value.copy(deep=True)
    frame.attrs = {}
    if (
        tuple(frame.columns) != columns
        or not frame.columns.is_unique
        or not frame.index.equals(pd.RangeIndex(len(frame)))
    ):
        raise DataValidationError("Analytics table differs from its canonical schema.")
    return frame


def _finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    return normalized


def _optional_finite(value: float | None, name: str) -> float | None:
    return None if value is None else _finite(value, name)


def _digest(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


__all__ = [
    "ACTIVE_RETURN",
    "CASH_WEIGHT",
    "DAILY_PORTFOLIO_COLUMNS",
    "DAILY_TRANSACTION_COST",
    "DAILY_TURNOVER",
    "DRAWDOWN",
    "EXECUTION_REASON_COLUMNS",
    "GROSS_EXPOSURE",
    "NET_EXPOSURE",
    "PORTFOLIO_RETURN",
    "POSITION_COUNT",
    "TRADE_COLUMNS",
    "BacktestMetricsEngine",
    "BacktestMetricsResult",
    "CapacityMetrics",
    "ExecutionPerformanceMetrics",
    "PortfolioPerformanceMetrics",
    "TradePerformanceMetrics",
]
