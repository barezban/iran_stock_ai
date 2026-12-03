"""Chronological, causal, event-driven portfolio simulation."""

from __future__ import annotations

import math
from time import monotonic
from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Literal

import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.utils.progress import (
    NullProgressReporter,
    ProgressEvent,
    ProgressReporter,
    ProgressStatus,
)

from .configuration import BacktestConfig
from .contracts import BacktestKey
from .execution_model import (
    ExecutionAttempt,
    ExecutionEvent,
    ExecutionFill,
    ExecutionModel,
    ExecutionOrder,
    ExecutionOrderKind,
    SessionExecutionRequest,
)
from .exit_policy import (
    ExitDecision,
    ExitPolicyEngine,
    ExitPosition,
    ExitPositionState,
    RankReplacementPanel,
)
from .market_data import (
    HAS_CORPORATE_ACTION,
    IS_LISTED,
    IS_OBSERVED,
    SECTOR,
    BacktestMarketPanel,
    BacktestMarketLookup,
)
from .position_tracker import (
    CorporateActionEvent,
    CorporateActionKind,
    LedgerEvent,
    PortfolioLedger,
    PortfolioLedgerSnapshot,
)
from .signal_builder import (
    COHORT_ID,
    EARLIEST_EXECUTION_DATE,
    ENTRY_PRICE_COLUMN,
    ORDER_ID,
    SELECTION_RANK,
    SIGNAL_DATE,
    SignalBuildResult,
)
from .transaction_costs import TransactionCostRequest, TransactionSide


@dataclass(slots=True)
class _PendingEntry:
    order: ExecutionOrder
    remaining_quantity: float
    reserved_budget: float
    input_priority: int


@dataclass(slots=True)
class _PendingExit:
    position_id: str
    decision: ExitDecision
    order: ExecutionOrder
    remaining_quantity: float
    input_priority: int


@dataclass(frozen=True, slots=True)
class PortfolioSimulationReport:
    """Compact reconciliation and lineage for one event-driven run."""

    key: BacktestKey
    session_count: int
    entry_order_count: int
    exit_order_count: int
    fill_count: int
    attempt_count: int
    snapshot_count: int
    final_open_positions: int
    unresolved_entry_order_ids: tuple[str, ...]
    unresolved_exit_position_ids: tuple[str, ...]
    signal_fingerprint: str
    market_fingerprint: str
    ranking_fingerprint: str | None
    corporate_actions_fingerprint: str
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        counts = {
            name: getattr(self, name)
            for name in (
                "session_count",
                "entry_order_count",
                "exit_order_count",
                "fill_count",
                "attempt_count",
                "snapshot_count",
                "final_open_positions",
            )
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        ):
            raise ValueError("Simulation counts must be non-negative integers.")
        if self.snapshot_count != self.session_count:
            raise ValueError("The simulator must persist exactly one snapshot per session.")
        entries = tuple(self.unresolved_entry_order_ids)
        exits = tuple(self.unresolved_exit_position_ids)
        if len(entries) != len(set(entries)) or len(exits) != len(set(exits)):
            raise ValueError("Unresolved identities must be unique.")
        if len(exits) != self.final_open_positions:
            raise ValueError(
                "unresolved_exit_position_ids must cover every final open lot."
            )
        digests = {
            name: _digest(getattr(self, name), name)
            for name in (
                "signal_fingerprint",
                "market_fingerprint",
                "corporate_actions_fingerprint",
                "configuration_fingerprint",
            )
        }
        ranking = (
            None
            if self.ranking_fingerprint is None
            else _digest(self.ranking_fingerprint, "ranking_fingerprint")
        )
        object.__setattr__(self, "unresolved_entry_order_ids", entries)
        object.__setattr__(self, "unresolved_exit_position_ids", exits)
        object.__setattr__(self, "ranking_fingerprint", ranking)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "counts": counts,
                    "unresolved_entries": entries,
                    "unresolved_exits": exits,
                    **digests,
                    "ranking": ranking,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PortfolioSimulationResult:
    """Immutable event stream and daily accounting states for one run."""

    key: BacktestKey
    orders: tuple[ExecutionOrder, ...]
    exit_decisions: tuple[ExitDecision, ...]
    fills: tuple[ExecutionFill, ...]
    attempts: tuple[ExecutionAttempt, ...]
    ledger_events: tuple[LedgerEvent, ...]
    snapshots: tuple[PortfolioLedgerSnapshot, ...]
    report: PortfolioSimulationReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        collections = (
            ("orders", tuple(self.orders), ExecutionOrder),
            ("exit_decisions", tuple(self.exit_decisions), ExitDecision),
            ("fills", tuple(self.fills), ExecutionFill),
            ("attempts", tuple(self.attempts), ExecutionAttempt),
            ("ledger_events", tuple(self.ledger_events), LedgerEvent),
            ("snapshots", tuple(self.snapshots), PortfolioLedgerSnapshot),
        )
        normalized: dict[str, tuple[object, ...]] = {}
        for name, values, expected in collections:
            if any(not isinstance(value, expected) for value in values):
                raise TypeError(f"{name} contains an invalid value.")
            normalized[name] = values
            object.__setattr__(self, name, values)
        orders = normalized["orders"]
        order_ids = tuple(value.order_id for value in orders)
        if len(order_ids) != len(set(order_ids)):
            raise ValueError("orders cannot repeat order IDs.")
        if any(value.order.order_id not in set(order_ids) for value in self.fills):
            raise ValueError("A fill references an unknown order.")
        if tuple(value.snapshot_date for value in self.snapshots) != tuple(
            sorted(value.snapshot_date for value in self.snapshots)
        ):
            raise ValueError("snapshots must be chronological.")
        if not isinstance(self.report, PortfolioSimulationReport) or self.report.key != self.key:
            raise ValueError("report differs from the simulation key.")
        expected_counts = {
            "entry_order_count": sum(
                value.kind is ExecutionOrderKind.ENTRY for value in self.orders
            ),
            "exit_order_count": sum(
                value.kind is ExecutionOrderKind.EXIT for value in self.orders
            ),
            "fill_count": len(self.fills),
            "attempt_count": len(self.attempts),
            "snapshot_count": len(self.snapshots),
            "final_open_positions": (
                0 if not self.snapshots else len(self.snapshots[-1].positions)
            ),
        }
        for name, expected in expected_counts.items():
            if getattr(self.report, name) != expected:
                raise ValueError(f"Simulation report field {name!r} is inconsistent.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    **{
                        name: tuple(value.data_fingerprint for value in values)
                        for name, values in normalized.items()
                    },
                    "report": self.report.data_fingerprint,
                }
            ),
        )


class EventDrivenPortfolioSimulator:
    """Replay signals, orders, fills, exits and accounting one session at a time."""

    def __init__(
        self,
        config: BacktestConfig | None = None,
        *,
        execution_model: ExecutionModel | None = None,
        exit_engine: ExitPolicyEngine | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        self.execution_model = execution_model or ExecutionModel(self.config)
        self.exit_engine = exit_engine or ExitPolicyEngine(self.config)
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        if self.execution_model.config != self.config or self.exit_engine.config != self.config:
            raise ArtifactContractError("Simulator component configurations differ.")

    def simulate(
        self,
        signals: SignalBuildResult,
        market: BacktestMarketPanel,
        *,
        rankings: RankReplacementPanel | None = None,
        corporate_actions: tuple[CorporateActionEvent, ...] = (),
    ) -> PortfolioSimulationResult:
        """Run a causal daily replay over the complete market calendar."""
        market_lookup = BacktestMarketLookup(market)
        self._validate_inputs(
            signals, market, market_lookup, rankings, corporate_actions
        )
        ledger = PortfolioLedger(self.config)
        pending_entries: dict[str, _PendingEntry] = {}
        pending_exits: dict[str, _PendingExit] = {}
        open_positions: dict[str, ExitPosition] = {}
        exit_requested: set[str] = set()
        exit_states: dict[str, ExitPositionState] = {}
        all_orders: list[ExecutionOrder] = []
        decisions: list[ExitDecision] = []
        fills: list[ExecutionFill] = []
        attempts: list[ExecutionAttempt] = []
        snapshots: list[PortfolioLedgerSnapshot] = []
        last_marks: dict[str, float] = {}

        ordinal_by_date = {
            date: ordinal for ordinal, date in enumerate(market.calendar.sessions)
        }
        rows = market_lookup.by_identity
        rank_lookup = (
            None
            if rankings is None
            else rankings.values.set_index([DATE_COLUMN, SYMBOL_COLUMN], drop=False)
        )
        signals_by_date = {
            pd.Timestamp(date): group.sort_values(SELECTION_RANK, kind="stable")
            for date, group in signals.orders.groupby(SIGNAL_DATE, sort=False)
        }
        signal_prefix_by_date: dict[pd.Timestamp, str] = {}
        signal_prefix = fingerprint(
            {"signal_key": signals.key.data_fingerprint, "date_groups": ()}
        )
        for signal_date in sorted(signals_by_date):
            signal_prefix = fingerprint(
                {
                    "previous": signal_prefix,
                    "date": signal_date,
                    "rows": fingerprint(signals_by_date[signal_date]),
                }
            )
            signal_prefix_by_date[signal_date] = signal_prefix
        actions_by_date: dict[pd.Timestamp, list[CorporateActionEvent]] = {}
        for action in corporate_actions:
            actions_by_date.setdefault(action.effective_date, []).append(action)

        run_id = fingerprint(
            {
                "signals": signals.data_fingerprint,
                "market": market.data_fingerprint,
                "configuration": configuration_fingerprint(self.config),
            }
        )
        started = monotonic()
        total_sessions = len(market.calendar.sessions)
        self.progress.report(
            ProgressEvent(
                run_id=run_id, stage="backtest", task_id="portfolio-simulation",
                status=ProgressStatus.STARTED, total=total_sessions, unit="sessions",
                operation="initializing chronological simulation", elapsed_seconds=0.0,
            )
        )

        for session_number, date in enumerate(market.calendar.sessions, start=1):
            consumed_capacity: dict[str, tuple[float, float]] = {}
            self._apply_actions(
                date,
                actions_by_date.get(date, ()),
                ledger,
                open_positions,
                pending_entries,
                pending_exits,
                last_marks,
                all_orders,
                exit_states,
            )
            session_requests = self._session_requests(
                date,
                ordinal_by_date,
                rows,
                pending_entries,
                pending_exits,
            )
            if session_requests:
                session = self.execution_model.execute_session(
                    session_requests,
                    market,
                    date,
                    consumed_capacity=consumed_capacity,
                    market_lookup=market_lookup,
                )
                attempts.extend(session.attempts)
                fills.extend(session.fills)
                self._apply_fills(
                    session.fills,
                    ledger,
                    market.key.horizon,
                    open_positions,
                    pending_entries,
                    pending_exits,
                )
            self._advance_exit_states(
                date,
                market_lookup,
                open_positions,
                exit_requested,
                exit_states,
            )
            intraday_order_ids = self._schedule_exits(
                date,
                "intraday",
                market,
                rankings,
                open_positions,
                exit_requested,
                pending_exits,
                decisions,
                all_orders,
                exit_states,
                rank_lookup,
            )
            intraday_requests = self._session_requests(
                date,
                ordinal_by_date,
                rows,
                pending_entries,
                pending_exits,
                order_ids=intraday_order_ids,
            )
            if intraday_requests:
                session = self.execution_model.execute_session(
                    intraday_requests,
                    market,
                    date,
                    consumed_capacity=consumed_capacity,
                    market_lookup=market_lookup,
                )
                attempts.extend(session.attempts)
                fills.extend(session.fills)
                self._apply_fills(
                    session.fills,
                    ledger,
                    market.key.horizon,
                    open_positions,
                    pending_entries,
                    pending_exits,
                )
            timeout_order_ids = self._schedule_exits(
                date,
                "scheduled",
                market,
                rankings,
                open_positions,
                exit_requested,
                pending_exits,
                decisions,
                all_orders,
                exit_states,
                rank_lookup,
            )
            timeout_requests = self._session_requests(
                date,
                ordinal_by_date,
                rows,
                pending_entries,
                pending_exits,
                order_ids=timeout_order_ids,
            )
            if timeout_requests:
                session = self.execution_model.execute_session(
                    timeout_requests,
                    market,
                    date,
                    consumed_capacity=consumed_capacity,
                    market_lookup=market_lookup,
                )
                attempts.extend(session.attempts)
                fills.extend(session.fills)
                self._apply_fills(
                    session.fills,
                    ledger,
                    market.key.horizon,
                    open_positions,
                    pending_entries,
                    pending_exits,
                )
            self._expire_orders(
                date,
                ordinal_by_date,
                market.calendar.sessions,
                ledger,
                pending_entries,
                pending_exits,
                all_orders,
            )
            mark_prices = self._mark_prices(
                date, market_lookup, open_positions, last_marks
            )
            pre_signal_snapshot = ledger.snapshot(date, mark_prices)
            self._schedule_exits(
                date,
                "after_close",
                market,
                rankings,
                open_positions,
                exit_requested,
                pending_exits,
                decisions,
                all_orders,
                exit_states,
                rank_lookup,
            )
            signal_rows = signals_by_date.get(date)
            if signal_rows is not None:
                self._create_entry_orders(
                    date,
                    signal_rows,
                    rows,
                    pre_signal_snapshot,
                    signals,
                    ledger,
                    pending_entries,
                    all_orders,
                    signal_prefix_by_date[date],
                )
            snapshots.append(ledger.snapshot(date, mark_prices))
            self.progress.report(
                ProgressEvent(
                    run_id=run_id, stage="backtest", task_id="portfolio-simulation",
                    status=(
                        ProgressStatus.COMPLETED
                        if session_number == total_sessions
                        else ProgressStatus.RUNNING
                    ),
                    completed=session_number, total=total_sessions, unit="sessions",
                    operation=f"session={date.date().isoformat()}",
                    message=(
                        f"open_positions={len(open_positions)}; "
                        f"pending_orders={len(pending_entries) + len(pending_exits)}; "
                        f"fills={len(fills)}"
                    ),
                    elapsed_seconds=monotonic() - started,
                )
            )

        unresolved_entries = tuple(sorted(pending_entries))
        unresolved_exits = tuple(sorted(open_positions))
        report = PortfolioSimulationReport(
            key=market.key,
            session_count=len(market.calendar.sessions),
            entry_order_count=sum(
                value.kind is ExecutionOrderKind.ENTRY for value in all_orders
            ),
            exit_order_count=sum(
                value.kind is ExecutionOrderKind.EXIT for value in all_orders
            ),
            fill_count=len(fills),
            attempt_count=len(attempts),
            snapshot_count=len(snapshots),
            final_open_positions=len(snapshots[-1].positions),
            unresolved_entry_order_ids=unresolved_entries,
            unresolved_exit_position_ids=unresolved_exits,
            signal_fingerprint=signals.data_fingerprint,
            market_fingerprint=market.data_fingerprint,
            ranking_fingerprint=(
                None if rankings is None else rankings.data_fingerprint
            ),
            corporate_actions_fingerprint=fingerprint(
                tuple(value.data_fingerprint for value in corporate_actions)
            ),
            configuration_fingerprint=configuration_fingerprint(self.config),
        )
        return PortfolioSimulationResult(
            key=market.key,
            orders=tuple(all_orders),
            exit_decisions=tuple(decisions),
            fills=tuple(fills),
            attempts=tuple(attempts),
            ledger_events=ledger.events,
            snapshots=tuple(snapshots),
            report=report,
        )

    def _validate_inputs(
        self,
        signals: SignalBuildResult,
        market: BacktestMarketPanel,
        market_lookup: BacktestMarketLookup,
        rankings: RankReplacementPanel | None,
        actions: tuple[CorporateActionEvent, ...],
    ) -> set[str]:
        if not isinstance(signals, SignalBuildResult):
            raise TypeError("signals must be SignalBuildResult.")
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        if signals.key != market.key or signals.config != self.config:
            raise ArtifactContractError("Signal, market and simulator contracts differ.")
        rank_enabled = self.config.exit_policy.rank_replacement_max_rank is not None
        if rank_enabled != (rankings is not None):
            raise ValueError(
                "RankReplacementPanel is required exactly when rank replacement is enabled."
            )
        if rankings is not None and rankings.key != market.key:
            raise ArtifactContractError("Ranking and market keys differ.")
        actions = tuple(actions)
        if any(not isinstance(value, CorporateActionEvent) for value in actions):
            raise TypeError("corporate_actions must contain CorporateActionEvent values.")
        action_ids = tuple(value.action_id for value in actions)
        if len(action_ids) != len(set(action_ids)):
            raise ValueError("corporate_actions cannot repeat action IDs.")
        identities = tuple((value.effective_date, value.symbol) for value in actions)
        if len(identities) != len(set(identities)):
            raise ValueError("Only one corporate action per date/symbol is supported.")
        symbols = set(market.source_references)
        for action in actions:
            if action.symbol not in symbols or not market.calendar.contains(action.effective_date):
                raise DataValidationError("A corporate action lies outside the market panel.")
            row = market_lookup.row(action.effective_date, action.symbol)
            if not bool(row[HAS_CORPORATE_ACTION]):
                raise DataValidationError(
                    "Every supplied corporate action must match a flagged market row."
                )
        flagged = {
            (pd.Timestamp(row[DATE_COLUMN]), str(row[SYMBOL_COLUMN]))
            for _, row in market.values.loc[market.values[HAS_CORPORATE_ACTION]].iterrows()
        }
        if flagged != set(identities):
            raise DataValidationError(
                "Every corporate-action market row requires one explicit accounting event."
            )

    def _create_entry_orders(
        self,
        date: pd.Timestamp,
        signal_rows: pd.DataFrame,
        market_rows: pd.DataFrame,
        snapshot: PortfolioLedgerSnapshot,
        signals: SignalBuildResult,
        ledger: PortfolioLedger,
        pending: dict[str, _PendingEntry],
        orders: list[ExecutionOrder],
        signal_prefix: str,
    ) -> None:
        sleeve = self.config.portfolio.initial_capital / signals.key.horizon
        count = len(signal_rows)
        if count == 0:
            return
        per_order = sleeve / count
        planned_symbol = Counter(
            {value.symbol: value.market_value for value in snapshot.positions}
        )
        planned_symbols = {value.symbol for value in snapshot.positions}
        planned_symbols.update(value.order.symbol for value in pending.values())
        planned_sector = Counter()
        for position in snapshot.positions:
            sector = str(market_rows.loc[(date, position.symbol), SECTOR])
            planned_sector[sector] += position.market_value
        available = ledger.available_cash
        for priority, (_, row) in enumerate(signal_rows.iterrows()):
            order_id = str(row[ORDER_ID])
            if order_id in pending:
                raise DataValidationError("Signal order was already activated.")
            symbol = str(row[SYMBOL_COLUMN])
            if (
                symbol not in planned_symbols
                and len(planned_symbols) >= self.config.portfolio.maximum_positions
            ):
                continue
            market_row = market_rows.loc[(date, symbol)]
            if not bool(market_row[IS_OBSERVED]) or not bool(market_row[IS_LISTED]):
                continue
            price = float(market_row[self.config.execution.valuation_price_column])
            if not math.isfinite(price) or price <= 0.0:
                continue
            sector = str(market_row[SECTOR])
            symbol_capacity = max(
                snapshot.equity * self.config.portfolio.maximum_symbol_weight
                - planned_symbol[symbol],
                0.0,
            )
            sector_capacity = max(
                snapshot.equity * self.config.portfolio.maximum_sector_weight
                - planned_sector[sector],
                0.0,
            )
            budget = min(per_order, available, symbol_capacity, sector_capacity)
            quantity = self._maximum_affordable_quantity(
                budget,
                price,
                date,
                TransactionSide.BUY,
                order_id,
            )
            if quantity <= 0.0:
                continue
            estimated = self._cash_required(
                quantity,
                price,
                date,
                TransactionSide.BUY,
                order_id,
            )
            source = fingerprint(
                {
                    "signal_prefix": signal_prefix,
                    "signal_key": signals.key.data_fingerprint,
                    "signal_configuration": signals.report.configuration_fingerprint,
                    "signal_row": fingerprint(row.to_dict()),
                    "market_observation": fingerprint(market_row.to_dict()),
                    "budget": budget,
                    "quantity": quantity,
                }
            )
            order = ExecutionOrder(
                order_id=order_id,
                symbol=symbol,
                cohort_id=str(row[COHORT_ID]),
                kind=ExecutionOrderKind.ENTRY,
                side=TransactionSide.BUY,
                created_date=date,
                earliest_execution_date=pd.Timestamp(row[EARLIEST_EXECUTION_DATE]),
                requested_quantity=quantity,
                price_column=str(row[ENTRY_PRICE_COLUMN]),
                time_to_live_sessions=self.config.execution.entry_order_ttl_sessions,
                currency=self.config.portfolio.currency,
                source_fingerprint=source,
                execution_event=ExecutionEvent.ENTRY_OPEN,
            )
            ledger.reserve_cash(
                order_id,
                estimated,
                date,
                source_fingerprint=order.data_fingerprint,
            )
            pending[order_id] = _PendingEntry(order, quantity, estimated, priority)
            orders.append(order)
            available -= estimated
            planned_symbol[symbol] += estimated
            planned_sector[sector] += estimated
            planned_symbols.add(symbol)

    def _schedule_exits(
        self,
        date: pd.Timestamp,
        timing: Literal["intraday", "scheduled", "after_close"],
        market: BacktestMarketPanel,
        rankings: RankReplacementPanel | None,
        positions: dict[str, ExitPosition],
        requested: set[str],
        pending: dict[str, _PendingExit],
        decisions: list[ExitDecision],
        orders: list[ExecutionOrder],
        states: dict[str, ExitPositionState],
        rank_lookup: pd.DataFrame | None,
    ) -> set[str]:
        candidates = tuple(
            value for key, value in positions.items() if key not in requested
        )
        if not candidates:
            return set()
        created: set[str] = set()
        for position in candidates:
            state = states.get(position.position_id)
            if state is None or state.last_session_date != date:
                continue
            decision = self.exit_engine.decision_for_timing(
                position, state, market, rank_lookup, timing=timing
            )
            if decision is None:
                continue
            position_id = decision.position.position_id
            requested.add(position_id)
            pending[decision.order.order_id] = _PendingExit(
                position_id=position_id,
                decision=decision,
                order=decision.order,
                remaining_quantity=decision.order.requested_quantity,
                input_priority=len(decisions),
            )
            decisions.append(decision)
            orders.append(decision.order)
            created.add(decision.order.order_id)
        return created

    def _advance_exit_states(
        self,
        date: pd.Timestamp,
        market_lookup: BacktestMarketLookup,
        positions: dict[str, ExitPosition],
        requested: set[str],
        states: dict[str, ExitPositionState],
    ) -> None:
        """Advance every eligible open lot exactly once for the current date."""
        for position_id in tuple(states):
            if position_id not in positions:
                states.pop(position_id)
        for position_id, position in positions.items():
            if position_id in requested:
                continue
            state = states.setdefault(
                position_id, ExitPositionState.for_position(position)
            )
            self.exit_engine.advance_state(
                position, state, market_lookup.row(date, position.symbol)
            )

    def _session_requests(
        self,
        date: pd.Timestamp,
        ordinals: dict[pd.Timestamp, int],
        market_rows: pd.DataFrame,
        entries: dict[str, _PendingEntry],
        exits: dict[str, _PendingExit],
        *,
        order_ids: set[str] | None = None,
    ) -> tuple[SessionExecutionRequest, ...]:
        requests: list[SessionExecutionRequest] = []
        for state in (*entries.values(), *exits.values()):
            order = state.order
            if order_ids is not None and order.order_id not in order_ids:
                continue
            expiry = (
                ordinals[order.earliest_execution_date]
                + order.time_to_live_sessions
                - 1
            )
            if date < order.earliest_execution_date or ordinals[date] > expiry:
                continue
            remaining = state.remaining_quantity
            if isinstance(state, _PendingEntry):
                row = market_rows.loc[(date, order.symbol)]
                reference = float(row[order.price_column])
                affordable = self._maximum_affordable_quantity(
                    state.reserved_budget,
                    reference,
                    date,
                    TransactionSide.BUY,
                    order.order_id,
                )
                remaining = min(remaining, affordable)
            if remaining > 0.0:
                requests.append(
                    SessionExecutionRequest(
                        order=order,
                        remaining_quantity=remaining,
                        input_priority=state.input_priority,
                    )
                )
        return tuple(requests)

    def _apply_fills(
        self,
        fills: tuple[ExecutionFill, ...],
        ledger: PortfolioLedger,
        horizon: int,
        positions: dict[str, ExitPosition],
        entries: dict[str, _PendingEntry],
        exits: dict[str, _PendingExit],
    ) -> None:
        for fill in fills:
            order_id = fill.order.order_id
            if fill.order.kind is ExecutionOrderKind.ENTRY:
                state = entries[order_id]
                position_id = ledger.apply_entry_fill(fill, horizon=horizon)
                position = ExitPosition.from_entry_fill(
                    fill,
                    horizon=horizon,
                )
                positions[position_id] = position
                state.remaining_quantity = max(
                    state.remaining_quantity - fill.quantity,
                    0.0,
                )
                state.reserved_budget = max(
                    state.reserved_budget + fill.costs.net_cash_flow,
                    0.0,
                )
                if state.remaining_quantity <= 1e-9:
                    if state.reserved_budget > 1e-8:
                        self._release_reservation(
                            ledger,
                            state.order,
                            fill.execution_date,
                        )
                    entries.pop(order_id)
                continue
            state = exits[order_id]
            ledger.apply_exit_fill(fill, position_id=state.position_id)
            state.remaining_quantity = max(state.remaining_quantity - fill.quantity, 0.0)
            existing = positions[state.position_id]
            if state.remaining_quantity <= 1e-9:
                positions.pop(state.position_id)
                exits.pop(order_id)
            else:
                positions[state.position_id] = replace(
                    existing,
                    quantity=state.remaining_quantity,
                )

    def _expire_orders(
        self,
        date: pd.Timestamp,
        ordinals: dict[pd.Timestamp, int],
        sessions: tuple[pd.Timestamp, ...],
        ledger: PortfolioLedger,
        entries: dict[str, _PendingEntry],
        exits: dict[str, _PendingExit],
        orders: list[ExecutionOrder],
    ) -> None:
        for order_id, state in tuple(entries.items()):
            expiry = (
                ordinals[state.order.earliest_execution_date]
                + state.order.time_to_live_sessions
                - 1
            )
            if ordinals[date] >= expiry:
                if state.reserved_budget > 1e-8:
                    self._release_reservation(ledger, state.order, date)
                entries.pop(order_id)
        for order_id, state in tuple(exits.items()):
            expiry = (
                ordinals[state.order.earliest_execution_date]
                + state.order.time_to_live_sessions
                - 1
            )
            if ordinals[date] >= expiry:
                if ordinals[date] >= len(sessions) - 1:
                    # Preserve the final unresolved obligation for reporting; a
                    # fill beyond the available historical calendar is unknown.
                    continue
                exits.pop(order_id)
                successor = self._reissued_exit_order(
                    state,
                    created_date=date,
                    earliest_execution_date=sessions[ordinals[date] + 1],
                )
                exits[successor.order.order_id] = successor
                orders.append(successor.order)

    def _reissued_exit_order(
        self,
        state: _PendingExit,
        *,
        created_date: pd.Timestamp,
        earliest_execution_date: pd.Timestamp,
    ) -> _PendingExit:
        """Renew one durable exit obligation for its exact unsold quantity."""
        previous = state.order
        remaining = state.remaining_quantity
        source = fingerprint(
            {
                "previous_order": previous.data_fingerprint,
                "position_id": state.position_id,
                "remaining_quantity": remaining,
                "created_date": created_date,
                "earliest_execution_date": earliest_execution_date,
                "event": ExecutionEvent.DELAYED_EXIT.value,
            }
        )
        order_id = sha256(
            (
                f"{previous.order_id}|delayed-exit|{created_date.isoformat()}|"
                f"{earliest_execution_date.isoformat()}|{remaining:.17g}"
            ).encode("utf-8")
        ).hexdigest()
        order = ExecutionOrder(
            order_id=order_id,
            symbol=previous.symbol,
            cohort_id=previous.cohort_id,
            kind=ExecutionOrderKind.EXIT,
            side=TransactionSide.SELL,
            created_date=created_date,
            earliest_execution_date=earliest_execution_date,
            requested_quantity=remaining,
            price_column=self.config.execution.exit_price_column,
            time_to_live_sessions=(
                self.config.execution.maximum_exit_delay_sessions + 1
            ),
            currency=previous.currency,
            source_fingerprint=source,
            execution_event=ExecutionEvent.DELAYED_EXIT,
            reference_price=None,
        )
        return _PendingExit(
            position_id=state.position_id,
            decision=state.decision,
            order=order,
            remaining_quantity=remaining,
            input_priority=state.input_priority,
        )

    @staticmethod
    def _release_reservation(
        ledger: PortfolioLedger,
        order: ExecutionOrder,
        date: pd.Timestamp,
    ) -> None:
        ledger.release_cash(
            order.order_id,
            date,
            source_fingerprint=order.data_fingerprint,
        )

    def _mark_prices(
        self,
        date: pd.Timestamp,
        market_lookup: BacktestMarketLookup,
        positions: dict[str, ExitPosition],
        last_marks: dict[str, float],
    ) -> dict[str, float]:
        open_symbols = {value.symbol for value in positions.values()}
        for symbol in open_symbols:
            row = market_lookup.row(date, symbol)
            if bool(row[IS_OBSERVED]):
                value = float(row[self.config.execution.valuation_price_column])
                if math.isfinite(value) and value > 0.0:
                    last_marks[symbol] = value
            if symbol not in last_marks:
                raise DataValidationError(f"No valid mark exists for open symbol {symbol!r}.")
        return {symbol: last_marks[symbol] for symbol in open_symbols}

    def _apply_actions(
        self,
        date: pd.Timestamp,
        actions: tuple[CorporateActionEvent, ...] | list[CorporateActionEvent],
        ledger: PortfolioLedger,
        positions: dict[str, ExitPosition],
        entries: dict[str, _PendingEntry],
        exits: dict[str, _PendingExit],
        last_marks: dict[str, float],
        orders: list[ExecutionOrder],
        exit_states: dict[str, ExitPositionState],
    ) -> None:
        for action in actions:
            ledger.apply_corporate_action(action)
            if (
                action.kind is not CorporateActionKind.SPLIT
                or not action.apply_to_ledger
            ):
                continue
            factor = action.split_factor
            if action.symbol in last_marks:
                last_marks[action.symbol] /= factor
            for position_id, position in tuple(positions.items()):
                if position.symbol == action.symbol:
                    positions[position_id] = replace(
                        position,
                        quantity=position.quantity * factor,
                        entry_price=position.entry_price / factor,
                    )
                    if position_id in exit_states:
                        exit_states[position_id].running_peak /= factor
            for state in (*entries.values(), *exits.values()):
                if state.order.symbol != action.symbol:
                    continue
                amended = replace(
                    state.order,
                    requested_quantity=state.order.requested_quantity * factor,
                )
                state.order = amended
                state.remaining_quantity *= factor
                for index, existing in enumerate(orders):
                    if existing.order_id == amended.order_id:
                        orders[index] = amended
                        break

    def _maximum_affordable_quantity(
        self,
        budget: float,
        price: float,
        date: pd.Timestamp,
        side: TransactionSide,
        identity: str,
    ) -> float:
        if not math.isfinite(budget) or budget <= 0.0 or not math.isfinite(price) or price <= 0.0:
            return 0.0
        portfolio = self.config.portfolio
        if portfolio.allow_fractional_shares:
            low, high = 0.0, budget / price
            for _ in range(60):
                middle = (low + high) / 2.0
                if self._cash_required(middle, price, date, side, identity) <= budget:
                    low = middle
                else:
                    high = middle
            return low
        lot = portfolio.round_lot_size
        high = max(int(budget // price) // lot, 0)
        low = 0
        while low < high:
            middle = (low + high + 1) // 2
            quantity = float(middle * lot)
            if self._cash_required(quantity, price, date, side, identity) <= budget:
                low = middle
            else:
                high = middle - 1
        return float(low * lot)

    def _cash_required(
        self,
        quantity: float,
        price: float,
        date: pd.Timestamp,
        side: TransactionSide,
        identity: str,
    ) -> float:
        if quantity <= 0.0:
            return 0.0
        transaction_id = sha256(
            f"estimate|{identity}|{date.isoformat()}|{quantity}|{price}".encode()
        ).hexdigest()
        costs = self.execution_model.costs.calculate(
            TransactionCostRequest(
                transaction_id=transaction_id,
                execution_date=date,
                side=side,
                reference_price=price,
                quantity=quantity,
                currency=self.config.portfolio.currency,
            )
        )
        return -costs.net_cash_flow if side is TransactionSide.BUY else 0.0


def _digest(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


__all__ = [
    "EventDrivenPortfolioSimulator",
    "PortfolioSimulationReport",
    "PortfolioSimulationResult",
]
