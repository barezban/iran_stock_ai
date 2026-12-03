"""Chronological pending-order execution over the canonical market panel."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN, VALUE, VOLUME
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint

from .configuration import BacktestConfig
from .contracts import BacktestKey
from .market_data import BacktestMarketLookup, BacktestMarketPanel
from .signal_builder import (
    COHORT_ID,
    EARLIEST_EXECUTION_DATE,
    ENTRY_PRICE_COLUMN,
    ORDER_ID,
    SIDE,
    SIGNAL_DATE,
    SignalBuildResult,
)
from .trading_constraints import (
    ConstraintReason,
    TradingConstraintDecision,
    TradingConstraintEvaluator,
)
from .transaction_costs import (
    TransactionCostBreakdown,
    TransactionCostError,
    TransactionCostModel,
    TransactionCostRequest,
    TransactionCostScheduleError,
    TransactionSide,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ExecutionOrderKind(StrEnum):
    """Portfolio role and execution priority of an order."""

    ENTRY = "entry"
    EXIT = "exit"


class ExecutionEvent(StrEnum):
    """Market event that determines an order's reference price and slippage."""

    GENERIC = "generic"
    ENTRY_OPEN = "entry_open"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TIMEOUT_CLOSE = "timeout_close"
    AFTER_CLOSE = "after_close"
    DELAYED_EXIT = "delayed_exit"


class ExecutionOrderStatus(StrEnum):
    """Final state of an order after the available market interval."""

    PENDING = "pending"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    EXPIRED = "expired"


class ExecutionAttemptStatus(StrEnum):
    """Outcome of one eligible order/session attempt."""

    BLOCKED = "blocked"
    PARTIAL = "partial"
    FILLED = "filled"


def _sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _nonblank(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank.")
    return normalized


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        normalized = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if (
        pd.isna(normalized)
        or normalized.tz is not None
        or normalized != normalized.normalize()
    ):
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return normalized


def _positive(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero.")
    return normalized


def _nonnegative(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return normalized


def _currency(value: str) -> str:
    normalized = _nonblank(value, "currency").upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise ValueError("currency must be a three-letter alphabetic code.")
    return normalized


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-8)


@dataclass(frozen=True, slots=True)
class ExecutionOrder:
    """Immutable sized order accepted by the daily execution engine."""

    order_id: str
    symbol: str
    cohort_id: str
    kind: ExecutionOrderKind | str
    side: TransactionSide | str
    created_date: pd.Timestamp | str
    earliest_execution_date: pd.Timestamp | str
    requested_quantity: float
    price_column: str
    time_to_live_sessions: int
    currency: str
    source_fingerprint: str
    execution_event: ExecutionEvent | str = ExecutionEvent.GENERIC
    reference_price: float | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        order_id = _sha256(self.order_id, "order_id")
        symbol = _nonblank(self.symbol, "symbol")
        cohort = _nonblank(self.cohort_id, "cohort_id")
        try:
            kind = ExecutionOrderKind(self.kind)
        except (TypeError, ValueError) as error:
            raise ValueError("kind must be 'entry' or 'exit'.") from error
        try:
            side = TransactionSide(self.side)
        except (TypeError, ValueError) as error:
            raise ValueError("side must be 'buy' or 'sell'.") from error
        if (kind is ExecutionOrderKind.ENTRY) != (side is TransactionSide.BUY):
            raise ValueError("The long-only baseline requires buy entries and sell exits.")
        created = _normalized_date(self.created_date, "created_date")
        earliest = _normalized_date(
            self.earliest_execution_date,
            "earliest_execution_date",
        )
        if earliest < created or (
            kind is ExecutionOrderKind.ENTRY and earliest <= created
        ):
            raise ValueError("Entry orders must execute strictly after their creation.")
        quantity = _positive(self.requested_quantity, "requested_quantity")
        price_column = _nonblank(self.price_column, "price_column")
        if (
            not isinstance(self.time_to_live_sessions, int)
            or isinstance(self.time_to_live_sessions, bool)
            or self.time_to_live_sessions <= 0
        ):
            raise ValueError("time_to_live_sessions must be a positive integer.")
        currency = _currency(self.currency)
        source = _sha256(self.source_fingerprint, "source_fingerprint")
        try:
            event = ExecutionEvent(self.execution_event)
        except (TypeError, ValueError) as error:
            raise ValueError("execution_event is unsupported.") from error
        reference = (
            None
            if self.reference_price is None
            else _positive(self.reference_price, "reference_price")
        )
        if kind is ExecutionOrderKind.ENTRY and event not in (
            ExecutionEvent.GENERIC,
            ExecutionEvent.ENTRY_OPEN,
        ):
            raise ValueError("Entry orders require the entry-open execution event.")
        if kind is ExecutionOrderKind.EXIT and event is ExecutionEvent.ENTRY_OPEN:
            raise ValueError("Exit orders cannot use the entry-open execution event.")
        if reference is not None and event not in (
            ExecutionEvent.STOP_LOSS,
            ExecutionEvent.TAKE_PROFIT,
        ):
            raise ValueError(
                "Only intraday stop/target events may pin a reference price."
            )
        object.__setattr__(self, "order_id", order_id)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "cohort_id", cohort)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "created_date", created)
        object.__setattr__(self, "earliest_execution_date", earliest)
        object.__setattr__(self, "requested_quantity", quantity)
        object.__setattr__(self, "price_column", price_column)
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "source_fingerprint", source)
        object.__setattr__(self, "execution_event", event)
        object.__setattr__(self, "reference_price", reference)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "order_id": order_id,
                    "symbol": symbol,
                    "cohort": cohort,
                    "kind": kind.value,
                    "side": side.value,
                    "created": created,
                    "earliest": earliest,
                    "quantity": quantity,
                    "price_column": price_column,
                    "ttl": self.time_to_live_sessions,
                    "currency": currency,
                    "source": source,
                    "execution_event": event.value,
                    "reference_price": reference,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ExecutionFill:
    """One capacity-limited fill with complete transaction-cost lineage."""

    fill_id: str
    order: ExecutionOrder
    execution_date: pd.Timestamp | str
    quantity: float
    reference_price: float
    volume_participation: float
    value_participation: float
    costs: TransactionCostBreakdown
    constraint_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        fill_id = _sha256(self.fill_id, "fill_id")
        if not isinstance(self.order, ExecutionOrder):
            raise TypeError("order must be ExecutionOrder.")
        date = _normalized_date(self.execution_date, "execution_date")
        quantity = _positive(self.quantity, "quantity")
        reference = _positive(self.reference_price, "reference_price")
        volume_participation = _nonnegative(
            self.volume_participation,
            "volume_participation",
        )
        value_participation = _nonnegative(
            self.value_participation,
            "value_participation",
        )
        if volume_participation > 1.0 or value_participation > 1.0:
            raise ValueError("Participation rates cannot exceed one.")
        if not isinstance(self.costs, TransactionCostBreakdown):
            raise TypeError("costs must be TransactionCostBreakdown.")
        if (
            self.costs.request.transaction_id != fill_id
            or self.costs.request.execution_date != date
            or self.costs.request.side is not self.order.side
            or not _close(self.costs.request.quantity, quantity)
            or not _close(self.costs.request.reference_price, reference)
            or self.costs.request.currency != self.order.currency
        ):
            raise ValueError("Transaction costs differ from the fill facts.")
        expected_event = (
            ExecutionEvent.DELAYED_EXIT.value
            if self.order.kind is ExecutionOrderKind.EXIT
            and date > self.order.created_date
            else self.order.execution_event.value
        )
        if self.costs.request.execution_event.value != expected_event:
            raise ValueError("Transaction-cost event differs from the fill event.")
        constraint = _sha256(
            self.constraint_fingerprint,
            "constraint_fingerprint",
        )
        object.__setattr__(self, "fill_id", fill_id)
        object.__setattr__(self, "execution_date", date)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "reference_price", reference)
        object.__setattr__(self, "volume_participation", volume_participation)
        object.__setattr__(self, "value_participation", value_participation)
        object.__setattr__(self, "constraint_fingerprint", constraint)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "fill_id": fill_id,
                    "order": self.order.data_fingerprint,
                    "date": date,
                    "quantity": quantity,
                    "reference_price": reference,
                    "participation": (
                        volume_participation,
                        value_participation,
                    ),
                    "costs": self.costs.data_fingerprint,
                    "constraint": constraint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ExecutionAttempt:
    """Auditable outcome of one eligible order on one market session."""

    order_id: str
    execution_date: pd.Timestamp | str
    status: ExecutionAttemptStatus | str
    constraint_reason: ConstraintReason | str
    remaining_before: float
    filled_quantity: float
    fill_id: str | None
    constraint_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        order_id = _sha256(self.order_id, "order_id")
        date = _normalized_date(self.execution_date, "execution_date")
        try:
            status = ExecutionAttemptStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("status is unsupported.") from error
        try:
            reason = ConstraintReason(self.constraint_reason)
        except (TypeError, ValueError) as error:
            raise ValueError("constraint_reason is unsupported.") from error
        remaining = _positive(self.remaining_before, "remaining_before")
        filled = _nonnegative(self.filled_quantity, "filled_quantity")
        if filled > remaining + 1e-9:
            raise ValueError("filled_quantity exceeds remaining_before.")
        if status is ExecutionAttemptStatus.BLOCKED:
            if filled != 0.0 or self.fill_id is not None or reason is ConstraintReason.ELIGIBLE:
                raise ValueError("Blocked attempts cannot contain a fill.")
            fill_id = None
        else:
            if filled <= 0.0 or reason is not ConstraintReason.ELIGIBLE:
                raise ValueError("Filled attempts must be eligible and positive.")
            if self.fill_id is None:
                raise ValueError("Filled attempts require fill_id.")
            fill_id = _sha256(self.fill_id, "fill_id")
            if status is ExecutionAttemptStatus.FILLED and not _close(
                filled,
                remaining,
            ):
                raise ValueError("A complete fill must consume remaining_before.")
            if status is ExecutionAttemptStatus.PARTIAL and filled >= remaining:
                raise ValueError("A partial fill must leave remaining quantity.")
        constraint = _sha256(
            self.constraint_fingerprint,
            "constraint_fingerprint",
        )
        object.__setattr__(self, "order_id", order_id)
        object.__setattr__(self, "execution_date", date)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "constraint_reason", reason)
        object.__setattr__(self, "remaining_before", remaining)
        object.__setattr__(self, "filled_quantity", filled)
        object.__setattr__(self, "fill_id", fill_id)
        object.__setattr__(self, "constraint_fingerprint", constraint)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "order": order_id,
                    "date": date,
                    "status": status.value,
                    "reason": reason.value,
                    "remaining": remaining,
                    "filled": filled,
                    "fill": fill_id,
                    "constraint": constraint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PendingOrder:
    """Final reconciled order state, including partial and expired outcomes."""

    order: ExecutionOrder
    status: ExecutionOrderStatus | str
    filled_quantity: float
    remaining_quantity: float
    attempt_count: int
    last_attempt_date: pd.Timestamp | str | None
    last_constraint_reason: ConstraintReason | str | None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.order, ExecutionOrder):
            raise TypeError("order must be ExecutionOrder.")
        try:
            status = ExecutionOrderStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("status is unsupported.") from error
        filled = _nonnegative(self.filled_quantity, "filled_quantity")
        remaining = _nonnegative(self.remaining_quantity, "remaining_quantity")
        if not _close(filled + remaining, self.order.requested_quantity):
            raise ValueError("Filled and remaining quantities do not reconcile.")
        if (
            not isinstance(self.attempt_count, int)
            or isinstance(self.attempt_count, bool)
            or self.attempt_count < 0
        ):
            raise ValueError("attempt_count must be a non-negative integer.")
        last_date = (
            None
            if self.last_attempt_date is None
            else _normalized_date(self.last_attempt_date, "last_attempt_date")
        )
        reason = (
            None
            if self.last_constraint_reason is None
            else ConstraintReason(self.last_constraint_reason)
        )
        if (self.attempt_count == 0) != (last_date is None):
            raise ValueError("last_attempt_date differs from attempt_count.")
        if status is ExecutionOrderStatus.FILLED and remaining != 0.0:
            raise ValueError("Filled orders cannot retain remaining quantity.")
        if status is ExecutionOrderStatus.PARTIALLY_FILLED and not (
            filled > 0.0 and remaining > 0.0
        ):
            raise ValueError("Partially filled orders require both quantities.")
        if status is ExecutionOrderStatus.PENDING and filled != 0.0:
            raise ValueError("Pending status is reserved for never-filled orders.")
        if status is ExecutionOrderStatus.EXPIRED and remaining <= 0.0:
            raise ValueError("Expired orders must retain unfilled quantity.")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "filled_quantity", filled)
        object.__setattr__(self, "remaining_quantity", remaining)
        object.__setattr__(self, "last_attempt_date", last_date)
        object.__setattr__(self, "last_constraint_reason", reason)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "order": self.order.data_fingerprint,
                    "status": status.value,
                    "filled": filled,
                    "remaining": remaining,
                    "attempts": self.attempt_count,
                    "last_date": last_date,
                    "last_reason": None if reason is None else reason.value,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """DataFrame-free reconciliation and lineage for one execution run."""

    key: BacktestKey
    order_count: int
    fill_count: int
    attempt_count: int
    filled_orders: int
    expired_orders: int
    requested_quantity: float
    filled_quantity: float
    market_fingerprint: str
    configuration_fingerprint: str
    orders_fingerprint: str
    fills_fingerprint: str
    attempts_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        counts = {
            name: getattr(self, name)
            for name in (
                "order_count",
                "fill_count",
                "attempt_count",
                "filled_orders",
                "expired_orders",
            )
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        ):
            raise ValueError("Execution counts must be non-negative integers.")
        if counts["filled_orders"] + counts["expired_orders"] > counts["order_count"]:
            raise ValueError("Terminal order counts exceed order_count.")
        requested = _nonnegative(self.requested_quantity, "requested_quantity")
        filled = _nonnegative(self.filled_quantity, "filled_quantity")
        if filled > requested + 1e-9:
            raise ValueError("filled_quantity exceeds requested_quantity.")
        digests = {
            name: _sha256(getattr(self, name), name)
            for name in (
                "market_fingerprint",
                "configuration_fingerprint",
                "orders_fingerprint",
                "fills_fingerprint",
                "attempts_fingerprint",
            )
        }
        object.__setattr__(self, "requested_quantity", requested)
        object.__setattr__(self, "filled_quantity", filled)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "counts": counts,
                    "quantities": (requested, filled),
                    **digests,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Immutable orders, fills, attempts, and execution audit report."""

    key: BacktestKey
    orders: tuple[PendingOrder, ...]
    fills: tuple[ExecutionFill, ...]
    attempts: tuple[ExecutionAttempt, ...]
    report: ExecutionReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        orders = tuple(self.orders)
        fills = tuple(self.fills)
        attempts = tuple(self.attempts)
        if any(not isinstance(value, PendingOrder) for value in orders):
            raise TypeError("orders must contain PendingOrder values.")
        if any(not isinstance(value, ExecutionFill) for value in fills):
            raise TypeError("fills must contain ExecutionFill values.")
        if any(not isinstance(value, ExecutionAttempt) for value in attempts):
            raise TypeError("attempts must contain ExecutionAttempt values.")
        identities = tuple(value.order.order_id for value in orders)
        if len(identities) != len(set(identities)):
            raise ValueError("orders cannot repeat order IDs.")
        fill_ids = tuple(value.fill_id for value in fills)
        if len(fill_ids) != len(set(fill_ids)):
            raise ValueError("fills cannot repeat fill IDs.")
        if any(value.order.order_id not in identities for value in fills) or any(
            value.order_id not in identities for value in attempts
        ):
            raise ValueError("Fill or attempt references an unknown order.")
        for pending in orders:
            order_id = pending.order.order_id
            order_fills = tuple(
                value for value in fills if value.order.order_id == order_id
            )
            order_attempts = tuple(
                value for value in attempts if value.order_id == order_id
            )
            if not _close(
                sum(value.quantity for value in order_fills),
                pending.filled_quantity,
            ):
                raise ValueError("Order filled quantity differs from its fills.")
            if len(order_attempts) != pending.attempt_count:
                raise ValueError("Order attempt_count differs from its attempts.")
            attempted_fill_ids = tuple(
                value.fill_id for value in order_attempts if value.fill_id is not None
            )
            if attempted_fill_ids != tuple(value.fill_id for value in order_fills):
                raise ValueError("Order fill attempts differ from its fills.")
            if order_attempts and (
                pending.last_attempt_date != order_attempts[-1].execution_date
                or pending.last_constraint_reason
                is not order_attempts[-1].constraint_reason
            ):
                raise ValueError("Order's last attempt fields are inconsistent.")
        if not isinstance(self.report, ExecutionReport) or self.report.key != self.key:
            raise ValueError("report differs from the execution key.")
        expected = {
            "order_count": len(orders),
            "fill_count": len(fills),
            "attempt_count": len(attempts),
            "filled_orders": sum(
                value.status is ExecutionOrderStatus.FILLED for value in orders
            ),
            "expired_orders": sum(
                value.status is ExecutionOrderStatus.EXPIRED for value in orders
            ),
            "requested_quantity": sum(
                value.order.requested_quantity for value in orders
            ),
            "filled_quantity": sum(value.filled_quantity for value in orders),
            "orders_fingerprint": fingerprint(
                tuple(value.data_fingerprint for value in orders)
            ),
            "fills_fingerprint": fingerprint(
                tuple(value.data_fingerprint for value in fills)
            ),
            "attempts_fingerprint": fingerprint(
                tuple(value.data_fingerprint for value in attempts)
            ),
        }
        for name, value in expected.items():
            observed = getattr(self.report, name)
            equal = _close(observed, value) if isinstance(value, float) else observed == value
            if not equal:
                raise ValueError(f"Execution report field {name!r} is inconsistent.")
        object.__setattr__(self, "orders", orders)
        object.__setattr__(self, "fills", fills)
        object.__setattr__(self, "attempts", attempts)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "orders": self.report.orders_fingerprint,
                    "fills": self.report.fills_fingerprint,
                    "attempts": self.report.attempts_fingerprint,
                    "report": self.report.data_fingerprint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class SessionExecutionRequest:
    """Point-in-time request for one still-pending order quantity."""

    order: ExecutionOrder
    remaining_quantity: float
    input_priority: int = 0
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.order, ExecutionOrder):
            raise TypeError("order must be ExecutionOrder.")
        remaining = _positive(self.remaining_quantity, "remaining_quantity")
        if remaining > self.order.requested_quantity + 1e-9:
            raise ValueError("remaining_quantity exceeds requested_quantity.")
        if (
            not isinstance(self.input_priority, int)
            or isinstance(self.input_priority, bool)
            or self.input_priority < 0
        ):
            raise ValueError("input_priority must be a non-negative integer.")
        object.__setattr__(self, "remaining_quantity", remaining)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "order": self.order.data_fingerprint,
                    "remaining": remaining,
                    "priority": self.input_priority,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class SessionExecutionResult:
    """Fills and attempts produced by exactly one exchange session."""

    key: BacktestKey
    execution_date: pd.Timestamp | str
    requests: tuple[SessionExecutionRequest, ...]
    fills: tuple[ExecutionFill, ...]
    attempts: tuple[ExecutionAttempt, ...]
    market_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        date = _normalized_date(self.execution_date, "execution_date")
        requests = tuple(self.requests)
        fills = tuple(self.fills)
        attempts = tuple(self.attempts)
        if any(not isinstance(value, SessionExecutionRequest) for value in requests):
            raise TypeError("requests must contain SessionExecutionRequest values.")
        if any(not isinstance(value, ExecutionFill) for value in fills):
            raise TypeError("fills must contain ExecutionFill values.")
        if any(not isinstance(value, ExecutionAttempt) for value in attempts):
            raise TypeError("attempts must contain ExecutionAttempt values.")
        order_ids = tuple(value.order.order_id for value in requests)
        if len(order_ids) != len(set(order_ids)):
            raise ValueError("requests cannot repeat order IDs.")
        if len(attempts) != len(requests):
            raise ValueError("Every session request must produce one attempt.")
        if tuple(value.order_id for value in attempts) != order_ids:
            raise ValueError("Session attempts differ from request order.")
        if any(value.execution_date != date for value in (*fills, *attempts)):
            raise ValueError("Session outputs must share execution_date.")
        fill_ids = tuple(value.fill_id for value in fills)
        if len(fill_ids) != len(set(fill_ids)):
            raise ValueError("fills cannot repeat fill IDs.")
        attempted_fill_ids = tuple(
            value.fill_id for value in attempts if value.fill_id is not None
        )
        if attempted_fill_ids != fill_ids:
            raise ValueError("Session fill attempts differ from fills.")
        market = _sha256(self.market_fingerprint, "market_fingerprint")
        object.__setattr__(self, "execution_date", date)
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "fills", fills)
        object.__setattr__(self, "attempts", attempts)
        object.__setattr__(self, "market_fingerprint", market)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "date": date,
                    "requests": tuple(value.data_fingerprint for value in requests),
                    "fills": tuple(value.data_fingerprint for value in fills),
                    "attempts": tuple(value.data_fingerprint for value in attempts),
                    "market": market,
                }
            ),
        )


@dataclass(slots=True)
class _MutableOrderState:
    order: ExecutionOrder
    input_priority: int
    filled: float
    remaining: float
    attempt_count: int = 0
    last_attempt_date: pd.Timestamp | None = None
    last_reason: ConstraintReason | None = None
    expired: bool = False


@dataclass(frozen=True, slots=True)
class _ConstraintOrderView:
    symbol: str
    side: TransactionSide
    remaining_quantity: float
    price_column: str


class ExecutionModel:
    """Execute orders chronologically with shared symbol/session capacity."""

    def __init__(
        self,
        config: BacktestConfig | None = None,
        *,
        constraints: TradingConstraintEvaluator | None = None,
        costs: TransactionCostModel | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        self.constraints = constraints or TradingConstraintEvaluator(self.config)
        self.costs = costs or TransactionCostModel(
            self.config.transaction_costs,
            currency=self.config.portfolio.currency,
        )
        if not isinstance(self.constraints, TradingConstraintEvaluator):
            raise TypeError("constraints must be TradingConstraintEvaluator.")
        if not isinstance(self.costs, TransactionCostModel):
            raise TypeError("costs must be TransactionCostModel.")
        if self.constraints.config != self.config:
            raise ArtifactContractError("Constraint and execution configurations differ.")
        if self.costs.configuration_fingerprint != configuration_fingerprint(
            self.config.transaction_costs
        ) or self.costs.currency != self.config.portfolio.currency:
            raise ArtifactContractError("Cost and execution configurations differ.")

    def execute_signal_entries(
        self,
        signals: SignalBuildResult,
        market: BacktestMarketPanel,
        requested_quantities: Mapping[str, float],
    ) -> ExecutionResult:
        """Size validated signal intents, then execute their pending entries."""
        if not isinstance(signals, SignalBuildResult):
            raise TypeError("signals must be SignalBuildResult.")
        if signals.config != self.config:
            raise ArtifactContractError("Signal and execution configurations differ.")
        if signals.key != market.key:
            raise ArtifactContractError("Signal and market keys differ.")
        quantities = dict(requested_quantities)
        order_ids = tuple(signals.orders[ORDER_ID].astype(str))
        if set(quantities) != set(order_ids):
            raise ValueError(
                "requested_quantities must cover every signal order exactly."
            )
        orders = tuple(
            self._entry_from_signal(row, quantities[str(row[ORDER_ID])], signals)
            for _, row in signals.orders.iterrows()
        )
        return self.execute(orders, market)

    def execute(
        self,
        orders: Sequence[ExecutionOrder],
        market: BacktestMarketPanel,
    ) -> ExecutionResult:
        """Run all eligible order/session events without reading future signals."""
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        orders = tuple(orders)
        if any(not isinstance(value, ExecutionOrder) for value in orders):
            raise TypeError("orders must contain ExecutionOrder values.")
        order_ids = tuple(value.order_id for value in orders)
        if len(order_ids) != len(set(order_ids)):
            raise ValueError("orders cannot repeat order IDs.")
        self._validate_orders(orders, market)
        states = {
            order.order_id: _MutableOrderState(
                order=order,
                input_priority=priority,
                filled=0.0,
                remaining=order.requested_quantity,
            )
            for priority, order in enumerate(orders)
        }
        attempts: list[ExecutionAttempt] = []
        fills: list[ExecutionFill] = []
        market_lookup = BacktestMarketLookup(market)
        values = market_lookup.by_identity
        ordinal_by_date = {
            date: ordinal for ordinal, date in enumerate(market.calendar.sessions)
        }
        symbol_frames = market_lookup.by_symbol
        expiry_by_order = {
            order.order_id: ordinal_by_date[order.earliest_execution_date]
            + order.time_to_live_sessions
            - 1
            for order in orders
        }
        used: dict[tuple[pd.Timestamp, str], tuple[float, float]] = {}
        for date in market.calendar.sessions:
            ordinal = ordinal_by_date[date]
            eligible = [
                state
                for state in states.values()
                if not state.expired
                and state.remaining > 0.0
                and date >= state.order.earliest_execution_date
                and ordinal <= expiry_by_order[state.order.order_id]
            ]
            eligible.sort(key=self._priority)
            for state in eligible:
                order = state.order
                row = values.loc[(date, order.symbol)]
                symbol_rows = symbol_frames[order.symbol].iloc[:ordinal]
                key = (date, order.symbol)
                consumed_volume, consumed_value = used.get(key, (0.0, 0.0))
                view = _ConstraintOrderView(
                    symbol=order.symbol,
                    side=order.side,
                    remaining_quantity=state.remaining,
                    price_column=order.price_column,
                )
                decision = self.constraints.evaluate(
                    view,
                    row,
                    symbol_rows,
                    consumed_volume=consumed_volume,
                    consumed_value=consumed_value,
                )
                state.attempt_count += 1
                state.last_attempt_date = date
                state.last_reason = decision.reason
                fill, rejection_reason = self._build_fill(
                    order,
                    date,
                    row,
                    decision,
                    len(fills),
                )
                if fill is None:
                    attempts.append(
                        self._blocked_attempt(
                            state,
                            date,
                            decision,
                            rejection_reason=rejection_reason,
                        )
                    )
                else:
                    before = state.remaining
                    state.filled += fill.quantity
                    state.remaining = max(before - fill.quantity, 0.0)
                    fills.append(fill)
                    used[key] = (
                        consumed_volume + fill.quantity,
                        consumed_value + fill.reference_price * fill.quantity,
                    )
                    status = (
                        ExecutionAttemptStatus.FILLED
                        if state.remaining <= 1e-9
                        else ExecutionAttemptStatus.PARTIAL
                    )
                    if status is ExecutionAttemptStatus.FILLED:
                        state.remaining = 0.0
                    attempts.append(
                        ExecutionAttempt(
                            order_id=order.order_id,
                            execution_date=date,
                            status=status,
                            constraint_reason=ConstraintReason.ELIGIBLE,
                            remaining_before=before,
                            filled_quantity=fill.quantity,
                            fill_id=fill.fill_id,
                            constraint_fingerprint=decision.data_fingerprint,
                        )
                    )
                if (
                    state.remaining > 0.0
                    and ordinal == expiry_by_order[order.order_id]
                ):
                    state.expired = True

        final_orders = tuple(
            self._final_state(states[order.order_id]) for order in orders
        )
        orders_fingerprint = fingerprint(
            tuple(value.data_fingerprint for value in final_orders)
        )
        fills_fingerprint = fingerprint(
            tuple(value.data_fingerprint for value in fills)
        )
        attempts_fingerprint = fingerprint(
            tuple(value.data_fingerprint for value in attempts)
        )
        report = ExecutionReport(
            key=market.key,
            order_count=len(final_orders),
            fill_count=len(fills),
            attempt_count=len(attempts),
            filled_orders=sum(
                value.status is ExecutionOrderStatus.FILLED for value in final_orders
            ),
            expired_orders=sum(
                value.status is ExecutionOrderStatus.EXPIRED for value in final_orders
            ),
            requested_quantity=sum(
                value.order.requested_quantity for value in final_orders
            ),
            filled_quantity=sum(value.filled_quantity for value in final_orders),
            market_fingerprint=market.data_fingerprint,
            configuration_fingerprint=configuration_fingerprint(self.config),
            orders_fingerprint=orders_fingerprint,
            fills_fingerprint=fills_fingerprint,
            attempts_fingerprint=attempts_fingerprint,
        )
        return ExecutionResult(
            key=market.key,
            orders=final_orders,
            fills=tuple(fills),
            attempts=tuple(attempts),
            report=report,
        )

    def execute_session(
        self,
        requests: Sequence[SessionExecutionRequest],
        market: BacktestMarketPanel,
        execution_date: pd.Timestamp | str,
        *,
        consumed_capacity: MutableMapping[str, tuple[float, float]] | None = None,
        market_lookup: BacktestMarketLookup | None = None,
    ) -> SessionExecutionResult:
        """Attempt pending quantities once using only the current and prior rows.

        This is the event-driven boundary used by the portfolio simulator. It
        deliberately performs no future-session traversal and does not decide
        whether an unfilled order remains pending; the owning event loop does.
        """
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        lookup = market_lookup or BacktestMarketLookup(market)
        if not isinstance(lookup, BacktestMarketLookup) or lookup.panel is not market:
            raise ArtifactContractError("market_lookup must belong to market.")
        date = _normalized_date(execution_date, "execution_date")
        if not market.calendar.contains(date):
            raise DataValidationError("execution_date must belong to the market calendar.")
        requests = tuple(requests)
        if any(not isinstance(value, SessionExecutionRequest) for value in requests):
            raise TypeError("requests must contain SessionExecutionRequest values.")
        order_ids = tuple(value.order.order_id for value in requests)
        if len(order_ids) != len(set(order_ids)):
            raise ValueError("requests cannot repeat order IDs.")
        orders = tuple(value.order for value in requests)
        self._validate_orders(orders, market)
        ordinal_by_date = {
            session: ordinal
            for ordinal, session in enumerate(market.calendar.sessions)
        }
        ordinal = ordinal_by_date[date]
        states: list[_MutableOrderState] = []
        for request in requests:
            order = request.order
            expiry = (
                ordinal_by_date[order.earliest_execution_date]
                + order.time_to_live_sessions
                - 1
            )
            if date < order.earliest_execution_date or ordinal > expiry:
                raise DataValidationError(
                    "Session requests must be within each order's eligible interval."
                )
            states.append(
                _MutableOrderState(
                    order=order,
                    input_priority=request.input_priority,
                    filled=order.requested_quantity - request.remaining_quantity,
                    remaining=request.remaining_quantity,
                )
            )
        states.sort(key=self._session_priority)
        values = lookup.by_identity
        symbol_frames = lookup.by_symbol
        fills: list[ExecutionFill] = []
        attempts: list[ExecutionAttempt] = []
        used: MutableMapping[str, tuple[float, float]] = (
            {} if consumed_capacity is None else consumed_capacity
        )
        for state in states:
            order = state.order
            row = values.loc[(date, order.symbol)]
            history = symbol_frames[order.symbol].iloc[:ordinal]
            consumed_volume, consumed_value = used.get(order.symbol, (0.0, 0.0))
            view = _ConstraintOrderView(
                symbol=order.symbol,
                side=order.side,
                remaining_quantity=state.remaining,
                price_column=order.price_column,
            )
            decision = self.constraints.evaluate(
                view,
                row,
                history,
                consumed_volume=consumed_volume,
                consumed_value=consumed_value,
                reference_price_override=self._reference_price(order, date, row),
            )
            fill, rejection_reason = self._build_fill(
                order,
                date,
                row,
                decision,
                len(fills),
            )
            if fill is None:
                attempts.append(
                    self._blocked_attempt(
                        state,
                        date,
                        decision,
                        rejection_reason=rejection_reason,
                    )
                )
                continue
            before = state.remaining
            state.remaining = max(before - fill.quantity, 0.0)
            fills.append(fill)
            used[order.symbol] = (
                consumed_volume + fill.quantity,
                consumed_value + fill.reference_price * fill.quantity,
            )
            attempts.append(
                ExecutionAttempt(
                    order_id=order.order_id,
                    execution_date=date,
                    status=(
                        ExecutionAttemptStatus.FILLED
                        if state.remaining <= 1e-9
                        else ExecutionAttemptStatus.PARTIAL
                    ),
                    constraint_reason=ConstraintReason.ELIGIBLE,
                    remaining_before=before,
                    filled_quantity=fill.quantity,
                    fill_id=fill.fill_id,
                    constraint_fingerprint=decision.data_fingerprint,
                )
            )
        request_by_order = {value.order.order_id: value for value in requests}
        ordered_requests = tuple(request_by_order[value.order_id] for value in attempts)
        return SessionExecutionResult(
            key=market.key,
            execution_date=date,
            requests=ordered_requests,
            fills=tuple(fills),
            attempts=tuple(attempts),
            market_fingerprint=market.data_fingerprint,
        )

    def _entry_from_signal(
        self,
        row: pd.Series,
        requested_quantity: float,
        signals: SignalBuildResult,
    ) -> ExecutionOrder:
        return ExecutionOrder(
            order_id=str(row[ORDER_ID]),
            symbol=str(row[SYMBOL_COLUMN]),
            cohort_id=str(row[COHORT_ID]),
            kind=ExecutionOrderKind.ENTRY,
            side=str(row[SIDE]),
            created_date=pd.Timestamp(row[SIGNAL_DATE]),
            earliest_execution_date=pd.Timestamp(row[EARLIEST_EXECUTION_DATE]),
            requested_quantity=requested_quantity,
            price_column=str(row[ENTRY_PRICE_COLUMN]),
            time_to_live_sessions=self.config.execution.entry_order_ttl_sessions,
            currency=self.config.portfolio.currency,
            source_fingerprint=signals.data_fingerprint,
            execution_event=ExecutionEvent.ENTRY_OPEN,
        )

    def _validate_orders(
        self,
        orders: tuple[ExecutionOrder, ...],
        market: BacktestMarketPanel,
    ) -> None:
        symbols = set(market.source_references)
        for order in orders:
            if order.symbol not in symbols:
                raise DataValidationError(
                    f"Order symbol {order.symbol!r} is absent from the market panel."
                )
            if not market.calendar.contains(order.created_date):
                raise DataValidationError(
                    "created_date must belong to the market calendar."
                )
            if not market.calendar.contains(order.earliest_execution_date):
                raise DataValidationError(
                    "earliest_execution_date must belong to the market calendar."
                )
            if order.currency != self.config.portfolio.currency:
                raise ArtifactContractError("Order currency differs from the portfolio.")
            expected_column = (
                self.config.execution.entry_price_column
                if order.kind is ExecutionOrderKind.ENTRY
                else self.config.execution.exit_price_column
            )
            if order.price_column != expected_column:
                raise ArtifactContractError(
                    "Order price column differs from the execution policy."
                )
            expected_ttl = (
                self.config.execution.entry_order_ttl_sessions
                if order.kind is ExecutionOrderKind.ENTRY
                else self.config.execution.maximum_exit_delay_sessions + 1
            )
            if order.time_to_live_sessions != expected_ttl:
                raise ArtifactContractError("Order TTL differs from execution policy.")

    def _build_fill(
        self,
        order: ExecutionOrder,
        date: pd.Timestamp,
        row: pd.Series,
        decision: TradingConstraintDecision,
        fill_sequence: int,
    ) -> tuple[ExecutionFill | None, ConstraintReason | None]:
        if not decision.executable or decision.reference_price is None:
            return None, None
        fill_identity = (
            f"{order.order_id}|{date.isoformat()}|{fill_sequence}|"
            f"{decision.proposed_fill_quantity}"
        )
        fill_id = sha256(fill_identity.encode("utf-8")).hexdigest()
        try:
            costs = self.costs.calculate(
                TransactionCostRequest(
                    transaction_id=fill_id,
                    execution_date=date,
                    side=order.side,
                    reference_price=decision.reference_price,
                    quantity=decision.proposed_fill_quantity,
                    currency=order.currency,
                    execution_event=(
                        ExecutionEvent.DELAYED_EXIT.value
                        if order.kind is ExecutionOrderKind.EXIT
                        and date > order.created_date
                        else order.execution_event.value
                    ),
                )
            )
        except TransactionCostScheduleError:
            raise
        except TransactionCostError:
            return None, ConstraintReason.TRANSACTION_COST_REJECTED
        tolerance = max(abs(costs.execution_price), 1.0) * np.finfo(float).eps * 32
        lower = decision.lower_price_limit
        upper = decision.upper_price_limit
        if (
            lower is None
            or upper is None
            or costs.execution_price < lower - tolerance
            or costs.execution_price > upper + tolerance
        ):
            return None, ConstraintReason.SLIPPAGE_EXCEEDS_PRICE_LIMIT
        session_volume = float(row[VOLUME])
        session_value = float(row[VALUE])
        volume_participation = decision.proposed_fill_quantity / session_volume
        value_participation = (
            decision.reference_price
            * decision.proposed_fill_quantity
            / session_value
        )
        return (
            ExecutionFill(
                fill_id=fill_id,
                order=order,
                execution_date=date,
                quantity=decision.proposed_fill_quantity,
                reference_price=decision.reference_price,
                volume_participation=volume_participation,
                value_participation=value_participation,
                costs=costs,
                constraint_fingerprint=decision.data_fingerprint,
            ),
            None,
        )

    @staticmethod
    def _reference_price(
        order: ExecutionOrder,
        date: pd.Timestamp,
        row: pd.Series,
    ) -> float | None:
        """Resolve the event price without using later bars or fabricating fills."""
        if order.kind is ExecutionOrderKind.EXIT and date > order.created_date:
            raw = row.get("Open")
            return None if pd.isna(raw) else float(raw)
        return order.reference_price

    @staticmethod
    def _blocked_attempt(
        state: _MutableOrderState,
        date: pd.Timestamp,
        decision: TradingConstraintDecision,
        *,
        rejection_reason: ConstraintReason | None = None,
    ) -> ExecutionAttempt:
        reason = rejection_reason or decision.reason
        if decision.executable and rejection_reason is None:
            raise ValueError("Executable decisions require an explicit rejection reason.")
        state.last_reason = reason
        return ExecutionAttempt(
            order_id=state.order.order_id,
            execution_date=date,
            status=ExecutionAttemptStatus.BLOCKED,
            constraint_reason=reason,
            remaining_before=state.remaining,
            filled_quantity=0.0,
            fill_id=None,
            constraint_fingerprint=decision.data_fingerprint,
        )

    @staticmethod
    def _priority(
        state: _MutableOrderState,
    ) -> tuple[int, pd.Timestamp, int, str]:
        kind_priority = 0 if state.order.kind is ExecutionOrderKind.EXIT else 1
        return (
            kind_priority,
            state.order.created_date,
            state.input_priority,
            state.order.order_id,
        )

    @staticmethod
    def _session_priority(
        state: _MutableOrderState,
    ) -> tuple[int, pd.Timestamp, int, str]:
        """Order same-session events by their supported execution timestamp."""
        timing_priority = 0 if state.order.kind is ExecutionOrderKind.ENTRY else 1
        return (
            timing_priority,
            state.order.created_date,
            state.input_priority,
            state.order.order_id,
        )

    @staticmethod
    def _final_state(state: _MutableOrderState) -> PendingOrder:
        if state.remaining <= 1e-9:
            status = ExecutionOrderStatus.FILLED
        elif state.expired:
            status = ExecutionOrderStatus.EXPIRED
        elif state.filled > 0.0:
            status = ExecutionOrderStatus.PARTIALLY_FILLED
        else:
            status = ExecutionOrderStatus.PENDING
        return PendingOrder(
            order=state.order,
            status=status,
            filled_quantity=state.filled,
            remaining_quantity=state.remaining,
            attempt_count=state.attempt_count,
            last_attempt_date=state.last_attempt_date,
            last_constraint_reason=state.last_reason,
        )


__all__ = [
    "ExecutionEvent",
    "ExecutionAttempt",
    "ExecutionAttemptStatus",
    "ExecutionFill",
    "ExecutionModel",
    "ExecutionOrder",
    "ExecutionOrderKind",
    "ExecutionOrderStatus",
    "ExecutionReport",
    "ExecutionResult",
    "PendingOrder",
    "SessionExecutionRequest",
    "SessionExecutionResult",
]
