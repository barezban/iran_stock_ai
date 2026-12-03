"""Cash, reservation, position-lot, P&L, and corporate-action accounting."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256

import pandas as pd

from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint

from .configuration import BacktestConfig
from .execution_model import ExecutionFill, ExecutionOrderKind
from .exit_policy import ExitPosition
from .transaction_costs import TransactionSide


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ZERO = Decimal("0")
_ONE = Decimal("1")


class LedgerError(ValueError):
    """Base error raised when a ledger mutation violates accounting rules."""


class InsufficientCashError(LedgerError):
    """Raised when a reservation or entry would violate available cash."""


class PositionAccountingError(LedgerError):
    """Raised when a position mutation is inconsistent with its lot."""


class LedgerEventKind(StrEnum):
    """Immutable journal event categories."""

    CASH_RESERVED = "cash_reserved"
    CASH_RELEASED = "cash_released"
    ENTRY_FILL = "entry_fill"
    EXIT_FILL = "exit_fill"
    SPLIT = "split"
    CASH_DIVIDEND = "cash_dividend"
    CORPORATE_ACTION_REFLECTED = "corporate_action_reflected"


class CorporateActionKind(StrEnum):
    """Supported explicit corporate-action transformations."""

    SPLIT = "split"
    CASH_DIVIDEND = "cash_dividend"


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


def _finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    return normalized


def _positive(value: float, name: str) -> float:
    normalized = _finite(value, name)
    if normalized <= 0.0:
        raise ValueError(f"{name} must be greater than zero.")
    return normalized


def _nonnegative(value: float, name: str) -> float:
    normalized = _finite(value, name)
    if normalized < 0.0:
        raise ValueError(f"{name} must be non-negative.")
    return normalized


def _currency(value: str) -> str:
    normalized = _nonblank(value, "currency").upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise ValueError("currency must be a three-letter alphabetic code.")
    return normalized


def _decimal(value: float | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-7)


@dataclass(frozen=True, slots=True)
class CorporateActionEvent:
    """Explicit action that is either accounted or already reflected in prices."""

    action_id: str
    effective_date: pd.Timestamp | str
    symbol: str
    kind: CorporateActionKind | str
    source_fingerprint: str
    split_factor: float = 1.0
    cash_per_share: float = 0.0
    withholding_tax_rate: float = 0.0
    apply_to_ledger: bool = True
    already_reflected_in_prices: bool = False
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        action_id = _sha256(self.action_id, "action_id")
        date = _normalized_date(self.effective_date, "effective_date")
        symbol = _nonblank(self.symbol, "symbol")
        try:
            kind = CorporateActionKind(self.kind)
        except (TypeError, ValueError) as error:
            raise ValueError("kind must be 'split' or 'cash_dividend'.") from error
        split_factor = _positive(self.split_factor, "split_factor")
        cash_per_share = _nonnegative(self.cash_per_share, "cash_per_share")
        tax_rate = _nonnegative(self.withholding_tax_rate, "withholding_tax_rate")
        if tax_rate >= 1.0:
            raise ValueError("withholding_tax_rate must be below one.")
        if not isinstance(self.apply_to_ledger, bool) or not isinstance(
            self.already_reflected_in_prices,
            bool,
        ):
            raise TypeError("Corporate-action accounting flags must be boolean.")
        if self.apply_to_ledger == self.already_reflected_in_prices:
            raise ValueError(
                "Exactly one of apply_to_ledger and already_reflected_in_prices "
                "must be true to prevent omission or double counting."
            )
        if kind is CorporateActionKind.SPLIT:
            if split_factor == 1.0 or cash_per_share != 0.0 or tax_rate != 0.0:
                raise ValueError(
                    "Split actions require a non-unit factor and no cash distribution."
                )
        elif split_factor != 1.0 or cash_per_share <= 0.0:
            raise ValueError(
                "Cash dividends require cash_per_share and a unit split factor."
            )
        source = _sha256(self.source_fingerprint, "source_fingerprint")
        object.__setattr__(self, "action_id", action_id)
        object.__setattr__(self, "effective_date", date)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "split_factor", split_factor)
        object.__setattr__(self, "cash_per_share", cash_per_share)
        object.__setattr__(self, "withholding_tax_rate", tax_rate)
        object.__setattr__(self, "source_fingerprint", source)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "action_id": action_id,
                    "date": date,
                    "symbol": symbol,
                    "kind": kind.value,
                    "split_factor": split_factor,
                    "cash_per_share": cash_per_share,
                    "tax_rate": tax_rate,
                    "apply": self.apply_to_ledger,
                    "reflected": self.already_reflected_in_prices,
                    "source": source,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class CashReservation:
    """Cash unavailable to other orders but still owned by the portfolio."""

    order_id: str
    amount: float
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        order_id = _sha256(self.order_id, "order_id")
        amount = _positive(self.amount, "amount")
        object.__setattr__(self, "order_id", order_id)
        object.__setattr__(self, "amount", amount)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint({"order_id": order_id, "amount": amount}),
        )


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    """Double-entry-style journal deltas for every ledger mutation."""

    event_id: str
    event_date: pd.Timestamp | str
    kind: LedgerEventKind | str
    cash_delta: float
    reserved_cash_delta: float
    quantity_delta: float
    cost_basis_delta: float
    realized_pnl_delta: float
    dividend_income_delta: float
    source_fingerprint: str
    order_id: str | None = None
    fill_id: str | None = None
    position_id: str | None = None
    action_id: str | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        event_id = _sha256(self.event_id, "event_id")
        date = _normalized_date(self.event_date, "event_date")
        try:
            kind = LedgerEventKind(self.kind)
        except (TypeError, ValueError) as error:
            raise ValueError("kind is unsupported.") from error
        deltas = {
            name: _finite(getattr(self, name), name)
            for name in (
                "cash_delta",
                "reserved_cash_delta",
                "quantity_delta",
                "cost_basis_delta",
                "realized_pnl_delta",
                "dividend_income_delta",
            )
        }
        source = _sha256(self.source_fingerprint, "source_fingerprint")
        optional_ids: dict[str, str | None] = {}
        for name in ("order_id", "fill_id", "position_id", "action_id"):
            value = getattr(self, name)
            optional_ids[name] = None if value is None else _sha256(value, name)
        object.__setattr__(self, "event_id", event_id)
        object.__setattr__(self, "event_date", date)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "source_fingerprint", source)
        for name, value in deltas.items():
            object.__setattr__(self, name, value)
        for name, value in optional_ids.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "event_id": event_id,
                    "date": date,
                    "kind": kind.value,
                    "deltas": deltas,
                    "source": source,
                    **optional_ids,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class LedgerPosition:
    """One open lot with cost basis and current mark-to-market values."""

    position_id: str
    symbol: str
    cohort_id: str
    horizon: int
    entry_date: pd.Timestamp | str
    quantity: float
    cost_basis: float
    average_cost: float
    mark_price: float
    market_value: float
    unrealized_pnl: float
    last_mark_date: pd.Timestamp | str
    source_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        position_id = _sha256(self.position_id, "position_id")
        symbol = _nonblank(self.symbol, "symbol")
        cohort = _nonblank(self.cohort_id, "cohort_id")
        if (
            not isinstance(self.horizon, int)
            or isinstance(self.horizon, bool)
            or self.horizon <= 0
        ):
            raise ValueError("horizon must be a positive integer.")
        entry_date = _normalized_date(self.entry_date, "entry_date")
        last_mark_date = _normalized_date(self.last_mark_date, "last_mark_date")
        if last_mark_date < entry_date:
            raise ValueError("last_mark_date cannot precede entry_date.")
        quantity = _positive(self.quantity, "quantity")
        cost_basis = _positive(self.cost_basis, "cost_basis")
        average_cost = _positive(self.average_cost, "average_cost")
        mark_price = _positive(self.mark_price, "mark_price")
        market_value = _positive(self.market_value, "market_value")
        unrealized = _finite(self.unrealized_pnl, "unrealized_pnl")
        if not _close(average_cost, cost_basis / quantity):
            raise ValueError("average_cost differs from cost basis and quantity.")
        if not _close(market_value, mark_price * quantity):
            raise ValueError("market_value differs from mark price and quantity.")
        if not _close(unrealized, market_value - cost_basis):
            raise ValueError("unrealized_pnl differs from market value and cost basis.")
        source = _sha256(self.source_fingerprint, "source_fingerprint")
        object.__setattr__(self, "position_id", position_id)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "cohort_id", cohort)
        object.__setattr__(self, "entry_date", entry_date)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "cost_basis", cost_basis)
        object.__setattr__(self, "average_cost", average_cost)
        object.__setattr__(self, "mark_price", mark_price)
        object.__setattr__(self, "market_value", market_value)
        object.__setattr__(self, "unrealized_pnl", unrealized)
        object.__setattr__(self, "last_mark_date", last_mark_date)
        object.__setattr__(self, "source_fingerprint", source)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "position_id": position_id,
                    "symbol": symbol,
                    "cohort": cohort,
                    "horizon": self.horizon,
                    "entry_date": entry_date,
                    "quantity": quantity,
                    "cost_basis": cost_basis,
                    "average_cost": average_cost,
                    "mark_price": mark_price,
                    "market_value": market_value,
                    "unrealized": unrealized,
                    "last_mark_date": last_mark_date,
                    "source": source,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PortfolioLedgerSnapshot:
    """Fully reconciled point-in-time portfolio accounting state."""

    snapshot_date: pd.Timestamp | str
    currency: str
    initial_capital: float
    cash: float
    reserved_cash: float
    available_cash: float
    market_value: float
    cost_basis: float
    realized_pnl: float
    unrealized_pnl: float
    dividend_income: float
    equity: float
    total_pnl: float
    positions: tuple[LedgerPosition, ...]
    reservations: tuple[CashReservation, ...]
    event_count: int
    events_fingerprint: str
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _normalized_date(self.snapshot_date, "snapshot_date")
        currency = _currency(self.currency)
        values = {
            name: _finite(getattr(self, name), name)
            for name in (
                "initial_capital",
                "cash",
                "reserved_cash",
                "available_cash",
                "market_value",
                "cost_basis",
                "realized_pnl",
                "unrealized_pnl",
                "dividend_income",
                "equity",
                "total_pnl",
            )
        }
        if any(
            values[name] < 0.0
            for name in (
                "initial_capital",
                "cash",
                "reserved_cash",
                "available_cash",
                "market_value",
                "cost_basis",
                "dividend_income",
                "equity",
            )
        ):
            raise ValueError("Non-P&L accounting values cannot be negative.")
        positions = tuple(self.positions)
        reservations = tuple(self.reservations)
        if any(not isinstance(value, LedgerPosition) for value in positions):
            raise TypeError("positions must contain LedgerPosition values.")
        if any(not isinstance(value, CashReservation) for value in reservations):
            raise TypeError("reservations must contain CashReservation values.")
        position_ids = tuple(value.position_id for value in positions)
        order_ids = tuple(value.order_id for value in reservations)
        if len(position_ids) != len(set(position_ids)) or tuple(sorted(position_ids)) != position_ids:
            raise ValueError("positions must have unique sorted IDs.")
        if len(order_ids) != len(set(order_ids)) or tuple(sorted(order_ids)) != order_ids:
            raise ValueError("reservations must have unique sorted order IDs.")
        if (
            not isinstance(self.event_count, int)
            or isinstance(self.event_count, bool)
            or self.event_count < 0
        ):
            raise ValueError("event_count must be a non-negative integer.")
        events = _sha256(self.events_fingerprint, "events_fingerprint")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        expected = {
            "reserved_cash": sum(value.amount for value in reservations),
            "market_value": sum(value.market_value for value in positions),
            "cost_basis": sum(value.cost_basis for value in positions),
            "unrealized_pnl": sum(value.unrealized_pnl for value in positions),
            "equity": values["cash"] + values["market_value"],
            "total_pnl": values["equity"] - values["initial_capital"],
        }
        for name, expected_value in expected.items():
            if not _close(values[name], expected_value):
                raise ValueError(f"{name} does not reconcile with ledger components.")
        # Addition is stable when nearly all cash is reserved; reconstructing a
        # tiny available balance by subtracting two large floats loses precision.
        if not _close(
            values["cash"],
            values["reserved_cash"] + values["available_cash"],
        ):
            raise ValueError("available_cash does not reconcile with ledger components.")
        pnl_components = (
            values["realized_pnl"]
            + values["unrealized_pnl"]
            + values["dividend_income"]
        )
        if not _close(values["total_pnl"], pnl_components):
            raise ValueError("Total P&L differs from realized, unrealized and dividends.")
        object.__setattr__(self, "snapshot_date", date)
        object.__setattr__(self, "currency", currency)
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "reservations", reservations)
        object.__setattr__(self, "events_fingerprint", events)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "currency": currency,
                    "values": values,
                    "positions": tuple(value.data_fingerprint for value in positions),
                    "reservations": tuple(
                        value.data_fingerprint for value in reservations
                    ),
                    "event_count": self.event_count,
                    "events": events,
                    "configuration": configuration,
                }
            ),
        )


@dataclass(slots=True)
class _PositionState:
    position_id: str
    symbol: str
    cohort_id: str
    horizon: int
    entry_date: pd.Timestamp
    quantity: Decimal
    cost_basis: Decimal
    mark_price: Decimal
    last_mark_date: pd.Timestamp
    source_fingerprint: str


class PortfolioLedger:
    """Transactional long-only portfolio ledger with immutable audit outputs."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        self._initial_capital = _decimal(self.config.portfolio.initial_capital)
        self._cash = self._initial_capital
        self._reservations: dict[str, Decimal] = {}
        self._positions: dict[str, _PositionState] = {}
        self._realized_pnl = _ZERO
        self._dividend_income = _ZERO
        self._events: list[LedgerEvent] = []
        self._fill_ids: set[str] = set()
        self._action_ids: set[str] = set()
        self._last_event_date: pd.Timestamp | None = None
        self._configuration_fingerprint = configuration_fingerprint(self.config)

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        """Return the immutable chronological accounting journal."""
        return tuple(self._events)

    @property
    def cash(self) -> float:
        return float(self._cash)

    @property
    def reserved_cash(self) -> float:
        return float(sum(self._reservations.values(), _ZERO))

    @property
    def available_cash(self) -> float:
        return float(self._cash - sum(self._reservations.values(), _ZERO))

    def reserve_cash(
        self,
        order_id: str,
        amount: float,
        event_date: pd.Timestamp | str,
        *,
        source_fingerprint: str,
    ) -> CashReservation:
        """Reserve cash for one pending entry without changing total cash."""
        order_id = _sha256(order_id, "order_id")
        source = _sha256(source_fingerprint, "source_fingerprint")
        date = self._date(event_date)
        amount_decimal = _decimal(_positive(amount, "amount"))
        if order_id in self._reservations:
            raise LedgerError("Cash is already reserved for this order.")
        if amount_decimal > self._spendable_cash():
            raise InsufficientCashError(
                "Reservation exceeds cash available after the minimum reserve."
            )
        self._reservations[order_id] = amount_decimal
        self._append_event(
            date,
            LedgerEventKind.CASH_RESERVED,
            source,
            reserved_cash_delta=amount_decimal,
            order_id=order_id,
        )
        return CashReservation(order_id, float(amount_decimal))

    def release_cash(
        self,
        order_id: str,
        event_date: pd.Timestamp | str,
        *,
        source_fingerprint: str,
    ) -> float:
        """Release the complete unconsumed reservation for an order."""
        order_id = _sha256(order_id, "order_id")
        source = _sha256(source_fingerprint, "source_fingerprint")
        date = self._date(event_date)
        if order_id not in self._reservations:
            raise LedgerError("No cash reservation exists for this order.")
        released = self._reservations.pop(order_id)
        self._append_event(
            date,
            LedgerEventKind.CASH_RELEASED,
            source,
            reserved_cash_delta=-released,
            order_id=order_id,
        )
        return float(released)

    def apply_entry_fill(self, fill: ExecutionFill, *, horizon: int) -> str:
        """Debit cash and create a cost-basis lot from one buy entry fill."""
        self._validate_fill(fill, TransactionSide.BUY, ExecutionOrderKind.ENTRY)
        if (
            not isinstance(horizon, int)
            or isinstance(horizon, bool)
            or horizon <= 0
        ):
            raise ValueError("horizon must be a positive integer.")
        if horizon not in self.config.horizons:
            raise PositionAccountingError("Fill horizon is not configured.")
        date = self._date(fill.execution_date)
        position = ExitPosition.from_entry_fill(fill, horizon=horizon)
        if position.position_id in self._positions:
            raise PositionAccountingError("Entry fill already created a position.")
        outflow = _decimal(-fill.costs.net_cash_flow)
        if outflow <= _ZERO:
            raise PositionAccountingError("Buy fills must have a positive cash outflow.")
        order_id = fill.order.order_id
        reserved_before = self._reservations.get(order_id, _ZERO)
        consumed_reservation = min(reserved_before, outflow)
        reserved_after = reserved_before - consumed_reservation
        other_reserved = sum(self._reservations.values(), _ZERO) - reserved_before
        minimum_cash = self._minimum_cash()
        if self._cash - outflow - other_reserved - reserved_after < minimum_cash:
            raise InsufficientCashError(
                "Entry fill exceeds available cash after reservations and minimum cash."
            )
        if self._open_symbol_count_after(fill.order.symbol) > self.config.portfolio.maximum_positions:
            raise PositionAccountingError("Entry exceeds maximum_positions.")

        self._cash -= outflow
        if reserved_before > _ZERO:
            if reserved_after > _ZERO:
                self._reservations[order_id] = reserved_after
            else:
                self._reservations.pop(order_id)
        self._positions[position.position_id] = _PositionState(
            position_id=position.position_id,
            symbol=position.symbol,
            cohort_id=position.cohort_id,
            horizon=horizon,
            entry_date=position.entry_date,
            quantity=_decimal(fill.quantity),
            cost_basis=outflow,
            mark_price=_decimal(fill.costs.execution_price),
            last_mark_date=date,
            source_fingerprint=fill.data_fingerprint,
        )
        self._fill_ids.add(fill.fill_id)
        self._append_event(
            date,
            LedgerEventKind.ENTRY_FILL,
            fill.data_fingerprint,
            cash_delta=-outflow,
            reserved_cash_delta=-consumed_reservation,
            quantity_delta=_decimal(fill.quantity),
            cost_basis_delta=outflow,
            order_id=order_id,
            fill_id=fill.fill_id,
            position_id=position.position_id,
        )
        return position.position_id

    def apply_exit_fill(self, fill: ExecutionFill, *, position_id: str) -> float:
        """Credit net proceeds and realize proportional lot cost basis."""
        self._validate_fill(fill, TransactionSide.SELL, ExecutionOrderKind.EXIT)
        position_id = _sha256(position_id, "position_id")
        date = self._date(fill.execution_date)
        if position_id not in self._positions:
            raise PositionAccountingError("Exit references an unknown open position.")
        position = self._positions[position_id]
        if (
            position.symbol != fill.order.symbol
            or position.cohort_id != fill.order.cohort_id
            or fill.order.currency != self.config.portfolio.currency
        ):
            raise PositionAccountingError("Exit fill differs from its position lot.")
        quantity = _decimal(fill.quantity)
        tolerance = Decimal("1e-10")
        if quantity > position.quantity + tolerance:
            raise PositionAccountingError("Exit quantity exceeds the open position.")
        if quantity >= position.quantity - tolerance:
            quantity = position.quantity
            removed_cost = position.cost_basis
        else:
            removed_cost = position.cost_basis * quantity / position.quantity
        proceeds = _decimal(fill.costs.net_cash_flow)
        if proceeds <= _ZERO:
            raise PositionAccountingError("Sell fills must have positive net proceeds.")
        realized = proceeds - removed_cost

        self._cash += proceeds
        self._realized_pnl += realized
        remaining_quantity = position.quantity - quantity
        if remaining_quantity <= tolerance:
            self._positions.pop(position_id)
        else:
            position.quantity = remaining_quantity
            position.cost_basis -= removed_cost
            position.mark_price = _decimal(fill.costs.execution_price)
            position.last_mark_date = date
        self._fill_ids.add(fill.fill_id)
        self._append_event(
            date,
            LedgerEventKind.EXIT_FILL,
            fill.data_fingerprint,
            cash_delta=proceeds,
            quantity_delta=-quantity,
            cost_basis_delta=-removed_cost,
            realized_pnl_delta=realized,
            order_id=fill.order.order_id,
            fill_id=fill.fill_id,
            position_id=position_id,
        )
        return float(realized)

    def apply_corporate_action(self, action: CorporateActionEvent) -> float:
        """Apply or explicitly ignore one non-duplicated corporate action."""
        if not isinstance(action, CorporateActionEvent):
            raise TypeError("action must be CorporateActionEvent.")
        date = self._date(action.effective_date)
        if action.action_id in self._action_ids:
            raise LedgerError("Corporate action was already processed.")
        affected = tuple(
            value for value in self._positions.values() if value.symbol == action.symbol
        )
        if action.already_reflected_in_prices:
            self._action_ids.add(action.action_id)
            self._append_event(
                date,
                LedgerEventKind.CORPORATE_ACTION_REFLECTED,
                action.data_fingerprint,
                action_id=action.action_id,
            )
            return 0.0

        if action.kind is CorporateActionKind.SPLIT:
            factor = _decimal(action.split_factor)
            quantity_before = sum((value.quantity for value in affected), _ZERO)
            for position in affected:
                position.quantity *= factor
                position.mark_price /= factor
                position.last_mark_date = date
            quantity_after = sum((value.quantity for value in affected), _ZERO)
            self._action_ids.add(action.action_id)
            self._append_event(
                date,
                LedgerEventKind.SPLIT,
                action.data_fingerprint,
                quantity_delta=quantity_after - quantity_before,
                action_id=action.action_id,
            )
            return 0.0

        gross = sum((value.quantity for value in affected), _ZERO) * _decimal(
            action.cash_per_share
        )
        net = gross * (_ONE - _decimal(action.withholding_tax_rate))
        self._cash += net
        self._dividend_income += net
        self._action_ids.add(action.action_id)
        self._append_event(
            date,
            LedgerEventKind.CASH_DIVIDEND,
            action.data_fingerprint,
            cash_delta=net,
            dividend_income_delta=net,
            action_id=action.action_id,
        )
        return float(net)

    def snapshot(
        self,
        snapshot_date: pd.Timestamp | str,
        mark_prices: Mapping[str, float],
    ) -> PortfolioLedgerSnapshot:
        """Mark every open symbol and return a fully reconciled immutable snapshot."""
        date = self._date(snapshot_date)
        self._assert_invariants()
        if not isinstance(mark_prices, Mapping):
            raise TypeError("mark_prices must be a mapping.")
        open_symbols = {value.symbol for value in self._positions.values()}
        missing = tuple(sorted(open_symbols - set(mark_prices)))
        if missing:
            raise PositionAccountingError(
                f"Mark prices are missing open symbols: {missing}."
            )
        normalized_marks = {
            symbol: _decimal(
                _positive(mark_prices[symbol], f"mark_prices[{symbol!r}]")
            )
            for symbol in open_symbols
        }
        for symbol, price in normalized_marks.items():
            for position in self._positions.values():
                if position.symbol == symbol:
                    position.mark_price = price
                    position.last_mark_date = date
        positions = tuple(
            self._position_contract(value)
            for value in sorted(
                self._positions.values(),
                key=lambda item: item.position_id,
            )
        )
        reservations = tuple(
            CashReservation(order_id, float(amount))
            for order_id, amount in sorted(self._reservations.items())
        )
        reserved = sum(self._reservations.values(), _ZERO)
        market_value = sum(
            (_decimal(value.market_value) for value in positions),
            _ZERO,
        )
        cost_basis = sum(
            (_decimal(value.cost_basis) for value in positions),
            _ZERO,
        )
        unrealized = market_value - cost_basis
        equity = self._cash + market_value
        events_fingerprint = fingerprint(
            tuple(value.data_fingerprint for value in self._events)
        )
        snapshot = PortfolioLedgerSnapshot(
            snapshot_date=date,
            currency=self.config.portfolio.currency,
            initial_capital=float(self._initial_capital),
            cash=float(self._cash),
            reserved_cash=float(reserved),
            available_cash=float(self._cash - reserved),
            market_value=float(market_value),
            cost_basis=float(cost_basis),
            realized_pnl=float(self._realized_pnl),
            unrealized_pnl=float(unrealized),
            dividend_income=float(self._dividend_income),
            equity=float(equity),
            total_pnl=float(equity - self._initial_capital),
            positions=positions,
            reservations=reservations,
            event_count=len(self._events),
            events_fingerprint=events_fingerprint,
            configuration_fingerprint=self._configuration_fingerprint,
        )
        self._last_event_date = date
        return snapshot

    def _position_contract(self, value: _PositionState) -> LedgerPosition:
        market_value = value.mark_price * value.quantity
        unrealized = market_value - value.cost_basis
        return LedgerPosition(
            position_id=value.position_id,
            symbol=value.symbol,
            cohort_id=value.cohort_id,
            horizon=value.horizon,
            entry_date=value.entry_date,
            quantity=float(value.quantity),
            cost_basis=float(value.cost_basis),
            average_cost=float(value.cost_basis / value.quantity),
            mark_price=float(value.mark_price),
            market_value=float(market_value),
            unrealized_pnl=float(unrealized),
            last_mark_date=value.last_mark_date,
            source_fingerprint=value.source_fingerprint,
        )

    def _validate_fill(
        self,
        fill: ExecutionFill,
        side: TransactionSide,
        kind: ExecutionOrderKind,
    ) -> None:
        if not isinstance(fill, ExecutionFill):
            raise TypeError("fill must be ExecutionFill.")
        if fill.fill_id in self._fill_ids:
            raise LedgerError("Execution fill was already applied.")
        if fill.order.side is not side or fill.order.kind is not kind:
            raise PositionAccountingError("Execution fill has the wrong ledger role.")
        if fill.order.currency != self.config.portfolio.currency:
            raise PositionAccountingError("Execution fill currency differs from ledger.")

    def _date(self, value: pd.Timestamp | str) -> pd.Timestamp:
        date = _normalized_date(value, "event_date")
        if self._last_event_date is not None and date < self._last_event_date:
            raise LedgerError("Ledger events must be applied chronologically.")
        return date

    def _minimum_cash(self) -> Decimal:
        return self._initial_capital * _decimal(
            self.config.portfolio.minimum_cash_reserve
        )

    def _spendable_cash(self) -> Decimal:
        return (
            self._cash
            - sum(self._reservations.values(), _ZERO)
            - self._minimum_cash()
        )

    def _open_symbol_count_after(self, symbol: str) -> int:
        symbols = {value.symbol for value in self._positions.values()}
        symbols.add(symbol)
        return len(symbols)

    def _append_event(
        self,
        date: pd.Timestamp,
        kind: LedgerEventKind,
        source_fingerprint: str,
        *,
        cash_delta: Decimal = _ZERO,
        reserved_cash_delta: Decimal = _ZERO,
        quantity_delta: Decimal = _ZERO,
        cost_basis_delta: Decimal = _ZERO,
        realized_pnl_delta: Decimal = _ZERO,
        dividend_income_delta: Decimal = _ZERO,
        order_id: str | None = None,
        fill_id: str | None = None,
        position_id: str | None = None,
        action_id: str | None = None,
    ) -> None:
        sequence = len(self._events)
        event_id = sha256(
            f"{source_fingerprint}|{kind.value}|{date.isoformat()}|{sequence}".encode(
                "utf-8"
            )
        ).hexdigest()
        self._events.append(
            LedgerEvent(
                event_id=event_id,
                event_date=date,
                kind=kind,
                cash_delta=float(cash_delta),
                reserved_cash_delta=float(reserved_cash_delta),
                quantity_delta=float(quantity_delta),
                cost_basis_delta=float(cost_basis_delta),
                realized_pnl_delta=float(realized_pnl_delta),
                dividend_income_delta=float(dividend_income_delta),
                source_fingerprint=source_fingerprint,
                order_id=order_id,
                fill_id=fill_id,
                position_id=position_id,
                action_id=action_id,
            )
        )
        self._last_event_date = date
        self._assert_invariants()

    def _assert_invariants(self) -> None:
        """Reconcile live balances and positions against the complete journal."""
        reservation_total = sum(self._reservations.values(), _ZERO)
        position_quantity = sum(
            (value.quantity for value in self._positions.values()),
            _ZERO,
        )
        position_cost_basis = sum(
            (value.cost_basis for value in self._positions.values()),
            _ZERO,
        )
        journal_cash = self._initial_capital + sum(
            (_decimal(value.cash_delta) for value in self._events),
            _ZERO,
        )
        journal_reserved = sum(
            (_decimal(value.reserved_cash_delta) for value in self._events),
            _ZERO,
        )
        journal_quantity = sum(
            (_decimal(value.quantity_delta) for value in self._events),
            _ZERO,
        )
        journal_cost_basis = sum(
            (_decimal(value.cost_basis_delta) for value in self._events),
            _ZERO,
        )
        journal_realized = sum(
            (_decimal(value.realized_pnl_delta) for value in self._events),
            _ZERO,
        )
        journal_dividends = sum(
            (_decimal(value.dividend_income_delta) for value in self._events),
            _ZERO,
        )
        comparisons = (
            (self._cash, journal_cash, "cash"),
            (reservation_total, journal_reserved, "reserved cash"),
            (position_quantity, journal_quantity, "position quantity"),
            (position_cost_basis, journal_cost_basis, "cost basis"),
            (self._realized_pnl, journal_realized, "realized P&L"),
            (self._dividend_income, journal_dividends, "dividend income"),
        )
        for observed, expected, name in comparisons:
            if not _close(float(observed), float(expected)):
                raise LedgerError(f"Journal does not reconcile {name}.")
        if (
            self._cash < _ZERO
            or reservation_total < _ZERO
            or reservation_total > self._cash
            or self._cash - reservation_total < self._minimum_cash()
            or any(
                value.quantity <= _ZERO or value.cost_basis <= _ZERO
                for value in self._positions.values()
            )
        ):
            raise LedgerError("Live ledger state violates non-negative invariants.")


__all__ = [
    "CashReservation",
    "CorporateActionEvent",
    "CorporateActionKind",
    "InsufficientCashError",
    "LedgerError",
    "LedgerEvent",
    "LedgerEventKind",
    "LedgerPosition",
    "PortfolioLedger",
    "PortfolioLedgerSnapshot",
    "PositionAccountingError",
]
