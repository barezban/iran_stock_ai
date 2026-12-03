"""Effective-dated, auditable transaction-cost calculations.

The model treats the supplied market price as an unaffected reference price.
Adverse slippage changes the execution price, while brokerage, exchange fees,
and taxes are explicit cash charges calculated from execution notional.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

import pandas as pd

from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint

from .configuration import TransactionCostConfig, TransactionCostSchedule


_BASIS_POINTS = Decimal("10000")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class TransactionSide(StrEnum):
    """Supported sides of an executed transaction."""

    BUY = "buy"
    SELL = "sell"


class TransactionExecutionEvent(StrEnum):
    """Execution event used to select a conservative slippage assumption."""

    GENERIC = "generic"
    ENTRY_OPEN = "entry_open"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TIMEOUT_CLOSE = "timeout_close"
    AFTER_CLOSE = "after_close"
    DELAYED_EXIT = "delayed_exit"


class TransactionCostError(ValueError):
    """Base error raised when a transaction cost cannot be calculated safely."""


class TransactionCostScheduleError(TransactionCostError):
    """Raised when an execution date has no unambiguous cost schedule."""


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


def _positive_finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero.")
    return normalized


def _nonnegative_finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return normalized


def _nonblank(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank.")
    return normalized


def _currency(value: str) -> str:
    normalized = _nonblank(value, "currency").upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise ValueError("currency must be a three-letter alphabetic code.")
    return normalized


def _sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _decimal(value: float) -> Decimal:
    return Decimal(str(value))


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-8)


@dataclass(frozen=True, slots=True)
class TransactionCostRequest:
    """Validated execution facts needed to price one transaction."""

    transaction_id: str
    execution_date: pd.Timestamp | str
    side: TransactionSide | str
    reference_price: float
    quantity: float
    currency: str = "IRR"
    execution_event: TransactionExecutionEvent | str = (
        TransactionExecutionEvent.GENERIC
    )
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        transaction_id = _nonblank(self.transaction_id, "transaction_id")
        date = _normalized_date(self.execution_date, "execution_date")
        try:
            side = TransactionSide(self.side)
        except (TypeError, ValueError) as error:
            raise ValueError("side must be 'buy' or 'sell'.") from error
        price = _positive_finite(self.reference_price, "reference_price")
        quantity = _positive_finite(self.quantity, "quantity")
        currency = _currency(self.currency)
        try:
            event = TransactionExecutionEvent(self.execution_event)
        except (TypeError, ValueError) as error:
            raise ValueError("execution_event is unsupported.") from error
        object.__setattr__(self, "transaction_id", transaction_id)
        object.__setattr__(self, "execution_date", date)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "reference_price", price)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "execution_event", event)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "transaction_id": transaction_id,
                    "execution_date": date,
                    "side": side.value,
                    "reference_price": price,
                    "quantity": quantity,
                    "currency": currency,
                    "execution_event": event.value,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class TransactionCostBreakdown:
    """Fully reconciled cash-flow and cost components for one transaction."""

    request: TransactionCostRequest
    schedule_name: str
    schedule_effective_from: pd.Timestamp | str
    schedule_effective_to: pd.Timestamp | str | None
    charged: bool
    brokerage_bps: float
    exchange_fee_bps: float
    tax_bps: float
    slippage_bps: float
    minimum_brokerage: float
    execution_price: float
    reference_notional: float
    execution_notional: float
    brokerage: float
    exchange_fees: float
    taxes: float
    slippage_cost: float
    explicit_cost: float
    total_cost: float
    effective_cost_bps: float
    net_cash_flow: float
    configuration_fingerprint: str
    schedule_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.request, TransactionCostRequest):
            raise TypeError("request must be TransactionCostRequest.")
        schedule_name = _nonblank(self.schedule_name, "schedule_name")
        start = _normalized_date(
            self.schedule_effective_from,
            "schedule_effective_from",
        )
        end = (
            None
            if self.schedule_effective_to is None
            else _normalized_date(
                self.schedule_effective_to,
                "schedule_effective_to",
            )
        )
        if end is not None and end < start:
            raise ValueError(
                "schedule_effective_to cannot precede schedule_effective_from."
            )
        if self.request.execution_date < start or (
            end is not None and self.request.execution_date > end
        ):
            raise ValueError("The selected schedule does not cover execution_date.")
        if not isinstance(self.charged, bool):
            raise TypeError("charged must be boolean.")
        rates = {
            name: _nonnegative_finite(getattr(self, name), name)
            for name in (
                "brokerage_bps",
                "exchange_fee_bps",
                "tax_bps",
                "slippage_bps",
            )
        }
        if rates["slippage_bps"] >= 10_000.0:
            raise ValueError("slippage_bps must be below 10,000.")
        if (
            rates["brokerage_bps"]
            + rates["exchange_fee_bps"]
            + rates["tax_bps"]
            >= 10_000.0
        ):
            raise ValueError(
                "Aggregate brokerage, fees and taxes must be below 10,000 bps."
            )
        minimum_brokerage = _nonnegative_finite(
            self.minimum_brokerage,
            "minimum_brokerage",
        )
        execution_price = _positive_finite(self.execution_price, "execution_price")
        values = {
            name: _nonnegative_finite(getattr(self, name), name)
            for name in (
                "reference_notional",
                "execution_notional",
                "brokerage",
                "exchange_fees",
                "taxes",
                "slippage_cost",
                "explicit_cost",
                "total_cost",
                "effective_cost_bps",
            )
        }
        if not isinstance(self.net_cash_flow, (int, float)) or isinstance(
            self.net_cash_flow,
            bool,
        ):
            raise TypeError("net_cash_flow must be numeric.")
        net_cash_flow = float(self.net_cash_flow)
        if not math.isfinite(net_cash_flow):
            raise ValueError("net_cash_flow must be finite.")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        schedule_fingerprint = _sha256(
            self.schedule_fingerprint,
            "schedule_fingerprint",
        )

        request = self.request
        expected_reference = request.reference_price * request.quantity
        slippage_multiplier = rates["slippage_bps"] / 10_000.0
        expected_execution_price = request.reference_price * (
            1.0 + slippage_multiplier
            if request.side is TransactionSide.BUY
            else 1.0 - slippage_multiplier
        )
        expected_execution = execution_price * request.quantity
        expected_slippage = (
            abs(execution_price - request.reference_price) * request.quantity
        )
        expected_explicit = (
            values["brokerage"] + values["exchange_fees"] + values["taxes"]
        )
        expected_brokerage = max(
            expected_execution * rates["brokerage_bps"] / 10_000.0,
            minimum_brokerage,
        )
        expected_exchange_fees = (
            expected_execution * rates["exchange_fee_bps"] / 10_000.0
        )
        expected_taxes = expected_execution * rates["tax_bps"] / 10_000.0
        expected_total = expected_explicit + values["slippage_cost"]
        expected_effective_bps = expected_total / expected_reference * 10_000.0
        expected_cash_flow = (
            -(expected_execution + expected_explicit)
            if request.side is TransactionSide.BUY
            else expected_execution - expected_explicit
        )
        reconciliations = (
            (execution_price, expected_execution_price, "execution_price"),
            (values["reference_notional"], expected_reference, "reference_notional"),
            (values["execution_notional"], expected_execution, "execution_notional"),
            (values["brokerage"], expected_brokerage, "brokerage"),
            (values["exchange_fees"], expected_exchange_fees, "exchange_fees"),
            (values["taxes"], expected_taxes, "taxes"),
            (values["slippage_cost"], expected_slippage, "slippage_cost"),
            (values["explicit_cost"], expected_explicit, "explicit_cost"),
            (values["total_cost"], expected_total, "total_cost"),
            (
                values["effective_cost_bps"],
                expected_effective_bps,
                "effective_cost_bps",
            ),
            (net_cash_flow, expected_cash_flow, "net_cash_flow"),
        )
        for observed, expected, name in reconciliations:
            if not _close(observed, expected):
                raise ValueError(f"{name} does not reconcile with its components.")
        if request.side is TransactionSide.BUY:
            if execution_price < request.reference_price:
                raise ValueError("Buy slippage cannot improve the execution price.")
            if net_cash_flow >= 0.0:
                raise ValueError("A buy must produce a negative net cash flow.")
        else:
            if execution_price > request.reference_price:
                raise ValueError("Sell slippage cannot improve the execution price.")
            if net_cash_flow <= 0.0:
                raise ValueError("A sell must produce a positive net cash flow.")
        if not self.charged and (
            any(value != 0.0 for value in rates.values())
            or any(
                values[name] != 0.0
                for name in (
                    "brokerage",
                    "exchange_fees",
                    "taxes",
                    "slippage_cost",
                    "explicit_cost",
                    "total_cost",
                    "effective_cost_bps",
                )
            )
            or execution_price != request.reference_price
            or minimum_brokerage != 0.0
        ):
            raise ValueError("An uncharged transaction must contain zero costs.")

        object.__setattr__(self, "schedule_name", schedule_name)
        object.__setattr__(self, "schedule_effective_from", start)
        object.__setattr__(self, "schedule_effective_to", end)
        object.__setattr__(self, "execution_price", execution_price)
        object.__setattr__(self, "minimum_brokerage", minimum_brokerage)
        for name, value in rates.items():
            object.__setattr__(self, name, value)
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "net_cash_flow", net_cash_flow)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(self, "schedule_fingerprint", schedule_fingerprint)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "request": request.data_fingerprint,
                    "schedule": schedule_fingerprint,
                    "configuration": configuration,
                    "charged": self.charged,
                    "rates": rates,
                    "minimum_brokerage": minimum_brokerage,
                    "execution_price": execution_price,
                    "reference_notional": values["reference_notional"],
                    "execution_notional": values["execution_notional"],
                    "costs": {
                        name: values[name]
                        for name in (
                            "brokerage",
                            "exchange_fees",
                            "taxes",
                            "slippage_cost",
                            "explicit_cost",
                            "total_cost",
                            "effective_cost_bps",
                        )
                    },
                    "net_cash_flow": net_cash_flow,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class TransactionCostBatch:
    """Reconciled aggregate of several transaction-cost calculations."""

    transactions: tuple[TransactionCostBreakdown, ...]
    reference_turnover: float
    execution_turnover: float
    explicit_cost: float
    slippage_cost: float
    total_cost: float
    net_cash_flow: float
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        transactions = tuple(self.transactions)
        if not transactions or any(
            not isinstance(value, TransactionCostBreakdown) for value in transactions
        ):
            raise ValueError(
                "transactions must contain TransactionCostBreakdown values."
            )
        identities = tuple(value.request.transaction_id for value in transactions)
        if len(identities) != len(set(identities)):
            raise ValueError("Transaction IDs must be unique within a batch.")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        if any(
            value.configuration_fingerprint != configuration for value in transactions
        ):
            raise ValueError("All batch transactions must use one configuration.")
        expected = {
            "reference_turnover": sum(
                value.reference_notional for value in transactions
            ),
            "execution_turnover": sum(
                value.execution_notional for value in transactions
            ),
            "explicit_cost": sum(value.explicit_cost for value in transactions),
            "slippage_cost": sum(value.slippage_cost for value in transactions),
            "total_cost": sum(value.total_cost for value in transactions),
            "net_cash_flow": sum(value.net_cash_flow for value in transactions),
        }
        normalized: dict[str, float] = {}
        for name, expected_value in expected.items():
            observed = getattr(self, name)
            if not isinstance(observed, (int, float)) or isinstance(observed, bool):
                raise TypeError(f"{name} must be numeric.")
            normalized[name] = float(observed)
            if not math.isfinite(normalized[name]) or not _close(
                normalized[name],
                expected_value,
            ):
                raise ValueError(f"{name} does not reconcile with transactions.")
        object.__setattr__(self, "transactions", transactions)
        for name, value in normalized.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "transactions": tuple(
                        value.data_fingerprint for value in transactions
                    ),
                    "totals": normalized,
                    "configuration": configuration,
                }
            ),
        )


class TransactionCostModel:
    """Apply the cost schedule active on each transaction's execution date."""

    def __init__(
        self,
        config: TransactionCostConfig | None = None,
        *,
        currency: str = "IRR",
    ) -> None:
        self.config = config or TransactionCostConfig()
        if not isinstance(self.config, TransactionCostConfig):
            raise TypeError("config must be TransactionCostConfig.")
        self.currency = _currency(currency)
        self.configuration_fingerprint = configuration_fingerprint(self.config)

    def resolve_schedule(
        self,
        execution_date: pd.Timestamp | str,
    ) -> TransactionCostSchedule:
        """Return the sole schedule covering an execution date, inclusively."""
        date = _normalized_date(execution_date, "execution_date")
        matches = tuple(
            schedule
            for schedule in self.config.schedules
            if schedule.effective_from <= date
            and (schedule.effective_to is None or date <= schedule.effective_to)
        )
        if not matches:
            raise TransactionCostScheduleError(
                f"No transaction-cost schedule covers {date.date().isoformat()}."
            )
        if len(matches) != 1:
            raise TransactionCostScheduleError(
                f"Multiple transaction-cost schedules cover {date.date().isoformat()}."
            )
        return matches[0]

    def calculate(
        self,
        request: TransactionCostRequest,
    ) -> TransactionCostBreakdown:
        """Calculate one deterministic, side-aware transaction cash flow."""
        if not isinstance(request, TransactionCostRequest):
            raise TypeError("request must be TransactionCostRequest.")
        if request.currency != self.currency:
            raise TransactionCostError(
                f"Request currency {request.currency!r} differs from model currency "
                f"{self.currency!r}."
            )
        schedule = self.resolve_schedule(request.execution_date)
        is_buy = request.side is TransactionSide.BUY
        charged = (
            self.config.charge_entry_costs
            if is_buy
            else self.config.charge_exit_costs
        )
        if charged:
            brokerage_bps = (
                schedule.buy_brokerage_bps
                if is_buy
                else schedule.sell_brokerage_bps
            )
            exchange_fee_bps = (
                schedule.buy_exchange_fee_bps
                if is_buy
                else schedule.sell_exchange_fee_bps
            )
            tax_bps = schedule.buy_tax_bps if is_buy else schedule.sell_tax_bps
            slippage_bps = self._slippage_bps(request, schedule)
        else:
            brokerage_bps = 0.0
            exchange_fee_bps = 0.0
            tax_bps = 0.0
            slippage_bps = 0.0

        reference_price = _decimal(request.reference_price)
        quantity = _decimal(request.quantity)
        slippage_rate = _decimal(slippage_bps) / _BASIS_POINTS
        execution_price = reference_price * (
            Decimal("1") + slippage_rate
            if is_buy
            else Decimal("1") - slippage_rate
        )
        reference_notional = reference_price * quantity
        execution_notional = execution_price * quantity
        if charged:
            brokerage = max(
                execution_notional * _decimal(brokerage_bps) / _BASIS_POINTS,
                _decimal(schedule.minimum_brokerage),
            )
            exchange_fees = (
                execution_notional * _decimal(exchange_fee_bps) / _BASIS_POINTS
            )
            taxes = execution_notional * _decimal(tax_bps) / _BASIS_POINTS
        else:
            brokerage = Decimal("0")
            exchange_fees = Decimal("0")
            taxes = Decimal("0")
        slippage_cost = abs(execution_price - reference_price) * quantity
        explicit_cost = brokerage + exchange_fees + taxes
        total_cost = explicit_cost + slippage_cost
        effective_cost_bps = total_cost / reference_notional * _BASIS_POINTS
        net_cash_flow = (
            -(execution_notional + explicit_cost)
            if is_buy
            else execution_notional - explicit_cost
        )
        if not is_buy and net_cash_flow <= 0:
            raise TransactionCostError(
                "Sell-side costs consume all execution proceeds; review the schedule "
                "or transaction size."
            )

        return TransactionCostBreakdown(
            request=request,
            schedule_name=schedule.name,
            schedule_effective_from=schedule.effective_from,
            schedule_effective_to=schedule.effective_to,
            charged=charged,
            brokerage_bps=brokerage_bps,
            exchange_fee_bps=exchange_fee_bps,
            tax_bps=tax_bps,
            slippage_bps=slippage_bps,
            minimum_brokerage=(
                schedule.minimum_brokerage if charged else 0.0
            ),
            execution_price=float(execution_price),
            reference_notional=float(reference_notional),
            execution_notional=float(execution_notional),
            brokerage=float(brokerage),
            exchange_fees=float(exchange_fees),
            taxes=float(taxes),
            slippage_cost=float(slippage_cost),
            explicit_cost=float(explicit_cost),
            total_cost=float(total_cost),
            effective_cost_bps=float(effective_cost_bps),
            net_cash_flow=float(net_cash_flow),
            configuration_fingerprint=self.configuration_fingerprint,
            schedule_fingerprint=configuration_fingerprint(schedule),
        )

    @staticmethod
    def _slippage_bps(
        request: TransactionCostRequest,
        schedule: TransactionCostSchedule,
    ) -> float:
        if request.side is TransactionSide.BUY:
            return schedule.buy_slippage_bps
        overrides = {
            TransactionExecutionEvent.STOP_LOSS: (
                schedule.stop_loss_sell_slippage_bps
            ),
            TransactionExecutionEvent.TAKE_PROFIT: (
                schedule.take_profit_sell_slippage_bps
            ),
            TransactionExecutionEvent.TIMEOUT_CLOSE: (
                schedule.timeout_sell_slippage_bps
            ),
            TransactionExecutionEvent.DELAYED_EXIT: (
                schedule.delayed_exit_sell_slippage_bps
            ),
        }
        override = overrides.get(request.execution_event)
        return schedule.sell_slippage_bps if override is None else override

    def calculate_many(
        self,
        requests: tuple[TransactionCostRequest, ...],
    ) -> TransactionCostBatch:
        """Calculate and reconcile a non-empty transaction batch in input order."""
        requests = tuple(requests)
        if not requests:
            raise ValueError("requests cannot be empty.")
        transactions = tuple(self.calculate(request) for request in requests)
        return TransactionCostBatch(
            transactions=transactions,
            reference_turnover=sum(
                value.reference_notional for value in transactions
            ),
            execution_turnover=sum(
                value.execution_notional for value in transactions
            ),
            explicit_cost=sum(value.explicit_cost for value in transactions),
            slippage_cost=sum(value.slippage_cost for value in transactions),
            total_cost=sum(value.total_cost for value in transactions),
            net_cash_flow=sum(value.net_cash_flow for value in transactions),
            configuration_fingerprint=self.configuration_fingerprint,
        )


__all__ = [
    "TransactionCostBatch",
    "TransactionCostBreakdown",
    "TransactionCostError",
    "TransactionExecutionEvent",
    "TransactionCostModel",
    "TransactionCostRequest",
    "TransactionCostScheduleError",
    "TransactionSide",
]
