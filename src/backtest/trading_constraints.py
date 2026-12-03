"""Conservative daily-bar trading constraints for simulated executions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np
import pandas as pd

from config.constants import HIGH, LOW, VALUE, VOLUME
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError

from .configuration import BacktestConfig
from .market_data import (
    HAS_CORPORATE_ACTION,
    IS_LISTED,
    IS_OBSERVED,
    IS_PRICE_ADJUSTED,
    IS_SUSPENDED,
    IS_TRADABLE,
    LOWER_PRICE_LIMIT,
    UPPER_PRICE_LIMIT,
)
from .transaction_costs import TransactionSide


class ExecutionOrderLike(Protocol):
    """Structural order fields consumed by the constraint evaluator."""

    symbol: str
    side: TransactionSide
    remaining_quantity: float
    price_column: str


class ConstraintReason(StrEnum):
    """Auditable reason for an execution-capacity decision."""

    ELIGIBLE = "eligible"
    NOT_LISTED = "not_listed"
    NOT_OBSERVED = "not_observed"
    SUSPENDED = "suspended"
    NOT_TRADABLE = "not_tradable"
    UNADJUSTED_CORPORATE_ACTION = "unadjusted_corporate_action"
    INVALID_REFERENCE_PRICE = "invalid_reference_price"
    PRICE_OUTSIDE_LIMITS = "price_outside_limits"
    LOCKED_UPPER_LIMIT_QUEUE = "locked_upper_limit_queue"
    LOCKED_LOWER_LIMIT_QUEUE = "locked_lower_limit_queue"
    INSUFFICIENT_LIQUIDITY_HISTORY = "insufficient_liquidity_history"
    BELOW_MINIMUM_AVERAGE_VOLUME = "below_minimum_average_volume"
    BELOW_MINIMUM_AVERAGE_VALUE = "below_minimum_average_value"
    NO_PARTICIPATION_CAPACITY = "no_participation_capacity"
    PARTIAL_FILL_DISABLED = "partial_fill_disabled"
    BELOW_MINIMUM_FILL_FRACTION = "below_minimum_fill_fraction"
    SLIPPAGE_EXCEEDS_PRICE_LIMIT = "slippage_exceeds_price_limit"
    TRANSACTION_COST_REJECTED = "transaction_cost_rejected"


def _finite_nonnegative(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return normalized


@dataclass(frozen=True, slots=True)
class TradingConstraintDecision:
    """One point-in-time fill-capacity decision before transaction costs."""

    executable: bool
    reason: ConstraintReason | str
    reference_price: float | None
    requested_quantity: float
    available_quantity: float
    proposed_fill_quantity: float
    volume_capacity: float
    value_capacity: float
    trailing_observations: int
    trailing_average_volume: float
    trailing_average_value: float
    lower_price_limit: float | None
    upper_price_limit: float | None
    queue_locked: bool = False
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.executable, bool):
            raise TypeError("executable must be boolean.")
        try:
            reason = ConstraintReason(self.reason)
        except (TypeError, ValueError) as error:
            raise ValueError("reason is unsupported.") from error
        if not isinstance(self.queue_locked, bool):
            raise TypeError("queue_locked must be boolean.")
        requested = _finite_nonnegative(
            self.requested_quantity,
            "requested_quantity",
        )
        if requested <= 0.0:
            raise ValueError("requested_quantity must be greater than zero.")
        values = {
            name: _finite_nonnegative(getattr(self, name), name)
            for name in (
                "available_quantity",
                "proposed_fill_quantity",
                "volume_capacity",
                "value_capacity",
                "trailing_average_volume",
                "trailing_average_value",
            )
        }
        if (
            not isinstance(self.trailing_observations, int)
            or isinstance(self.trailing_observations, bool)
            or self.trailing_observations < 0
        ):
            raise ValueError("trailing_observations must be a non-negative integer.")
        optional_prices: dict[str, float | None] = {}
        for name in (
            "reference_price",
            "lower_price_limit",
            "upper_price_limit",
        ):
            raw = getattr(self, name)
            if raw is None:
                optional_prices[name] = None
                continue
            normalized = _finite_nonnegative(raw, name)
            if normalized <= 0.0:
                raise ValueError(f"{name} must be greater than zero when present.")
            optional_prices[name] = normalized
        if values["proposed_fill_quantity"] > min(
            requested,
            values["available_quantity"],
        ) + 1e-9:
            raise ValueError("proposed_fill_quantity exceeds available capacity.")
        if self.executable != (values["proposed_fill_quantity"] > 0.0):
            raise ValueError("executable differs from proposed_fill_quantity.")
        if self.executable and reason is not ConstraintReason.ELIGIBLE:
            raise ValueError("Executable decisions must use reason='eligible'.")
        if not self.executable and reason is ConstraintReason.ELIGIBLE:
            raise ValueError("Blocked decisions require a non-eligible reason.")
        lower = optional_prices["lower_price_limit"]
        upper = optional_prices["upper_price_limit"]
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("lower_price_limit cannot exceed upper_price_limit.")
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "requested_quantity", requested)
        for name, value in values.items():
            object.__setattr__(self, name, value)
        for name, value in optional_prices.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "executable": self.executable,
                    "reason": reason.value,
                    "reference_price": optional_prices["reference_price"],
                    "requested": requested,
                    "capacity": values,
                    "history": self.trailing_observations,
                    "limits": (lower, upper),
                    "queue_locked": self.queue_locked,
                }
            ),
        )


class TradingConstraintEvaluator:
    """Evaluate suspension, limits, history, and shared daily capacity."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")

    def evaluate(
        self,
        order: ExecutionOrderLike,
        market_row: pd.Series,
        trailing_rows: pd.DataFrame,
        *,
        consumed_volume: float = 0.0,
        consumed_value: float = 0.0,
        reference_price_override: float | None = None,
    ) -> TradingConstraintDecision:
        """Return the maximum conservative fill available to one order."""
        if not isinstance(market_row, pd.Series):
            raise TypeError("market_row must be a Series.")
        if not isinstance(trailing_rows, pd.DataFrame):
            raise TypeError("trailing_rows must be a DataFrame.")
        consumed_volume = _finite_nonnegative(consumed_volume, "consumed_volume")
        consumed_value = _finite_nonnegative(consumed_value, "consumed_value")
        requested = _finite_nonnegative(
            order.remaining_quantity,
            "remaining_quantity",
        )
        if requested <= 0.0:
            raise ValueError("remaining_quantity must be greater than zero.")

        history = self._liquidity_history(trailing_rows)
        averages = self._averages(history)
        lower = self._optional_price(market_row.get(LOWER_PRICE_LIMIT))
        upper = self._optional_price(market_row.get(UPPER_PRICE_LIMIT))
        common = {
            "requested_quantity": requested,
            "trailing_observations": len(history),
            "trailing_average_volume": averages[0],
            "trailing_average_value": averages[1],
            "lower_price_limit": lower,
            "upper_price_limit": upper,
        }

        def blocked(
            reason: ConstraintReason,
            *,
            reference_price: float | None = None,
            queue_locked: bool = False,
            volume_capacity: float = 0.0,
            value_capacity: float = 0.0,
            available_quantity: float = 0.0,
        ) -> TradingConstraintDecision:
            return TradingConstraintDecision(
                executable=False,
                reason=reason,
                reference_price=reference_price,
                available_quantity=available_quantity,
                proposed_fill_quantity=0.0,
                volume_capacity=volume_capacity,
                value_capacity=value_capacity,
                queue_locked=queue_locked,
                **common,
            )

        if not self._flag(market_row, IS_LISTED):
            return blocked(ConstraintReason.NOT_LISTED)
        if not self._flag(market_row, IS_OBSERVED):
            return blocked(ConstraintReason.NOT_OBSERVED)
        if self._flag(market_row, IS_SUSPENDED):
            return blocked(ConstraintReason.SUSPENDED)
        tradability = market_row.get(IS_TRADABLE)
        if pd.isna(tradability):
            if self.config.constraints.require_explicit_tradability:
                return blocked(ConstraintReason.NOT_TRADABLE)
        elif not bool(tradability):
            return blocked(ConstraintReason.NOT_TRADABLE)
        if (
            self.config.constraints.corporate_action_policy == "reject_unadjusted"
            and self._flag(market_row, HAS_CORPORATE_ACTION)
            and not self._flag(market_row, IS_PRICE_ADJUSTED)
        ):
            return blocked(ConstraintReason.UNADJUSTED_CORPORATE_ACTION)

        reference_price = self._optional_price(
            market_row.get(order.price_column)
            if reference_price_override is None
            else reference_price_override
        )
        if reference_price is None:
            return blocked(ConstraintReason.INVALID_REFERENCE_PRICE)
        if lower is None or upper is None or not (
            lower <= reference_price <= upper
        ):
            return blocked(
                ConstraintReason.PRICE_OUTSIDE_LIMITS,
                reference_price=reference_price,
            )
        queue_reason = self._locked_queue_reason(
            order.side,
            market_row,
            lower,
            upper,
        )
        if queue_reason is not None:
            return blocked(
                queue_reason,
                reference_price=reference_price,
                queue_locked=queue_reason
                in (
                    ConstraintReason.LOCKED_UPPER_LIMIT_QUEUE,
                    ConstraintReason.LOCKED_LOWER_LIMIT_QUEUE,
                ),
            )
        liquidity = self.config.liquidity
        if len(history) < liquidity.minimum_history_sessions:
            return blocked(
                ConstraintReason.INSUFFICIENT_LIQUIDITY_HISTORY,
                reference_price=reference_price,
            )
        if averages[0] < liquidity.minimum_average_daily_volume:
            return blocked(
                ConstraintReason.BELOW_MINIMUM_AVERAGE_VOLUME,
                reference_price=reference_price,
            )
        if averages[1] < liquidity.minimum_average_daily_value:
            return blocked(
                ConstraintReason.BELOW_MINIMUM_AVERAGE_VALUE,
                reference_price=reference_price,
            )
        session_volume = self._finite_market_value(market_row.get(VOLUME), VOLUME)
        session_value = self._finite_market_value(market_row.get(VALUE), VALUE)
        volume_capacity = max(
            session_volume * liquidity.maximum_volume_participation
            - consumed_volume,
            0.0,
        )
        remaining_value = max(
            session_value * liquidity.maximum_value_participation - consumed_value,
            0.0,
        )
        value_capacity = remaining_value / reference_price
        available = min(volume_capacity, value_capacity)
        available = self._round_capacity(available)
        if available <= 0.0:
            return blocked(
                ConstraintReason.NO_PARTICIPATION_CAPACITY,
                reference_price=reference_price,
                volume_capacity=volume_capacity,
                value_capacity=value_capacity,
            )
        proposed = min(requested, available)
        if proposed < requested and not self.config.execution.allow_partial_fills:
            return blocked(
                ConstraintReason.PARTIAL_FILL_DISABLED,
                reference_price=reference_price,
                volume_capacity=volume_capacity,
                value_capacity=value_capacity,
                available_quantity=available,
            )
        if proposed / requested < liquidity.minimum_fill_fraction:
            return blocked(
                ConstraintReason.BELOW_MINIMUM_FILL_FRACTION,
                reference_price=reference_price,
                volume_capacity=volume_capacity,
                value_capacity=value_capacity,
                available_quantity=available,
            )
        return TradingConstraintDecision(
            executable=True,
            reason=ConstraintReason.ELIGIBLE,
            reference_price=reference_price,
            requested_quantity=requested,
            available_quantity=available,
            proposed_fill_quantity=proposed,
            volume_capacity=volume_capacity,
            value_capacity=value_capacity,
            trailing_observations=len(history),
            trailing_average_volume=averages[0],
            trailing_average_value=averages[1],
            lower_price_limit=lower,
            upper_price_limit=upper,
        )

    def _liquidity_history(self, rows: pd.DataFrame) -> pd.DataFrame:
        required = (IS_OBSERVED, VOLUME, VALUE)
        missing = tuple(name for name in required if name not in rows)
        if missing:
            raise DataValidationError(
                f"Trailing market rows lack liquidity fields: {missing}."
            )
        history = rows.loc[rows[IS_OBSERVED].fillna(False), (VOLUME, VALUE)].tail(
            self.config.liquidity.lookback_sessions
        )
        numeric = history.apply(pd.to_numeric, errors="coerce")
        valid = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
        return numeric.loc[valid]

    @staticmethod
    def _averages(history: pd.DataFrame) -> tuple[float, float]:
        if history.empty:
            return 0.0, 0.0
        return float(history[VOLUME].mean()), float(history[VALUE].mean())

    def _round_capacity(self, value: float) -> float:
        portfolio = self.config.portfolio
        if portfolio.allow_fractional_shares:
            return value
        lot = portfolio.round_lot_size
        return float(math.floor(value / lot) * lot)

    @staticmethod
    def _flag(row: pd.Series, name: str) -> bool:
        value = row.get(name)
        return False if pd.isna(value) else bool(value)

    @staticmethod
    def _optional_price(value: object) -> float | None:
        if not isinstance(value, (int, float, np.number)) or isinstance(value, bool):
            return None
        normalized = float(value)
        if not math.isfinite(normalized) or normalized <= 0.0:
            return None
        return normalized

    @staticmethod
    def _finite_market_value(value: object, name: str) -> float:
        if not isinstance(value, (int, float, np.number)) or isinstance(value, bool):
            raise DataValidationError(f"Market {name} must be numeric.")
        normalized = float(value)
        if not math.isfinite(normalized) or normalized < 0.0:
            raise DataValidationError(
                f"Market {name} must be finite and non-negative."
            )
        return normalized

    @staticmethod
    def _locked_queue_reason(
        side: TransactionSide,
        row: pd.Series,
        lower: float,
        upper: float,
    ) -> ConstraintReason | None:
        high = TradingConstraintEvaluator._optional_price(row.get(HIGH))
        low = TradingConstraintEvaluator._optional_price(row.get(LOW))
        if high is None or low is None:
            return ConstraintReason.INVALID_REFERENCE_PRICE
        scale = max(abs(lower), abs(upper), 1.0)
        tolerance = np.finfo(np.float64).eps * scale * 32.0
        if (
            side is TransactionSide.BUY
            and low >= upper - tolerance
        ):
            return ConstraintReason.LOCKED_UPPER_LIMIT_QUEUE
        if (
            side is TransactionSide.SELL
            and high <= lower + tolerance
        ):
            return ConstraintReason.LOCKED_LOWER_LIMIT_QUEUE
        return None


__all__ = [
    "ConstraintReason",
    "TradingConstraintDecision",
    "TradingConstraintEvaluator",
]
