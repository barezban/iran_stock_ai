"""Point-in-time holdings validation and deterministic NAV calculation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError

from .configuration import PortfolioConfig
from .contracts import (
    HoldingPosition,
    HoldingsSnapshot,
    HoldingsValidationResult,
    MarkedHolding,
)


def _date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError(f"{name} must be a timezone-naive normalized date.")
    return result


class PortfolioHoldingsValidator:
    """Validate one immutable holdings snapshot for a prediction session."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def validate(
        self,
        snapshot: HoldingsSnapshot,
        *,
        trading_date: pd.Timestamp | str,
        trading_sessions: Sequence[pd.Timestamp | str] | None = None,
    ) -> HoldingsValidationResult:
        """Mark positions and reject stale or internally inconsistent state.

        ``trading_sessions`` is mandatory whenever the snapshot predates the
        prediction date. Calendar-day approximations are deliberately rejected.
        """
        if not isinstance(snapshot, HoldingsSnapshot):
            raise TypeError("snapshot must be HoldingsSnapshot.")
        date = _date(trading_date, "trading_date")
        self._validate_snapshot_integrity(snapshot)
        age = self._age_in_sessions(
            snapshot.as_of_date,
            date,
            trading_sessions=trading_sessions,
        )
        maximum_age = self.config.constraints.maximum_holdings_age_sessions
        if age > maximum_age:
            raise ArtifactContractError(
                f"Holdings snapshot is {age} trading sessions old; "
                f"maximum permitted age is {maximum_age}."
            )

        values = tuple(position.market_value for position in snapshot.positions)
        nav = snapshot.cash + sum(values)
        if not math.isfinite(nav) or nav <= 0.0:
            raise ArtifactContractError("Holdings NAV must be finite and positive.")
        positions = tuple(
            MarkedHolding(
                position=position,
                market_value=market_value,
                current_weight=market_value / nav,
            )
            for position, market_value in zip(
                snapshot.positions,
                values,
                strict=True,
            )
        )
        return HoldingsValidationResult(
            snapshot=snapshot,
            trading_date=date,
            age_sessions=age,
            nav=nav,
            cash=snapshot.cash,
            cash_weight=snapshot.cash / nav,
            positions=positions,
        )

    def _validate_snapshot_integrity(self, snapshot: HoldingsSnapshot) -> None:
        if (
            not isinstance(snapshot.cash, (int, float))
            or isinstance(snapshot.cash, bool)
            or not math.isfinite(float(snapshot.cash))
            or snapshot.cash < 0.0
        ):
            raise ArtifactContractError(
                "Holdings snapshot cash must be finite and non-negative."
            )
        if _date(snapshot.as_of_date, "holdings as_of_date") != snapshot.as_of_date:
            raise ArtifactContractError("Holdings snapshot date is not normalized.")
        positions = snapshot.positions
        if any(not isinstance(value, HoldingPosition) for value in positions):
            raise ArtifactContractError(
                "Holdings snapshot contains an invalid position contract."
            )
        symbols = tuple(value.symbol for value in positions)
        if tuple(sorted(symbols)) != symbols or len(symbols) != len(set(symbols)):
            raise ArtifactContractError(
                "Holdings positions must be unique and sorted by symbol."
            )
        expected_position_fingerprints: list[str] = []
        for position in positions:
            values = (
                position.quantity,
                position.available_quantity,
                position.average_cost,
                position.reference_price,
            )
            if any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                for value in values
            ):
                raise ArtifactContractError(
                    f"Holding {position.symbol!r} contains a non-finite quantity or price."
                )
            if (
                position.quantity <= 0.0
                or position.available_quantity < 0.0
                or position.available_quantity > position.quantity
                or position.average_cost < 0.0
                or position.reference_price <= 0.0
            ):
                raise ArtifactContractError(
                    f"Holding {position.symbol!r} has invalid quantities or prices."
                )
            if not self.config.constraints.allow_fractional_shares and (
                not float(position.quantity).is_integer()
                or not float(position.available_quantity).is_integer()
            ):
                raise ArtifactContractError(
                    f"Holding {position.symbol!r} has fractional share quantities."
                )
            market_value = position.quantity * position.reference_price
            if not math.isfinite(market_value):
                raise ArtifactContractError(
                    f"Holding {position.symbol!r} has a non-finite market value."
                )
            expected = fingerprint(
                {
                    "symbol": position.symbol,
                    "quantity": float(position.quantity),
                    "available_quantity": float(position.available_quantity),
                    "average_cost": float(position.average_cost),
                    "reference_price": float(position.reference_price),
                    "sector": position.sector,
                    "tradable": position.tradable,
                }
            )
            if expected != position.data_fingerprint:
                raise ArtifactContractError(
                    f"Holding {position.symbol!r} changed after snapshot creation."
                )
            expected_position_fingerprints.append(expected)
        expected_snapshot = fingerprint(
            {
                "snapshot_id": snapshot.snapshot_id,
                "date": snapshot.as_of_date,
                "cash": float(snapshot.cash),
                "currency": snapshot.currency,
                "positions": tuple(expected_position_fingerprints),
            }
        )
        if expected_snapshot != snapshot.data_fingerprint:
            raise ArtifactContractError(
                "Holdings snapshot changed after its immutable identity was created."
            )

    @staticmethod
    def _age_in_sessions(
        snapshot_date: pd.Timestamp,
        trading_date: pd.Timestamp,
        *,
        trading_sessions: Sequence[pd.Timestamp | str] | None,
    ) -> int:
        if snapshot_date > trading_date:
            raise ArtifactContractError(
                "Holdings snapshot cannot be later than the prediction trading date."
            )
        if snapshot_date == trading_date:
            if trading_sessions is not None:
                sessions = PortfolioHoldingsValidator._sessions(trading_sessions)
                if trading_date not in sessions:
                    raise ArtifactContractError(
                        "Prediction trading date is absent from the supplied calendar."
                    )
            return 0
        if trading_sessions is None:
            raise ArtifactContractError(
                "An explicit trading calendar is required to validate stale holdings."
            )
        sessions = PortfolioHoldingsValidator._sessions(trading_sessions)
        if snapshot_date not in sessions or trading_date not in sessions:
            raise ArtifactContractError(
                "Holdings and prediction dates must exist in the supplied calendar."
            )
        return sum(snapshot_date < session <= trading_date for session in sessions)

    @staticmethod
    def _sessions(
        values: Sequence[pd.Timestamp | str],
    ) -> tuple[pd.Timestamp, ...]:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError("trading_sessions must be a date sequence.")
        sessions = tuple(_date(value, "trading session") for value in values)
        if not sessions or tuple(sorted(set(sessions))) != sessions:
            raise ValueError(
                "trading_sessions must contain unique, strictly increasing dates."
            )
        return sessions


HoldingsValidator = PortfolioHoldingsValidator


__all__ = ["HoldingsValidator", "PortfolioHoldingsValidator"]
