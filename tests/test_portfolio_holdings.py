"""Tests for point-in-time holdings validation and NAV calculation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pandas as pd
import pytest

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    HoldingPosition,
    HoldingsSnapshot,
    PortfolioConfig,
    PortfolioConstraintConfig,
    PortfolioHoldingsValidator,
)


DATE = pd.Timestamp("2026-09-06")
SESSIONS = (
    pd.Timestamp("2026-09-02"),
    pd.Timestamp("2026-09-05"),
    DATE,
)


def _position(
    symbol: str,
    *,
    quantity: float,
    available: float | None = None,
    price: float,
) -> HoldingPosition:
    return HoldingPosition(
        symbol=symbol,
        quantity=quantity,
        available_quantity=quantity if available is None else available,
        average_cost=price * 0.9,
        reference_price=price,
        sector="Sector",
    )


def _snapshot(
    *,
    as_of_date: pd.Timestamp = DATE,
    cash: float = 100_000.0,
    positions: tuple[HoldingPosition, ...] = (),
) -> HoldingsSnapshot:
    return HoldingsSnapshot(
        snapshot_id=fingerprint("holdings-snapshot"),
        as_of_date=as_of_date,
        cash=cash,
        positions=positions,
    )


def test_validates_nav_cash_and_current_weights() -> None:
    snapshot = _snapshot(
        positions=(
            _position("BBB", quantity=100.0, price=1_000.0),
            _position("AAA", quantity=400.0, price=500.0),
        )
    )

    result = PortfolioHoldingsValidator().validate(
        snapshot,
        trading_date=DATE,
    )

    assert result.nav == 400_000.0
    assert result.cash == 100_000.0
    assert result.cash_weight == 0.25
    assert result.current_weights == (("AAA", 0.5), ("BBB", 0.25))
    assert result.age_sessions == 0
    assert result.cash_weight + sum(
        position.current_weight for position in result.positions
    ) == pytest.approx(1.0)


def test_snapshot_and_marked_results_are_immutable() -> None:
    snapshot = _snapshot(
        positions=(_position("AAA", quantity=10.0, price=1_000.0),)
    )
    result = PortfolioHoldingsValidator().validate(snapshot, trading_date=DATE)

    with pytest.raises(FrozenInstanceError):
        snapshot.cash = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.nav = 0.0  # type: ignore[misc]


def test_one_session_old_snapshot_is_accepted_with_explicit_calendar() -> None:
    snapshot = _snapshot(as_of_date=SESSIONS[-2])

    result = PortfolioHoldingsValidator().validate(
        snapshot,
        trading_date=DATE,
        trading_sessions=SESSIONS,
    )

    assert result.age_sessions == 1


def test_stale_snapshot_is_rejected_by_configured_session_age() -> None:
    snapshot = _snapshot(as_of_date=SESSIONS[0])

    with pytest.raises(ArtifactContractError, match="2 trading sessions old"):
        PortfolioHoldingsValidator().validate(
            snapshot,
            trading_date=DATE,
            trading_sessions=SESSIONS,
        )


def test_stale_validation_never_approximates_calendar_days() -> None:
    snapshot = _snapshot(as_of_date=SESSIONS[-2])

    with pytest.raises(ArtifactContractError, match="explicit trading calendar"):
        PortfolioHoldingsValidator().validate(snapshot, trading_date=DATE)

    with pytest.raises(ArtifactContractError, match="must exist"):
        PortfolioHoldingsValidator().validate(
            snapshot,
            trading_date=DATE,
            trading_sessions=(SESSIONS[0], DATE),
        )


def test_future_snapshot_is_rejected() -> None:
    snapshot = _snapshot(as_of_date=pd.Timestamp("2026-09-07"))

    with pytest.raises(ArtifactContractError, match="cannot be later"):
        PortfolioHoldingsValidator().validate(snapshot, trading_date=DATE)


def test_fractional_quantities_follow_portfolio_policy() -> None:
    snapshot = _snapshot(
        positions=(_position("AAA", quantity=10.5, price=1_000.0),)
    )
    with pytest.raises(ArtifactContractError, match="fractional"):
        PortfolioHoldingsValidator().validate(snapshot, trading_date=DATE)

    fractional = replace(
        PortfolioConfig(),
        constraints=replace(
            PortfolioConfig().constraints,
            allow_fractional_shares=True,
        ),
    )
    result = PortfolioHoldingsValidator(fractional).validate(
        snapshot,
        trading_date=DATE,
    )
    assert result.positions[0].market_value == 10_500.0


def test_zero_nav_and_zero_quantity_positions_are_rejected() -> None:
    with pytest.raises(ArtifactContractError, match="NAV"):
        PortfolioHoldingsValidator().validate(
            _snapshot(cash=0.0),
            trading_date=DATE,
        )

    zero_position = _position("AAA", quantity=0.0, price=1_000.0)
    with pytest.raises(ArtifactContractError, match="invalid quantities"):
        PortfolioHoldingsValidator().validate(
            _snapshot(positions=(zero_position,)),
            trading_date=DATE,
        )


def test_mutated_quantity_or_reference_price_is_detected() -> None:
    position = _position("AAA", quantity=10.0, price=1_000.0)
    snapshot = _snapshot(positions=(position,))
    object.__setattr__(position, "reference_price", float("inf"))

    with pytest.raises(ArtifactContractError, match="non-finite"):
        PortfolioHoldingsValidator().validate(snapshot, trading_date=DATE)


def test_custom_zero_age_policy_requires_same_session_snapshot() -> None:
    config = replace(
        PortfolioConfig(),
        constraints=PortfolioConstraintConfig(maximum_holdings_age_sessions=0),
    )
    snapshot = _snapshot(as_of_date=SESSIONS[-2])

    with pytest.raises(ArtifactContractError, match="maximum permitted age is 0"):
        PortfolioHoldingsValidator(config).validate(
            snapshot,
            trading_date=DATE,
            trading_sessions=SESSIONS,
        )
