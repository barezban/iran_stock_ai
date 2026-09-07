"""Deterministic, non-executable order-intent generation."""

from __future__ import annotations

import math
from enum import StrEnum

from src.core.exceptions import ArtifactContractError

from .configuration import PortfolioConfig
from .contracts import (
    HoldingPosition,
    HoldingsValidationResult,
    OrderIntent,
    OrderIntentResult,
    OrderSide,
    PortfolioAllocation,
    PortfolioOptimizationResult,
)


class OrderIntentReason(StrEnum):
    """Machine-readable reasons attached to proposed trades."""

    PORTFOLIO_REBALANCE = "PORTFOLIO_REBALANCE"
    TARGET_WEIGHT_INCREASE = "TARGET_WEIGHT_INCREASE"
    TARGET_WEIGHT_DECREASE = "TARGET_WEIGHT_DECREASE"
    LOT_SIZE_ADJUSTED = "LOT_SIZE_ADJUSTED"
    CAPACITY_LIMITED = "CAPACITY_LIMITED"
    AVAILABLE_QUANTITY_LIMITED = "AVAILABLE_QUANTITY_LIMITED"


class PortfolioOrderIntentBuilder:
    """Convert optimized target weights into safe proposed quantity changes.

    This boundary never submits an order.  It independently reapplies execution
    granularity, minimum-notional, capacity, sell-availability, and cash-reserve
    rules before returning immutable intent contracts.
    """

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def build(
        self,
        optimization: PortfolioOptimizationResult,
        holdings: HoldingsValidationResult,
    ) -> OrderIntentResult:
        """Build deterministic proposed trades for one optimization result."""
        self._validate_inputs(optimization, holdings)
        holding_by_symbol = {
            value.symbol: value.position for value in holdings.positions
        }
        intents: list[OrderIntent] = []
        for allocation in optimization.allocations:
            intent = self._build_one(
                allocation,
                holding_by_symbol.get(allocation.symbol),
                optimization,
            )
            if intent is not None:
                intents.append(intent)
        self._validate_aggregate(intents, holdings)
        return OrderIntentResult(
            lineage=optimization.lineage,
            optimization_fingerprint=optimization.data_fingerprint,
            intents=tuple(intents),
        )

    def _validate_inputs(
        self,
        optimization: PortfolioOptimizationResult,
        holdings: HoldingsValidationResult,
    ) -> None:
        if not isinstance(optimization, PortfolioOptimizationResult):
            raise TypeError("optimization must be PortfolioOptimizationResult.")
        if not isinstance(holdings, HoldingsValidationResult):
            raise TypeError("holdings must be HoldingsValidationResult.")
        lineage = optimization.lineage
        if lineage.configuration_fingerprint != self.config.configuration_fingerprint:
            raise ArtifactContractError(
                "Optimization uses a different portfolio configuration."
            )
        if (
            holdings.trading_date != lineage.trading_date
            or holdings.snapshot.snapshot_id != lineage.holdings_snapshot_id
            or holdings.snapshot.data_fingerprint != lineage.holdings_data_fingerprint
        ):
            raise ArtifactContractError(
                "Validated holdings differ from order-intent lineage."
            )
        if not math.isclose(
            optimization.portfolio_value,
            holdings.nav,
            rel_tol=1e-12,
            abs_tol=1e-9,
        ) or not math.isclose(
            optimization.cash_before,
            holdings.cash,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ArtifactContractError(
                "Optimization capital differs from validated holdings."
            )
        allocations = {value.symbol: value for value in optimization.allocations}
        holdings_symbols = {value.symbol for value in holdings.positions}
        if not holdings_symbols.issubset(allocations):
            raise ArtifactContractError(
                "Optimization omitted one or more existing holdings."
            )
        for symbol, allocation in allocations.items():
            marked = next(
                (value for value in holdings.positions if value.symbol == symbol),
                None,
            )
            expected_quantity = 0.0 if marked is None else marked.position.quantity
            expected_weight = 0.0 if marked is None else marked.current_weight
            if not math.isclose(
                allocation.current_quantity,
                expected_quantity,
                rel_tol=0.0,
                abs_tol=1e-9,
            ) or not math.isclose(
                allocation.current_weight,
                expected_weight,
                rel_tol=0.0,
                abs_tol=1e-10,
            ):
                raise ArtifactContractError(
                    f"Optimization current position differs for {symbol!r}."
                )
            if marked is not None and not math.isclose(
                allocation.reference_price,
                marked.position.reference_price,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ArtifactContractError(
                    f"Optimization reference price differs for {symbol!r}."
                )
            implied_target = (
                allocation.target_weight
                * optimization.portfolio_value
                / allocation.reference_price
            )
            if not math.isclose(
                implied_target,
                allocation.target_quantity,
                rel_tol=1e-9,
                abs_tol=1e-8,
            ):
                raise ArtifactContractError(
                    f"Optimization target weight and quantity differ for {symbol!r}."
                )

    def _build_one(
        self,
        allocation: PortfolioAllocation,
        position: HoldingPosition | None,
        optimization: PortfolioOptimizationResult,
    ) -> OrderIntent | None:
        current_quantity = allocation.current_quantity
        desired_quantity = (
            allocation.target_weight
            * optimization.portfolio_value
            / allocation.reference_price
        )
        raw_delta = desired_quantity - current_quantity
        tolerance = max(self.config.objective.solver_tolerance, 1e-12)
        if math.isclose(raw_delta, 0.0, rel_tol=0.0, abs_tol=tolerance):
            return None
        side = OrderSide.BUY if raw_delta > 0.0 else OrderSide.SELL
        requested_quantity = abs(raw_delta)
        rounded_quantity = self._round_trade_quantity(requested_quantity)
        reasons = {
            OrderIntentReason.PORTFOLIO_REBALANCE.value,
            (
                OrderIntentReason.TARGET_WEIGHT_INCREASE.value
                if side is OrderSide.BUY
                else OrderIntentReason.TARGET_WEIGHT_DECREASE.value
            ),
        }
        if not math.isclose(
            rounded_quantity,
            requested_quantity,
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            reasons.add(OrderIntentReason.LOT_SIZE_ADJUSTED.value)

        trade_quantity = rounded_quantity
        if side is OrderSide.BUY:
            capacity_quantity = self._round_trade_quantity(
                allocation.estimated_capacity / allocation.reference_price
            )
            if trade_quantity > capacity_quantity + tolerance:
                trade_quantity = capacity_quantity
                reasons.add(OrderIntentReason.CAPACITY_LIMITED.value)
        else:
            available_quantity = 0.0
            if position is not None:
                available_quantity = (
                    position.available_quantity if position.tradable else 0.0
                )
            available_quantity = self._round_trade_quantity(available_quantity)
            if trade_quantity > available_quantity + tolerance:
                trade_quantity = available_quantity
                reasons.add(OrderIntentReason.AVAILABLE_QUANTITY_LIMITED.value)

        if trade_quantity <= tolerance:
            return None
        gross = trade_quantity * allocation.reference_price
        if gross + 1e-7 < self.config.constraints.minimum_order_value:
            return None
        target_quantity = (
            current_quantity + trade_quantity
            if side is OrderSide.BUY
            else current_quantity - trade_quantity
        )
        if target_quantity < -tolerance:
            raise ArtifactContractError(
                f"Order intent would create a short position in {allocation.symbol!r}."
            )
        target_quantity = max(target_quantity, 0.0)
        target_weight = (
            target_quantity
            * allocation.reference_price
            / optimization.portfolio_value
        )
        cost = (
            gross
            * self.config.objective.estimated_transaction_cost_bps
            / 10_000.0
        )
        net = gross + cost if side is OrderSide.BUY else gross - cost
        utilization = 0.0
        if side is OrderSide.BUY:
            if allocation.estimated_capacity <= 0.0:
                return None
            utilization = min(gross / allocation.estimated_capacity, 1.0)
        return OrderIntent(
            lineage=optimization.lineage,
            symbol=allocation.symbol,
            side=side,
            reference_price=allocation.reference_price,
            current_quantity=current_quantity,
            target_quantity=target_quantity,
            current_weight=allocation.current_weight,
            target_weight=target_weight,
            gross_notional=gross,
            estimated_transaction_cost=cost,
            net_notional=net,
            capacity_utilization=utilization,
            reason_codes=tuple(reasons),
            optimization_fingerprint=optimization.data_fingerprint,
        )

    def _round_trade_quantity(self, quantity: float) -> float:
        if quantity <= 0.0:
            return 0.0
        if self.config.constraints.allow_fractional_shares:
            return float(quantity)
        lot = self.config.constraints.round_lot_size
        return float(math.floor((quantity + 1e-12) / lot) * lot)

    def _validate_aggregate(
        self,
        intents: list[OrderIntent],
        holdings: HoldingsValidationResult,
    ) -> None:
        buy_cash = sum(
            value.net_notional for value in intents if value.side is OrderSide.BUY
        )
        sell_cash = sum(
            value.net_notional for value in intents if value.side is OrderSide.SELL
        )
        cash_after = holdings.cash + sell_cash - buy_cash
        required_cash = self.config.constraints.minimum_cash_reserve * holdings.nav
        if cash_after < required_cash - 1e-6:
            raise ArtifactContractError(
                "Available-position or lot limits leave insufficient cash reserve."
            )
        by_symbol = {value.symbol: value for value in holdings.positions}
        for intent in intents:
            if intent.side is not OrderSide.SELL:
                continue
            marked = by_symbol.get(intent.symbol)
            if marked is None or (
                -intent.quantity_delta
                > marked.position.available_quantity + 1e-9
            ):
                raise ArtifactContractError(
                    f"Sell intent exceeds available quantity for {intent.symbol!r}."
                )


OrderIntentBuilder = PortfolioOrderIntentBuilder


__all__ = [
    "OrderIntentBuilder",
    "OrderIntentReason",
    "PortfolioOrderIntentBuilder",
]
