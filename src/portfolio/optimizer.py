"""Cost- and covariance-aware optimizer with a deterministic safety path."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

import numpy as np

from src.core.exceptions import ArtifactContractError

from .configuration import PortfolioConfig
from .contracts import (
    ConstrainedPortfolioCandidate,
    ConstraintEvaluationResult,
    CovarianceSnapshot,
    HoldingsValidationResult,
    PortfolioAllocation,
    PortfolioOptimizationResult,
)


class DeterministicPortfolioOptimizer:
    """Select and weight a portfolio with deterministic numerical refinement."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def optimize(
        self,
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
        covariance: CovarianceSnapshot | None = None,
    ) -> PortfolioOptimizationResult:
        """Build a portfolio, refining baseline weights when covariance is supplied.

        Invalid covariance is a contract error.  A valid covariance input whose
        numerical solve fails is different: the already validated deterministic
        allocation is returned with explicit fallback audit fields.
        """
        self._validate_inputs(constrained, holdings)
        if covariance is not None:
            self._validate_covariance(covariance, constrained)
        baseline, baseline_selected = self._baseline_optimize(constrained, holdings)
        if covariance is None or not baseline_selected:
            return baseline
        final_count = constrained.optimization_constraints.maximum_positions
        pool = tuple(
            value
            for value in self._rank_candidates(constrained.eligible)
            if self._maximum_target_weight(value, holdings.nav, holdings) > 0.0
        )
        numerical_results: list[PortfolioOptimizationResult] = []
        last_error: Exception | None = None
        for selected in combinations(pool, final_count):
            try:
                targets = self._solve_numerical(
                    selected,
                    baseline,
                    constrained,
                    holdings,
                    covariance,
                )
                allocations = self._materialize_allocations(
                    targets,
                    selected,
                    constrained,
                    holdings,
                )
                numerical_results.append(
                    self._result(
                        allocations,
                        constrained,
                        holdings,
                        converged=True,
                        solver="scipy_slsqp",
                        covariance=covariance,
                        used_covariance=True,
                    )
                )
            except (
                ArithmeticError,
                ImportError,
                RuntimeError,
                ValueError,
                ArtifactContractError,
            ) as error:
                last_error = error
        if numerical_results:
            return sorted(
                numerical_results,
                key=lambda result: (-result.objective_value, result.selected_symbols),
            )[0]
        reason = (
            "no_feasible_solution"
            if last_error is None
            else type(last_error).__name__
        )
        return self._result(
            baseline.allocations,
            constrained,
            holdings,
            converged=True,
            solver=self.config.objective.method,
            covariance=covariance,
            used_covariance=False,
            fallback_used=True,
            fallback_reason=f"numerical_fallback:{reason}",
        )

    def _baseline_optimize(
        self,
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
    ) -> tuple[
        PortfolioOptimizationResult,
        tuple[ConstrainedPortfolioCandidate, ...],
    ]:
        """Construct the deterministic allocation used as solver seed and fallback."""
        final_count = constrained.optimization_constraints.maximum_positions
        ranked = self._rank_candidates(constrained.eligible)
        feasible = tuple(
            value
            for value in ranked
            if self._maximum_target_weight(value, holdings.nav, holdings) > 0.0
        )
        if len(feasible) < final_count:
            return self._insufficient_result(constrained, holdings), ()
        selected = feasible[:final_count]
        raw_weights = self._raw_weights(selected)
        desired = self._allocate_weights(
            selected,
            raw_weights,
            constrained,
            holdings,
        )
        desired = self._enforce_turnover(desired, selected, holdings, constrained)
        allocations = self._materialize_allocations(
            desired,
            selected,
            constrained,
            holdings,
        )
        return (
            self._result(allocations, constrained, holdings, converged=True),
            selected,
        )

    def _validate_inputs(
        self,
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
    ) -> None:
        if not isinstance(constrained, ConstraintEvaluationResult):
            raise TypeError("constrained must be ConstraintEvaluationResult.")
        if not isinstance(holdings, HoldingsValidationResult):
            raise TypeError("holdings must be HoldingsValidationResult.")
        lineage = constrained.lineage
        if (
            lineage.configuration_fingerprint
            != self.config.configuration_fingerprint
            or constrained.optimization_constraints.configuration_fingerprint
            != self.config.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Optimizer inputs use a different portfolio configuration."
            )
        if (
            holdings.trading_date != lineage.trading_date
            or holdings.snapshot.snapshot_id != lineage.holdings_snapshot_id
            or holdings.snapshot.data_fingerprint != lineage.holdings_data_fingerprint
        ):
            raise ArtifactContractError(
                "Validated holdings differ from optimizer decision lineage."
            )
        if self.config.objective.method != "deterministic_two_pass":
            raise ArtifactContractError("Optimizer method is unsupported.")

    def _validate_covariance(
        self,
        covariance: CovarianceSnapshot,
        constrained: ConstraintEvaluationResult,
    ) -> None:
        if not isinstance(covariance, CovarianceSnapshot):
            raise TypeError("covariance must be CovarianceSnapshot or None.")
        if covariance.as_of_date != constrained.lineage.trading_date:
            raise ArtifactContractError(
                "Covariance date differs from the portfolio trading date."
            )
        expected_symbols = {value.symbol for value in constrained.eligible}
        if set(covariance.symbols) != expected_symbols:
            raise ArtifactContractError(
                "Covariance symbol coverage must exactly match eligible candidates."
            )
        objective = self.config.objective
        if covariance.observation_count < objective.minimum_covariance_observations:
            raise ArtifactContractError(
                "Covariance estimate has insufficient observations."
            )
        if not math.isclose(
            covariance.shrinkage,
            objective.covariance_shrinkage,
            rel_tol=0.0,
            abs_tol=objective.solver_tolerance,
        ):
            raise ArtifactContractError(
                "Covariance shrinkage differs from portfolio configuration."
            )

    def _solve_numerical(
        self,
        selected: tuple[ConstrainedPortfolioCandidate, ...],
        baseline: PortfolioOptimizationResult,
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
        covariance: CovarianceSnapshot,
    ) -> dict[str, float]:
        """Solve the continuous convex objective from the deterministic seed."""
        from scipy.optimize import minimize

        symbols = tuple(value.symbol for value in selected)
        covariance_indices = {symbol: index for index, symbol in enumerate(covariance.symbols)}
        indices = [covariance_indices[symbol] for symbol in symbols]
        full_matrix = np.asarray(covariance.covariance_matrix, dtype=np.float64)
        matrix = full_matrix[np.ix_(indices, indices)]
        utilities = np.asarray(
            [self._per_weight_utility(value) for value in selected],
            dtype=np.float64,
        )
        current = np.asarray(
            [dict(holdings.current_weights).get(symbol, 0.0) for symbol in symbols],
            dtype=np.float64,
        )
        baseline_weights = {value.symbol: value.target_weight for value in baseline.allocations}
        initial = np.asarray(
            [baseline_weights.get(symbol, 0.0) for symbol in symbols],
            dtype=np.float64,
        )
        limits = constrained.optimization_constraints
        minimums = np.asarray(
            [
                self._minimum_numerical_target_weight(
                    value,
                    holdings.nav,
                    holdings,
                )
                for value in selected
            ],
            dtype=np.float64,
        )
        maximums = np.asarray(
            [
                min(
                    limits.maximum_position_weight,
                    self._maximum_target_weight(value, holdings.nav, holdings),
                )
                for value in selected
            ],
            dtype=np.float64,
        )
        if (minimums > maximums).any():
            raise RuntimeError("numerical_bounds_infeasible")
        initial = np.clip(initial, minimums, maximums)
        selected_set = set(symbols)
        sell_floor = sum(
            weight
            for symbol, weight in holdings.current_weights
            if symbol not in selected_set
        )
        cost_rate = self.config.objective.estimated_transaction_cost_bps / 10_000.0

        def turnover(weights: np.ndarray) -> float:
            return float(sell_floor + np.abs(weights - current).sum())

        objective = self.config.objective

        def loss(weights: np.ndarray) -> float:
            portfolio_variance = float(weights @ matrix @ weights)
            weight_turnover = turnover(weights)
            return float(
                -(utilities @ weights)
                + objective.covariance_risk_penalty * portfolio_variance
                + objective.turnover_penalty * weight_turnover
                + objective.transaction_cost_penalty * cost_rate * weight_turnover
            )

        constraints: list[dict[str, object]] = [
            {
                "type": "ineq",
                "fun": lambda weights: limits.maximum_turnover - turnover(weights),
            },
            {
                "type": "ineq",
                "fun": lambda weights: (
                    1.0
                    - limits.minimum_cash_reserve
                    - float(np.sum(weights))
                    - cost_rate * turnover(weights)
                ),
            },
        ]
        sectors = tuple(sorted({value.sector for value in selected}))
        for sector in sectors:
            sector_indices = np.asarray(
                [index for index, value in enumerate(selected) if value.sector == sector],
                dtype=np.int64,
            )
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda weights, positions=sector_indices: (
                        limits.maximum_sector_weight
                        - float(np.sum(weights[positions]))
                    ),
                }
            )
        result = minimize(
            loss,
            initial,
            method="SLSQP",
            bounds=tuple(zip(minimums, maximums, strict=True)),
            constraints=tuple(constraints),
            options={
                "ftol": objective.solver_tolerance,
                "maxiter": objective.maximum_iterations,
                "disp": False,
            },
        )
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError("numerical_solver_did_not_converge")
        self._validate_numerical_weights(
            result.x,
            selected,
            minimums,
            maximums,
            constrained,
            holdings,
        )
        return {
            symbol: float(weight)
            for symbol, weight in zip(symbols, result.x, strict=True)
        }

    def _validate_numerical_weights(
        self,
        weights: np.ndarray,
        selected: tuple[ConstrainedPortfolioCandidate, ...],
        minimums: np.ndarray,
        maximums: np.ndarray,
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
    ) -> None:
        """Reject any solver result outside hard limits before lot sizing."""
        tolerance = max(self.config.objective.solver_tolerance * 10.0, 1e-8)
        if (
            weights.shape != minimums.shape
            or not np.isfinite(weights).all()
            or (weights < minimums - tolerance).any()
            or (weights > maximums + tolerance).any()
        ):
            raise RuntimeError("numerical_solution_violates_position_bounds")
        limits = constrained.optimization_constraints
        current = dict(holdings.current_weights)
        selected_symbols = {value.symbol for value in selected}
        turnover = sum(
            weight for symbol, weight in current.items() if symbol not in selected_symbols
        ) + sum(
            abs(float(weight) - current.get(value.symbol, 0.0))
            for weight, value in zip(weights, selected, strict=True)
        )
        if turnover > limits.maximum_turnover + tolerance:
            raise RuntimeError("numerical_solution_violates_turnover")
        cost_rate = self.config.objective.estimated_transaction_cost_bps / 10_000.0
        if (
            float(weights.sum()) + cost_rate * turnover
            > 1.0 - limits.minimum_cash_reserve + tolerance
        ):
            raise RuntimeError("numerical_solution_violates_cash_reserve")
        sector_weights: dict[str, float] = defaultdict(float)
        for weight, value in zip(weights, selected, strict=True):
            sector_weights[value.sector] += float(weight)
        if any(
            weight > limits.maximum_sector_weight + tolerance
            for weight in sector_weights.values()
        ):
            raise RuntimeError("numerical_solution_violates_sector_limit")

    def _rank_candidates(
        self,
        candidates: tuple[ConstrainedPortfolioCandidate, ...],
    ) -> tuple[ConstrainedPortfolioCandidate, ...]:
        if not candidates:
            return ()
        utilities = self._raw_weights(candidates)
        return tuple(
            value
            for _, value in sorted(
                zip(utilities, candidates, strict=True),
                key=lambda pair: (-pair[0], pair[1].symbol),
            )
        )

    def _raw_weights(
        self,
        candidates: tuple[ConstrainedPortfolioCandidate, ...],
    ) -> tuple[float, ...]:
        if not candidates:
            return ()
        scores = np.asarray(
            [value.candidate.combined_ranking_score for value in candidates],
            dtype=np.float64,
        )
        maximum = float(scores.max())
        scaled = np.exp(np.clip(scores - maximum, -700.0, 0.0))
        epsilon = max(self.config.objective.solver_tolerance, 1e-12)
        risks = np.asarray(
            [
                value.candidate.combined_downside_risk
                + self.config.objective.uncertainty_penalty
                * value.candidate.combined_uncertainty
                + epsilon
                for value in candidates
            ],
            dtype=np.float64,
        )
        raw = scaled / risks
        if not np.isfinite(raw).all() or (raw <= 0.0).any():
            raise ArtifactContractError("Candidate optimization weights are invalid.")
        return tuple(float(value) for value in raw)

    def _allocate_weights(
        self,
        candidates: tuple[ConstrainedPortfolioCandidate, ...],
        raw_weights: tuple[float, ...],
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
    ) -> dict[str, float]:
        limits = constrained.optimization_constraints
        cost_rate = self.config.objective.estimated_transaction_cost_bps / 10_000.0
        total_budget = max(
            0.0,
            1.0
            - limits.minimum_cash_reserve
            - cost_rate * limits.maximum_turnover,
        )
        caps = {
            value.symbol: min(
                limits.maximum_position_weight,
                self._maximum_target_weight(value, holdings.nav, holdings),
            )
            for value in candidates
        }
        minimums = {
            value.symbol: self._minimum_target_weight(value, holdings.nav, holdings)
            for value in candidates
        }
        if any(minimums[value.symbol] > caps[value.symbol] for value in candidates):
            raise ArtifactContractError(
                "A selected candidate cannot support its minimum target position."
            )
        sector_minimums: dict[str, float] = defaultdict(float)
        for value in candidates:
            sector_minimums[value.sector] += minimums[value.symbol]
        if any(
            value > limits.maximum_sector_weight + 1e-12
            for value in sector_minimums.values()
        ) or sum(minimums.values()) > total_budget + 1e-12:
            raise ArtifactContractError(
                "Minimum final positions violate cash or sector constraints."
            )

        targets = dict(minimums)
        raw = {value.symbol: weight for value, weight in zip(candidates, raw_weights, strict=True)}
        sectors = {value.symbol: value.sector for value in candidates}
        tolerance = self.config.objective.solver_tolerance
        for _ in range(self.config.objective.maximum_iterations):
            remaining = total_budget - sum(targets.values())
            if remaining <= tolerance:
                break
            sector_used: dict[str, float] = defaultdict(float)
            for symbol, weight in targets.items():
                sector_used[sectors[symbol]] += weight
            active = tuple(
                symbol
                for symbol in sorted(targets)
                if caps[symbol] - targets[symbol] > tolerance
                and limits.maximum_sector_weight - sector_used[sectors[symbol]]
                > tolerance
            )
            if not active:
                break
            raw_total = sum(raw[symbol] for symbol in active)
            proposals = {
                symbol: min(
                    remaining * raw[symbol] / raw_total,
                    caps[symbol] - targets[symbol],
                )
                for symbol in active
            }
            by_sector: dict[str, list[str]] = defaultdict(list)
            for symbol in active:
                by_sector[sectors[symbol]].append(symbol)
            for sector, symbols in by_sector.items():
                room = limits.maximum_sector_weight - sector_used[sector]
                proposed = sum(proposals[symbol] for symbol in symbols)
                if proposed > room and proposed > 0.0:
                    scale = room / proposed
                    for symbol in symbols:
                        proposals[symbol] *= scale
            added = sum(proposals.values())
            if added <= tolerance:
                break
            for symbol, value in proposals.items():
                targets[symbol] += value
        return targets

    def _enforce_turnover(
        self,
        desired: dict[str, float],
        candidates: tuple[ConstrainedPortfolioCandidate, ...],
        holdings: HoldingsValidationResult,
        constrained: ConstraintEvaluationResult,
    ) -> dict[str, float]:
        current = dict(holdings.current_weights)
        selected = set(desired)
        sell_floor = sum(
            weight for symbol, weight in current.items() if symbol not in selected
        )

        def turnover(alpha: float) -> float:
            selected_turnover = sum(
                abs(alpha * desired[symbol] - current.get(symbol, 0.0))
                for symbol in selected
            )
            return sell_floor + selected_turnover

        maximum = constrained.optimization_constraints.maximum_turnover
        if turnover(1.0) <= maximum + 1e-12:
            return desired
        breakpoints = {0.0, 1.0}
        for symbol, target in desired.items():
            if target > 0.0:
                breakpoints.add(min(max(current.get(symbol, 0.0) / target, 0.0), 1.0))
        minimum_alpha = min(breakpoints, key=lambda value: (turnover(value), -value))
        if turnover(minimum_alpha) > maximum + 1e-12:
            raise ArtifactContractError(
                "No portfolio with the requested position count satisfies the "
                "turnover limit."
            )
        low = minimum_alpha
        high = 1.0
        for _ in range(100):
            middle = (low + high) / 2.0
            if turnover(middle) <= maximum:
                low = middle
            else:
                high = middle
        scaled = {symbol: value * low for symbol, value in desired.items()}
        if any(value <= 0.0 for value in scaled.values()):
            raise ArtifactContractError(
                "Turnover limit cannot fund every final selected position."
            )
        return scaled

    def _materialize_allocations(
        self,
        targets: dict[str, float],
        selected: tuple[ConstrainedPortfolioCandidate, ...],
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
    ) -> tuple[PortfolioAllocation, ...]:
        candidates = {value.symbol: value for value in selected}
        current_positions = {
            value.symbol: value.position for value in holdings.positions
        }
        current_weights = dict(holdings.current_weights)
        allocations: list[PortfolioAllocation] = []
        all_symbols = tuple(sorted(set(targets) | set(current_positions)))
        for symbol in all_symbols:
            candidate = candidates.get(symbol)
            current = current_positions.get(symbol)
            if candidate is not None:
                price = candidate.reference_price
                sector = candidate.sector
                expected_return = candidate.candidate.combined_expected_return
                capacity = candidate.estimated_capacity
                if current is not None and (
                    current.sector != sector
                    or not math.isclose(
                        current.reference_price,
                        price,
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    )
                ):
                    raise ArtifactContractError(
                        f"Holding and tradability metadata differ for {symbol!r}."
                    )
            else:
                assert current is not None
                price = current.reference_price
                sector = current.sector
                expected_return = 0.0
                capacity = 0.0
            current_quantity = 0.0 if current is None else current.quantity
            target_weight = targets.get(symbol, 0.0)
            target_quantity = self._target_quantity(
                target_weight * holdings.nav,
                price,
                constrained,
            )
            actual_target_weight = target_quantity * price / holdings.nav
            current_value = current_quantity * price
            target_value = target_quantity * price
            if candidate is not None and target_value - current_value > capacity + 1e-7:
                raise ArtifactContractError(
                    f"Target for {symbol!r} exceeds estimated buy capacity."
                )
            if (
                candidate is not None
                and target_value > current_value
                and target_value - current_value
                < constrained.optimization_constraints.minimum_order_value - 1e-7
            ):
                raise ArtifactContractError(
                    f"Target buy for {symbol!r} is below minimum order value."
                )
            utility = 0.0
            if candidate is not None:
                utility = actual_target_weight * self._per_weight_utility(candidate)
            allocations.append(
                PortfolioAllocation(
                    symbol=symbol,
                    sector=sector,
                    reference_price=price,
                    current_quantity=current_quantity,
                    target_quantity=target_quantity,
                    current_weight=current_weights.get(symbol, 0.0),
                    target_weight=actual_target_weight,
                    expected_return=expected_return,
                    estimated_capacity=capacity,
                    utility_contribution=utility,
                )
            )
        self._validate_materialized(allocations, candidates, constrained, holdings)
        return tuple(allocations)

    def _target_quantity(
        self,
        target_value: float,
        price: float,
        constrained: ConstraintEvaluationResult,
    ) -> float:
        limits = constrained.optimization_constraints
        quantity = max(target_value / price, 0.0)
        if limits.allow_fractional_shares:
            return quantity
        lot = limits.round_lot_size
        return float(math.floor((quantity + 1e-12) / lot) * lot)

    def _validate_materialized(
        self,
        allocations: list[PortfolioAllocation],
        selected: dict[str, ConstrainedPortfolioCandidate],
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
    ) -> None:
        limits = constrained.optimization_constraints
        selected_allocations = [
            value for value in allocations if value.symbol in selected and value.target_weight > 0.0
        ]
        if len(selected_allocations) != limits.maximum_positions:
            raise ArtifactContractError(
                "Lot sizing prevented construction of the requested-size portfolio."
            )
        if any(
            value.target_weight > limits.maximum_position_weight + 1e-10
            for value in allocations
        ):
            raise ArtifactContractError("A target exceeds maximum position weight.")
        sectors: dict[str, float] = defaultdict(float)
        for value in allocations:
            sectors[value.sector] += value.target_weight
        if any(
            value > limits.maximum_sector_weight + 1e-10
            for value in sectors.values()
        ):
            raise ArtifactContractError("A target exceeds maximum sector weight.")
        turnover = sum(abs(value.weight_delta) for value in allocations)
        if turnover > limits.maximum_turnover + 1e-8:
            raise ArtifactContractError("Materialized turnover exceeds its limit.")
        cost = self._transaction_cost(allocations, holdings.nav)
        target_cash = holdings.nav - sum(
            value.target_quantity * value.reference_price for value in allocations
        ) - cost
        if target_cash < limits.minimum_cash_reserve * holdings.nav - 1e-6:
            raise ArtifactContractError("Materialized cash reserve is insufficient.")

    def _result(
        self,
        allocations: tuple[PortfolioAllocation, ...],
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
        *,
        converged: bool,
        solver: str | None = None,
        covariance: CovarianceSnapshot | None = None,
        used_covariance: bool = False,
        fallback_used: bool = False,
        fallback_reason: str | None = None,
    ) -> PortfolioOptimizationResult:
        turnover = sum(abs(value.weight_delta) for value in allocations)
        cost = self._transaction_cost(allocations, holdings.nav)
        target_cash = holdings.nav - sum(
            value.target_quantity * value.reference_price for value in allocations
        ) - cost
        utility = sum(value.utility_contribution for value in allocations)
        covariance_risk = 0.0
        if covariance is not None:
            weights = {value.symbol: value.target_weight for value in allocations}
            vector = np.asarray(
                [weights.get(symbol, 0.0) for symbol in covariance.symbols],
                dtype=np.float64,
            )
            matrix = np.asarray(covariance.covariance_matrix, dtype=np.float64)
            covariance_risk = float(vector @ matrix @ vector)
        objective = (
            utility
            - self.config.objective.covariance_risk_penalty * covariance_risk
            - self.config.objective.turnover_penalty * turnover
            - self.config.objective.transaction_cost_penalty * cost / holdings.nav
        )
        return PortfolioOptimizationResult(
            lineage=constrained.lineage,
            source_constraint_fingerprint=constrained.data_fingerprint,
            allocations=allocations,
            portfolio_value=holdings.nav,
            cash_before=holdings.cash,
            target_cash=target_cash,
            turnover=turnover,
            estimated_transaction_cost=cost,
            objective_value=objective,
            solver=solver or self.config.objective.method,
            converged=converged,
            covariance_fingerprint=(
                None if covariance is None else covariance.data_fingerprint
            ),
            used_covariance=used_covariance,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )

    def _insufficient_result(
        self,
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
    ) -> PortfolioOptimizationResult:
        if self.config.objective.insufficient_candidates_policy == "reject":
            raise ArtifactContractError(
                "Too few eligible candidates for the final portfolio."
            )
        allocations = tuple(
            PortfolioAllocation(
                symbol=value.symbol,
                sector=value.position.sector,
                reference_price=value.position.reference_price,
                current_quantity=value.position.quantity,
                target_quantity=value.position.quantity,
                current_weight=value.current_weight,
                target_weight=value.current_weight,
                expected_return=0.0,
                estimated_capacity=0.0,
                utility_contribution=0.0,
            )
            for value in holdings.positions
        )
        return self._result(
            allocations,
            constrained,
            holdings,
            converged=True,
        )

    def _maximum_target_weight(
        self,
        candidate: ConstrainedPortfolioCandidate,
        nav: float,
        holdings: HoldingsValidationResult,
    ) -> float:
        current = next(
            (
                value.market_value
                for value in holdings.positions
                if value.symbol == candidate.symbol
            ),
            0.0,
        )
        return (current + candidate.estimated_capacity) / nav

    def _minimum_target_weight(
        self,
        candidate: ConstrainedPortfolioCandidate,
        nav: float,
        holdings: HoldingsValidationResult,
    ) -> float:
        current = next(
            (
                value.market_value
                for value in holdings.positions
                if value.symbol == candidate.symbol
            ),
            0.0,
        )
        minimum_order = self.config.constraints.minimum_order_value
        if current > 0.0:
            return min(current / nav, self.config.constraints.maximum_position_weight)
        if self.config.constraints.allow_fractional_shares:
            minimum_value = max(minimum_order, self.config.objective.solver_tolerance * nav)
        else:
            minimum_value = max(
                minimum_order,
                candidate.reference_price * self.config.constraints.round_lot_size,
            )
        return minimum_value / nav

    def _minimum_numerical_target_weight(
        self,
        candidate: ConstrainedPortfolioCandidate,
        nav: float,
        holdings: HoldingsValidationResult,
    ) -> float:
        """Return the smallest feasible retained position for numerical rebalancing.

        The baseline deliberately preserves an already-held selected position as
        its starting floor.  Numerical optimization may reduce that position, so
        its floor is one tradable lot (or numerical epsilon for fractional shares).
        A new position still has to satisfy the configured minimum order value.
        """
        is_held = any(
            value.symbol == candidate.symbol and value.market_value > 0.0
            for value in holdings.positions
        )
        if self.config.constraints.allow_fractional_shares:
            minimum_value = self.config.objective.solver_tolerance * nav
        else:
            minimum_value = (
                candidate.reference_price * self.config.constraints.round_lot_size
            )
        if not is_held:
            minimum_value = max(
                minimum_value,
                self.config.constraints.minimum_order_value,
            )
        return minimum_value / nav

    def _per_weight_utility(self, candidate: ConstrainedPortfolioCandidate) -> float:
        signal = candidate.candidate
        objective = self.config.objective
        return (
            objective.expected_return_weight * signal.combined_expected_return
            - objective.downside_penalty * signal.combined_downside_risk
            - objective.uncertainty_penalty * signal.combined_uncertainty
        )

    def _transaction_cost(
        self,
        allocations: list[PortfolioAllocation] | tuple[PortfolioAllocation, ...],
        nav: float,
    ) -> float:
        del nav
        rate = self.config.objective.estimated_transaction_cost_bps / 10_000.0
        return sum(
            abs(value.quantity_delta) * value.reference_price * rate
            for value in allocations
        )


BaselinePortfolioOptimizer = DeterministicPortfolioOptimizer
CostCovarianceAwarePortfolioOptimizer = DeterministicPortfolioOptimizer


__all__ = [
    "BaselinePortfolioOptimizer",
    "CostCovarianceAwarePortfolioOptimizer",
    "DeterministicPortfolioOptimizer",
]
