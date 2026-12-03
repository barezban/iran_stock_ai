"""Independent acceptance evidence for realized event-driven backtests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint

from .configuration import BacktestAcceptanceConfig, BacktestConfig
from .contracts import BacktestKey
from .diagnostics import BacktestAnalyticsResult
from .portfolio_simulator import PortfolioSimulationResult


class BacktestAcceptanceStatus(StrEnum):
    """Outcome of one rule or the complete strategy gate."""

    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class BacktestAcceptanceRule:
    """Auditable evidence for one configured threshold."""

    name: str
    status: BacktestAcceptanceStatus | str
    observed: float | int | None
    operator: str
    threshold: float | int
    explanation: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name cannot be blank.")
        try:
            status = BacktestAcceptanceStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("status is unsupported.") from error
        if self.operator not in (">=", "<="):
            raise ValueError("operator must be '>=' or '<='.")
        for value, label, optional in (
            (self.observed, "observed", True),
            (self.threshold, "threshold", False),
        ):
            if value is None and optional:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{label} must be numeric.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{label} must be finite.")
        if not isinstance(self.explanation, str) or not self.explanation.strip():
            raise ValueError("explanation cannot be blank.")
        if self.observed is None and status is not BacktestAcceptanceStatus.INCONCLUSIVE:
            raise ValueError("Missing observations must be inconclusive.")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "status", status)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "name": self.name.strip(),
                    "status": status.value,
                    "observed": self.observed,
                    "operator": self.operator,
                    "threshold": self.threshold,
                    "explanation": self.explanation.strip(),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BacktestAcceptanceResult:
    """Complete strategy gate, independent of model-metric acceptance."""

    key: BacktestKey
    status: BacktestAcceptanceStatus | str
    rules: tuple[BacktestAcceptanceRule, ...]
    configuration_fingerprint: str
    analytics_fingerprint: str
    simulation_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        try:
            status = BacktestAcceptanceStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("status is unsupported.") from error
        rules = tuple(self.rules)
        if not rules or any(not isinstance(value, BacktestAcceptanceRule) for value in rules):
            raise ValueError("rules must contain acceptance-rule evidence.")
        names = tuple(value.name for value in rules)
        if len(names) != len(set(names)):
            raise ValueError("Acceptance rule names must be unique.")
        expected = (
            BacktestAcceptanceStatus.FAIL
            if any(value.status is BacktestAcceptanceStatus.FAIL for value in rules)
            else BacktestAcceptanceStatus.INCONCLUSIVE
            if any(
                value.status is BacktestAcceptanceStatus.INCONCLUSIVE
                for value in rules
            )
            else BacktestAcceptanceStatus.PASS
        )
        if status is not expected:
            raise ValueError("Overall status does not reconcile with rule evidence.")
        for name in (
            "configuration_fingerprint",
            "analytics_fingerprint",
            "simulation_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "rules", rules)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "status": status.value,
                    "rules": tuple(value.data_fingerprint for value in rules),
                    "configuration": self.configuration_fingerprint,
                    "analytics": self.analytics_fingerprint,
                    "simulation": self.simulation_fingerprint,
                }
            ),
        )


class BacktestAcceptanceEvaluator:
    """Evaluate realized strategy evidence without changing publication state."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")

    def evaluate(
        self,
        analytics: BacktestAnalyticsResult,
        simulation: PortfolioSimulationResult,
    ) -> BacktestAcceptanceResult:
        if not isinstance(analytics, BacktestAnalyticsResult):
            raise TypeError("analytics must be BacktestAnalyticsResult.")
        if not isinstance(simulation, PortfolioSimulationResult):
            raise TypeError("simulation must be PortfolioSimulationResult.")
        if analytics.key != simulation.key:
            raise ArtifactContractError("Acceptance inputs use different backtest keys.")
        policy = self.config.acceptance
        portfolio = analytics.metrics.portfolio
        trades = analytics.metrics.trades
        execution = analytics.metrics.execution
        metadata_rule = self._execution_metadata_rule()
        rules = (
            metadata_rule,
            self._minimum("closed_trades", trades.closed_trades, policy.minimum_closed_trades),
            self._minimum("total_return", portfolio.total_return, policy.minimum_total_return),
            self._minimum(
                "excess_total_return",
                portfolio.excess_total_return,
                policy.minimum_excess_return,
            ),
            self._minimum(
                "sharpe_ratio",
                portfolio.sharpe_ratio,
                policy.minimum_sharpe_ratio,
            ),
            self._maximum(
                "maximum_drawdown",
                portfolio.maximum_drawdown,
                policy.maximum_drawdown,
            ),
            self._minimum(
                "profit_factor",
                trades.profit_factor,
                policy.minimum_profit_factor,
            ),
            self._minimum(
                "order_fill_rate",
                execution.order_fill_rate,
                policy.minimum_order_fill_rate,
            ),
            self._maximum(
                "total_cost_drag",
                portfolio.total_cost_drag,
                policy.maximum_total_cost_drag,
            ),
            self._maximum(
                "unresolved_positions",
                simulation.report.final_open_positions,
                policy.maximum_unresolved_positions,
            ),
        )
        status = (
            BacktestAcceptanceStatus.FAIL
            if any(value.status is BacktestAcceptanceStatus.FAIL for value in rules)
            else BacktestAcceptanceStatus.INCONCLUSIVE
            if any(
                value.status is BacktestAcceptanceStatus.INCONCLUSIVE
                for value in rules
            )
            else BacktestAcceptanceStatus.PASS
        )
        return BacktestAcceptanceResult(
            key=analytics.key,
            status=status,
            rules=rules,
            configuration_fingerprint=fingerprint(
                {
                    "acceptance": configuration_fingerprint(policy),
                    "execution_metadata_policy": (
                        self.config.constraints.execution_metadata_policy
                    ),
                }
            ),
            analytics_fingerprint=analytics.data_fingerprint,
            simulation_fingerprint=simulation.data_fingerprint,
        )

    def _execution_metadata_rule(self) -> BacktestAcceptanceRule:
        """Return auditable eligibility for explicit or proxy execution evidence."""
        metadata_policy = self.config.constraints.execution_metadata_policy
        if metadata_policy == "require_explicit":
            return BacktestAcceptanceRule(
                name="execution_metadata_eligibility",
                status=BacktestAcceptanceStatus.PASS,
                observed=1,
                operator=">=",
                threshold=1,
                explanation=(
                    "Explicit exchange execution metadata is required and available."
                ),
            )
        if self.config.acceptance.allow_observed_ohlcv_proxy:
            return BacktestAcceptanceRule(
                name="execution_metadata_eligibility",
                status=BacktestAcceptanceStatus.PASS,
                observed=1,
                operator=">=",
                threshold=1,
                explanation=(
                    "The configured acceptance policy permits observed OHLCV proxies; "
                    "tradability and executable limits remain inferred rather than "
                    "exchange-observed."
                ),
            )
        return BacktestAcceptanceRule(
            name="execution_metadata_eligibility",
            status=BacktestAcceptanceStatus.INCONCLUSIVE,
            observed=None,
            operator=">=",
            threshold=1,
            explanation=(
                "Exchange execution metadata is unavailable and the configured "
                "acceptance policy does not permit observed OHLCV proxies."
            ),
        )

    @staticmethod
    def _minimum(
        name: str,
        observed: float | int | None,
        threshold: float | int,
    ) -> BacktestAcceptanceRule:
        return BacktestAcceptanceEvaluator._rule(name, observed, threshold, ">=")

    @staticmethod
    def _maximum(
        name: str,
        observed: float | int | None,
        threshold: float | int,
    ) -> BacktestAcceptanceRule:
        return BacktestAcceptanceEvaluator._rule(name, observed, threshold, "<=")

    @staticmethod
    def _rule(
        name: str,
        observed: float | int | None,
        threshold: float | int,
        operator: str,
    ) -> BacktestAcceptanceRule:
        if observed is None:
            status = BacktestAcceptanceStatus.INCONCLUSIVE
            explanation = f"{name} is unavailable, so this rule is inconclusive."
        else:
            passed = observed >= threshold if operator == ">=" else observed <= threshold
            status = (
                BacktestAcceptanceStatus.PASS
                if passed
                else BacktestAcceptanceStatus.FAIL
            )
            explanation = (
                f"Observed {name}={observed!r} must be {operator} {threshold!r}."
            )
        return BacktestAcceptanceRule(
            name=name,
            status=status,
            observed=observed,
            operator=operator,
            threshold=threshold,
            explanation=explanation,
        )


__all__ = [
    "BacktestAcceptanceEvaluator",
    "BacktestAcceptanceResult",
    "BacktestAcceptanceRule",
    "BacktestAcceptanceStatus",
]
