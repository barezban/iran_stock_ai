"""Stable policy and output-schema contracts for daily portfolio decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from config.constants import FORECAST_HORIZONS, RANDOM_STATE, TOP_K
from src.core.cache import fingerprint
from src.targets import (
    LEGACY_TARGET_SCHEMA_VERSION,
    RELEVANCE_FORMULA_V3_VERSION,
    TARGET_SCHEMA_V3_VERSION,
    TargetConfig,
    TargetNameSchema,
)


DrawdownProbabilitySemantic = Literal["safety_probability"]
HorizonAggregationMethod = Literal["weighted_mean_conservative_risk"]
InsufficientCandidatesPolicy = Literal["hold_cash", "reject"]
OptimizerMethod = Literal["deterministic_two_pass"]


def _integer(name: str, value: Any, *, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _finite(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None:
        invalid = normalized < minimum if minimum_inclusive else normalized <= minimum
        if invalid:
            relation = "at least" if minimum_inclusive else "greater than"
            raise ValueError(f"{name} must be {relation} {minimum}.")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return normalized


def _optional_finite(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _finite(name, value, minimum=minimum, maximum=maximum)


def _probability(name: str, value: Any) -> float:
    return _finite(name, value, minimum=0.0, maximum=1.0)


def _choice(name: str, value: Any, supported: tuple[str, ...]) -> str:
    if value not in supported:
        choices = ", ".join(repr(item) for item in supported)
        raise ValueError(f"{name} must be one of: {choices}.")
    return str(value)


def _columns(name: str, values: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(values, tuple) or not values:
        raise TypeError(f"{name} must be a non-empty tuple.")
    normalized = tuple(
        value.strip() if isinstance(value, str) else value for value in values
    )
    if (
        any(not isinstance(value, str) or not value for value in normalized)
        or len(normalized) != len(set(normalized))
    ):
        raise ValueError(f"{name} must contain unique non-blank names.")
    return tuple(value for value in normalized if isinstance(value, str))


@dataclass(frozen=True, slots=True)
class CandidateSelectionConfig:
    """Stage-B candidate funnel and its maximum selectable universe."""

    top_k: int = TOP_K
    rank_column: str = "DailyRank"
    score_column: str = "RankingScore"
    tie_break_columns: tuple[str, ...] = ("RankingScore", "Symbol")

    def __post_init__(self) -> None:
        top_k = _integer("top_k", self.top_k)
        rank = self.rank_column.strip() if isinstance(self.rank_column, str) else ""
        score = self.score_column.strip() if isinstance(self.score_column, str) else ""
        if rank != "DailyRank" or score != "RankingScore":
            raise ValueError(
                "Candidate selection must use DailyRank and RankingScore."
            )
        ties = _columns("tie_break_columns", self.tie_break_columns)
        if ties != ("RankingScore", "Symbol"):
            raise ValueError(
                "tie_break_columns must be RankingScore descending then Symbol ascending."
            )
        object.__setattr__(self, "top_k", top_k)
        object.__setattr__(self, "rank_column", rank)
        object.__setattr__(self, "score_column", score)
        object.__setattr__(self, "tie_break_columns", ties)


@dataclass(frozen=True, slots=True)
class RiskFilterConfig:
    """Stage-A thresholds applied after Stage-B candidate selection."""

    minimum_expected_return: float = 0.0
    minimum_return_probability: float = 0.50
    minimum_drawdown_safety_probability: float = 0.50
    maximum_downside_risk: float = 0.10
    maximum_uncertainty: float = 0.20
    maximum_time_to_peak: float | None = None
    require_crossing_corrected_quantiles: bool = True
    drawdown_probability_semantic: DrawdownProbabilitySemantic = (
        "safety_probability"
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "minimum_expected_return",
            _finite("minimum_expected_return", self.minimum_expected_return),
        )
        object.__setattr__(
            self,
            "minimum_return_probability",
            _probability(
                "minimum_return_probability", self.minimum_return_probability
            ),
        )
        object.__setattr__(
            self,
            "minimum_drawdown_safety_probability",
            _probability(
                "minimum_drawdown_safety_probability",
                self.minimum_drawdown_safety_probability,
            ),
        )
        for name in ("maximum_downside_risk", "maximum_uncertainty"):
            object.__setattr__(
                self,
                name,
                _finite(name, getattr(self, name), minimum=0.0),
            )
        object.__setattr__(
            self,
            "maximum_time_to_peak",
            _optional_finite(
                "maximum_time_to_peak",
                self.maximum_time_to_peak,
                minimum=0.0,
            ),
        )
        if not isinstance(self.require_crossing_corrected_quantiles, bool):
            raise TypeError("require_crossing_corrected_quantiles must be boolean.")
        object.__setattr__(
            self,
            "drawdown_probability_semantic",
            _choice(
                "drawdown_probability_semantic",
                self.drawdown_probability_semantic,
                ("safety_probability",),
            ),
        )


@dataclass(frozen=True, slots=True)
class HorizonCombinationConfig:
    """Deterministic combination policy for the configured forecast horizons."""

    weights: tuple[float, ...] = (0.50, 0.50)
    method: HorizonAggregationMethod = "weighted_mean_conservative_risk"
    maximum_expected_return_disagreement: float = 0.10
    require_complete_horizons: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.weights, tuple) or not self.weights:
            raise TypeError("weights must be a non-empty tuple.")
        weights = tuple(_finite("horizon weight", value, minimum=0.0) for value in self.weights)
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("horizon weights must sum to one.")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(
            self,
            "method",
            _choice(
                "method",
                self.method,
                ("weighted_mean_conservative_risk",),
            ),
        )
        object.__setattr__(
            self,
            "maximum_expected_return_disagreement",
            _finite(
                "maximum_expected_return_disagreement",
                self.maximum_expected_return_disagreement,
                minimum=0.0,
            ),
        )
        if not isinstance(self.require_complete_horizons, bool):
            raise TypeError("require_complete_horizons must be boolean.")


@dataclass(frozen=True, slots=True)
class PortfolioConstraintConfig:
    """Capital, tradability, liquidity, and concentration constraints."""

    maximum_position_weight: float = 0.35
    maximum_sector_weight: float = 0.50
    minimum_cash_reserve: float = 0.10
    maximum_turnover: float = 0.50
    minimum_average_daily_value: float = 0.0
    maximum_value_participation: float = 0.10
    minimum_order_value: float = 0.0
    maximum_holdings_age_sessions: int = 1
    require_tradable: bool = True
    allow_fractional_shares: bool = False
    round_lot_size: int = 1
    excluded_sectors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "maximum_position_weight",
            "maximum_sector_weight",
            "minimum_cash_reserve",
            "maximum_value_participation",
        ):
            value = _probability(name, getattr(self, name))
            if name in {
                "maximum_position_weight",
                "maximum_sector_weight",
                "maximum_value_participation",
            } and value == 0.0:
                raise ValueError(f"{name} must be greater than zero.")
            object.__setattr__(self, name, value)
        if self.minimum_cash_reserve == 1.0:
            raise ValueError("minimum_cash_reserve must be below one.")
        if self.maximum_sector_weight < self.maximum_position_weight:
            raise ValueError(
                "maximum_sector_weight cannot be below maximum_position_weight."
            )
        object.__setattr__(
            self,
            "maximum_turnover",
            _finite("maximum_turnover", self.maximum_turnover, minimum=0.0, maximum=2.0),
        )
        for name in ("minimum_average_daily_value", "minimum_order_value"):
            object.__setattr__(
                self,
                name,
                _finite(name, getattr(self, name), minimum=0.0),
            )
        object.__setattr__(
            self,
            "maximum_holdings_age_sessions",
            _integer(
                "maximum_holdings_age_sessions",
                self.maximum_holdings_age_sessions,
                minimum=0,
            ),
        )
        for name in ("require_tradable", "allow_fractional_shares"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        lot = _integer("round_lot_size", self.round_lot_size)
        if self.allow_fractional_shares and lot != 1:
            raise ValueError(
                "round_lot_size must be one when fractional shares are enabled."
            )
        sectors = tuple(
            value.strip() if isinstance(value, str) else value
            for value in self.excluded_sectors
        )
        if any(not isinstance(value, str) or not value for value in sectors):
            raise ValueError("excluded_sectors must contain non-blank strings.")
        if len(sectors) != len(set(sectors)):
            raise ValueError("excluded_sectors must be unique.")
        object.__setattr__(self, "round_lot_size", lot)
        object.__setattr__(self, "excluded_sectors", tuple(sorted(sectors)))


@dataclass(frozen=True, slots=True)
class PortfolioObjectiveConfig:
    """Coefficients and numerical policy for deterministic optimization."""

    expected_return_weight: float = 1.0
    covariance_risk_penalty: float = 1.0
    downside_penalty: float = 1.0
    uncertainty_penalty: float = 0.25
    turnover_penalty: float = 0.10
    transaction_cost_penalty: float = 1.0
    estimated_transaction_cost_bps: float = 100.0
    covariance_lookback_sessions: int = 60
    minimum_covariance_observations: int = 20
    covariance_shrinkage: float = 0.10
    method: OptimizerMethod = "deterministic_two_pass"
    insufficient_candidates_policy: InsufficientCandidatesPolicy = "hold_cash"
    solver_tolerance: float = 1e-9
    maximum_iterations: int = 1_000
    random_state: int = RANDOM_STATE

    def __post_init__(self) -> None:
        for name in (
            "expected_return_weight",
            "covariance_risk_penalty",
            "downside_penalty",
            "uncertainty_penalty",
            "turnover_penalty",
            "transaction_cost_penalty",
            "estimated_transaction_cost_bps",
        ):
            value = _finite(name, getattr(self, name), minimum=0.0)
            if name == "expected_return_weight" and value == 0.0:
                raise ValueError("expected_return_weight must be greater than zero.")
            object.__setattr__(self, name, value)
        lookback = _integer(
            "covariance_lookback_sessions", self.covariance_lookback_sessions, minimum=2
        )
        observations = _integer(
            "minimum_covariance_observations",
            self.minimum_covariance_observations,
            minimum=2,
        )
        if observations > lookback:
            raise ValueError(
                "minimum_covariance_observations cannot exceed "
                "covariance_lookback_sessions."
            )
        object.__setattr__(self, "covariance_lookback_sessions", lookback)
        object.__setattr__(self, "minimum_covariance_observations", observations)
        object.__setattr__(
            self,
            "covariance_shrinkage",
            _probability("covariance_shrinkage", self.covariance_shrinkage),
        )
        object.__setattr__(
            self,
            "method",
            _choice("method", self.method, ("deterministic_two_pass",)),
        )
        object.__setattr__(
            self,
            "insufficient_candidates_policy",
            _choice(
                "insufficient_candidates_policy",
                self.insufficient_candidates_policy,
                ("hold_cash", "reject"),
            ),
        )
        object.__setattr__(
            self,
            "solver_tolerance",
            _finite(
                "solver_tolerance",
                self.solver_tolerance,
                minimum=0.0,
                minimum_inclusive=False,
            ),
        )
        object.__setattr__(
            self,
            "maximum_iterations",
            _integer("maximum_iterations", self.maximum_iterations),
        )
        object.__setattr__(
            self,
            "random_state",
            _integer("random_state", self.random_state, minimum=0),
        )


@dataclass(frozen=True, slots=True)
class PortfolioOutputSchema:
    """Canonical decision and non-executable order-intent schemas."""

    schema_version: str = "1"
    decision_columns: tuple[str, ...] = (
        "Date",
        "Symbol",
        "Sector",
        "Selected",
        "FinalRank",
        "EligibilityStatus",
        "RejectionReasons",
        "CombinedRankingScore",
        "CombinedExpectedReturn",
        "CombinedReturnProbability",
        "CombinedDrawdownSafetyProbability",
        "CombinedDownsideRisk",
        "CombinedUncertainty",
        "HorizonDisagreement",
        "AverageDailyValue",
        "EstimatedCapacity",
        "ReferencePrice",
        "PortfolioValue",
        "CashBefore",
        "TargetCash",
        "CurrentQuantity",
        "CurrentWeight",
        "TargetQuantity",
        "TargetWeight",
        "WeightDelta",
        "GrossTradeNotional",
        "EstimatedTransactionCost",
        "NetTradeNotional",
        "PredictionArtifactId",
        "PredictionDataFingerprint",
        "ChampionBundleId",
        "ChampionGeneration",
        "ChampionEventId",
        "FeatureArtifactId",
        "FeatureDataFingerprint",
        "HoldingsSnapshotId",
        "HoldingsDataFingerprint",
        "RequestedPositionCount",
        "PortfolioConfigurationFingerprint",
        "PortfolioOutputSchemaFingerprint",
        "TradabilityArtifactId",
        "TradabilityDataFingerprint",
        "TradabilitySnapshotFingerprint",
    )
    order_intent_columns: tuple[str, ...] = (
        "Date",
        "IntentId",
        "Symbol",
        "Side",
        "IntentStatus",
        "ReferencePrice",
        "CurrentQuantity",
        "TargetQuantity",
        "QuantityDelta",
        "CurrentWeight",
        "TargetWeight",
        "GrossNotional",
        "EstimatedTransactionCost",
        "NetNotional",
        "CapacityUtilization",
        "ReasonCodes",
        "PredictionArtifactId",
        "PredictionDataFingerprint",
        "ChampionBundleId",
        "ChampionGeneration",
        "ChampionEventId",
        "FeatureArtifactId",
        "FeatureDataFingerprint",
        "HoldingsSnapshotId",
        "HoldingsDataFingerprint",
        "RequestedPositionCount",
        "PortfolioConfigurationFingerprint",
        "PortfolioOutputSchemaFingerprint",
        "TradabilityArtifactId",
        "TradabilityDataFingerprint",
        "TradabilitySnapshotFingerprint",
    )

    def __post_init__(self) -> None:
        version = self.schema_version.strip() if isinstance(self.schema_version, str) else ""
        if not version:
            raise ValueError("schema_version must be a non-blank string.")
        decisions = _columns("decision_columns", self.decision_columns)
        intents = _columns("order_intent_columns", self.order_intent_columns)
        if decisions[:2] != ("Date", "Symbol"):
            raise ValueError("Decision output must begin with Date and Symbol.")
        if intents[:3] != ("Date", "IntentId", "Symbol"):
            raise ValueError(
                "Order-intent output must begin with Date, IntentId and Symbol."
            )
        required_lineage = {
            "PredictionArtifactId",
            "PredictionDataFingerprint",
            "ChampionBundleId",
            "ChampionGeneration",
            "ChampionEventId",
            "FeatureArtifactId",
            "FeatureDataFingerprint",
            "HoldingsSnapshotId",
            "HoldingsDataFingerprint",
            "RequestedPositionCount",
            "PortfolioConfigurationFingerprint",
            "PortfolioOutputSchemaFingerprint",
            "TradabilityArtifactId",
            "TradabilityDataFingerprint",
            "TradabilitySnapshotFingerprint",
        }
        if not required_lineage.issubset(decisions) or not required_lineage.issubset(
            intents
        ):
            raise ValueError("Decision and order-intent schemas require full lineage.")
        object.__setattr__(self, "schema_version", version)
        object.__setattr__(self, "decision_columns", decisions)
        object.__setattr__(self, "order_intent_columns", intents)

    @property
    def data_fingerprint(self) -> str:
        """Return the deterministic identity of both persisted schemas."""
        return fingerprint(self)

    @classmethod
    def from_target_config(cls, target: TargetConfig) -> PortfolioOutputSchema:
        """Return the portfolio artifact schema paired with a target schema."""
        if not isinstance(target, TargetConfig):
            raise TypeError("target must be TargetConfig.")
        return cls(
            schema_version=(
                "1"
                if target.schema_version == LEGACY_TARGET_SCHEMA_VERSION
                else "2" if target.schema_version != TARGET_SCHEMA_V3_VERSION else "3"
            )
        )


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    """Complete versioned policy for prediction-to-order-intent decisions."""

    horizons: tuple[int, ...] = FORECAST_HORIZONS
    target_schema_version: str = LEGACY_TARGET_SCHEMA_VERSION
    return_threshold: float = 0.10
    maximum_drawdown_threshold: float = 0.05
    candidate_selection: CandidateSelectionConfig = field(
        default_factory=CandidateSelectionConfig
    )
    risk_filter: RiskFilterConfig = field(default_factory=RiskFilterConfig)
    horizon_combination: HorizonCombinationConfig = field(
        default_factory=HorizonCombinationConfig
    )
    constraints: PortfolioConstraintConfig = field(
        default_factory=PortfolioConstraintConfig
    )
    objective: PortfolioObjectiveConfig = field(
        default_factory=PortfolioObjectiveConfig
    )
    output: PortfolioOutputSchema | None = None

    def __post_init__(self) -> None:
        horizons = tuple(self.horizons)
        if horizons != FORECAST_HORIZONS:
            raise ValueError(
                f"Portfolio horizons must be the production horizons {FORECAST_HORIZONS}."
            )
        target = TargetConfig(
            horizons=horizons,
            schema_version=self.target_schema_version,
            relevance_formula_version=(
                RELEVANCE_FORMULA_V3_VERSION
                if self.target_schema_version == TARGET_SCHEMA_V3_VERSION
                else "2"
            ),
            return_threshold=self.return_threshold,
            maximum_drawdown_threshold=self.maximum_drawdown_threshold,
        )
        output = self.output or PortfolioOutputSchema.from_target_config(target)
        expected_types = {
            "candidate_selection": CandidateSelectionConfig,
            "risk_filter": RiskFilterConfig,
            "horizon_combination": HorizonCombinationConfig,
            "constraints": PortfolioConstraintConfig,
            "objective": PortfolioObjectiveConfig,
        }
        for name, expected in expected_types.items():
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be {expected.__name__}.")
        if not isinstance(output, PortfolioOutputSchema):
            raise TypeError("output must be PortfolioOutputSchema.")
        if (
            target.schema_version == TARGET_SCHEMA_V3_VERSION
            and self.risk_filter.maximum_time_to_peak is not None
        ):
            raise ValueError(
                "maximum_time_to_peak is unavailable for target schema v3."
            )
        if output != PortfolioOutputSchema.from_target_config(target):
            raise ValueError("output must match the configured target schema.")
        if len(self.horizon_combination.weights) != len(horizons):
            raise ValueError("One horizon weight is required for every horizon.")
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "target_schema_version", target.schema_version)
        object.__setattr__(self, "return_threshold", target.return_threshold)
        object.__setattr__(
            self,
            "maximum_drawdown_threshold",
            target.maximum_drawdown_threshold,
        )
        object.__setattr__(self, "output", output)

    @property
    def target_config(self) -> TargetConfig:
        """Return the target identity required from daily inference."""
        return TargetConfig(
            horizons=self.horizons,
            schema_version=self.target_schema_version,
            relevance_formula_version=(
                RELEVANCE_FORMULA_V3_VERSION
                if self.target_schema_version == TARGET_SCHEMA_V3_VERSION
                else "2"
            ),
            return_threshold=self.return_threshold,
            maximum_drawdown_threshold=self.maximum_drawdown_threshold,
        )

    @property
    def target_columns(self):
        """Return canonical target columns for the portfolio's first horizon."""
        return TargetNameSchema(self.target_config).for_horizon(self.horizons[0])

    @property
    def return_event_target(self) -> str:
        return self.target_columns.classification[0]

    @property
    def downside_safety_target(self) -> str:
        return self.target_columns.classification[1]

    @classmethod
    def from_target_config(
        cls,
        target: TargetConfig,
        **overrides: object,
    ) -> PortfolioConfig:
        """Build portfolio selection and audit policy for one target schema."""
        if not isinstance(target, TargetConfig):
            raise TypeError("target must be TargetConfig.")
        if target.horizons != FORECAST_HORIZONS:
            raise ValueError(
                f"Portfolio horizons must be the production horizons {FORECAST_HORIZONS}."
            )
        if any(
            name in overrides
            for name in (
                "horizons",
                "target_schema_version",
                "return_threshold",
                "maximum_drawdown_threshold",
                "output",
            )
        ):
            raise TypeError("Target-derived portfolio fields cannot be overridden.")
        return cls(
            horizons=target.horizons,
            target_schema_version=target.schema_version,
            return_threshold=target.return_threshold,
            maximum_drawdown_threshold=target.maximum_drawdown_threshold,
            output=PortfolioOutputSchema.from_target_config(target),
            **overrides,
        )

    @property
    def configuration_fingerprint(self) -> str:
        """Return a deterministic identity for every decision policy."""
        return fingerprint(self)

    @property
    def output_schema_fingerprint(self) -> str:
        """Return the independent persisted-schema fingerprint."""
        assert self.output is not None
        return self.output.data_fingerprint


__all__ = [
    "CandidateSelectionConfig",
    "DrawdownProbabilitySemantic",
    "HorizonAggregationMethod",
    "HorizonCombinationConfig",
    "InsufficientCandidatesPolicy",
    "OptimizerMethod",
    "PortfolioConfig",
    "PortfolioConstraintConfig",
    "PortfolioObjectiveConfig",
    "PortfolioOutputSchema",
    "RiskFilterConfig",
]
