"""Validated configuration for leakage-safe model evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from config.constants import BUY_K, QUANTILES, TOP_K
from config.settings import Settings
from src.models import ModelFamily, ModelTrainingConfig
from src.models.configuration import XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE
from src.models.predictions import PredictionPartition


EvaluationErrorPolicy = Literal["raise", "collect"]
CalibrationBinningStrategy = Literal["uniform", "quantile"]
RankingBaselineStrategy = Literal["symbol_mean", "global_mean"]
TemporalDiagnosticFrequency = Literal["year", "quarter", "month"]
AcceptanceRuleKind = Literal["absolute", "baseline_improvement"]
AcceptanceMetricScope = Literal["fold", "pooled"]
AcceptanceAggregation = Literal["worst", "mean"]
AcceptanceOperator = Literal["lt", "lte", "gt", "gte"]


def _positive_integer(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _finite_non_negative(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return normalized


def _quantiles(values: Any) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("quantiles must be an iterable of numeric levels.")
    try:
        normalized = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise TypeError("quantiles must contain numeric levels.") from error
    if (
        len(normalized) < 2
        or tuple(sorted(set(normalized))) != normalized
        or any(
            not math.isfinite(value) or not 0.0 < value < 1.0 for value in normalized
        )
    ):
        raise ValueError(
            "quantiles must contain at least two unique increasing levels in (0, 1)."
        )
    return normalized


def _positive_unique_integers(name: str, values: Any) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of integers.")
    try:
        normalized = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of integers.") from error
    if (
        not normalized
        or any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in normalized
        )
        or any(value <= 0 for value in normalized)
        or tuple(sorted(set(normalized))) != normalized
    ):
        raise ValueError(f"{name} must contain unique increasing positive integers.")
    return normalized


@dataclass(frozen=True, slots=True)
class OOFAssemblyConfig:
    """Explicit overlap resolution and bounded collision diagnostics."""

    maximum_collision_examples: int = 20
    overlap_policy: str = "raise"

    def __post_init__(self) -> None:
        if self.overlap_policy not in {"raise", "earliest_fold_per_date"}:
            raise ValueError("Unsupported OOF overlap_policy.")
        object.__setattr__(
            self,
            "maximum_collision_examples",
            _positive_integer(
                "maximum_collision_examples",
                self.maximum_collision_examples,
            ),
        )


@dataclass(frozen=True, slots=True)
class QuantileEvaluationConfig:
    """Metrics and raw/effective comparison policy for joint quantiles."""

    quantiles: tuple[float, ...] = QUANTILES
    coverage_interval: tuple[float, float] = (0.10, 0.90)
    evaluate_raw: bool = True
    evaluate_effective: bool = True
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        levels = _quantiles(self.quantiles)
        if 0.5 not in levels:
            raise ValueError("quantiles must include the Q50 median level.")
        try:
            interval = tuple(float(value) for value in self.coverage_interval)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "coverage_interval must contain two quantile levels."
            ) from error
        if (
            len(interval) != 2
            or interval[0] >= interval[1]
            or any(value not in levels for value in interval)
        ):
            raise ValueError(
                "coverage_interval must contain two increasing configured quantiles."
            )
        if not isinstance(self.evaluate_raw, bool) or not isinstance(
            self.evaluate_effective, bool
        ):
            raise TypeError("quantile evaluation flags must be boolean.")
        if not self.evaluate_raw and not self.evaluate_effective:
            raise ValueError(
                "At least one quantile prediction representation is required."
            )
        epsilon = _finite_non_negative("epsilon", self.epsilon)
        if epsilon == 0.0:
            raise ValueError("epsilon must be greater than zero.")
        object.__setattr__(self, "quantiles", levels)
        object.__setattr__(self, "coverage_interval", interval)
        object.__setattr__(self, "epsilon", epsilon)


@dataclass(frozen=True, slots=True)
class ClassificationEvaluationConfig:
    """Probability discrimination and calibration evaluation policy."""

    calibration_bins: int = 10
    binning_strategy: CalibrationBinningStrategy = "quantile"
    minimum_class_count: int = 1
    evaluate_raw: bool = True
    evaluate_calibrated: bool = True
    probability_epsilon: float = 1e-15

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "calibration_bins",
            _positive_integer("calibration_bins", self.calibration_bins),
        )
        object.__setattr__(
            self,
            "minimum_class_count",
            _positive_integer("minimum_class_count", self.minimum_class_count),
        )
        if self.binning_strategy not in ("uniform", "quantile"):
            raise ValueError("binning_strategy must be 'uniform' or 'quantile'.")
        if not isinstance(self.evaluate_raw, bool) or not isinstance(
            self.evaluate_calibrated, bool
        ):
            raise TypeError("classifier evaluation flags must be boolean.")
        if not self.evaluate_raw and not self.evaluate_calibrated:
            raise ValueError(
                "At least one classifier probability representation is required."
            )
        epsilon = _finite_non_negative(
            "probability_epsilon",
            self.probability_epsilon,
        )
        if epsilon == 0.0 or epsilon >= 0.5:
            raise ValueError("probability_epsilon must lie in (0, 0.5).")
        object.__setattr__(self, "probability_epsilon", epsilon)


@dataclass(frozen=True, slots=True)
class RankingEvaluationConfig:
    """Daily-query metric policy tied to the configured relevance grades."""

    top_k_values: tuple[int, ...] = (TOP_K,)
    minimum_group_size: int = 2
    maximum_relevance_grade: int = XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE
    exponential_gain: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "top_k_values",
            _positive_unique_integers("top_k_values", self.top_k_values),
        )
        object.__setattr__(
            self,
            "minimum_group_size",
            _positive_integer("minimum_group_size", self.minimum_group_size),
        )
        object.__setattr__(
            self,
            "maximum_relevance_grade",
            _positive_integer(
                "maximum_relevance_grade",
                self.maximum_relevance_grade,
            ),
        )
        if self.minimum_group_size < 2:
            raise ValueError("minimum_group_size must be at least two.")
        if not isinstance(self.exponential_gain, bool):
            raise TypeError("exponential_gain must be boolean.")
        if (
            self.exponential_gain
            and self.maximum_relevance_grade > XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE
        ):
            raise ValueError(
                "Exponential NDCG gain supports relevance grades only through "
                f"{XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE}."
            )


@dataclass(frozen=True, slots=True)
class TopKSignalEvaluationConfig:
    """Compact equal-weight signal simulation policy used during evaluation."""

    k_values: tuple[int, ...] = (BUY_K, TOP_K)
    transaction_cost_bps: float = 0.0
    minimum_dates: int = 1
    annual_trading_periods: int = 252
    charge_initial_turnover: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "k_values",
            _positive_unique_integers("k_values", self.k_values),
        )
        transaction_cost_bps = _finite_non_negative(
            "transaction_cost_bps",
            self.transaction_cost_bps,
        )
        if transaction_cost_bps > 10_000.0:
            raise ValueError("transaction_cost_bps must not exceed 10000.")
        object.__setattr__(self, "transaction_cost_bps", transaction_cost_bps)
        object.__setattr__(
            self,
            "minimum_dates",
            _positive_integer("minimum_dates", self.minimum_dates),
        )
        object.__setattr__(
            self,
            "annual_trading_periods",
            _positive_integer(
                "annual_trading_periods",
                self.annual_trading_periods,
            ),
        )
        if not isinstance(self.charge_initial_turnover, bool):
            raise TypeError("charge_initial_turnover must be boolean.")


@dataclass(frozen=True, slots=True)
class BaselineEvaluationConfig:
    """Training-only policies for fold-specific forecast baselines."""

    use_training_sample_weight: bool = True
    ranking_strategy: RankingBaselineStrategy = "symbol_mean"
    minimum_training_rows: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.use_training_sample_weight, bool):
            raise TypeError("use_training_sample_weight must be boolean.")
        if self.ranking_strategy not in ("symbol_mean", "global_mean"):
            raise ValueError("ranking_strategy must be 'symbol_mean' or 'global_mean'.")
        object.__setattr__(
            self,
            "minimum_training_rows",
            _positive_integer("minimum_training_rows", self.minimum_training_rows),
        )


@dataclass(frozen=True, slots=True)
class DiagnosticsEvaluationConfig:
    """Temporal, regime, and cross-sectional diagnostic slicing policy."""

    temporal_frequency: TemporalDiagnosticFrequency = "year"
    minimum_slice_rows: int = 2
    minimum_slice_dates: int = 1
    minimum_cross_section_size: int = 2
    regime_column: str = "MarketRegime"
    sector_column: str = "Sector"
    include_sector_slices: bool = True
    include_regime_slices: bool = True

    def __post_init__(self) -> None:
        if self.temporal_frequency not in ("year", "quarter", "month"):
            raise ValueError(
                "temporal_frequency must be 'year', 'quarter', or 'month'."
            )
        for name in (
            "minimum_slice_rows",
            "minimum_slice_dates",
            "minimum_cross_section_size",
        ):
            object.__setattr__(
                self,
                name,
                _positive_integer(name, getattr(self, name)),
            )
        if self.minimum_cross_section_size < 2:
            raise ValueError("minimum_cross_section_size must be at least two.")
        for name in ("regime_column", "sector_column"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")
            object.__setattr__(self, name, value.strip())
        if self.regime_column == self.sector_column:
            raise ValueError("regime_column and sector_column must differ.")
        if not isinstance(self.include_regime_slices, bool):
            raise TypeError("include_regime_slices must be boolean.")
        if not isinstance(self.include_sector_slices, bool):
            raise TypeError("include_sector_slices must be boolean.")


@dataclass(frozen=True, slots=True)
class AcceptanceRuleConfig:
    """One declarative threshold or model-vs-baseline acceptance rule."""

    rule_name: str
    metric_name: str
    operator: AcceptanceOperator
    threshold: float
    family: ModelFamily | None = None
    target_names: tuple[str, ...] = ()
    horizons: tuple[int, ...] = ()
    kind: AcceptanceRuleKind = "absolute"
    scope: AcceptanceMetricScope = "fold"
    aggregation: AcceptanceAggregation = "worst"

    def __post_init__(self) -> None:
        for name in ("rule_name", "metric_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")
            normalized = value.strip()
            if any(
                not (character.isalnum() or character in "._-")
                for character in normalized
            ):
                raise ValueError(
                    f"{name} may contain only letters, digits, '.', '_' and '-'."
                )
            object.__setattr__(self, name, normalized)
        if self.operator not in ("lt", "lte", "gt", "gte"):
            raise ValueError("operator must be lt, lte, gt, or gte.")
        if not isinstance(self.threshold, (int, float)) or isinstance(
            self.threshold, bool
        ):
            raise TypeError("threshold must be numeric.")
        threshold = float(self.threshold)
        if not math.isfinite(threshold):
            raise ValueError("threshold must be finite.")
        family = self.family
        if family is not None:
            try:
                family = ModelFamily(family)
            except (TypeError, ValueError) as error:
                raise ValueError("family is unsupported.") from error
        targets = _unique_names("target_names", self.target_names)
        horizons = _optional_positive_integers("horizons", self.horizons)
        if self.kind not in ("absolute", "baseline_improvement"):
            raise ValueError("kind must be absolute or baseline_improvement.")
        if self.scope not in ("fold", "pooled"):
            raise ValueError("scope must be fold or pooled.")
        if self.aggregation not in ("worst", "mean"):
            raise ValueError("aggregation must be worst or mean.")
        if self.kind == "baseline_improvement" and self.scope != "fold":
            raise ValueError("Baseline-improvement rules require fold-scoped metrics.")
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "target_names", targets)
        object.__setattr__(self, "horizons", horizons)


def _unique_names(name: str, values: Any) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of names.")
    try:
        raw = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of names.") from error
    if any(not isinstance(value, str) or not value.strip() for value in raw):
        raise ValueError(f"{name} must contain non-blank strings.")
    normalized = tuple(value.strip() for value in raw)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{name} cannot contain duplicates.")
    return normalized


def _optional_positive_integers(name: str, values: Any) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of integers.")
    try:
        normalized = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of integers.") from error
    if (
        any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in normalized
        )
        or tuple(sorted(set(normalized))) != normalized
    ):
        raise ValueError(f"{name} must contain unique increasing positive integers.")
    return normalized


def _baseline_rule(
    phase: str,
    family: ModelFamily,
    metric_name: str,
) -> AcceptanceRuleConfig:
    return AcceptanceRuleConfig(
        rule_name=f"{phase}_{family.value}_beats_baseline",
        metric_name=metric_name,
        operator="gte",
        threshold=0.0,
        family=family,
        kind="baseline_improvement",
        scope="fold",
        aggregation="worst",
    )


@dataclass(frozen=True, slots=True)
class AcceptanceEvaluationConfig:
    """Leakage-safe validation-candidate and held-out final acceptance policy."""

    candidate_rules: tuple[AcceptanceRuleConfig, ...] = field(
        default_factory=lambda: (
            _baseline_rule(
                "candidate", ModelFamily.QUANTILE, "effective_mean_pinball_loss"
            ),
            _baseline_rule(
                "candidate", ModelFamily.CLASSIFICATION, "calibrated_brier_score"
            ),
            _baseline_rule("candidate", ModelFamily.RANKING, f"ndcg_at_{TOP_K}"),
        )
    )
    final_rules: tuple[AcceptanceRuleConfig, ...] = field(
        default_factory=lambda: (
            _baseline_rule(
                "final", ModelFamily.QUANTILE, "effective_mean_pinball_loss"
            ),
            _baseline_rule(
                "final", ModelFamily.CLASSIFICATION, "calibrated_brier_score"
            ),
            _baseline_rule("final", ModelFamily.RANKING, f"ndcg_at_{TOP_K}"),
        )
    )

    def __post_init__(self) -> None:
        for name in ("candidate_rules", "final_rules"):
            values = tuple(getattr(self, name))
            if (
                not values
                or any(not isinstance(value, AcceptanceRuleConfig) for value in values)
                or len({value.rule_name for value in values}) != len(values)
            ):
                raise ValueError(f"{name} must contain non-empty uniquely named rules.")
            object.__setattr__(self, name, values)

    @classmethod
    def for_top_k(cls, top_k: int) -> AcceptanceEvaluationConfig:
        """Derive ranking acceptance metric names from the training Top-K policy."""
        top_k = _positive_integer("top_k", top_k)
        return cls(
            candidate_rules=(
                _baseline_rule(
                    "candidate",
                    ModelFamily.QUANTILE,
                    "effective_mean_pinball_loss",
                ),
                _baseline_rule(
                    "candidate",
                    ModelFamily.CLASSIFICATION,
                    "calibrated_brier_score",
                ),
                _baseline_rule("candidate", ModelFamily.RANKING, f"ndcg_at_{top_k}"),
            ),
            final_rules=(
                _baseline_rule(
                    "final", ModelFamily.QUANTILE, "effective_mean_pinball_loss"
                ),
                _baseline_rule(
                    "final", ModelFamily.CLASSIFICATION, "calibrated_brier_score"
                ),
                _baseline_rule("final", ModelFamily.RANKING, f"ndcg_at_{top_k}"),
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Top-level immutable policy for one complete model-evaluation run."""

    partitions: tuple[PredictionPartition, ...] = (
        PredictionPartition.VALIDATION,
        PredictionPartition.TEST,
    )
    quantile: QuantileEvaluationConfig = field(default_factory=QuantileEvaluationConfig)
    classification: ClassificationEvaluationConfig = field(
        default_factory=ClassificationEvaluationConfig
    )
    ranking: RankingEvaluationConfig = field(default_factory=RankingEvaluationConfig)
    top_k_signal: TopKSignalEvaluationConfig = field(
        default_factory=TopKSignalEvaluationConfig
    )
    baseline: BaselineEvaluationConfig = field(default_factory=BaselineEvaluationConfig)
    diagnostics: DiagnosticsEvaluationConfig = field(
        default_factory=DiagnosticsEvaluationConfig
    )
    acceptance: AcceptanceEvaluationConfig = field(
        default_factory=AcceptanceEvaluationConfig
    )
    oof: OOFAssemblyConfig = field(default_factory=OOFAssemblyConfig)
    minimum_rows: int = 1
    minimum_dates: int = 1
    evaluate_per_fold: bool = True
    evaluate_pooled: bool = True
    error_policy: EvaluationErrorPolicy = "raise"
    schema_version: str = "1"

    def __post_init__(self) -> None:
        try:
            partitions = tuple(PredictionPartition(value) for value in self.partitions)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "partitions contain an unsupported prediction partition."
            ) from error
        canonical = tuple(value for value in PredictionPartition if value in partitions)
        if (
            not partitions
            or len(partitions) != len(set(partitions))
            or partitions != canonical
        ):
            raise ValueError("partitions must be unique and in canonical order.")
        nested = (
            ("quantile", self.quantile, QuantileEvaluationConfig),
            ("classification", self.classification, ClassificationEvaluationConfig),
            ("ranking", self.ranking, RankingEvaluationConfig),
            ("top_k_signal", self.top_k_signal, TopKSignalEvaluationConfig),
            ("baseline", self.baseline, BaselineEvaluationConfig),
            ("diagnostics", self.diagnostics, DiagnosticsEvaluationConfig),
            ("acceptance", self.acceptance, AcceptanceEvaluationConfig),
            ("oof", self.oof, OOFAssemblyConfig),
        )
        for name, value, expected_type in nested:
            if not isinstance(value, expected_type):
                raise TypeError(f"{name} has an invalid configuration type.")
        for name in ("minimum_rows", "minimum_dates"):
            object.__setattr__(
                self,
                name,
                _positive_integer(name, getattr(self, name)),
            )
        if not isinstance(self.evaluate_per_fold, bool) or not isinstance(
            self.evaluate_pooled, bool
        ):
            raise TypeError("evaluation aggregation flags must be boolean.")
        if not self.evaluate_per_fold and not self.evaluate_pooled:
            raise ValueError("At least one evaluation aggregation is required.")
        if self.error_policy not in ("raise", "collect"):
            raise ValueError("error_policy must be 'raise' or 'collect'.")
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ValueError("schema_version must be a non-blank string.")
        object.__setattr__(self, "partitions", partitions)
        object.__setattr__(self, "schema_version", self.schema_version.strip())

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        model_config: ModelTrainingConfig | None = None,
        **overrides: Any,
    ) -> EvaluationConfig:
        """Derive metric identities from the exact training configuration."""
        if not isinstance(settings, Settings):
            raise TypeError("settings must be Settings.")
        models = model_config or ModelTrainingConfig.from_settings(settings)
        if not isinstance(models, ModelTrainingConfig):
            raise TypeError("model_config must be ModelTrainingConfig.")
        protected = {"quantile", "ranking", "top_k_signal", "acceptance"}
        overlap = sorted(protected.intersection(overrides))
        if overlap:
            raise TypeError(
                f"Settings-derived evaluation configurations cannot be overridden: {overlap}."
            )
        quantiles = models.quantile.quantiles
        return cls(
            quantile=QuantileEvaluationConfig(
                quantiles=quantiles,
                coverage_interval=(quantiles[0], quantiles[-1]),
            ),
            ranking=RankingEvaluationConfig(
                top_k_values=(models.ranking.top_k,),
                maximum_relevance_grade=(models.ranking.maximum_relevance_grade),
                exponential_gain=models.ranking.exponential_gain,
            ),
            top_k_signal=TopKSignalEvaluationConfig(
                k_values=tuple(sorted({settings.buy_k, settings.top_k})),
            ),
            acceptance=AcceptanceEvaluationConfig.for_top_k(models.ranking.top_k),
            **overrides,
        )


__all__ = [
    "AcceptanceAggregation",
    "AcceptanceEvaluationConfig",
    "AcceptanceMetricScope",
    "AcceptanceOperator",
    "AcceptanceRuleConfig",
    "AcceptanceRuleKind",
    "BaselineEvaluationConfig",
    "CalibrationBinningStrategy",
    "ClassificationEvaluationConfig",
    "EvaluationConfig",
    "EvaluationErrorPolicy",
    "DiagnosticsEvaluationConfig",
    "OOFAssemblyConfig",
    "QuantileEvaluationConfig",
    "RankingEvaluationConfig",
    "RankingBaselineStrategy",
    "TopKSignalEvaluationConfig",
    "TemporalDiagnosticFrequency",
]
