"""Validated policy configuration for fold-independent production refitting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Mapping

from config.constants import TARGET_RELEVANCE
from src.targets import TargetConfig, TargetNameSchema

from src.models.configuration import ModelTrainingConfig, RankingModelConfig

if TYPE_CHECKING:
    from .contracts import ProductionModelKey


ParameterAggregation = Literal["median", "recency_weighted_median"]
FeatureRankAggregation = Literal["mean", "recency_weighted_mean"]
RefitErrorPolicy = Literal["raise", "skip"]


def _integer(name: str, value: object, *, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _finite(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return normalized


def _metric_mapping(value: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError("validation_metrics must be a mapping.")
    expected = {"quantile", "classification", "ranking"}
    if set(value) != expected:
        raise ValueError(
            "validation_metrics must define quantile, classification, and ranking."
        )
    normalized: dict[str, str] = {}
    for family, metric in sorted(value.items()):
        if not isinstance(metric, str) or not metric.strip():
            raise ValueError("Every validation metric must be a non-blank string.")
        normalized[family] = metric.strip()
    return MappingProxyType(normalized)


def _default_validation_metrics() -> dict[str, str]:
    return {
        "quantile": "effective_mean_pinball_loss",
        "classification": "calibrated_log_loss",
        "ranking": "ndcg_at_10",
    }


@dataclass(frozen=True, slots=True)
class ProductionParameterSelectionConfig:
    """Policy for consolidating completed walk-forward parameter evidence."""

    minimum_completed_folds: int = 2
    best_iteration_aggregation: ParameterAggregation = "recency_weighted_median"
    fold_recency_decay: float = 0.0
    validation_metrics: Mapping[str, str] = field(
        default_factory=_default_validation_metrics
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "minimum_completed_folds",
            _integer(
                "minimum_completed_folds",
                self.minimum_completed_folds,
                minimum=1,
            ),
        )
        if self.best_iteration_aggregation not in (
            "median",
            "recency_weighted_median",
        ):
            raise ValueError(
                "best_iteration_aggregation must be 'median' or "
                "'recency_weighted_median'."
            )
        object.__setattr__(
            self,
            "fold_recency_decay",
            _finite(
                "fold_recency_decay",
                self.fold_recency_decay,
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "validation_metrics",
            _metric_mapping(self.validation_metrics),
        )


@dataclass(frozen=True, slots=True)
class ProductionFeatureSchemaConfig:
    """Policy for freezing one stable feature schema across completed folds."""

    minimum_fold_frequency: float = 0.60
    minimum_features: int = 1
    maximum_features: int = 250
    rank_aggregation: FeatureRankAggregation = "recency_weighted_mean"
    fold_recency_decay: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "minimum_fold_frequency",
            _finite(
                "minimum_fold_frequency",
                self.minimum_fold_frequency,
                minimum=0.0,
                maximum=1.0,
            ),
        )
        minimum = _integer("minimum_features", self.minimum_features, minimum=1)
        maximum = _integer("maximum_features", self.maximum_features, minimum=1)
        if minimum > maximum:
            raise ValueError("minimum_features cannot exceed maximum_features.")
        object.__setattr__(self, "minimum_features", minimum)
        object.__setattr__(self, "maximum_features", maximum)
        if self.rank_aggregation not in ("mean", "recency_weighted_mean"):
            raise ValueError(
                "rank_aggregation must be 'mean' or 'recency_weighted_mean'."
            )
        object.__setattr__(
            self,
            "fold_recency_decay",
            _finite(
                "fold_recency_decay",
                self.fold_recency_decay,
                minimum=0.0,
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionCalibrationSplitConfig:
    """Final chronological partition reserved for classifier calibration."""

    calibration_dates: int = 126
    minimum_training_dates: int = 504
    minimum_calibration_dates: int = 20
    minimum_samples: int = 1_000
    minimum_positives: int = 50
    minimum_negatives: int = 50
    preserve_complete_dates: bool = True

    def __post_init__(self) -> None:
        for name in (
            "calibration_dates",
            "minimum_training_dates",
            "minimum_calibration_dates",
            "minimum_samples",
            "minimum_positives",
            "minimum_negatives",
        ):
            object.__setattr__(
                self,
                name,
                _integer(name, getattr(self, name), minimum=1),
            )
        if self.minimum_calibration_dates > self.calibration_dates:
            raise ValueError(
                "minimum_calibration_dates cannot exceed calibration_dates."
            )
        if self.minimum_positives + self.minimum_negatives > self.minimum_samples:
            raise ValueError(
                "minimum_samples must cover minimum positive and negative counts."
            )
        if not isinstance(self.preserve_complete_dates, bool):
            raise TypeError("preserve_complete_dates must be boolean.")


@dataclass(frozen=True, slots=True)
class ProductionRankingRefitConfig:
    """Point-in-time daily-group requirements for the final ranker."""

    minimum_group_size: int = 2
    require_complete_daily_groups: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "minimum_group_size",
            _integer("minimum_group_size", self.minimum_group_size, minimum=2),
        )
        if not isinstance(self.require_complete_daily_groups, bool):
            raise TypeError("require_complete_daily_groups must be boolean.")


@dataclass(frozen=True, slots=True)
class ProductionRefitConfig:
    """Complete validated policy for building one production model bundle."""

    target: TargetConfig = field(default_factory=TargetConfig)
    model: ModelTrainingConfig = field(default_factory=ModelTrainingConfig)
    parameter_selection: ProductionParameterSelectionConfig = field(
        default_factory=ProductionParameterSelectionConfig
    )
    feature_schema: ProductionFeatureSchemaConfig = field(
        default_factory=ProductionFeatureSchemaConfig
    )
    calibration_split: ProductionCalibrationSplitConfig = field(
        default_factory=ProductionCalibrationSplitConfig
    )
    ranking: ProductionRankingRefitConfig = field(
        default_factory=ProductionRankingRefitConfig
    )
    recency_decay_lambda: float = 0.001
    max_workers: int = 1
    error_policy: RefitErrorPolicy = "raise"

    def __post_init__(self) -> None:
        expected_types = {
            "target": TargetConfig,
            "model": ModelTrainingConfig,
            "parameter_selection": ProductionParameterSelectionConfig,
            "feature_schema": ProductionFeatureSchemaConfig,
            "calibration_split": ProductionCalibrationSplitConfig,
            "ranking": ProductionRankingRefitConfig,
        }
        for name, expected in expected_types.items():
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be {expected.__name__}.")
        expected_grade = self.target.relevance_grade_count - 1
        if self.model.ranking.maximum_relevance_grade != expected_grade:
            raise ValueError(
                "Ranking maximum_relevance_grade must equal the target relevance "
                f"grade maximum ({expected_grade})."
            )
        object.__setattr__(
            self,
            "recency_decay_lambda",
            _finite(
                "recency_decay_lambda",
                self.recency_decay_lambda,
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "max_workers",
            _integer("max_workers", self.max_workers, minimum=1),
        )
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")

    @classmethod
    def from_target_config(
        cls,
        target: TargetConfig,
        *,
        parameter_selection: ProductionParameterSelectionConfig | None = None,
        feature_schema: ProductionFeatureSchemaConfig | None = None,
        calibration_split: ProductionCalibrationSplitConfig | None = None,
        ranking: ProductionRankingRefitConfig | None = None,
        recency_decay_lambda: float = 0.001,
        max_workers: int = 1,
        error_policy: RefitErrorPolicy = "raise",
    ) -> ProductionRefitConfig:
        """Build model defaults that agree with a custom target configuration."""
        if not isinstance(target, TargetConfig):
            raise TypeError("target must be TargetConfig.")
        model = ModelTrainingConfig(
            ranking=RankingModelConfig(
                maximum_relevance_grade=target.relevance_grade_count - 1
            )
        )
        return cls(
            target=target,
            model=model,
            parameter_selection=(
                parameter_selection or ProductionParameterSelectionConfig()
            ),
            feature_schema=feature_schema or ProductionFeatureSchemaConfig(),
            calibration_split=(
                calibration_split or ProductionCalibrationSplitConfig()
            ),
            ranking=ranking or ProductionRankingRefitConfig(),
            recency_decay_lambda=recency_decay_lambda,
            max_workers=max_workers,
            error_policy=error_policy,
        )

    @property
    def horizons(self) -> tuple[int, ...]:
        """Return configured production forecast horizons."""
        return self.target.horizons

    @property
    def quantile_targets(self) -> tuple[str, ...]:
        """Return continuous Stage-A targets in stable training order."""
        return TargetNameSchema(self.target).for_horizon(
            self.target.horizons[0]
        ).quantile_regression

    @property
    def classification_targets(self) -> tuple[str, ...]:
        """Return binary Stage-A targets in stable training order."""
        return TargetNameSchema(self.target).for_horizon(
            self.target.horizons[0]
        ).classification

    @property
    def ranking_target(self) -> str:
        """Return the semantic Stage-B ranking target."""
        return TARGET_RELEVANCE

    def expected_model_keys(self) -> tuple[ProductionModelKey, ...]:
        """Return exact fold-independent model coverage for one bundle."""
        from .contracts import ProductionModelKey
        from src.models.contracts import ModelFamily

        keys: list[ProductionModelKey] = []
        for horizon in self.horizons:
            keys.extend(
                ProductionModelKey(
                    family=ModelFamily.QUANTILE,
                    target_name=target,
                    horizon=horizon,
                    quantiles=self.model.quantile.quantiles,
                )
                for target in self.quantile_targets
            )
            keys.extend(
                ProductionModelKey(
                    family=ModelFamily.CLASSIFICATION,
                    target_name=target,
                    horizon=horizon,
                )
                for target in self.classification_targets
            )
            keys.append(
                ProductionModelKey(
                    family=ModelFamily.RANKING,
                    target_name=self.ranking_target,
                    horizon=horizon,
                )
            )
        return tuple(sorted(keys))


__all__ = [
    "FeatureRankAggregation",
    "ParameterAggregation",
    "ProductionCalibrationSplitConfig",
    "ProductionFeatureSchemaConfig",
    "ProductionParameterSelectionConfig",
    "ProductionRankingRefitConfig",
    "ProductionRefitConfig",
    "RefitErrorPolicy",
]
