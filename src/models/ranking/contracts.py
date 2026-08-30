"""Compact evaluation and training contracts for Stage B rankers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint

from ..contracts import ModelFamily, ModelKey, ModelStage
from ..estimators import EstimatorFitReport
from ..persistence import ModelArtifactWriteResult


@dataclass(frozen=True, slots=True)
class RankingPartitionMetrics:
    """Daily-query macro averages for one held-out ranking partition."""

    rows: int
    groups: int
    top_k: int
    maximum_relevance_grade: int
    exponential_gain: bool
    ndcg_at_k: float
    map_at_k: float
    precision_at_k: float
    spearman: float | None
    spearman_groups: int
    top_k_mean_relevance: float

    def __post_init__(self) -> None:
        for name in ("rows", "groups", "top_k", "maximum_relevance_grade"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be positive.")
        if not isinstance(self.exponential_gain, bool):
            raise TypeError("exponential_gain must be boolean.")
        if self.rows < self.groups * 2:
            raise ValueError("Ranking rows cannot satisfy the query count.")
        for name in ("ndcg_at_k", "map_at_k", "precision_at_k"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1].")
            object.__setattr__(self, name, value)
        relevance = float(self.top_k_mean_relevance)
        if (
            not math.isfinite(relevance)
            or relevance < 0.0
            or relevance > self.maximum_relevance_grade
        ):
            raise ValueError(
                "top_k_mean_relevance must lie inside the relevance-grade contract."
            )
        object.__setattr__(self, "top_k_mean_relevance", relevance)
        if (
            not isinstance(self.spearman_groups, int)
            or isinstance(self.spearman_groups, bool)
            or not 0 <= self.spearman_groups <= self.groups
        ):
            raise ValueError("spearman_groups is invalid.")
        if self.spearman is None:
            if self.spearman_groups:
                raise ValueError("Undefined Spearman requires zero valid groups.")
        else:
            value = float(self.spearman)
            if not math.isfinite(value) or not -1.0 <= value <= 1.0:
                raise ValueError("spearman must lie in [-1, 1] or be None.")
            if not self.spearman_groups:
                raise ValueError("Defined Spearman requires valid groups.")
            object.__setattr__(self, "spearman", value)


@dataclass(frozen=True, slots=True)
class RankingTrainingReport:
    key: ModelKey
    fit: EstimatorFitReport
    validation: RankingPartitionMetrics
    test: RankingPartitionMetrics
    training_groups: int
    artifact_reference: ArtifactReference
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        if (
            self.key.stage is not ModelStage.STAGE_B
            or self.key.family is not ModelFamily.RANKING
        ):
            raise ValueError("key must identify a Stage B ranker.")
        if not isinstance(self.fit, EstimatorFitReport):
            raise TypeError("fit must be EstimatorFitReport.")
        if not isinstance(self.validation, RankingPartitionMetrics) or not isinstance(
            self.test, RankingPartitionMetrics
        ):
            raise TypeError("validation and test ranking metrics are required.")
        if self.fit.validation_rows != self.validation.rows:
            raise ValueError("Fit and validation ranking rows disagree.")
        if (
            self.validation.top_k != self.test.top_k
            or self.validation.maximum_relevance_grade
            != self.test.maximum_relevance_grade
            or self.validation.exponential_gain != self.test.exponential_gain
        ):
            raise ValueError("Validation and test ranking metric contracts must match.")
        if (
            not isinstance(self.training_groups, int)
            or isinstance(self.training_groups, bool)
            or self.training_groups <= 0
        ):
            raise ValueError("training_groups must be positive.")
        if (
            not isinstance(self.artifact_reference, ArtifactReference)
            or self.artifact_reference.stage is not ArtifactStage.MODELS
        ):
            raise ValueError("artifact_reference must identify a model artifact.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "training": self.fit.training_fingerprint,
                    "validation": {
                        "ndcg": self.validation.ndcg_at_k,
                        "map": self.validation.map_at_k,
                    },
                    "test": {
                        "ndcg": self.test.ndcg_at_k,
                        "map": self.test.map_at_k,
                    },
                    "metric_contract": {
                        "top_k": self.validation.top_k,
                        "maximum_relevance_grade": (
                            self.validation.maximum_relevance_grade
                        ),
                        "exponential_gain": self.validation.exponential_gain,
                    },
                    "artifact": self.artifact_reference.artifact_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class RankingModelTrainingResult:
    artifact: ModelArtifactWriteResult
    report: RankingTrainingReport
    prediction_reference: ArtifactReference | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact, ModelArtifactWriteResult):
            raise TypeError("artifact must be ModelArtifactWriteResult.")
        if not isinstance(self.report, RankingTrainingReport):
            raise TypeError("report must be RankingTrainingReport.")
        if self.artifact.reference != self.report.artifact_reference:
            raise ValueError("Ranking artifact and report references differ.")
        if self.prediction_reference is not None:
            if not isinstance(self.prediction_reference, ArtifactReference):
                raise TypeError(
                    "prediction_reference must be ArtifactReference or None."
                )
            if self.prediction_reference.stage is not ArtifactStage.PREDICTIONS:
                raise ValueError(
                    "prediction_reference must identify a prediction artifact."
                )


@dataclass(frozen=True, slots=True)
class RankingTrainingFailure:
    key: ModelKey
    error_type: str
    message: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.key, ModelKey)
            or self.key.family is not ModelFamily.RANKING
        ):
            raise ValueError("Failure key must identify a ranker.")
        for name in ("error_type", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} cannot be blank.")


@dataclass(frozen=True, slots=True)
class RankingTrainingRun:
    results: tuple[RankingModelTrainingResult, ...]
    failures: tuple[RankingTrainingFailure, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, RankingModelTrainingResult) for value in self.results
        ) or any(
            not isinstance(value, RankingTrainingFailure) for value in self.failures
        ):
            raise TypeError("Ranking run values are invalid.")
        results = tuple(sorted(self.results, key=lambda value: value.report.key))
        failures = tuple(sorted(self.failures, key=lambda value: value.key))
        keys = tuple(value.report.key for value in results) + tuple(
            value.key for value in failures
        )
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Ranking run must be non-empty with unique keys.")
        object.__setattr__(self, "results", results)
        object.__setattr__(self, "failures", failures)
