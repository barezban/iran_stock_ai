"""Compact reports for calibrated Stage A binary classifiers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint

from ..contracts import ModelFamily, ModelKey, ModelStage
from ..estimators import EstimatorFitReport
from ..persistence import ModelArtifactWriteResult


@dataclass(frozen=True, slots=True)
class BinaryPartitionMetrics:
    """Probability-quality metrics for one held-out partition."""

    rows: int
    positives: int
    negatives: int
    log_loss: float
    brier_score: float
    roc_auc: float | None
    expected_calibration_error: float
    mean_probability: float

    def __post_init__(self) -> None:
        for name in ("rows", "positives", "negatives"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.rows <= 0 or self.positives + self.negatives != self.rows:
            raise ValueError("Binary metric class counts must equal positive rows.")
        for name in (
            "log_loss",
            "brier_score",
            "expected_calibration_error",
            "mean_probability",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
            object.__setattr__(self, name, value)
        if self.brier_score > 1.0 or self.expected_calibration_error > 1.0:
            raise ValueError("Brier score and calibration error cannot exceed one.")
        if self.mean_probability > 1.0:
            raise ValueError("mean_probability cannot exceed one.")
        if self.roc_auc is not None:
            auc = float(self.roc_auc)
            if not math.isfinite(auc) or not 0.0 <= auc <= 1.0:
                raise ValueError("roc_auc must lie in [0, 1] or be None.")
            object.__setattr__(self, "roc_auc", auc)


@dataclass(frozen=True, slots=True)
class IsotonicCalibrationReport:
    """DataFrame-free identity and sufficiency audit for one calibrator."""

    samples: int
    positives: int
    negatives: int
    threshold_count: int
    data_fingerprint: str
    configuration_fingerprint: str

    def __post_init__(self) -> None:
        for name in ("samples", "positives", "negatives", "threshold_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.positives + self.negatives != self.samples:
            raise ValueError("Calibration class counts must equal samples.")
        for name in ("data_fingerprint", "configuration_fingerprint"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")


@dataclass(frozen=True, slots=True)
class ClassifierTrainingReport:
    """Audit of raw and calibrated validation/test probabilities."""

    key: ModelKey
    fit: EstimatorFitReport
    calibration: IsotonicCalibrationReport
    raw_validation: BinaryPartitionMetrics
    calibrated_validation: BinaryPartitionMetrics
    raw_test: BinaryPartitionMetrics
    calibrated_test: BinaryPartitionMetrics
    artifact_reference: ArtifactReference
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        if (
            self.key.stage is not ModelStage.STAGE_A
            or self.key.family is not ModelFamily.CLASSIFICATION
        ):
            raise ValueError("key must identify a Stage A classifier.")
        if not isinstance(self.fit, EstimatorFitReport):
            raise TypeError("fit must be EstimatorFitReport.")
        if not isinstance(self.calibration, IsotonicCalibrationReport):
            raise TypeError("calibration must be IsotonicCalibrationReport.")
        metrics = (
            self.raw_validation,
            self.calibrated_validation,
            self.raw_test,
            self.calibrated_test,
        )
        if any(not isinstance(value, BinaryPartitionMetrics) for value in metrics):
            raise TypeError("Classifier probability metrics are invalid.")
        if (
            self.fit.validation_rows != self.raw_validation.rows
            or self.raw_validation.rows != self.calibrated_validation.rows
            or self.raw_test.rows != self.calibrated_test.rows
            or self.calibration.samples != self.raw_validation.rows
        ):
            raise ValueError("Classifier report partition row counts disagree.")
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
                    "fit": self.fit.training_fingerprint,
                    "calibration": self.calibration.data_fingerprint,
                    "raw_validation": self.raw_validation.log_loss,
                    "calibrated_validation": self.calibrated_validation.log_loss,
                    "raw_test": self.raw_test.log_loss,
                    "calibrated_test": self.calibrated_test.log_loss,
                    "artifact": self.artifact_reference.artifact_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ClassifierModelTrainingResult:
    artifact: ModelArtifactWriteResult
    report: ClassifierTrainingReport
    prediction_reference: ArtifactReference | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact, ModelArtifactWriteResult):
            raise TypeError("artifact must be ModelArtifactWriteResult.")
        if not isinstance(self.report, ClassifierTrainingReport):
            raise TypeError("report must be ClassifierTrainingReport.")
        if self.artifact.reference != self.report.artifact_reference:
            raise ValueError("Classifier artifact and report references differ.")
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
class ClassifierTrainingFailure:
    key: ModelKey
    error_type: str
    message: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.key, ModelKey)
            or self.key.family is not ModelFamily.CLASSIFICATION
        ):
            raise ValueError("Failure key must identify a classifier.")
        for name in ("error_type", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} cannot be blank.")


@dataclass(frozen=True, slots=True)
class ClassifierTrainingRun:
    results: tuple[ClassifierModelTrainingResult, ...]
    failures: tuple[ClassifierTrainingFailure, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, ClassifierModelTrainingResult)
            for value in self.results
        ) or any(
            not isinstance(value, ClassifierTrainingFailure) for value in self.failures
        ):
            raise TypeError("Classifier run values are invalid.")
        results = tuple(sorted(self.results, key=lambda value: value.report.key))
        failures = tuple(sorted(self.failures, key=lambda value: value.key))
        keys = tuple(value.report.key for value in results) + tuple(
            value.key for value in failures
        )
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Classifier run must be non-empty with unique keys.")
        object.__setattr__(self, "results", results)
        object.__setattr__(self, "failures", failures)
