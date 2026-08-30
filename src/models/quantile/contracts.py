"""Validated outputs and audit reports for joint quantile models."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import pandas as pd
import numpy as np

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint

from ..contracts import ModelFamily, ModelKey, ModelStage
from ..estimators import EstimatorFitReport
from ..persistence import ModelArtifactWriteResult


def quantile_label(value: float) -> str:
    """Return a stable human-readable label such as ``Q10`` or ``Q2.5``."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError("quantile value must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0.0 < normalized < 1.0:
        raise ValueError("quantile value must be finite and lie in (0, 1).")
    percentage = normalized * 100.0
    rendered = f"{percentage:.10f}".rstrip("0").rstrip(".")
    return f"Q{rendered}"


@dataclass(frozen=True, slots=True)
class JointQuantilePrediction:
    """One aligned multi-quantile prediction with crossing diagnostics."""

    values: pd.DataFrame
    raw_values: pd.DataFrame
    quantiles: tuple[float, ...]
    raw_crossing_rows: int
    maximum_raw_violation: float
    projected: bool

    def __post_init__(self) -> None:
        if (
            not isinstance(self.values, pd.DataFrame)
            or self.values.empty
            or not isinstance(self.raw_values, pd.DataFrame)
            or self.raw_values.empty
        ):
            raise ValueError("values and raw_values must be non-empty DataFrames.")
        quantiles = tuple(float(value) for value in self.quantiles)
        if (
            len(quantiles) < 2
            or tuple(sorted(set(quantiles))) != quantiles
            or any(not 0.0 < value < 1.0 for value in quantiles)
        ):
            raise ValueError("quantiles must be increasing unique levels in (0, 1).")
        expected = tuple(quantile_label(value) for value in quantiles)
        if (
            tuple(self.values.columns) != expected
            or tuple(self.raw_values.columns) != expected
        ):
            raise ValueError("Prediction columns must match quantile labels.")
        if not self.values.index.is_unique or not self.values.index.equals(
            self.raw_values.index
        ):
            raise ValueError("Prediction indexes must be unique and aligned.")
        try:
            numeric = self.values.to_numpy(dtype=np.float64)
            raw_numeric = self.raw_values.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("Prediction values must be numeric.") from error
        if not np.isfinite(numeric).all() or not np.isfinite(raw_numeric).all():
            raise ValueError("Prediction values must be finite.")
        raw_differences = np.diff(raw_numeric, axis=1)
        crossing_rows = int((raw_differences < 0.0).any(axis=1).sum())
        maximum_violation = float(np.maximum(-raw_differences, 0.0).max(initial=0.0))
        if (
            not isinstance(self.raw_crossing_rows, int)
            or isinstance(self.raw_crossing_rows, bool)
            or not 0 <= self.raw_crossing_rows <= len(self.values)
        ):
            raise ValueError("raw_crossing_rows is invalid.")
        violation = float(self.maximum_raw_violation)
        if not math.isfinite(violation) or violation < 0.0:
            raise ValueError("maximum_raw_violation must be finite and non-negative.")
        if not isinstance(self.projected, bool):
            raise TypeError("projected must be boolean.")
        if self.raw_crossing_rows != crossing_rows or not math.isclose(
            violation,
            maximum_violation,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Raw crossing diagnostics differ from raw_values.")
        if self.projected and (np.diff(numeric, axis=1) < 0.0).any():
            raise ValueError("Projected quantile predictions must be non-decreasing.")
        if not self.projected and not np.array_equal(numeric, raw_numeric):
            raise ValueError("Unprojected values must exactly retain raw_values.")
        values = self.values.copy(deep=True)
        raw_values = self.raw_values.copy(deep=True)
        values.attrs = {}
        raw_values.attrs = {}
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "raw_values", raw_values)
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(self, "maximum_raw_violation", violation)

    @property
    def raw_crossing_rate(self) -> float:
        return self.raw_crossing_rows / len(self.values)


@dataclass(frozen=True, slots=True)
class QuantilePartitionMetrics:
    """Leakage-neutral diagnostics for one held-out dataset partition."""

    rows: int
    pinball_loss: Mapping[str, float]
    mean_pinball_loss: float
    interval_coverage: float
    mean_interval_width: float
    raw_crossing_rate: float
    maximum_raw_violation: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.rows, int)
            or isinstance(self.rows, bool)
            or self.rows <= 0
        ):
            raise ValueError("rows must be positive.")
        losses = dict(self.pinball_loss)
        if not losses or any(
            not isinstance(name, str)
            or not name
            or not math.isfinite(float(value))
            or float(value) < 0.0
            for name, value in losses.items()
        ):
            raise ValueError("pinball_loss must contain finite non-negative values.")
        for name in (
            "mean_pinball_loss",
            "interval_coverage",
            "mean_interval_width",
            "raw_crossing_rate",
            "maximum_raw_violation",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
            object.__setattr__(self, name, value)
        if self.interval_coverage > 1.0 or self.raw_crossing_rate > 1.0:
            raise ValueError("Coverage and crossing rates cannot exceed one.")
        object.__setattr__(
            self,
            "pinball_loss",
            MappingProxyType({name: float(value) for name, value in losses.items()}),
        )


@dataclass(frozen=True, slots=True)
class QuantileTrainingReport:
    """DataFrame-free audit of one fitted and published quantile model."""

    key: ModelKey
    fit: EstimatorFitReport
    validation: QuantilePartitionMetrics
    test: QuantilePartitionMetrics
    artifact_reference: ArtifactReference
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        if (
            self.key.stage is not ModelStage.STAGE_A
            or self.key.family is not ModelFamily.QUANTILE
        ):
            raise ValueError("key must identify a Stage A quantile model.")
        if not isinstance(self.fit, EstimatorFitReport):
            raise TypeError("fit must be EstimatorFitReport.")
        if not isinstance(self.validation, QuantilePartitionMetrics) or not isinstance(
            self.test, QuantilePartitionMetrics
        ):
            raise TypeError("validation and test metrics are required.")
        if not isinstance(self.artifact_reference, ArtifactReference):
            raise TypeError("artifact_reference must be ArtifactReference.")
        if self.artifact_reference.stage is not ArtifactStage.MODELS:
            raise ValueError("artifact_reference must identify a model artifact.")
        if self.fit.validation_rows != self.validation.rows:
            raise ValueError("Fit and validation metric row counts must agree.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "training": self.fit.training_fingerprint,
                    "validation": dict(self.validation.pinball_loss),
                    "test": dict(self.test.pinball_loss),
                    "artifact": self.artifact_reference.artifact_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class QuantileModelTrainingResult:
    """Published artifact and compact report returned by one training job."""

    artifact: ModelArtifactWriteResult
    report: QuantileTrainingReport
    prediction_reference: ArtifactReference | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact, ModelArtifactWriteResult):
            raise TypeError("artifact must be ModelArtifactWriteResult.")
        if not isinstance(self.report, QuantileTrainingReport):
            raise TypeError("report must be QuantileTrainingReport.")
        if self.artifact.reference != self.report.artifact_reference:
            raise ValueError("Artifact and report references must agree.")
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
class QuantileTrainingFailure:
    """Serializable failure retained when the configured policy is ``skip``."""

    key: ModelKey
    error_type: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        if self.key.family is not ModelFamily.QUANTILE:
            raise ValueError("A quantile failure must identify a quantile model.")
        for name in ("error_type", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} cannot be blank.")


@dataclass(frozen=True, slots=True)
class JointQuantileTrainingRun:
    """Deterministically ordered outcome of all quantile specifications."""

    results: tuple[QuantileModelTrainingResult, ...]
    failures: tuple[QuantileTrainingFailure, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, QuantileModelTrainingResult) for value in self.results
        ) or any(
            not isinstance(value, QuantileTrainingFailure) for value in self.failures
        ):
            raise TypeError("Training runs contain invalid result or failure values.")
        results = tuple(sorted(self.results, key=lambda value: value.report.key))
        failures = tuple(sorted(self.failures, key=lambda value: value.key))
        keys = tuple(value.report.key for value in results) + tuple(
            value.key for value in failures
        )
        if len(keys) != len(set(keys)):
            raise ValueError("A quantile training run contains duplicate model keys.")
        if not results and not failures:
            raise ValueError("A quantile training run cannot be empty.")
        object.__setattr__(self, "results", results)
        object.__setattr__(self, "failures", failures)
