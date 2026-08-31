"""Stage-A binary-classifier discrimination and calibration evaluation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypeAlias

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.models import ModelFamily
from src.models.predictions import DATE_COLUMN

from ..alignment import AlignedPredictionLabels
from ..configuration import CalibrationBinningStrategy, EvaluationConfig
from ..contracts import EvaluationMetricSet, MetricDirection, MetricValue
from ..oof import OutOfFoldPredictionLabels
from .common import MetricArrayPair, MetricComputation, metric_value


ClassifierEvaluationObservations: TypeAlias = (
    AlignedPredictionLabels | OutOfFoldPredictionLabels
)


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """One non-empty probability bin with observed calibration statistics."""

    index: int
    lower_bound: float
    upper_bound: float
    observations: int
    positives: int
    mean_probability: float
    observed_positive_rate: float
    absolute_gap: float

    def __post_init__(self) -> None:
        if not isinstance(self.index, int) or isinstance(self.index, bool):
            raise TypeError("Calibration-bin index must be an integer.")
        if self.index < 0:
            raise ValueError("Calibration-bin index cannot be negative.")
        for name in ("observations", "positives"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
        if self.observations <= 0 or not 0 <= self.positives <= self.observations:
            raise ValueError("Calibration-bin class counts are invalid.")
        lower = _unit_interval(self.lower_bound, name="lower_bound")
        upper = _unit_interval(self.upper_bound, name="upper_bound")
        if lower > upper:
            raise ValueError("Calibration-bin bounds must be increasing.")
        mean = _unit_interval(self.mean_probability, name="mean_probability")
        rate = _unit_interval(
            self.observed_positive_rate,
            name="observed_positive_rate",
        )
        gap = _unit_interval(self.absolute_gap, name="absolute_gap")
        below_lower = mean < lower and not math.isclose(
            mean,
            lower,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        above_upper = mean > upper and not math.isclose(
            mean,
            upper,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        if below_lower or above_upper:
            raise ValueError("mean_probability must lie within its bin bounds.")
        expected_rate = self.positives / self.observations
        if not math.isclose(rate, expected_rate, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("observed_positive_rate differs from bin class counts.")
        if not math.isclose(gap, abs(mean - rate), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("absolute_gap differs from the bin calibration gap.")
        object.__setattr__(self, "lower_bound", lower)
        object.__setattr__(self, "upper_bound", upper)
        object.__setattr__(self, "mean_probability", mean)
        object.__setattr__(self, "observed_positive_rate", rate)
        object.__setattr__(self, "absolute_gap", gap)


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Auditable ECE/MCE result retaining every non-empty calibration bin."""

    strategy: CalibrationBinningStrategy
    requested_bins: int
    bins: tuple[CalibrationBin, ...]
    observations: int
    expected_calibration_error: float
    maximum_calibration_error: float
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if self.strategy not in ("uniform", "quantile"):
            raise ValueError("Calibration strategy must be 'uniform' or 'quantile'.")
        for name in ("requested_bins", "observations"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        bins = tuple(self.bins)
        if not bins or any(not isinstance(value, CalibrationBin) for value in bins):
            raise ValueError("bins must contain non-empty CalibrationBin values.")
        if tuple(value.index for value in bins) != tuple(range(len(bins))):
            raise ValueError("Calibration bins must have contiguous canonical indices.")
        if any(
            left.upper_bound > right.lower_bound
            for left, right in zip(bins[:-1], bins[1:], strict=True)
        ):
            raise ValueError("Calibration-bin bounds must be ordered and disjoint.")
        if len(bins) > self.requested_bins:
            raise ValueError("Non-empty calibration bins exceed requested_bins.")
        if sum(value.observations for value in bins) != self.observations:
            raise ValueError("Calibration-bin observations do not cover all rows.")
        ece = _unit_interval(
            self.expected_calibration_error,
            name="expected_calibration_error",
        )
        mce = _unit_interval(
            self.maximum_calibration_error,
            name="maximum_calibration_error",
        )
        expected_ece = (
            sum(value.observations * value.absolute_gap for value in bins)
            / self.observations
        )
        expected_mce = max(value.absolute_gap for value in bins)
        if not math.isclose(ece, expected_ece, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("ECE differs from the weighted bin calibration gaps.")
        if not math.isclose(mce, expected_mce, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("MCE differs from the maximum bin calibration gap.")
        object.__setattr__(self, "bins", bins)
        object.__setattr__(self, "expected_calibration_error", ece)
        object.__setattr__(self, "maximum_calibration_error", mce)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "strategy": self.strategy,
                    "requested_bins": self.requested_bins,
                    "observations": self.observations,
                    "bins": tuple(
                        (
                            value.index,
                            value.lower_bound,
                            value.upper_bound,
                            value.observations,
                            value.positives,
                            value.mean_probability,
                            value.observed_positive_rate,
                            value.absolute_gap,
                        )
                        for value in bins
                    ),
                    "ece": ece,
                    "mce": mce,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ClassifierMetricEvaluationResult:
    """Canonical metrics plus calibration-bin diagnostics by representation."""

    metrics: EvaluationMetricSet
    calibration: Mapping[str, CalibrationSummary]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, EvaluationMetricSet):
            raise TypeError("metrics must be EvaluationMetricSet.")
        summaries = dict(self.calibration)
        if not summaries or any(
            name not in ("raw", "calibrated")
            or not isinstance(value, CalibrationSummary)
            for name, value in summaries.items()
        ):
            raise ValueError(
                "calibration must map enabled probability representations to summaries."
            )
        for name, summary in summaries.items():
            if summary.observations != self.metrics.rows:
                raise ValueError("Calibration summaries must cover all metric rows.")
            ece = self.metrics.metrics.get(f"{name}_expected_calibration_error")
            mce = self.metrics.metrics.get(f"{name}_maximum_calibration_error")
            if (
                ece is None
                or mce is None
                or ece.value != summary.expected_calibration_error
                or mce.value != summary.maximum_calibration_error
            ):
                raise ValueError(
                    "Calibration summaries differ from their canonical metrics."
                )
        ordered = dict(sorted(summaries.items()))
        object.__setattr__(self, "calibration", MappingProxyType(ordered))
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "metrics": self.metrics.data_fingerprint,
                    "calibration": tuple(
                        (name, value.data_fingerprint)
                        for name, value in ordered.items()
                    ),
                }
            ),
        )


def binary_log_loss(
    observed: object,
    probability: object,
    *,
    epsilon: float = 1e-15,
) -> float:
    """Return finite binary cross-entropy after explicit probability clipping."""
    pair = _binary_probability_pair(observed, probability)
    clipping = _probability_epsilon(epsilon)
    predicted = np.clip(pair.predicted, clipping, 1.0 - clipping)
    loss = -(
        pair.observed * np.log(predicted) + (1.0 - pair.observed) * np.log1p(-predicted)
    )
    return float(np.mean(loss))


def brier_score(observed: object, probability: object) -> float:
    """Return mean squared probability error for binary observations."""
    pair = _binary_probability_pair(observed, probability)
    return float(np.mean(np.square(pair.predicted - pair.observed)))


def roc_auc(
    observed: object,
    probability: object,
    *,
    minimum_class_count: int = 1,
) -> MetricComputation:
    """Return tie-aware ROC-AUC or an explained result for insufficient classes."""
    pair = _binary_probability_pair(observed, probability)
    minimum = _positive_integer(minimum_class_count, name="minimum_class_count")
    positives = int(pair.observed.sum())
    negatives = pair.observations - positives
    if positives < minimum or negatives < minimum:
        return MetricComputation(
            None,
            "ROC-AUC requires at least "
            f"{minimum} observation(s) from each binary class; found "
            f"{positives} positive and {negatives} negative.",
        )
    ranks = pd.Series(pair.predicted, copy=False).rank(method="average").to_numpy()
    positive_rank_sum = float(ranks[pair.observed == 1.0].sum())
    value = (positive_rank_sum - positives * (positives + 1.0) / 2.0) / (
        positives * negatives
    )
    return MetricComputation(float(np.clip(value, 0.0, 1.0)))


def calibration_summary(
    observed: object,
    probability: object,
    *,
    bins: int = 10,
    strategy: CalibrationBinningStrategy = "quantile",
) -> CalibrationSummary:
    """Build deterministic non-empty bins and standard ECE/MCE diagnostics."""
    pair = _binary_probability_pair(observed, probability)
    requested = _positive_integer(bins, name="bins")
    if strategy not in ("uniform", "quantile"):
        raise ValueError("strategy must be 'uniform' or 'quantile'.")
    assignments, bounds = _calibration_assignments(
        pair.predicted,
        bins=requested,
        strategy=strategy,
    )
    results: list[CalibrationBin] = []
    for source_index in np.unique(assignments):
        mask = assignments == source_index
        probabilities = pair.predicted[mask]
        labels = pair.observed[mask]
        mean_probability = float(probabilities.mean())
        observed_rate = float(labels.mean())
        lower, upper = bounds[int(source_index)]
        results.append(
            CalibrationBin(
                index=len(results),
                lower_bound=lower,
                upper_bound=upper,
                observations=int(mask.sum()),
                positives=int(labels.sum()),
                mean_probability=mean_probability,
                observed_positive_rate=observed_rate,
                absolute_gap=abs(mean_probability - observed_rate),
            )
        )
    ece = sum(value.observations * value.absolute_gap for value in results)
    ece /= pair.observations
    return CalibrationSummary(
        strategy=strategy,
        requested_bins=requested,
        bins=tuple(results),
        observations=pair.observations,
        expected_calibration_error=ece,
        maximum_calibration_error=max(value.absolute_gap for value in results),
    )


class ClassifierMetricEvaluator:
    """Evaluate raw and isotonic-calibrated classifier probabilities."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")

    def evaluate(
        self,
        observations: ClassifierEvaluationObservations,
    ) -> EvaluationMetricSet:
        """Return canonical classifier metrics for one fold or pooled OOF table."""
        return self.evaluate_with_report(observations).metrics

    def evaluate_with_report(
        self,
        observations: ClassifierEvaluationObservations,
    ) -> ClassifierMetricEvaluationResult:
        """Return metrics together with auditable calibration-bin summaries."""
        self._validate_observations(observations)
        frame = observations.values
        rows = len(frame)
        dates = int(frame[DATE_COLUMN].nunique())
        if rows < self.config.minimum_rows:
            raise DataValidationError(
                "Classifier evaluation requires at least "
                f"{self.config.minimum_rows} rows."
            )
        if dates < self.config.minimum_dates:
            raise DataValidationError(
                "Classifier evaluation requires at least "
                f"{self.config.minimum_dates} dates."
            )
        labels = frame[observations.label_column].to_numpy(dtype=np.float64)
        positives = int(labels.sum())
        negatives = rows - positives
        metrics: dict[str, MetricValue] = {
            "observed_positive_rate": _defined_metric(
                "observed_positive_rate",
                positives / rows,
                MetricDirection.DIAGNOSTIC,
                rows,
            ),
            "positive_count": _defined_metric(
                "positive_count",
                positives,
                MetricDirection.DIAGNOSTIC,
                rows,
            ),
            "negative_count": _defined_metric(
                "negative_count",
                negatives,
                MetricDirection.DIAGNOSTIC,
                rows,
            ),
        }
        representations: list[tuple[str, str]] = []
        if self.config.classification.evaluate_raw:
            representations.append(("raw", "RawProbability"))
        if self.config.classification.evaluate_calibrated:
            representations.append(("calibrated", "CalibratedProbability"))
        summaries: dict[str, CalibrationSummary] = {}
        for prefix, column in representations:
            probabilities = frame[column].to_numpy(dtype=np.float64)
            summaries[prefix] = self._representation_metrics(
                metrics,
                prefix,
                labels,
                probabilities,
                rows,
            )
        if {"raw", "calibrated"}.issubset(summaries):
            for metric_name in (
                "log_loss",
                "brier_score",
                "expected_calibration_error",
            ):
                raw_value = metrics[f"raw_{metric_name}"].value
                calibrated_value = metrics[f"calibrated_{metric_name}"].value
                if raw_value is None or calibrated_value is None:
                    raise RuntimeError("Classifier loss metrics must be defined.")
                name = f"calibration_{metric_name}_improvement"
                metrics[name] = _defined_metric(
                    name,
                    raw_value - calibrated_value,
                    MetricDirection.MAXIMIZE,
                    rows,
                )
        metric_set = EvaluationMetricSet(
            key=observations.key,
            metrics=metrics,
            rows=rows,
            dates=dates,
            start_date=frame[DATE_COLUMN].min(),
            end_date=frame[DATE_COLUMN].max(),
            observation_fingerprint=observations.data_fingerprint,
        )
        return ClassifierMetricEvaluationResult(metric_set, summaries)

    def _representation_metrics(
        self,
        metrics: dict[str, MetricValue],
        prefix: str,
        labels: np.ndarray,
        probabilities: np.ndarray,
        rows: int,
    ) -> CalibrationSummary:
        config = self.config.classification
        summary = calibration_summary(
            labels,
            probabilities,
            bins=config.calibration_bins,
            strategy=config.binning_strategy,
        )
        scalar_metrics = (
            (
                "log_loss",
                binary_log_loss(
                    labels, probabilities, epsilon=config.probability_epsilon
                ),
                MetricDirection.MINIMIZE,
            ),
            (
                "brier_score",
                brier_score(labels, probabilities),
                MetricDirection.MINIMIZE,
            ),
            (
                "expected_calibration_error",
                summary.expected_calibration_error,
                MetricDirection.MINIMIZE,
            ),
            (
                "maximum_calibration_error",
                summary.maximum_calibration_error,
                MetricDirection.MINIMIZE,
            ),
            (
                "mean_probability",
                float(probabilities.mean()),
                MetricDirection.DIAGNOSTIC,
            ),
            (
                "absolute_probability_bias",
                abs(float(probabilities.mean()) - float(labels.mean())),
                MetricDirection.MINIMIZE,
            ),
        )
        for suffix, value, direction in scalar_metrics:
            name = f"{prefix}_{suffix}"
            metrics[name] = _defined_metric(name, value, direction, rows)
        name = f"{prefix}_roc_auc"
        metrics[name] = metric_value(
            name,
            MetricDirection.MAXIMIZE,
            roc_auc(
                labels,
                probabilities,
                minimum_class_count=config.minimum_class_count,
            ),
            observations=rows,
        )
        return summary

    @staticmethod
    def _validate_observations(
        observations: ClassifierEvaluationObservations,
    ) -> None:
        if not isinstance(
            observations,
            (AlignedPredictionLabels, OutOfFoldPredictionLabels),
        ):
            raise TypeError(
                "observations must be aligned fold or pooled OOF observations."
            )
        family = (
            observations.key.model_key.family
            if isinstance(observations, AlignedPredictionLabels)
            else observations.key.family
        )
        if family is not ModelFamily.CLASSIFICATION:
            raise ArtifactContractError(
                "ClassifierMetricEvaluator requires classification observations."
            )
        if observations.prediction_columns != (
            "RawProbability",
            "CalibratedProbability",
        ):
            raise ArtifactContractError(
                "Classifier prediction columns differ from the probability schema."
            )


def _binary_probability_pair(
    observed: object,
    probability: object,
) -> MetricArrayPair:
    pair = MetricArrayPair(observed, probability)
    if not np.isin(pair.observed, (0.0, 1.0)).all():
        raise DataValidationError("Binary observed values must contain only 0 and 1.")
    if ((pair.predicted < 0.0) | (pair.predicted > 1.0)).any():
        raise DataValidationError("Predicted probabilities must lie in [0, 1].")
    return pair


def _calibration_assignments(
    probabilities: np.ndarray,
    *,
    bins: int,
    strategy: CalibrationBinningStrategy,
) -> tuple[np.ndarray, tuple[tuple[float, float], ...]]:
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, bins + 1, dtype=np.float64)
        assignments = np.minimum(
            np.searchsorted(edges[1:-1], probabilities, side="right"),
            bins - 1,
        )
        bounds = tuple(
            (float(edges[index]), float(edges[index + 1])) for index in range(bins)
        )
        return assignments.astype(np.int64, copy=False), bounds
    quantiles = np.linspace(0.0, 1.0, bins + 1, dtype=np.float64)
    edges = np.unique(np.quantile(probabilities, quantiles))
    if len(edges) == 1:
        assignments = np.zeros(len(probabilities), dtype=np.int64)
        value = float(edges[0])
        return assignments, ((value, value),)
    assignments = np.searchsorted(edges[1:-1], probabilities, side="right")
    bounds = tuple(
        (float(edges[index]), float(edges[index + 1]))
        for index in range(len(edges) - 1)
    )
    return assignments.astype(np.int64, copy=False), bounds


def _defined_metric(
    name: str,
    value: float | int,
    direction: MetricDirection,
    observations: int,
) -> MetricValue:
    return MetricValue(
        name=name,
        value=float(value),
        direction=direction,
        observations=observations,
    )


def _positive_integer(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _probability_epsilon(value: float) -> float:
    try:
        epsilon = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError("epsilon must be numeric.") from error
    if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must lie in (0, 0.5).")
    return epsilon


def _unit_interval(value: float, *, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric.") from error
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1].")
    return normalized


__all__ = [
    "CalibrationBin",
    "CalibrationSummary",
    "ClassifierEvaluationObservations",
    "ClassifierMetricEvaluationResult",
    "ClassifierMetricEvaluator",
    "binary_log_loss",
    "brier_score",
    "calibration_summary",
    "roc_auc",
]
