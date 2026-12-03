"""Stage-A joint-quantile metrics and fold/OOF evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import pandas as pd

from config.constants import TARGET_MAX_RETURN
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.models import ModelFamily
from src.models.predictions import DATE_COLUMN
from src.models.quantile import quantile_label
from src.targets import TargetConfig, TargetNameSchema

from ..alignment import AlignedPredictionLabels
from ..configuration import EvaluationConfig
from ..contracts import (
    EvaluationKey,
    EvaluationMetricSet,
    MetricDirection,
    MetricValue,
    PooledEvaluationKey,
)
from ..oof import OutOfFoldPredictionLabels
from .common import (
    MetricArrayPair,
    MetricComputation,
    daily_metric_groups,
    macro_average,
    metric_value,
    ndcg_at_k,
    select_top_k,
    spearman_correlation,
    top_k_overlap_precision,
    average_precision_at_k,
    weighted_mean,
)


QuantileEvaluationObservations: TypeAlias = (
    AlignedPredictionLabels | OutOfFoldPredictionLabels
)


@dataclass(frozen=True, slots=True)
class QuantileCrossingDiagnostics:
    """Raw crossing magnitude and effective-projection row coverage."""

    crossing_rate: float
    maximum_violation: float
    projection_rate: float

    def __post_init__(self) -> None:
        for name in ("crossing_rate", "projection_rate"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1].")
            object.__setattr__(self, name, value)
        violation = float(self.maximum_violation)
        if not math.isfinite(violation) or violation < 0.0:
            raise ValueError("maximum_violation must be finite and non-negative.")
        object.__setattr__(self, "maximum_violation", violation)


@dataclass(frozen=True, slots=True)
class QuantileIntervalStatistics:
    """Observed central-interval coverage and envelope width."""

    coverage: float
    expected_coverage: float
    coverage_error: float
    mean_width: float

    def __post_init__(self) -> None:
        for name in ("coverage", "expected_coverage", "coverage_error"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1].")
            object.__setattr__(self, name, value)
        width = float(self.mean_width)
        if not math.isfinite(width) or width < 0.0:
            raise ValueError("mean_width must be finite and non-negative.")
        object.__setattr__(self, "mean_width", width)


def pinball_loss(
    observed: object,
    predicted: object,
    quantile: float,
    sample_weight: object | None = None,
) -> float:
    """Return mean asymmetric quantile loss for one quantile level."""
    level = _quantile_level(quantile)
    pair = MetricArrayPair(observed, predicted, sample_weight)
    error = pair.observed - pair.predicted
    losses = np.maximum(level * error, (level - 1.0) * error)
    return weighted_mean(losses, pair.sample_weight)


def empirical_quantile_coverage(
    observed: object,
    predicted: object,
) -> float:
    """Return the empirical fraction at or below one predicted quantile."""
    pair = MetricArrayPair(observed, predicted)
    return float(np.mean(pair.observed <= pair.predicted))


def interval_statistics(
    observed: object,
    lower_prediction: object,
    upper_prediction: object,
    *,
    lower_quantile: float,
    upper_quantile: float,
) -> QuantileIntervalStatistics:
    """Calculate envelope coverage so raw crossings remain separately visible."""
    lower_level = _quantile_level(lower_quantile)
    upper_level = _quantile_level(upper_quantile)
    if lower_level >= upper_level:
        raise ValueError("lower_quantile must be below upper_quantile.")
    lower_pair = MetricArrayPair(observed, lower_prediction)
    upper_pair = MetricArrayPair(observed, upper_prediction)
    if not np.array_equal(lower_pair.observed, upper_pair.observed):
        raise DataValidationError("Interval endpoints use different observations.")
    lower = np.minimum(lower_pair.predicted, upper_pair.predicted)
    upper = np.maximum(lower_pair.predicted, upper_pair.predicted)
    coverage = float(
        np.mean((lower_pair.observed >= lower) & (lower_pair.observed <= upper))
    )
    expected = upper_level - lower_level
    return QuantileIntervalStatistics(
        coverage=coverage,
        expected_coverage=expected,
        coverage_error=abs(coverage - expected),
        mean_width=float(np.mean(upper - lower)),
    )


def crossing_diagnostics(
    raw_predictions: object,
    effective_predictions: object,
    projected: object,
) -> QuantileCrossingDiagnostics:
    """Validate effective quantiles and calculate raw crossing diagnostics."""
    raw = _finite_matrix(raw_predictions, name="raw_predictions")
    effective = _finite_matrix(
        effective_predictions,
        name="effective_predictions",
    )
    if raw.shape != effective.shape:
        raise DataValidationError("Raw and effective quantile matrices must align.")
    if raw.shape[1] < 2:
        raise DataValidationError("Quantile matrices require at least two levels.")
    try:
        projected_values = np.asarray(projected)
    except (TypeError, ValueError) as error:
        raise DataValidationError("projected must be a boolean vector.") from error
    if (
        projected_values.ndim != 1
        or projected_values.shape != (len(raw),)
        or not np.issubdtype(projected_values.dtype, np.bool_)
    ):
        raise DataValidationError("projected must be a boolean row vector.")
    raw_differences = np.diff(raw, axis=1)
    effective_differences = np.diff(effective, axis=1)
    if (effective_differences < 0.0).any():
        raise DataValidationError("Effective quantile predictions must not cross.")
    changed = np.not_equal(raw, effective).any(axis=1)
    if not np.array_equal(projected_values, changed):
        raise DataValidationError(
            "QuantileProjected differs from raw/effective prediction changes."
        )
    violations = np.maximum(-raw_differences, 0.0)
    crossing_rows = (violations > 0.0).any(axis=1)
    return QuantileCrossingDiagnostics(
        crossing_rate=float(np.mean(crossing_rows)),
        maximum_violation=float(violations.max(initial=0.0)),
        projection_rate=float(np.mean(projected_values)),
    )


class QuantileMetricEvaluator:
    """Evaluate one joint-quantile fold or collision-free pooled OOF table."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")

    def evaluate(
        self,
        observations: QuantileEvaluationObservations,
    ) -> EvaluationMetricSet:
        """Return complete pointwise, calibration, crossing, and ranking metrics."""
        self._validate_observations(observations)
        frame = observations.values
        rows = len(frame)
        dates = int(frame[DATE_COLUMN].nunique())
        if rows < self.config.minimum_rows:
            raise DataValidationError(
                f"Quantile evaluation requires at least {self.config.minimum_rows} rows."
            )
        if dates < self.config.minimum_dates:
            raise DataValidationError(
                f"Quantile evaluation requires at least {self.config.minimum_dates} dates."
            )
        levels = self.config.quantile.quantiles
        labels = tuple(quantile_label(value) for value in levels)
        observed = frame[observations.label_column].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        raw = frame.loc[:, tuple(f"Raw_{value}" for value in labels)].to_numpy(
            dtype=np.float64
        )
        effective = frame.loc[:, labels].to_numpy(dtype=np.float64)
        projected = frame["QuantileProjected"].to_numpy(dtype=bool)
        diagnostics = crossing_diagnostics(raw, effective, projected)
        metrics: dict[str, MetricValue] = {}
        representations: list[tuple[str, np.ndarray]] = []
        if self.config.quantile.evaluate_raw:
            representations.append(("raw", raw))
        if self.config.quantile.evaluate_effective:
            representations.append(("effective", effective))
        for prefix, predictions in representations:
            self._pointwise_metrics(
                metrics, prefix, observed, predictions, levels, rows
            )
            self._ranking_metrics(
                metrics,
                prefix,
                frame,
                observed,
                predictions[:, levels.index(0.5)],
                target_config=observations.target_config,
            )
        self._diagnostic_metrics(metrics, diagnostics, rows)
        return EvaluationMetricSet(
            key=observations.key,
            metrics=metrics,
            rows=rows,
            dates=dates,
            start_date=frame[DATE_COLUMN].min(),
            end_date=frame[DATE_COLUMN].max(),
            observation_fingerprint=observations.data_fingerprint,
        )

    def _validate_observations(
        self,
        observations: QuantileEvaluationObservations,
    ) -> None:
        if not isinstance(
            observations,
            (AlignedPredictionLabels, OutOfFoldPredictionLabels),
        ):
            raise TypeError(
                "observations must be aligned fold or pooled OOF predictions."
            )
        key = observations.key
        if isinstance(key, EvaluationKey):
            family = key.model_key.family
            levels = key.model_key.quantiles
        elif isinstance(key, PooledEvaluationKey):
            family = key.family
            levels = key.quantiles
        else:  # guarded by the observation contracts
            raise TypeError("Quantile observations contain an unsupported key.")
        if family is not ModelFamily.QUANTILE:
            raise ValueError("QuantileMetricEvaluator requires quantile observations.")
        if levels != self.config.quantile.quantiles:
            raise ArtifactContractError(
                "Evaluation quantiles differ from the prediction identity."
            )

    def _pointwise_metrics(
        self,
        metrics: dict[str, MetricValue],
        prefix: str,
        observed: np.ndarray,
        predictions: np.ndarray,
        levels: tuple[float, ...],
        rows: int,
    ) -> None:
        losses: list[float] = []
        for index, level in enumerate(levels):
            label = quantile_label(level).lower()
            loss = pinball_loss(observed, predictions[:, index], level)
            losses.append(loss)
            metrics[f"{prefix}_pinball_loss_{label}"] = _defined_metric(
                f"{prefix}_pinball_loss_{label}",
                loss,
                MetricDirection.MINIMIZE,
                rows,
            )
            empirical = empirical_quantile_coverage(
                observed,
                predictions[:, index],
            )
            metrics[f"{prefix}_empirical_coverage_{label}"] = _defined_metric(
                f"{prefix}_empirical_coverage_{label}",
                empirical,
                MetricDirection.DIAGNOSTIC,
                rows,
            )
            metrics[f"{prefix}_calibration_error_{label}"] = _defined_metric(
                f"{prefix}_calibration_error_{label}",
                abs(empirical - level),
                MetricDirection.MINIMIZE,
                rows,
            )
        metrics[f"{prefix}_mean_pinball_loss"] = _defined_metric(
            f"{prefix}_mean_pinball_loss",
            float(np.mean(losses)),
            MetricDirection.MINIMIZE,
            rows,
        )
        lower_level, upper_level = self.config.quantile.coverage_interval
        lower_index = levels.index(lower_level)
        upper_index = levels.index(upper_level)
        interval = interval_statistics(
            observed,
            predictions[:, lower_index],
            predictions[:, upper_index],
            lower_quantile=lower_level,
            upper_quantile=upper_level,
        )
        interval_name = (
            f"{quantile_label(lower_level).lower()}_"
            f"{quantile_label(upper_level).lower()}"
        )
        values = (
            ("interval_coverage", interval.coverage, MetricDirection.DIAGNOSTIC),
            (
                "interval_coverage_error",
                interval.coverage_error,
                MetricDirection.MINIMIZE,
            ),
            ("mean_interval_width", interval.mean_width, MetricDirection.DIAGNOSTIC),
        )
        for suffix, value, direction in values:
            name = f"{prefix}_{suffix}_{interval_name}"
            metrics[name] = _defined_metric(name, value, direction, rows)

    def _ranking_metrics(
        self,
        metrics: dict[str, MetricValue],
        prefix: str,
        frame: pd.DataFrame,
        observed: np.ndarray,
        median_prediction: np.ndarray,
        *,
        target_config: TargetConfig,
    ) -> None:
        groups = daily_metric_groups(
            frame,
            minimum_group_size=self.config.ranking.minimum_group_size,
        )
        target_name = observations_target_name(
            frame,
            target_config=target_config,
        )
        ndcg_values: dict[int, list[MetricComputation]] = {
            value: [] for value in self.config.ranking.top_k_values
        }
        precision_values = {value: [] for value in self.config.ranking.top_k_values}
        map_values = {value: [] for value in self.config.ranking.top_k_values}
        top_target_values = {value: [] for value in self.config.ranking.top_k_values}
        correlations: list[MetricComputation] = []
        for group in groups.groups:
            positions = group.positions
            group_observed = observed[positions]
            group_prediction = median_prediction[positions]
            relevance, score = _ranking_desirability(
                group_observed,
                group_prediction,
                target_name,
            )
            correlations.append(spearman_correlation(group_observed, group_prediction))
            for k in self.config.ranking.top_k_values:
                ndcg_values[k].append(
                    ndcg_at_k(
                        relevance,
                        score,
                        k,
                        group.symbols,
                        exponential_gain=False,
                    )
                )
                precision_values[k].append(
                    top_k_overlap_precision(relevance, score, k, group.symbols)
                )
                map_values[k].append(
                    average_precision_at_k(relevance, score, k, group.symbols)
                )
                selection = select_top_k(score, k, group.symbols)
                top_target_values[k].append(
                    MetricComputation(
                        float(np.mean(group_observed[selection.positions]))
                    )
                )
        eligible_rows = groups.eligible_rows
        spearman_aggregate = macro_average(
            correlations,
            undefined_reason="No eligible daily group has defined Spearman correlation.",
        )
        name = f"{prefix}_daily_spearman"
        metrics[name] = metric_value(
            name,
            MetricDirection.MAXIMIZE,
            spearman_aggregate,
            observations=eligible_rows,
        )
        target_direction = (
            MetricDirection.MAXIMIZE
            if target_name == TARGET_MAX_RETURN
            else MetricDirection.MINIMIZE
        )
        for k in self.config.ranking.top_k_values:
            aggregates = (
                (
                    f"{prefix}_ndcg_at_{k}",
                    ndcg_values[k],
                    MetricDirection.MAXIMIZE,
                    "No eligible daily group has positive ideal NDCG gain.",
                ),
                (
                    f"{prefix}_precision_at_{k}",
                    precision_values[k],
                    MetricDirection.MAXIMIZE,
                    "No eligible daily group is available for Precision@K.",
                ),
                (
                    f"{prefix}_map_at_{k}",
                    map_values[k],
                    MetricDirection.MAXIMIZE,
                    "No eligible daily group is available for MAP@K.",
                ),
                (
                    f"{prefix}_top_{k}_mean_realized_target",
                    top_target_values[k],
                    target_direction,
                    "No eligible daily group is available for Top-K outcome.",
                ),
            )
            for metric_name, values, direction, reason in aggregates:
                metrics[metric_name] = metric_value(
                    metric_name,
                    direction,
                    macro_average(values, undefined_reason=reason),
                    observations=eligible_rows,
                )

    @staticmethod
    def _diagnostic_metrics(
        metrics: dict[str, MetricValue],
        diagnostics: QuantileCrossingDiagnostics,
        rows: int,
    ) -> None:
        values = (
            (
                "raw_crossing_rate",
                diagnostics.crossing_rate,
                MetricDirection.MINIMIZE,
            ),
            (
                "raw_maximum_crossing_violation",
                diagnostics.maximum_violation,
                MetricDirection.MINIMIZE,
            ),
            (
                "quantile_projection_rate",
                diagnostics.projection_rate,
                MetricDirection.DIAGNOSTIC,
            ),
        )
        for name, value, direction in values:
            metrics[name] = _defined_metric(name, value, direction, rows)


def observations_target_name(
    frame: pd.DataFrame,
    *,
    target_config: TargetConfig,
) -> str:
    """Return the one validated target identity from an aligned metric frame."""
    if not isinstance(target_config, TargetConfig):
        raise TypeError("target_config must be TargetConfig.")
    if "Target" not in frame or frame.empty:
        raise DataValidationError("Quantile metric frame has no Target identity.")
    values = frame["Target"].unique()
    if len(values) != 1 or not isinstance(values[0], str):
        raise DataValidationError("Quantile metric frame must contain one target.")
    target = str(values[0])
    horizons = frame["Horizon"].unique() if "Horizon" in frame else ()
    if len(horizons) != 1:
        raise DataValidationError("Quantile metric frame must contain one horizon.")
    try:
        route = TargetNameSchema(target_config).route_for_target(
            int(horizons[0]), target
        )
    except (TypeError, ValueError) as error:
        raise DataValidationError("Quantile metric target is unsupported.") from error
    if route != "quantile":
        raise DataValidationError("Quantile metric target is unsupported.")
    return target


def _ranking_desirability(
    observed: np.ndarray,
    predicted: np.ndarray,
    target_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    if target_name == TARGET_MAX_RETURN:
        minimum = min(0.0, float(observed.min()))
        return observed - minimum, predicted
    maximum = float(observed.max())
    return maximum - observed, -predicted


def _defined_metric(
    name: str,
    value: float,
    direction: MetricDirection,
    observations: int,
) -> MetricValue:
    return MetricValue(
        name=name,
        value=float(value),
        direction=direction,
        observations=observations,
    )


def _finite_matrix(values: object, *, name: str) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must be numeric.") from error
    if matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise DataValidationError(f"{name} must be a non-empty matrix.")
    if not np.isfinite(matrix).all():
        raise DataValidationError(f"{name} must contain only finite values.")
    return np.array(matrix, dtype=np.float64, copy=True)


def _quantile_level(value: float) -> float:
    try:
        level = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError("quantile must be numeric.") from error
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("quantile must lie in (0, 1).")
    return level


__all__ = [
    "QuantileCrossingDiagnostics",
    "QuantileEvaluationObservations",
    "QuantileIntervalStatistics",
    "QuantileMetricEvaluator",
    "crossing_diagnostics",
    "empirical_quantile_coverage",
    "interval_statistics",
    "observations_target_name",
    "pinball_loss",
]
