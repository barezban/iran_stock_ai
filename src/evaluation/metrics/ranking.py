"""Stage-B daily-query ranking metrics and fold/OOF evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.models import ModelFamily
from src.models.configuration import XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE
from src.models.predictions import DATE_COLUMN, SYMBOL_COLUMN

from ..alignment import AlignedPredictionLabels
from ..configuration import EvaluationConfig
from ..contracts import (
    EvaluationKey,
    EvaluationMetricSet,
    MetricDirection,
    MetricValue,
)
from ..oof import OutOfFoldPredictionLabels
from .common import (
    DailyGroupCollection,
    MetricArrayPair,
    MetricComputation,
    daily_metric_groups,
    macro_average,
    metric_value,
    ndcg_at_k,
    select_top_k,
    spearman_correlation,
    stable_descending_order,
)


RankingEvaluationObservations: TypeAlias = (
    AlignedPredictionLabels | OutOfFoldPredictionLabels
)


@dataclass(frozen=True, slots=True)
class RankingAtKMetrics:
    """Metrics for one daily query and one requested Top-K cutoff."""

    requested_k: int
    effective_k: int
    ndcg: MetricComputation
    average_precision: MetricComputation
    precision: MetricComputation
    mean_relevance: float

    def __post_init__(self) -> None:
        for name in ("requested_k", "effective_k"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.effective_k > self.requested_k:
            raise ValueError("effective_k cannot exceed requested_k.")
        for name in ("ndcg", "average_precision", "precision"):
            value = getattr(self, name)
            if not isinstance(value, MetricComputation):
                raise TypeError(f"{name} must be MetricComputation.")
            if value.value is not None and not 0.0 <= value.value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1] when defined.")
        relevance = float(self.mean_relevance)
        if not math.isfinite(relevance) or relevance < 0.0:
            raise ValueError("mean_relevance must be finite and non-negative.")
        object.__setattr__(self, "mean_relevance", relevance)


@dataclass(frozen=True, slots=True)
class RankingMetricEvaluationResult:
    """Canonical ranking metrics with explicit daily-group coverage."""

    metrics: EvaluationMetricSet
    groups: DailyGroupCollection
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, EvaluationMetricSet):
            raise TypeError("metrics must be EvaluationMetricSet.")
        if not isinstance(self.groups, DailyGroupCollection):
            raise TypeError("groups must be DailyGroupCollection.")
        family = (
            self.metrics.key.model_key.family
            if isinstance(self.metrics.key, EvaluationKey)
            else self.metrics.key.family
        )
        if family is not ModelFamily.RANKING:
            raise ValueError("Ranking evaluation results require a ranking metric key.")
        if self.metrics.rows != self.groups.total_rows:
            raise ValueError("Metric rows differ from daily-group coverage.")
        if self.metrics.dates != self.groups.total_dates:
            raise ValueError("Metric dates differ from daily-group coverage.")
        expected_coverage = {
            "eligible_date_count": self.groups.eligible_dates,
            "excluded_date_count": self.groups.excluded_dates,
            "eligible_row_count": self.groups.eligible_rows,
            "excluded_row_count": self.groups.excluded_rows,
        }
        if any(
            name not in self.metrics.metrics
            or self.metrics.metrics[name].value != float(value)
            for name, value in expected_coverage.items()
        ):
            raise ValueError("Coverage metrics differ from daily-group accounting.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "metrics": self.metrics.data_fingerprint,
                    "groups": self.groups.data_fingerprint,
                }
            ),
        )


def validated_relevance_grades(
    values: object,
    *,
    maximum_relevance_grade: int,
) -> np.ndarray:
    """Return immutable integer-valued grades under the evaluation contract."""
    maximum = _positive_integer(
        maximum_relevance_grade,
        name="maximum_relevance_grade",
    )
    try:
        grades = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise DataValidationError("Relevance grades must be numeric.") from error
    if grades.ndim != 1 or grades.size == 0:
        raise DataValidationError(
            "Relevance grades must be a non-empty one-dimensional vector."
        )
    if (
        not np.isfinite(grades).all()
        or (grades < 0.0).any()
        or (grades > maximum).any()
        or not np.equal(grades, np.floor(grades)).all()
    ):
        raise DataValidationError(
            f"Relevance grades must contain integers from zero through {maximum}."
        )
    owned = np.array(grades, dtype=np.float64, copy=True)
    owned.setflags(write=False)
    return owned


def ranking_metrics_at_k(
    relevance: object,
    scores: object,
    k: int,
    tie_breakers: object,
    *,
    maximum_relevance_grade: int,
    exponential_gain: bool,
) -> RankingAtKMetrics:
    """Calculate deterministic NDCG, MAP, Precision, and mean relevance at K."""
    if not isinstance(exponential_gain, bool):
        raise TypeError("exponential_gain must be boolean.")
    maximum = _positive_integer(
        maximum_relevance_grade,
        name="maximum_relevance_grade",
    )
    if exponential_gain and maximum > XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE:
        raise ValueError(
            "Exponential NDCG gain supports relevance grades only through "
            f"{XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE}."
        )
    grades = validated_relevance_grades(
        relevance,
        maximum_relevance_grade=maximum,
    )
    pair = MetricArrayPair(grades, scores)
    selection = select_top_k(pair.predicted, k, tie_breakers)
    ideal = select_top_k(pair.observed, k, tie_breakers)
    relevance_threshold = pair.observed[ideal.positions[-1]]
    relevant = pair.observed >= relevance_threshold
    hits = relevant[selection.positions]
    precision = MetricComputation(float(hits.mean()))
    cumulative_precision = np.cumsum(hits) / np.arange(
        1,
        selection.effective_k + 1,
        dtype=np.float64,
    )
    average_precision = MetricComputation(
        float(
            np.sum(cumulative_precision * hits)
            / min(int(relevant.sum()), selection.effective_k)
        )
    )
    return RankingAtKMetrics(
        requested_k=selection.requested_k,
        effective_k=selection.effective_k,
        ndcg=ndcg_at_k(
            pair.observed,
            pair.predicted,
            k,
            tie_breakers,
            exponential_gain=exponential_gain,
        ),
        average_precision=average_precision,
        precision=precision,
        mean_relevance=float(pair.observed[selection.positions].mean()),
    )


class RankingMetricEvaluator:
    """Evaluate Stage-B scores independently by date, then macro-average dates."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")

    def evaluate(
        self,
        observations: RankingEvaluationObservations,
    ) -> EvaluationMetricSet:
        """Return canonical daily-query ranking metrics."""
        return self.evaluate_with_report(observations).metrics

    def evaluate_with_report(
        self,
        observations: RankingEvaluationObservations,
    ) -> RankingMetricEvaluationResult:
        """Return metrics and auditable eligible/excluded query coverage."""
        self._validate_observations(observations)
        frame = observations.values
        rows = len(frame)
        dates = int(frame[DATE_COLUMN].nunique())
        if rows < self.config.minimum_rows:
            raise DataValidationError(
                f"Ranking evaluation requires at least {self.config.minimum_rows} rows."
            )
        if dates < self.config.minimum_dates:
            raise DataValidationError(
                "Ranking evaluation requires at least "
                f"{self.config.minimum_dates} dates."
            )
        ranking = self.config.ranking
        expected_maximum = observations.target_config.relevance_grade_count - 1
        if ranking.maximum_relevance_grade != expected_maximum:
            raise ArtifactContractError(
                "Ranking evaluation maximum_relevance_grade must equal the target "
                f"relevance-grade maximum ({expected_maximum})."
            )
        grades = validated_relevance_grades(
            frame[observations.label_column],
            maximum_relevance_grade=ranking.maximum_relevance_grade,
        )
        scores = MetricArrayPair(
            grades,
            frame["RankingScore"],
        ).predicted
        self._validate_persisted_ranks(frame, scores)
        groups = daily_metric_groups(
            frame,
            minimum_group_size=ranking.minimum_group_size,
        )
        metrics = self._daily_metrics(grades, scores, groups)
        self._coverage_metrics(metrics, grades, scores, groups, rows)
        metric_set = EvaluationMetricSet(
            key=observations.key,
            metrics=metrics,
            rows=rows,
            dates=dates,
            start_date=frame[DATE_COLUMN].min(),
            end_date=frame[DATE_COLUMN].max(),
            observation_fingerprint=observations.data_fingerprint,
        )
        return RankingMetricEvaluationResult(metric_set, groups)

    def _daily_metrics(
        self,
        grades: np.ndarray,
        scores: np.ndarray,
        groups: DailyGroupCollection,
    ) -> dict[str, MetricValue]:
        top_k_values = self.config.ranking.top_k_values
        ndcg_values: dict[int, list[MetricComputation]] = {
            value: [] for value in top_k_values
        }
        map_values: dict[int, list[MetricComputation]] = {
            value: [] for value in top_k_values
        }
        precision_values: dict[int, list[MetricComputation]] = {
            value: [] for value in top_k_values
        }
        relevance_values: dict[int, list[MetricComputation]] = {
            value: [] for value in top_k_values
        }
        correlations: list[MetricComputation] = []
        for group in groups.groups:
            positions = group.positions
            group_grades = grades[positions]
            group_scores = scores[positions]
            correlations.append(spearman_correlation(group_grades, group_scores))
            for k in top_k_values:
                values = ranking_metrics_at_k(
                    group_grades,
                    group_scores,
                    k,
                    group.symbols,
                    maximum_relevance_grade=(
                        self.config.ranking.maximum_relevance_grade
                    ),
                    exponential_gain=self.config.ranking.exponential_gain,
                )
                ndcg_values[k].append(values.ndcg)
                map_values[k].append(values.average_precision)
                precision_values[k].append(values.precision)
                relevance_values[k].append(MetricComputation(values.mean_relevance))
        metrics: dict[str, MetricValue] = {}
        eligible_rows = groups.eligible_rows
        metrics["daily_spearman"] = metric_value(
            "daily_spearman",
            MetricDirection.MAXIMIZE,
            macro_average(
                correlations,
                undefined_reason=(
                    "No eligible daily group has defined Spearman correlation."
                ),
            ),
            observations=eligible_rows,
        )
        for k in top_k_values:
            definitions = (
                (
                    f"ndcg_at_{k}",
                    ndcg_values[k],
                    "No eligible daily group has positive ideal NDCG gain.",
                ),
                (
                    f"map_at_{k}",
                    map_values[k],
                    "No eligible daily group is available for MAP@K.",
                ),
                (
                    f"precision_at_{k}",
                    precision_values[k],
                    "No eligible daily group is available for Precision@K.",
                ),
                (
                    f"top_{k}_mean_relevance",
                    relevance_values[k],
                    "No eligible daily group is available for Top-K relevance.",
                ),
            )
            for name, values, reason in definitions:
                metrics[name] = metric_value(
                    name,
                    MetricDirection.MAXIMIZE,
                    macro_average(values, undefined_reason=reason),
                    observations=eligible_rows,
                )
        return metrics

    @staticmethod
    def _coverage_metrics(
        metrics: dict[str, MetricValue],
        grades: np.ndarray,
        scores: np.ndarray,
        groups: DailyGroupCollection,
        rows: int,
    ) -> None:
        values = (
            ("eligible_date_count", groups.eligible_dates),
            ("excluded_date_count", groups.excluded_dates),
            ("eligible_row_count", groups.eligible_rows),
            ("excluded_row_count", groups.excluded_rows),
            ("mean_relevance_grade", float(grades.mean())),
            ("maximum_observed_relevance_grade", float(grades.max())),
            ("mean_ranking_score", float(scores.mean())),
        )
        for name, value in values:
            metrics[name] = _defined_metric(
                name,
                value,
                MetricDirection.DIAGNOSTIC,
                rows,
            )

    @staticmethod
    def _validate_persisted_ranks(
        frame: pd.DataFrame,
        scores: np.ndarray,
    ) -> None:
        ranks = frame["Rank"]
        try:
            numeric = ranks.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError) as error:
            raise DataValidationError(
                "Persisted Rank values must be numeric."
            ) from error
        if (
            not np.isfinite(numeric).all()
            or (numeric < 1.0).any()
            or not np.equal(numeric, np.floor(numeric)).all()
        ):
            raise DataValidationError(
                "Persisted Rank values must be positive integers."
            )
        for _, group in frame.groupby(DATE_COLUMN, sort=True, observed=True):
            positions = group.index.to_numpy(dtype=np.int64)
            symbols = tuple(group[SYMBOL_COLUMN].astype(str).tolist())
            order = stable_descending_order(scores[positions], symbols)
            expected = np.empty(len(group), dtype=np.int64)
            expected[order] = np.arange(1, len(group) + 1, dtype=np.int64)
            observed = numeric[positions].astype(np.int64, copy=False)
            if not np.array_equal(observed, expected):
                raise DataValidationError(
                    "Persisted Rank differs from RankingScore order with canonical "
                    "Symbol tie-breaking."
                )

    @staticmethod
    def _validate_observations(
        observations: RankingEvaluationObservations,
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
        if family is not ModelFamily.RANKING:
            raise ArtifactContractError(
                "RankingMetricEvaluator requires ranking observations."
            )
        if observations.prediction_columns != ("RankingScore", "Rank"):
            raise ArtifactContractError(
                "Ranking prediction columns differ from the ranking schema."
            )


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


__all__ = [
    "RankingAtKMetrics",
    "RankingEvaluationObservations",
    "RankingMetricEvaluationResult",
    "RankingMetricEvaluator",
    "ranking_metrics_at_k",
    "validated_relevance_grades",
]
