"""Macro-averaged daily query metrics for stock ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.exceptions import ModelTrainingError
from src.dataset_builder import RankingGroupSet

from ..configuration import XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE
from .contracts import RankingPartitionMetrics


def validated_relevance_grades(
    target: pd.Series,
    *,
    maximum_relevance_grade: int,
    partition: str,
) -> np.ndarray:
    """Return validated integer grades under one configured ranking contract."""
    if not isinstance(target, pd.Series):
        raise TypeError(f"{partition} ranking target must be a pandas Series.")
    if (
        not isinstance(maximum_relevance_grade, int)
        or isinstance(maximum_relevance_grade, bool)
        or maximum_relevance_grade <= 0
    ):
        raise ValueError("maximum_relevance_grade must be a positive integer.")
    try:
        labels = target.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ModelTrainingError(
            f"{partition} ranking target must be numeric relevance grades."
        ) from error
    if (
        not np.isfinite(labels).all()
        or (labels < 0.0).any()
        or (labels > maximum_relevance_grade).any()
        or not np.equal(labels, np.floor(labels)).all()
    ):
        raise ModelTrainingError(
            f"{partition} ranking target must contain integer grades from zero "
            f"through {maximum_relevance_grade}."
        )
    return labels


class RankingMetricEvaluator:
    """Evaluate each trading date independently, then macro-average dates."""

    def __init__(
        self,
        top_k: int = 10,
        *,
        maximum_relevance_grade: int = XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE,
        exponential_gain: bool | None = None,
    ) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be positive.")
        if (
            not isinstance(maximum_relevance_grade, int)
            or isinstance(maximum_relevance_grade, bool)
            or maximum_relevance_grade <= 0
        ):
            raise ValueError("maximum_relevance_grade must be positive.")
        if exponential_gain is not None and not isinstance(exponential_gain, bool):
            raise TypeError("exponential_gain must be boolean or None.")
        self.top_k = top_k
        self.maximum_relevance_grade = maximum_relevance_grade
        self.exponential_gain = (
            maximum_relevance_grade <= XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE
            if exponential_gain is None
            else exponential_gain
        )
        if (
            self.exponential_gain
            and maximum_relevance_grade > XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE
        ):
            raise ValueError(
                "Exponential NDCG gain supports relevance grades only through "
                f"{XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE}."
            )

    def evaluate(
        self,
        target: pd.Series,
        score: object,
        groups: RankingGroupSet,
    ) -> RankingPartitionMetrics:
        labels = validated_relevance_grades(
            target,
            maximum_relevance_grade=self.maximum_relevance_grade,
            partition="evaluation",
        )
        if not isinstance(groups, RankingGroupSet):
            raise TypeError("groups must be RankingGroupSet.")
        if not target.index.equals(groups.row_qid.index):
            raise ValueError("Ranking targets and query groups must align.")
        predictions = np.asarray(score, dtype=np.float64)
        if predictions.shape != (len(target),) or not np.isfinite(predictions).all():
            raise ModelTrainingError("Ranking scores are invalid.")
        ndcg: list[float] = []
        average_precision: list[float] = []
        precision: list[float] = []
        correlations: list[float] = []
        top_relevance: list[float] = []
        for group in groups.groups:
            group_labels = labels[group.start : group.stop]
            group_scores = predictions[group.start : group.stop]
            k = min(self.top_k, group.size)
            predicted_order = np.argsort(-group_scores, kind="stable")
            ideal_order = np.argsort(-group_labels, kind="stable")
            ndcg.append(self._ndcg(group_labels, predicted_order, ideal_order, k))
            threshold = group_labels[ideal_order[k - 1]]
            relevant = group_labels >= threshold
            hits = relevant[predicted_order[:k]]
            precision.append(float(hits.mean()))
            cumulative = np.cumsum(hits)
            ranks = np.arange(1, k + 1, dtype=np.float64)
            denominator = min(int(relevant.sum()), k)
            average_precision.append(
                float(np.sum((cumulative / ranks) * hits) / denominator)
            )
            top_relevance.append(float(group_labels[predicted_order[:k]].mean()))
            if len(np.unique(group_labels)) > 1 and len(np.unique(group_scores)) > 1:
                label_rank = pd.Series(group_labels).rank(method="average")
                score_rank = pd.Series(group_scores).rank(method="average")
                correlation = label_rank.corr(score_rank)
                if pd.notna(correlation):
                    correlations.append(float(correlation))
        return RankingPartitionMetrics(
            rows=len(target),
            groups=len(groups.groups),
            top_k=self.top_k,
            maximum_relevance_grade=self.maximum_relevance_grade,
            exponential_gain=self.exponential_gain,
            ndcg_at_k=float(np.mean(ndcg)),
            map_at_k=float(np.mean(average_precision)),
            precision_at_k=float(np.mean(precision)),
            spearman=(float(np.mean(correlations)) if correlations else None),
            spearman_groups=len(correlations),
            top_k_mean_relevance=float(np.mean(top_relevance)),
        )

    def _ndcg(
        self,
        labels: np.ndarray,
        predicted_order: np.ndarray,
        ideal_order: np.ndarray,
        k: int,
    ) -> float:
        discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))
        gains = np.exp2(labels) - 1.0 if self.exponential_gain else labels
        dcg = float(np.sum(gains[predicted_order[:k]] / discounts))
        ideal = float(np.sum(gains[ideal_order[:k]] / discounts))
        return dcg / ideal if ideal > 0.0 else 0.0
