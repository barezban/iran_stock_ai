"""Tests for prediction, training, and evaluation result contracts."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.prediction import PredictionResult
from src.core.exceptions import ModelTrainingError, PredictionError
from src.core.results import (
    ClassificationMetrics,
    EvaluationResult,
    QuantileMetrics,
    RankingMetrics,
    TrainingResult,
)


def _prediction(**overrides) -> PredictionResult:
    values = {
        "symbol": "FOLD",
        "date": "2025-01-01",
        "forecast_horizon": 5,
        "q10_return": -0.02,
        "q50_return": 0.08,
        "q90_return": 0.20,
        "q10_drawdown": -0.10,
        "q50_drawdown": -0.05,
        "q90_drawdown": -0.01,
        "q10_time_to_peak": 1.0,
        "q50_time_to_peak": 3.0,
        "q90_time_to_peak": 5.0,
        "probability_return_ge_10": 0.65,
        "probability_drawdown_breach_5": 0.25,
        "return_probability_calibrated": True,
        "drawdown_probability_calibrated": True,
        "ranking_score": 1.25,
        "rank": 2,
        "model_versions": {"return_q50": "v1", "ranker": "v3"},
        "data_fingerprint": "abc123",
    }
    values.update(overrides)
    return PredictionResult(**values)


def _ranking_metrics() -> RankingMetrics:
    return RankingMetrics(
        ndcg_at_k=0.80,
        map_at_k=0.70,
        precision_at_k=0.60,
        spearman=0.40,
        top_k_return=0.12,
        top_k_sharpe=1.50,
        top_k_drawdown=0.08,
        information_ratio=0.90,
        k=10,
    )


def test_prediction_contains_all_layers_and_derived_features() -> None:
    prediction = _prediction()

    assert prediction.date == pd.Timestamp("2025-01-01")
    assert prediction.expected_return == pytest.approx(0.08)
    assert prediction.upside_potential == pytest.approx(0.12)
    assert prediction.downside_risk == pytest.approx(0.10)
    assert prediction.uncertainty == pytest.approx(0.22)
    assert prediction.skewness_proxy == pytest.approx(0.02)
    assert prediction.risk_adjusted_forecast_score() == pytest.approx(0.08 / 0.22)
    assert prediction.probabilities_calibrated
    assert prediction.rank == 2
    assert prediction.as_record()["forecast_horizon"] == 5
    assert prediction.as_record()["probabilities_calibrated"] is True
    assert prediction.as_record()["risk_adjusted_forecast_score"] == pytest.approx(
        0.08 / 0.22
    )


def test_prediction_model_versions_are_immutable() -> None:
    prediction = _prediction()

    with pytest.raises(TypeError):
        prediction.model_versions["ranker"] = "changed"  # type: ignore[index]


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"q10_return": 0.10}, "Q10 <= Q50 <= Q90"),
        ({"probability_return_ge_10": 1.1}, "between zero and one"),
        ({"q10_time_to_peak": -1.0}, "cannot be negative"),
        ({"rank": 0}, "rank must be positive"),
        ({"forecast_horizon": 0}, "forecast_horizon"),
    ],
)
def test_prediction_rejects_invalid_outputs(overrides, message: str) -> None:
    with pytest.raises(PredictionError, match=message):
        _prediction(**overrides)


def test_prediction_invalid_date_raises_domain_error() -> None:
    with pytest.raises(PredictionError, match="date must be valid"):
        _prediction(date="not-a-date")


def test_training_result_is_traceable_and_metric_agnostic() -> None:
    result = TrainingResult(
        model_name="maximum_return_q50",
        model_version="2025.01",
        dataset_fingerprint="f" * 64,
        training_cutoff="2024-12-31",
        scores={"pinball_loss": 0.03, "ndcg@10": 0.72},
        best_iteration=125,
        artifact_path="models/maximum_return_q50.joblib",
    )

    assert result.training_cutoff == pd.Timestamp("2024-12-31")
    assert result.scores["ndcg@10"] == pytest.approx(0.72)
    with pytest.raises(TypeError):
        result.scores["new"] = 1.0  # type: ignore[index]


def test_invalid_training_result_raises_domain_error() -> None:
    with pytest.raises(ModelTrainingError, match="scores cannot be empty"):
        TrainingResult(
            model_name="model",
            model_version="v1",
            dataset_fingerprint="f" * 64,
            training_cutoff="2025-01-01",
            scores={},
        )


def test_complete_evaluation_represents_stage_a_and_stage_b() -> None:
    quantile = QuantileMetrics(
        pinball_loss={0.1: 0.02, 0.5: 0.03, 0.9: 0.04},
        coverage=0.82,
        mean_interval_width=0.20,
        ndcg_at_k=0.76,
        precision_at_k=0.60,
        spearman=0.42,
        top_k_return=0.11,
    )
    classifier = ClassificationMetrics(
        brier_score=0.16,
        log_loss=0.48,
        expected_calibration_error=0.03,
        roc_auc=0.74,
        positive_rate=0.20,
        calibrated=True,
    )
    evaluation = EvaluationResult(
        dataset_fingerprint="d" * 64,
        evaluation_start="2025-01-01",
        evaluation_end="2025-06-30",
        quantile={"maximum_return": quantile},
        classification={"return_ge_10": classifier},
        ranking=_ranking_metrics(),
    )

    assert evaluation.quantile["maximum_return"].coverage == pytest.approx(0.82)
    assert evaluation.classification["return_ge_10"].calibrated
    assert evaluation.ranking is not None
    assert evaluation.ranking.information_ratio == pytest.approx(0.90)
    with pytest.raises(TypeError):
        evaluation.quantile["other"] = quantile  # type: ignore[index]


@pytest.mark.parametrize(
    "metric",
    [
        lambda: QuantileMetrics(pinball_loss={0.5: -0.1}),
        lambda: ClassificationMetrics(1.2, 0.4, 0.1),
        lambda: RankingMetrics(1.1, 0.7, 0.6, 0.4, 0.1, 1.0, 0.1, 0.5),
        lambda: RankingMetrics(0.8, 0.7, 0.6, 0.4, 0.1, 1.0, -0.1, 0.5),
    ],
)
def test_metric_contracts_reject_invalid_values(metric) -> None:
    with pytest.raises(ValueError):
        metric()


def test_evaluation_requires_at_least_one_metric_group() -> None:
    with pytest.raises(ValueError, match="At least one"):
        EvaluationResult(
            dataset_fingerprint="d" * 64,
            evaluation_start="2025-01-01",
            evaluation_end="2025-01-02",
        )
