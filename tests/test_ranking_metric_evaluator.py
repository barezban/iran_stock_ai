"""Focused tests for Stage-B daily-query ranking evaluation."""

from __future__ import annotations

from hashlib import sha256

import pandas as pd
import pytest

from config.constants import TARGET_RELEVANCE
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.evaluation import (
    EvaluationConfig,
    EvaluationKey,
    OOFAssembler,
    PredictionLabelAligner,
    RankingEvaluationConfig,
    RankingMetricEvaluator,
)
from src.evaluation.metrics import (
    ranking_metrics_at_k,
    validated_relevance_grades,
)
from src.models import ModelFamily, ModelKey, ModelPredictionSet, ModelStage
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _target_reference() -> TargetDatasetReference:
    return TargetDatasetReference(
        dataset_id=_digest("ranking-targets"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("ranking-target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("ranking-target-values"),
    )


def _aligned_ranking(
    tmp_path,
    *,
    fold_id: int = 0,
    date_offset: int = 0,
    grades: tuple[int, ...] = (0, 1, 2, 3, 0, 1, 2, 3),
    corrupt_rank: bool = False,
):
    target_config = TargetConfig()
    key = ModelKey(
        ModelStage.STAGE_B,
        ModelFamily.RANKING,
        TARGET_RELEVANCE,
        5,
        fold_id,
    )
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"]) + pd.Timedelta(
        days=date_offset
    )
    observations = tuple(
        (date, symbol, grade)
        for date, date_grades in zip((dates[0], dates[1]), (grades[:4], grades[4:]))
        for symbol, grade in zip(("AAA", "BBB", "CCC", "DDD"), date_grades)
    )
    scores = (0.1, 0.2, 0.3, 0.4) * 2
    correct_ranks = (4, 3, 2, 1) * 2
    ranks = (1, 2, 3, 4) * 2 if corrupt_rank else correct_ranks
    prediction_columns = expected_prediction_columns(key)
    rows: list[dict[str, object]] = []
    for partition in PredictionPartition:
        for number, (date, symbol, _) in enumerate(observations):
            rows.append(
                {
                    "Date": date,
                    "Symbol": symbol,
                    "Horizon": 5,
                    "Fold": fold_id,
                    "Partition": partition.value,
                    "Target": TARGET_RELEVANCE,
                    "ModelFamily": ModelFamily.RANKING.value,
                    "RankingScore": scores[number],
                    "Rank": ranks[number],
                }
            )
    prediction_set = ModelPredictionSet(
        key=key,
        values=pd.DataFrame(rows).loc[:, (*IDENTITY_COLUMNS, *prediction_columns)],
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            f"ranking-model-{fold_id}",
        ),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{TARGET_RELEVANCE}:h5:f{fold_id}",
            f"ranking-dataset-{fold_id}",
        ),
        dataset_fingerprint=_digest(f"ranking-dataset-values-{fold_id}"),
    )
    targets = pd.DataFrame(
        [
            {
                "Date": date,
                "Symbol": symbol,
                "Horizon": 5,
                "EntryDate": date + pd.Timedelta(days=1),
                "EntryPrice": float(100 + number),
                "LabelEndDate": date + pd.Timedelta(days=5),
                "LabelAvailable": True,
                TARGET_RELEVANCE_GRADE: grade,
            }
            for number, (date, symbol, grade) in enumerate(observations)
        ]
    )
    targets[TARGET_RELEVANCE_GRADE] = targets[TARGET_RELEVANCE_GRADE].astype("int8")
    return PredictionLabelAligner(Paths(project_root=tmp_path)).align_loaded(
        EvaluationKey(key, PredictionPartition.VALIDATION),
        prediction_set,
        targets,
        prediction_reference=_reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{key.name}",
            f"ranking-predictions-{fold_id}",
        ),
        target_reference=_target_reference(),
        target_config=target_config,
    )


def _evaluation_config(
    *,
    top_k_values: tuple[int, ...] = (2,),
    minimum_group_size: int = 2,
    maximum_relevance_grade: int = 31,
    exponential_gain: bool = True,
) -> EvaluationConfig:
    return EvaluationConfig(
        ranking=RankingEvaluationConfig(
            top_k_values=top_k_values,
            minimum_group_size=minimum_group_size,
            maximum_relevance_grade=maximum_relevance_grade,
            exponential_gain=exponential_gain,
        )
    )


def test_standalone_ranking_metrics_are_deterministic_and_exact() -> None:
    values = ranking_metrics_at_k(
        [0, 1, 2, 3],
        [0.1, 0.2, 0.3, 0.4],
        2,
        ("AAA", "BBB", "CCC", "DDD"),
        maximum_relevance_grade=31,
        exponential_gain=True,
    )
    tied = ranking_metrics_at_k(
        [0, 1, 2, 3],
        [0.5, 0.5, 0.5, 0.5],
        2,
        ("AAA", "BBB", "CCC", "DDD"),
        maximum_relevance_grade=31,
        exponential_gain=True,
    )

    assert values.effective_k == 2
    assert values.ndcg.value == pytest.approx(1.0)
    assert values.precision.value == pytest.approx(1.0)
    assert values.average_precision.value == pytest.approx(1.0)
    assert values.mean_relevance == pytest.approx(2.5)
    assert tied.mean_relevance == pytest.approx(0.5)
    assert tied.ndcg.value < 1.0


def test_zero_relevance_query_has_explicitly_undefined_ndcg() -> None:
    values = ranking_metrics_at_k(
        [0, 0, 0],
        [0.3, 0.2, 0.1],
        2,
        ("AAA", "BBB", "CCC"),
        maximum_relevance_grade=31,
        exponential_gain=True,
    )

    assert values.ndcg.value is None
    assert "ideal discounted gain is zero" in values.ndcg.undefined_reason
    assert values.precision.value is not None


def test_ranking_evaluator_returns_complete_daily_macro_metrics(tmp_path) -> None:
    observations = _aligned_ranking(tmp_path)
    report = RankingMetricEvaluator(_evaluation_config()).evaluate_with_report(
        observations
    )
    metrics = report.metrics

    assert metrics.key == observations.key
    assert metrics.rows == 8
    assert metrics.dates == 2
    assert len(metrics.metrics) == 12
    assert metrics.metrics["ndcg_at_2"].value == pytest.approx(1.0)
    assert metrics.metrics["map_at_2"].value == pytest.approx(1.0)
    assert metrics.metrics["precision_at_2"].value == pytest.approx(1.0)
    assert metrics.metrics["daily_spearman"].value == pytest.approx(1.0)
    assert metrics.metrics["daily_spearman"].groups == 2
    assert metrics.metrics["top_2_mean_relevance"].value == pytest.approx(2.5)
    assert report.groups.eligible_dates == 2
    assert report.groups.excluded_dates == 0
    assert len(report.data_fingerprint) == 64


def test_ranking_evaluator_supports_multiple_top_k_cutoffs(tmp_path) -> None:
    observations = _aligned_ranking(tmp_path)
    metrics = RankingMetricEvaluator(_evaluation_config(top_k_values=(2, 3))).evaluate(
        observations
    )

    assert len(metrics.metrics) == 16
    assert metrics.metrics["ndcg_at_3"].value == pytest.approx(1.0)
    assert metrics.metrics["top_3_mean_relevance"].value == pytest.approx(2.0)


def test_small_daily_groups_are_audited_and_metrics_are_undefined(tmp_path) -> None:
    observations = _aligned_ranking(tmp_path)
    report = RankingMetricEvaluator(
        _evaluation_config(minimum_group_size=5)
    ).evaluate_with_report(observations)

    assert report.groups.eligible_dates == 0
    assert report.groups.excluded_dates == 2
    assert report.metrics.metrics["ndcg_at_2"].value is None
    assert report.metrics.metrics["daily_spearman"].groups == 0
    assert report.metrics.metrics["excluded_row_count"].value == pytest.approx(8.0)


def test_constant_daily_grades_preserve_undefined_spearman(tmp_path) -> None:
    observations = _aligned_ranking(tmp_path, grades=(0,) * 8)
    metrics = RankingMetricEvaluator(_evaluation_config()).evaluate(observations)

    assert metrics.metrics["daily_spearman"].value is None
    assert metrics.metrics["ndcg_at_2"].value is None
    assert metrics.metrics["precision_at_2"].value == pytest.approx(1.0)


def test_ranking_evaluator_rejects_target_grade_contract_drift(tmp_path) -> None:
    observations = _aligned_ranking(tmp_path)
    evaluator = RankingMetricEvaluator(_evaluation_config(maximum_relevance_grade=15))

    with pytest.raises(ArtifactContractError, match="target relevance-grade maximum"):
        evaluator.evaluate(observations)


def test_ranking_evaluator_rejects_score_rank_disagreement(tmp_path) -> None:
    observations = _aligned_ranking(tmp_path, corrupt_rank=True)

    with pytest.raises(DataValidationError, match="differs from RankingScore"):
        RankingMetricEvaluator(_evaluation_config()).evaluate(observations)


def test_ranking_evaluator_accepts_collision_free_pooled_oof(tmp_path) -> None:
    first = _aligned_ranking(tmp_path, fold_id=0, date_offset=0)
    second = _aligned_ranking(tmp_path, fold_id=1, date_offset=10)
    pooled = OOFAssembler().assemble((first, second)).oof

    metrics = RankingMetricEvaluator(_evaluation_config()).evaluate(pooled)

    assert metrics.rows == 16
    assert metrics.dates == 4
    assert metrics.key == pooled.key


@pytest.mark.parametrize(
    "call",
    [
        lambda: validated_relevance_grades([0, 1.5], maximum_relevance_grade=31),
        lambda: validated_relevance_grades([-1, 1], maximum_relevance_grade=31),
        lambda: ranking_metrics_at_k(
            [0, 1],
            [0.2, 0.8],
            1,
            ("AAA", "BBB"),
            maximum_relevance_grade=63,
            exponential_gain=True,
        ),
        lambda: ranking_metrics_at_k(
            [0, 1],
            [0.2, float("nan")],
            1,
            ("AAA", "BBB"),
            maximum_relevance_grade=31,
            exponential_gain=True,
        ),
    ],
)
def test_ranking_metric_primitives_reject_invalid_inputs(call) -> None:
    with pytest.raises((TypeError, ValueError, DataValidationError)):
        call()
