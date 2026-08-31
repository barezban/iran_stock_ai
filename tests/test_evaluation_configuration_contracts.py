"""Focused tests for evaluation configuration, identities, and results."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pytest

from config.constants import TARGET_MAX_RETURN
from config.paths import Paths
from config.settings import Settings
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import (
    AcceptanceDecision,
    AcceptancePhase,
    AcceptanceRuleResult,
    AcceptanceStatus,
    ClassificationEvaluationConfig,
    ComparisonOperator,
    EvaluationConfig,
    EvaluationFailure,
    EvaluationInputBundle,
    EvaluationKey,
    EvaluationMetricSet,
    EvaluationRun,
    EvaluationRunReference,
    EvaluationScope,
    MetricDirection,
    MetricValue,
    ModelEvaluationResult,
    OOFAssemblyConfig,
    PooledEvaluationKey,
    PooledEvaluationResult,
    QuantileEvaluationConfig,
    RankingEvaluationConfig,
    TopKSignalEvaluationConfig,
)
from src.models import (
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.models.predictions import PredictionPartition
from src.targets import TargetDatasetReference


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(
    stage: ArtifactStage,
    name: str,
    marker: str,
) -> ArtifactReference:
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
        dataset_id=_digest("targets"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("target-values"),
    )


def _model_key(fold_id: int = 0) -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        fold_id,
        quantiles=(0.1, 0.5, 0.9),
    )


def _trained_reference(fold_id: int = 0) -> TrainedModelReference:
    key = _model_key(fold_id)
    return TrainedModelReference(
        key=key,
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            f"model-{fold_id}",
        ),
        prediction_reference=_reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{key.name}",
            f"predictions-{fold_id}",
        ),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{key.target_name}:h{key.horizon}:f{key.fold_id}",
            f"dataset-{fold_id}",
        ),
        report_fingerprint=_digest(f"report-{fold_id}"),
        estimator_parameters_fingerprint=_digest(f"parameters-{fold_id}"),
    )


def _training_run(*, folds: tuple[int, ...] = (0,)) -> UnifiedModelTrainingRun:
    return UnifiedModelTrainingRun(
        references=tuple(_trained_reference(value) for value in folds),
        plan_fingerprint=_digest("plan"),
        model_configuration_fingerprint=_digest("model-config"),
        target_configuration_fingerprint=_digest("target-config"),
    )


def _inputs(*, folds: tuple[int, ...] = (0,)) -> EvaluationInputBundle:
    return EvaluationInputBundle(
        training_run=_training_run(folds=folds),
        target_reference=_target_reference(),
        configuration_fingerprint=_digest("evaluation-config"),
    )


def _metric_set(
    key: EvaluationKey | PooledEvaluationKey,
    *,
    marker: str,
) -> EvaluationMetricSet:
    metric = MetricValue(
        name="pinball_loss",
        value=0.12,
        direction=MetricDirection.MINIMIZE,
        observations=20,
    )
    return EvaluationMetricSet(
        key=key,
        metrics={metric.name: metric},
        rows=20,
        dates=10,
        start_date="2024-01-01",
        end_date="2024-01-31",
        observation_fingerprint=_digest(marker),
    )


def _model_result(
    inputs: EvaluationInputBundle,
    partition: PredictionPartition,
    *,
    fold_id: int = 0,
) -> ModelEvaluationResult:
    source = next(
        value for value in inputs.trained_references if value.key.fold_id == fold_id
    )
    key = EvaluationKey(source.key, partition)
    return ModelEvaluationResult(
        key=key,
        metrics=_metric_set(key, marker=f"{fold_id}-{partition.value}"),
        model_reference=source.model_reference,
        prediction_reference=source.prediction_reference,
        dataset_reference=source.dataset_reference,
        target_reference=inputs.target_reference,
    )


def _acceptance(
    status: AcceptanceStatus = AcceptanceStatus.PASS,
) -> AcceptanceDecision:
    observed = None if status is AcceptanceStatus.INCONCLUSIVE else 0.12
    threshold = None if status is AcceptanceStatus.INCONCLUSIVE else 0.15
    return AcceptanceDecision(
        phase=AcceptancePhase.CANDIDATE,
        rules=(
            AcceptanceRuleResult(
                rule_name="maximum_pinball",
                metric_name="pinball_loss",
                status=status,
                operator=ComparisonOperator.LESS_THAN_OR_EQUAL,
                observed=observed,
                threshold=threshold,
                message="Configured pinball-loss gate.",
            ),
        ),
    )


def test_default_evaluation_configuration_is_complete_and_validated() -> None:
    config = EvaluationConfig()

    assert config.partitions == (
        PredictionPartition.VALIDATION,
        PredictionPartition.TEST,
    )
    assert config.quantile.quantiles == (0.1, 0.5, 0.9)
    assert config.classification.calibration_bins == 10
    assert config.ranking.top_k_values == (10,)
    assert config.top_k_signal.k_values == (3, 10)
    assert config.top_k_signal.annual_trading_periods == 252
    assert config.top_k_signal.charge_initial_turnover is True
    assert config.baseline.use_training_sample_weight is True
    assert config.baseline.ranking_strategy == "symbol_mean"
    assert config.diagnostics.temporal_frequency == "year"
    assert config.diagnostics.regime_column == "MarketRegime"
    assert config.diagnostics.minimum_cross_section_size == 2
    assert config.diagnostics.include_sector_slices is True
    assert {value.family for value in config.acceptance.candidate_rules} == {
        ModelFamily.QUANTILE,
        ModelFamily.CLASSIFICATION,
        ModelFamily.RANKING,
    }
    assert all(
        value.kind == "baseline_improvement"
        for value in config.acceptance.candidate_rules
    )
    assert config.acceptance.candidate_rules[-1].metric_name == "ndcg_at_10"
    assert config.oof.maximum_collision_examples == 20


def test_evaluation_configuration_is_derived_from_training_settings(tmp_path) -> None:
    settings = Settings(
        quantiles=(0.05, 0.5, 0.95),
        top_k=7,
        buy_k=2,
        paths=Paths(project_root=tmp_path),
    )
    models = ModelTrainingConfig.from_settings(settings, relevance_grade_count=64)

    config = EvaluationConfig.from_settings(settings, model_config=models)

    assert config.quantile.quantiles == models.quantile.quantiles
    assert config.ranking.top_k_values == (7,)
    assert config.ranking.maximum_relevance_grade == 63
    assert config.ranking.exponential_gain is False
    assert config.top_k_signal.k_values == (2, 7)
    assert config.acceptance.candidate_rules[-1].metric_name == "ndcg_at_7"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: QuantileEvaluationConfig(coverage_interval=(0.2, 0.8)),
        lambda: QuantileEvaluationConfig(
            evaluate_raw=False,
            evaluate_effective=False,
        ),
        lambda: ClassificationEvaluationConfig(
            evaluate_raw=False,
            evaluate_calibrated=False,
        ),
        lambda: RankingEvaluationConfig(
            maximum_relevance_grade=63,
            exponential_gain=True,
        ),
        lambda: TopKSignalEvaluationConfig(k_values=(10, 3)),
        lambda: OOFAssemblyConfig(maximum_collision_examples=0),
        lambda: EvaluationConfig(
            partitions=(
                PredictionPartition.TEST,
                PredictionPartition.VALIDATION,
            )
        ),
        lambda: EvaluationConfig(
            evaluate_per_fold=False,
            evaluate_pooled=False,
        ),
    ],
)
def test_evaluation_configuration_rejects_inconsistent_policies(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_fold_and_pooled_evaluation_identities_are_deterministic() -> None:
    fold = EvaluationKey(_model_key(), PredictionPartition.TEST)
    pooled = PooledEvaluationKey(
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        PredictionPartition.TEST,
        (0, 1),
        quantiles=(0.1, 0.5, 0.9),
    )

    assert fold.scope is EvaluationScope.FOLD
    assert pooled.scope is EvaluationScope.POOLED
    assert fold == EvaluationKey(_model_key(), PredictionPartition.TEST)
    assert len(fold.data_fingerprint) == 64
    assert pooled.fold_ids == (0, 1)
    assert pooled.quantiles == (0.1, 0.5, 0.9)
    with pytest.raises(ValueError, match="fold_ids"):
        replace(pooled, fold_ids=(1, 0))
    with pytest.raises(ValueError, match="quantile identities"):
        replace(pooled, quantiles=())


def test_input_bundle_fingerprints_complete_explicit_lineage() -> None:
    inputs = _inputs()
    repeated = _inputs()

    assert inputs.trained_references == inputs.training_run.references
    assert inputs.data_fingerprint == repeated.data_fingerprint
    assert inputs.partitions == tuple(PredictionPartition)
    with pytest.raises(ValueError, match="canonical order"):
        replace(
            inputs,
            partitions=(PredictionPartition.TEST, PredictionPartition.VALIDATION),
        )


def test_metric_values_require_finite_or_explained_undefined_values() -> None:
    undefined = MetricValue(
        name="roc_auc",
        value=None,
        direction=MetricDirection.MAXIMIZE,
        observations=20,
        undefined_reason="Only one class was observed.",
    )

    assert undefined.value is None
    with pytest.raises(ValueError, match="undefined_reason"):
        replace(undefined, undefined_reason=None)
    with pytest.raises(ValueError, match="finite"):
        MetricValue(
            name="bad",
            value=float("nan"),
            direction=MetricDirection.DIAGNOSTIC,
            observations=1,
        )


def test_metric_set_is_immutable_and_date_normalized() -> None:
    key = EvaluationKey(_model_key(), PredictionPartition.VALIDATION)
    metrics = _metric_set(key, marker="metric-set")

    assert metrics.start_date.isoformat() == "2024-01-01T00:00:00"
    assert len(metrics.data_fingerprint) == 64
    with pytest.raises(TypeError):
        metrics.metrics["other"] = metrics.metrics["pinball_loss"]  # type: ignore[index]


def test_model_evaluation_result_enforces_source_identity() -> None:
    inputs = _inputs()
    result = _model_result(inputs, PredictionPartition.VALIDATION)
    wrong_prediction = _reference(
        ArtifactStage.PREDICTIONS,
        "model_predictions:wrong",
        "wrong-prediction",
    )

    assert result.key.partition is PredictionPartition.VALIDATION
    with pytest.raises(ArtifactContractError, match="source references"):
        replace(result, prediction_reference=wrong_prediction)


def test_pooled_result_requires_exact_fold_sources() -> None:
    inputs = _inputs(folds=(0, 1))
    sources = tuple(
        _model_result(inputs, PredictionPartition.TEST, fold_id=fold_id)
        for fold_id in (0, 1)
    )
    key = PooledEvaluationKey(
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        PredictionPartition.TEST,
        (0, 1),
        quantiles=(0.1, 0.5, 0.9),
    )
    pooled = PooledEvaluationResult(
        key=key,
        metrics=_metric_set(key, marker="pooled"),
        source_results=sources,
    )

    assert tuple(value.key.model_key.fold_id for value in pooled.source_results) == (
        0,
        1,
    )
    with pytest.raises(ValueError, match="pooled identity"):
        replace(pooled, source_results=sources[:1])


def test_acceptance_decision_uses_fail_then_inconclusive_precedence() -> None:
    passing = _acceptance(AcceptanceStatus.PASS).rules[0]
    inconclusive = replace(
        passing,
        rule_name="coverage",
        status=AcceptanceStatus.INCONCLUSIVE,
        observed=None,
        threshold=None,
    )
    failing = replace(
        passing,
        rule_name="baseline",
        status=AcceptanceStatus.FAIL,
        observed=0.20,
    )

    assert _acceptance().status is AcceptanceStatus.PASS
    assert (
        AcceptanceDecision(
            AcceptancePhase.CANDIDATE,
            (passing, inconclusive),
        ).status
        is AcceptanceStatus.INCONCLUSIVE
    )
    assert (
        AcceptanceDecision(
            AcceptancePhase.FINAL,
            (passing, inconclusive, failing),
        ).status
        is AcceptanceStatus.FAIL
    )


def test_evaluation_run_requires_complete_model_partition_coverage() -> None:
    inputs = _inputs()
    validation = _model_result(inputs, PredictionPartition.VALIDATION)
    test = _model_result(inputs, PredictionPartition.TEST)
    run = EvaluationRun(
        inputs=inputs,
        model_results=(test, validation),
        pooled_results=(),
        acceptance=_acceptance(),
    )

    assert tuple(value.key.partition for value in run.model_results) == (
        PredictionPartition.TEST,
        PredictionPartition.VALIDATION,
    )
    assert len(run.data_fingerprint) == 64
    with pytest.raises(ValueError, match="every configured model and partition"):
        replace(run, model_results=(validation,))


def test_collect_policy_can_represent_complete_evaluation_failure() -> None:
    inputs = _inputs()
    failures = tuple(
        EvaluationFailure(
            EvaluationKey(_model_key(), partition),
            "PredictionReadError",
            f"Could not read {partition.value} predictions.",
        )
        for partition in inputs.partitions
    )

    run = EvaluationRun(
        inputs=inputs,
        model_results=(),
        pooled_results=(),
        acceptance=_acceptance(AcceptanceStatus.INCONCLUSIVE),
        failures=failures,
    )

    assert not run.model_results
    assert len(run.failures) == 2


def test_evaluation_run_reference_requires_evaluation_artifact_stage() -> None:
    reference = _reference(
        ArtifactStage.EVALUATION,
        "model_evaluation:test",
        "evaluation-artifact",
    )
    result = EvaluationRunReference(
        reference=reference,
        evaluation_fingerprint=_digest("evaluation-run"),
        acceptance_status=AcceptanceStatus.PASS,
    )

    assert result.reference.stage is ArtifactStage.EVALUATION
    with pytest.raises(ValueError, match="evaluation artifact"):
        replace(
            result,
            reference=_reference(
                ArtifactStage.PREDICTIONS,
                "wrong",
                "wrong-stage",
            ),
        )


def test_configuration_fingerprint_changes_with_metric_policy() -> None:
    baseline = EvaluationConfig()
    changed = replace(
        baseline,
        classification=replace(
            baseline.classification,
            calibration_bins=20,
        ),
    )

    assert configuration_fingerprint(baseline) != configuration_fingerprint(changed)
