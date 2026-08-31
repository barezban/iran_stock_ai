"""Focused tests for leakage-safe candidate and final acceptance rules."""

from __future__ import annotations

from hashlib import sha256

import pandas as pd
import pytest

from config.constants import TARGET_MAX_RETURN
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.evaluation import (
    AcceptanceDecision,
    AcceptanceEvaluationConfig,
    AcceptancePhase,
    AcceptanceRuleConfig,
    AcceptanceStatus,
    BaselineEvaluationResult,
    BaselinePredictionSet,
    BaselineStrategy,
    EvaluationConfig,
    EvaluationKey,
    EvaluationMetricSet,
    MetricDirection,
    MetricValue,
    ModelAcceptanceEvaluator,
    PooledEvaluationKey,
)
from src.models import ModelFamily, ModelKey, ModelStage
from src.models.predictions import IDENTITY_COLUMNS, PredictionPartition
from src.targets import TargetDatasetReference


METRIC = "effective_mean_pinball_loss"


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
        dataset_id=_digest("acceptance-targets"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("acceptance-target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("acceptance-target-values"),
    )


def _key(fold_id: int = 0) -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        fold_id,
        quantiles=(0.1, 0.5, 0.9),
    )


def _metric_set(
    key: EvaluationKey | PooledEvaluationKey,
    value: float | None,
    *,
    metric_name: str = METRIC,
    direction: MetricDirection = MetricDirection.MINIMIZE,
) -> EvaluationMetricSet:
    metric = MetricValue(
        name=metric_name,
        value=value,
        direction=direction,
        observations=2,
        undefined_reason="Metric is mathematically undefined."
        if value is None
        else None,
    )
    return EvaluationMetricSet(
        key=key,
        metrics={metric_name: metric},
        rows=2,
        dates=1,
        start_date="2024-01-02",
        end_date="2024-01-02",
        observation_fingerprint=_digest(f"observations-{key.name}-{value}"),
    )


def _baseline(
    partition: PredictionPartition,
    value: float,
    *,
    fold_id: int = 0,
) -> BaselineEvaluationResult:
    model_key = _key(fold_id)
    key = EvaluationKey(model_key, partition)
    date = pd.Timestamp("2024-01-02") + pd.Timedelta(days=fold_id * 10)
    rows = []
    for symbol in ("AAA", "BBB"):
        rows.append(
            {
                "Date": date,
                "Symbol": symbol,
                "Horizon": 5,
                "Fold": fold_id,
                "Partition": partition.value,
                "Target": TARGET_MAX_RETURN,
                "ModelFamily": ModelFamily.QUANTILE.value,
                "Raw_Q10": 0.01,
                "Raw_Q50": 0.05,
                "Raw_Q90": 0.10,
                "Q10": 0.01,
                "Q50": 0.05,
                "Q90": 0.10,
                "QuantileProjected": False,
            }
        )
    predictions = BaselinePredictionSet(
        key=key,
        strategy=BaselineStrategy.EMPIRICAL_QUANTILES,
        values=pd.DataFrame(rows).loc[
            :,
            (
                *IDENTITY_COLUMNS,
                "Raw_Q10",
                "Raw_Q50",
                "Raw_Q90",
                "Q10",
                "Q50",
                "Q90",
                "QuantileProjected",
            ),
        ],
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{TARGET_MAX_RETURN}:h5:f{fold_id}",
            f"baseline-dataset-{fold_id}",
        ),
        dataset_fingerprint=_digest(f"baseline-dataset-values-{fold_id}"),
        training_cutoff="2023-12-29",
        training_rows=100,
        training_fingerprint=_digest(f"baseline-training-{fold_id}"),
        source_observation_fingerprint=_digest(
            f"baseline-source-{partition.value}-{fold_id}"
        ),
        target_reference=_target_reference(),
    )
    metrics = _metric_set(key, value)
    metrics = EvaluationMetricSet(
        key=metrics.key,
        metrics=metrics.metrics,
        rows=metrics.rows,
        dates=metrics.dates,
        start_date=metrics.start_date,
        end_date=metrics.end_date,
        observation_fingerprint=predictions.data_fingerprint,
    )
    return BaselineEvaluationResult(predictions, metrics)


def _rules(
    *,
    aggregation: str = "worst",
) -> AcceptanceEvaluationConfig:
    candidate = AcceptanceRuleConfig(
        rule_name="candidate_quantile_improvement",
        metric_name=METRIC,
        operator="gte",
        threshold=0.0,
        family=ModelFamily.QUANTILE,
        kind="baseline_improvement",
        scope="fold",
        aggregation=aggregation,
    )
    final = AcceptanceRuleConfig(
        rule_name="final_quantile_improvement",
        metric_name=METRIC,
        operator="gte",
        threshold=0.0,
        family=ModelFamily.QUANTILE,
        kind="baseline_improvement",
        scope="fold",
        aggregation=aggregation,
    )
    return AcceptanceEvaluationConfig((candidate,), (final,))


def test_default_acceptance_policy_covers_all_model_families() -> None:
    policy = AcceptanceEvaluationConfig()

    assert {value.family for value in policy.candidate_rules} == {
        ModelFamily.QUANTILE,
        ModelFamily.CLASSIFICATION,
        ModelFamily.RANKING,
    }
    assert all(value.kind == "baseline_improvement" for value in policy.final_rules)
    assert policy.candidate_rules[-1].metric_name == "ndcg_at_10"
    assert AcceptanceEvaluationConfig.for_top_k(7).candidate_rules[-1].metric_name == (
        "ndcg_at_7"
    )


def test_candidate_and_final_rules_use_their_declared_partitions() -> None:
    validation_key = EvaluationKey(_key(), PredictionPartition.VALIDATION)
    test_key = EvaluationKey(_key(), PredictionPartition.TEST)
    metrics = (
        _metric_set(validation_key, 0.20),
        _metric_set(test_key, 0.25),
    )
    baselines = (
        _baseline(PredictionPartition.VALIDATION, 0.30),
        _baseline(PredictionPartition.TEST, 0.30),
    )

    result = ModelAcceptanceEvaluator(EvaluationConfig(acceptance=_rules())).evaluate(
        metrics, baselines
    )

    assert result.candidate.status is AcceptanceStatus.PASS
    assert result.candidate.rules[0].observed == pytest.approx(0.10)
    assert result.final is not None
    assert result.final.status is AcceptanceStatus.PASS
    assert result.final.rules[0].observed == pytest.approx(0.05)
    assert result.status is AcceptanceStatus.PASS
    assert len(result.configuration_fingerprint) == 64
    assert len(result.metric_fingerprints) == 2
    assert len(result.baseline_fingerprints) == 2


def test_standalone_final_gate_recomputes_exact_candidate_evidence() -> None:
    validation_key = EvaluationKey(_key(), PredictionPartition.VALIDATION)
    test_key = EvaluationKey(_key(), PredictionPartition.TEST)
    metrics = (
        _metric_set(validation_key, 0.20),
        _metric_set(test_key, 0.25),
    )
    baselines = (
        _baseline(PredictionPartition.VALIDATION, 0.30),
        _baseline(PredictionPartition.TEST, 0.30),
    )
    evaluator = ModelAcceptanceEvaluator(EvaluationConfig(acceptance=_rules()))

    candidate = evaluator.evaluate_candidate(metrics, baselines)
    final = evaluator.evaluate_final(candidate, metrics, baselines)

    assert candidate.status is AcceptanceStatus.PASS
    assert final.phase is AcceptancePhase.FINAL
    assert final.status is AcceptanceStatus.PASS


def test_failed_candidate_result_excludes_unopened_test_lineage() -> None:
    validation_key = EvaluationKey(_key(), PredictionPartition.VALIDATION)
    test_key = EvaluationKey(_key(), PredictionPartition.TEST)
    validation_metric = _metric_set(validation_key, 0.40)
    test_metric = _metric_set(test_key, 0.01)
    validation_baseline = _baseline(PredictionPartition.VALIDATION, 0.30)
    test_baseline = _baseline(PredictionPartition.TEST, 0.30)

    result = ModelAcceptanceEvaluator(EvaluationConfig(acceptance=_rules())).evaluate(
        (validation_metric, test_metric),
        (validation_baseline, test_baseline),
    )

    assert result.final is None
    assert result.metric_fingerprints == (validation_metric.data_fingerprint,)
    assert result.baseline_fingerprints == (
        validation_baseline.data_fingerprint,
    )


def test_failed_candidate_prevents_final_test_decision() -> None:
    validation_key = EvaluationKey(_key(), PredictionPartition.VALIDATION)
    test_key = EvaluationKey(_key(), PredictionPartition.TEST)
    result = ModelAcceptanceEvaluator(EvaluationConfig(acceptance=_rules())).evaluate(
        (_metric_set(validation_key, 0.40), _metric_set(test_key, 0.01)),
        (
            _baseline(PredictionPartition.VALIDATION, 0.30),
            _baseline(PredictionPartition.TEST, 0.30),
        ),
    )

    assert result.candidate.status is AcceptanceStatus.FAIL
    assert result.candidate.rules[0].observed == pytest.approx(-0.10)
    assert result.final is None
    assert result.status is AcceptanceStatus.FAIL


def test_worst_aggregation_requires_every_fold_to_beat_baseline() -> None:
    metrics = (
        _metric_set(EvaluationKey(_key(0), PredictionPartition.VALIDATION), 0.20),
        _metric_set(EvaluationKey(_key(1), PredictionPartition.VALIDATION), 0.31),
    )
    baselines = (
        _baseline(PredictionPartition.VALIDATION, 0.30, fold_id=0),
        _baseline(PredictionPartition.VALIDATION, 0.30, fold_id=1),
    )

    decision = ModelAcceptanceEvaluator(
        EvaluationConfig(acceptance=_rules())
    ).evaluate_candidate(metrics, baselines)

    assert decision.status is AcceptanceStatus.FAIL
    assert decision.rules[0].observed == pytest.approx(-0.01)


def test_mean_aggregation_uses_the_mean_improvement() -> None:
    metrics = (
        _metric_set(EvaluationKey(_key(0), PredictionPartition.VALIDATION), 0.20),
        _metric_set(EvaluationKey(_key(1), PredictionPartition.VALIDATION), 0.31),
    )
    baselines = (
        _baseline(PredictionPartition.VALIDATION, 0.30, fold_id=0),
        _baseline(PredictionPartition.VALIDATION, 0.30, fold_id=1),
    )

    decision = ModelAcceptanceEvaluator(
        EvaluationConfig(acceptance=_rules(aggregation="mean"))
    ).evaluate_candidate(metrics, baselines)

    assert decision.status is AcceptanceStatus.PASS
    assert decision.rules[0].observed == pytest.approx(0.045)


def test_missing_or_undefined_baseline_metric_is_inconclusive() -> None:
    key = EvaluationKey(_key(), PredictionPartition.VALIDATION)
    evaluator = ModelAcceptanceEvaluator(EvaluationConfig(acceptance=_rules()))

    missing = evaluator.evaluate_candidate((_metric_set(key, 0.20),))
    undefined = evaluator.evaluate_candidate(
        (_metric_set(key, None),),
        (_baseline(PredictionPartition.VALIDATION, 0.30),),
    )

    assert missing.status is AcceptanceStatus.INCONCLUSIVE
    assert "unavailable" in missing.rules[0].message
    assert undefined.status is AcceptanceStatus.INCONCLUSIVE
    assert "undefined" in undefined.rules[0].message


def test_empty_evidence_produces_auditable_inconclusive_result() -> None:
    result = ModelAcceptanceEvaluator(EvaluationConfig(acceptance=_rules())).evaluate(
        ()
    )

    assert result.candidate.status is AcceptanceStatus.INCONCLUSIVE
    assert result.final is None
    assert result.metric_fingerprints == ()
    assert result.baseline_fingerprints == ()


def test_absolute_pooled_rule_does_not_require_a_baseline() -> None:
    rule = AcceptanceRuleConfig(
        rule_name="candidate_pooled_ndcg",
        metric_name="ndcg_at_10",
        operator="gte",
        threshold=0.60,
        family=ModelFamily.QUANTILE,
        kind="absolute",
        scope="pooled",
    )
    policy = AcceptanceEvaluationConfig(
        candidate_rules=(rule,),
        final_rules=(
            AcceptanceRuleConfig(
                rule_name="final_pooled_ndcg",
                metric_name="ndcg_at_10",
                operator="gte",
                threshold=0.60,
                family=ModelFamily.QUANTILE,
                kind="absolute",
                scope="pooled",
            ),
        ),
    )
    key = PooledEvaluationKey(
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        PredictionPartition.VALIDATION,
        (0, 1),
        quantiles=(0.1, 0.5, 0.9),
    )

    decision = ModelAcceptanceEvaluator(
        EvaluationConfig(acceptance=policy)
    ).evaluate_candidate(
        (
            _metric_set(
                key,
                0.70,
                metric_name="ndcg_at_10",
                direction=MetricDirection.MAXIMIZE,
            ),
        )
    )

    assert decision.status is AcceptanceStatus.PASS
    assert decision.rules[0].observed == pytest.approx(0.70)


def test_final_rules_reject_nonpassing_or_foreign_candidate_gate() -> None:
    evaluator = ModelAcceptanceEvaluator(EvaluationConfig(acceptance=_rules()))
    failed = evaluator.evaluate_candidate(
        (_metric_set(EvaluationKey(_key(), PredictionPartition.VALIDATION), 0.40),),
        (_baseline(PredictionPartition.VALIDATION, 0.30),),
    )
    foreign = AcceptanceDecision(
        AcceptancePhase.CANDIDATE,
        (
            failed.rules[0].__class__(
                rule_name="foreign_rule",
                metric_name=METRIC,
                status=AcceptanceStatus.PASS,
                operator="gte",
                observed=1.0,
                threshold=0.0,
                message="Foreign passing decision.",
            ),
        ),
    )

    with pytest.raises(ArtifactContractError, match="passing candidate"):
        evaluator.evaluate_final(failed, ())
    with pytest.raises(ArtifactContractError, match="configured passing candidate"):
        evaluator.evaluate_final(foreign, ())


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"operator": "equals"}, ValueError),
        ({"threshold": float("nan")}, ValueError),
        ({"kind": "baseline_improvement", "scope": "pooled"}, ValueError),
        ({"aggregation": "best"}, ValueError),
        ({"horizons": (10, 5)}, ValueError),
    ],
)
def test_acceptance_rule_configuration_is_strict(kwargs, error) -> None:
    values = {
        "rule_name": "candidate_rule",
        "metric_name": METRIC,
        "operator": "gte",
        "threshold": 0.0,
    }
    values.update(kwargs)
    with pytest.raises(error):
        AcceptanceRuleConfig(**values)
