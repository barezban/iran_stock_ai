"""Focused tests for deterministic production hyperparameter selection."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.refit import (
    ProductionFeatureSchemaConfig,
    ProductionFeatureSchemaSelector,
    ProductionModelKey,
    ProductionParameterSelectionConfig,
    ProductionParameterSelector,
    ProductionRefitConfig,
)
from src.evaluation import (
    AcceptanceDecision,
    AcceptancePhase,
    AcceptanceRuleResult,
    AcceptanceStatus,
    ComparisonOperator,
    EvaluationInputBundle,
    EvaluationKey,
    EvaluationMetricSet,
    EvaluationRun,
    EvaluationRunReference,
    MetricDirection,
    MetricValue,
    ModelEvaluationResult,
)
from src.models import (
    EstimatorFitReport,
    FoldTrainingEvidence,
    HyperparameterSearchConfig,
    HyperparameterTrial,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    ParameterSelectionSource,
    SearchDirection,
    TemporalSearchResult,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.models.predictions import PredictionPartition
from src.feature_selection import SupervisedSelectionSchema
from src.feature_selection.feature_selector import TrainingProvenance
from src.targets import TargetConfig, TargetDatasetReference
from src.validation import InnerTemporalFold, InnerTemporalPlan
from src.validation import WalkForwardFold


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _artifact(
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
        manifest_sha256=_digest(f"manifest-{marker}"),
        schema_version="2" if stage is ArtifactStage.MODELS else "1",
    )


def _config(
    *,
    search: bool = False,
    aggregation: str = "median",
    decay: float = 0.0,
) -> ProductionRefitConfig:
    model = ModelTrainingConfig(
        hyperparameter_search=HyperparameterSearchConfig(enabled=search)
    )
    return ProductionRefitConfig(
        target=TargetConfig(horizons=(5,)),
        model=model,
        parameter_selection=ProductionParameterSelectionConfig(
            minimum_completed_folds=2,
            best_iteration_aggregation=aggregation,  # type: ignore[arg-type]
            fold_recency_decay=decay,
        ),
    )


def _family_config(config: ProductionRefitConfig, family: ModelFamily) -> object:
    if family is ModelFamily.QUANTILE:
        return config.model.quantile
    if family is ModelFamily.CLASSIFICATION:
        return config.model.classifier
    return config.model.ranking


def _parameters(
    config: ProductionRefitConfig, family: ModelFamily
) -> dict[str, object]:
    value = _family_config(config, family)
    return value.estimator_parameters()  # type: ignore[union-attr]


def _model_key(key: ProductionModelKey, fold_id: int) -> ModelKey:
    return ModelKey(
        stage=ModelStage.STAGE_B
        if key.family is ModelFamily.RANKING
        else ModelStage.STAGE_A,
        family=key.family,
        target_name=key.target_name,
        horizon=key.horizon,
        fold_id=fold_id,
        quantiles=key.quantiles,
    )


def _inner_objective(family: ModelFamily) -> tuple[SearchDirection, str]:
    if family is ModelFamily.QUANTILE:
        return SearchDirection.MINIMIZE, "mean_pinball_loss"
    if family is ModelFamily.CLASSIFICATION:
        return SearchDirection.MINIMIZE, "raw_log_loss"
    return SearchDirection.MAXIMIZE, "ndcg_at_k"


def _search_result(
    config: ProductionRefitConfig,
    key: ModelKey,
    fold_id: int,
) -> tuple[TemporalSearchResult, dict[str, object]]:
    direction, objective = _inner_objective(key.family)
    # The two outer folds deliberately prefer different local winners.  The
    # selector must consolidate all inner evidence, independent of fold order.
    scores = (
        ((0.10, 0.20), (0.30, 0.05))
        if direction is SearchDirection.MINIMIZE
        else ((0.80, 0.70), (0.60, 0.90))
    )[fold_id]
    trials = (
        HyperparameterTrial(0, {"max_depth": 2}, (scores[0],), scores[0], 0.0),
        HyperparameterTrial(1, {"max_depth": 4}, (scores[1],), scores[1], 0.0),
    )
    winner = min(
        trials,
        key=lambda value: (
            value.mean_score
            if direction is SearchDirection.MINIMIZE
            else -value.mean_score,
            value.candidate_fingerprint,
        ),
    )
    inner = InnerTemporalFold(
        fold_id=0,
        horizon=5,
        train_dates=pd.date_range("2020-01-01", periods=5),
        validation_dates=pd.date_range("2020-01-10", periods=2),
        purge_sessions=5,
    )
    dataset_fingerprint = _digest(f"dataset-values-{key.name}")
    result = TemporalSearchResult(
        key=key,
        backend="deterministic_grid",
        objective_name=objective,
        direction=direction,
        inner_plan=InnerTemporalPlan(
            horizon=5,
            outer_training_fingerprint=_digest(f"outer-{key.name}"),
            folds=(inner,),
        ),
        dataset_fingerprint=dataset_fingerprint,
        search_configuration_fingerprint=configuration_fingerprint(
            config.model.hyperparameter_search
        ),
        trials=trials,
        failures=(),
        best_trial_id=winner.trial_id,
    )
    selected = _parameters(config, key.family)
    selected.update(winner.parameters)
    return result, selected


def _fold_sources(
    config: ProductionRefitConfig,
    *,
    search: bool,
    reverse: bool = False,
    tie_candidates: bool = False,
) -> tuple[tuple[TrainedModelReference, ...], dict[str, FoldTrainingEvidence]]:
    references: list[TrainedModelReference] = []
    evidence_by_model: dict[str, FoldTrainingEvidence] = {}
    for production_key in config.expected_model_keys():
        for fold_id in range(2):
            key = _model_key(production_key, fold_id)
            temporal_search = None
            parameters = _parameters(config, key.family)
            source = ParameterSelectionSource.FAMILY_DEFAULTS
            if search:
                temporal_search, parameters = _search_result(config, key, fold_id)
                source = ParameterSelectionSource.TEMPORAL_SEARCH
            elif tie_candidates:
                parameters["max_depth"] = 2 if fold_id == 0 else 4
            fit_report = EstimatorFitReport(
                training_rows=100,
                validation_rows=20,
                feature_count=10,
                training_fingerprint=_digest(f"train-{key.name}"),
                validation_fingerprint=_digest(f"validation-{key.name}"),
                best_iteration=99 if fold_id == 0 else 199,
            )
            evidence = FoldTrainingEvidence(
                key=key,
                training_spec_fingerprint=_digest(f"spec-{key.name}"),
                dataset_fingerprint=(
                    temporal_search.dataset_fingerprint
                    if temporal_search is not None
                    else _digest(f"dataset-values-{key.name}")
                ),
                configuration_fingerprint=configuration_fingerprint(
                    _family_config(config, key.family)
                ),
                selected_parameters=parameters,
                fit_report=fit_report,
                selection_source=source,
                temporal_search=temporal_search,
            )
            model = _artifact(
                ArtifactStage.MODELS,
                f"trained_model:{key.name}",
                f"model-{key.name}",
            )
            dataset = _artifact(
                ArtifactStage.DATASETS,
                f"model_dataset:{key.target_name}:h{key.horizon}:f{key.fold_id}",
                f"dataset-{key.name}",
            )
            prediction = _artifact(
                ArtifactStage.PREDICTIONS,
                f"model_predictions:{key.name}",
                f"prediction-{key.name}",
            )
            references.append(
                TrainedModelReference(
                    key=key,
                    model_reference=model,
                    prediction_reference=prediction,
                    dataset_reference=dataset,
                    report_fingerprint=_digest(f"report-{key.name}"),
                    estimator_parameters_fingerprint=(
                        evidence.selected_parameters_fingerprint
                    ),
                    search_result_fingerprint=evidence.search_result_fingerprint,
                    training_evidence_fingerprint=evidence.data_fingerprint,
                )
            )
            evidence_by_model[model.artifact_id] = evidence
    if reverse:
        references.reverse()
    return tuple(references), evidence_by_model


def _metric_definition(family: ModelFamily) -> tuple[str, MetricDirection]:
    if family is ModelFamily.QUANTILE:
        return "effective_mean_pinball_loss", MetricDirection.MINIMIZE
    if family is ModelFamily.CLASSIFICATION:
        return "calibrated_log_loss", MetricDirection.MINIMIZE
    return "ndcg_at_10", MetricDirection.MAXIMIZE


def _acceptance(phase: AcceptancePhase) -> AcceptanceDecision:
    return AcceptanceDecision(
        phase,
        (
            AcceptanceRuleResult(
                rule_name=f"{phase.value}_gate",
                metric_name="eligibility",
                status=AcceptanceStatus.PASS,
                operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                observed=1.0,
                threshold=1.0,
                message=f"{phase.value.title()} eligibility passed.",
            ),
        ),
    )


def _evaluation(
    config: ProductionRefitConfig,
    references: tuple[TrainedModelReference, ...],
    *,
    test_shift: float = 0.0,
) -> tuple[EvaluationRunReference, EvaluationRun]:
    training = UnifiedModelTrainingRun(
        references=references,
        plan_fingerprint=_digest("plan"),
        model_configuration_fingerprint=configuration_fingerprint(config.model),
        target_configuration_fingerprint=configuration_fingerprint(config.target),
    )
    target = TargetDatasetReference(
        dataset_id=_digest("targets"),
        dataset_name="market-targets",
        manifest_path="targets/market/manifest.json",
        manifest_sha256=_digest("target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("target-values"),
    )
    inputs = EvaluationInputBundle(
        training_run=training,
        target_reference=target,
        configuration_fingerprint=_digest("evaluation-config"),
    )
    results: list[ModelEvaluationResult] = []
    for source in references:
        metric_name, direction = _metric_definition(source.key.family)
        for partition in PredictionPartition:
            # Validation carries selection evidence.  Test can change arbitrarily
            # without changing the selected parameter set.
            value = (
                0.5
                if partition is PredictionPartition.VALIDATION
                else 1000.0 + test_shift + source.key.fold_id
            )
            key = EvaluationKey(source.key, partition)
            metrics = EvaluationMetricSet(
                key=key,
                metrics={
                    metric_name: MetricValue(
                        metric_name,
                        value,
                        direction,
                        observations=20,
                    )
                },
                rows=20,
                dates=10,
                start_date="2024-01-01",
                end_date="2024-01-15",
                observation_fingerprint=_digest(
                    f"observations-{source.key.name}-{partition.value}-{value}"
                ),
            )
            results.append(
                ModelEvaluationResult(
                    key=key,
                    metrics=metrics,
                    model_reference=source.model_reference,
                    prediction_reference=source.prediction_reference,
                    dataset_reference=source.dataset_reference,
                    target_reference=target,
                )
            )
    run = EvaluationRun(
        inputs=inputs,
        model_results=tuple(results),
        pooled_results=(),
        acceptance=_acceptance(AcceptancePhase.FINAL),
        candidate_acceptance=_acceptance(AcceptancePhase.CANDIDATE),
    )
    artifact = _artifact(
        ArtifactStage.EVALUATION,
        "model_evaluation:run",
        f"evaluation-{run.data_fingerprint}",
    )
    return (
        EvaluationRunReference(
            reference=artifact,
            evaluation_fingerprint=run.data_fingerprint,
            acceptance_status=AcceptanceStatus.PASS,
        ),
        run,
    )


class _EvaluationReader:
    def __init__(self, run: EvaluationRun) -> None:
        self.run = run

    def read(self, reference: EvaluationRunReference) -> object:
        del reference
        return SimpleNamespace(run=self.run)


class _EvidenceReader:
    def __init__(self, values: dict[str, FoldTrainingEvidence]) -> None:
        self.values = values

    def read_training_evidence(
        self,
        reference: ArtifactReference,
    ) -> FoldTrainingEvidence:
        return self.values[reference.artifact_id]


class _SelectionReader:
    def __init__(
        self,
        feature_sets: dict[tuple[str, int], tuple[str, ...]],
        *,
        wrong_task: bool = False,
        dtype_overrides: dict[tuple[str, int], dict[str, str]] | None = None,
    ) -> None:
        self.feature_sets = feature_sets
        self.wrong_task = wrong_task
        self.dtype_overrides = dtype_overrides or {}

    def read(
        self,
        reference: TrainedModelReference,
        target_reference: TargetDatasetReference,
    ) -> SupervisedSelectionSchema:
        key = reference.key
        selected = self.feature_sets[(key.target_name, key.fold_id)]
        fold = WalkForwardFold(
            fold_id=key.fold_id,
            horizon=key.horizon,
            train_dates=pd.date_range("2020-01-01", periods=5),
            validation_dates=pd.date_range("2020-01-10", periods=2),
            test_dates=pd.date_range("2020-01-20", periods=2),
            embargo_sessions=0,
        )
        task = (
            "regression"
            if key.family is ModelFamily.QUANTILE
            else "classification"
            if key.family is ModelFamily.CLASSIFICATION
            else "ranking"
        )
        if self.wrong_task and key.family is ModelFamily.QUANTILE:
            task = "classification"
        source = _artifact(
            ArtifactStage.FEATURES,
            "cross_sectional:market",
            f"features-{key.target_name}-{key.fold_id}",
        )
        candidate = _artifact(
            ArtifactStage.FEATURES,
            f"unsupervised_selection:{key.target_name}-f{key.fold_id}",
            f"candidate-{key.target_name}-{key.fold_id}",
        )
        selection = _artifact(
            ArtifactStage.FEATURES,
            f"supervised_selection:{key.target_name}-h{key.horizon}-f{key.fold_id}",
            f"selection-{key.target_name}-{key.fold_id}",
        )
        return SupervisedSelectionSchema(
            selection_name=f"{key.target_name}-h{key.horizon}-f{key.fold_id}",
            target_name=key.target_name,
            fold=fold,
            prediction_task=task,
            selected_features=selected,
            removed_features=(),
            training_provenance=TrainingProvenance(
                fold_id=f"h{key.horizon}-fold{key.fold_id}",
                partition="train",
                split_strategy="expanding_walk_forward",
                rows=100,
                columns=selected,
                index_start="0",
                index_end="99",
                feature_fingerprint=_digest(
                    f"feature-values-{key.target_name}-{key.fold_id}"
                ),
                target_fingerprint=_digest(
                    f"target-values-{key.target_name}-{key.fold_id}"
                ),
                fitted_at_utc="2024-01-01T00:00:00+00:00",
                metadata={
                    "fold_fingerprint": fold.data_fingerprint,
                    "feature_dtypes": self.dtype_overrides.get(
                        (key.target_name, key.fold_id),
                        {name: "float64" for name in selected},
                    ),
                },
            ),
            source_feature_reference=source,
            candidate_reference=candidate,
            target_reference=target_reference,
            reference=selection,
        )


def _select(
    config: ProductionRefitConfig,
    references: tuple[TrainedModelReference, ...],
    evidence: dict[str, FoldTrainingEvidence],
    *,
    test_shift: float = 0.0,
) -> tuple[object, ...]:
    evaluation_reference, run = _evaluation(
        config,
        references,
        test_shift=test_shift,
    )
    selector = ProductionParameterSelector(
        config,
        evaluation_reader=_EvaluationReader(run),
        evidence_reader=_EvidenceReader(evidence),
    )
    return selector.select_all(evaluation_reference)


def _select_schemas(
    config: ProductionRefitConfig,
    references: tuple[TrainedModelReference, ...],
    feature_sets: dict[tuple[str, int], tuple[str, ...]],
    *,
    wrong_task: bool = False,
    dtype_overrides: dict[tuple[str, int], dict[str, str]] | None = None,
) -> tuple[object, ...]:
    evaluation_reference, run = _evaluation(config, references)
    selector = ProductionFeatureSchemaSelector(
        config,
        evaluation_reader=_EvaluationReader(run),
        selection_reader=_SelectionReader(
            feature_sets,
            wrong_task=wrong_task,
            dtype_overrides=dtype_overrides,
        ),
    )
    return selector.select_all(evaluation_reference)


def _feature_sets(
    config: ProductionRefitConfig,
    fold_zero: tuple[str, ...],
    fold_one: tuple[str, ...],
) -> dict[tuple[str, int], tuple[str, ...]]:
    return {
        (key.target_name, fold_id): fold_zero if fold_id == 0 else fold_one
        for key in config.expected_model_keys()
        for fold_id in range(2)
    }


def test_validation_selection_uses_family_metrics_and_deterministic_ties() -> None:
    config = _config()
    references, evidence = _fold_sources(
        config,
        search=False,
        tie_candidates=True,
    )

    selected = _select(config, references, evidence)

    expected_metrics = {
        ModelFamily.QUANTILE: "effective_mean_pinball_loss",
        ModelFamily.CLASSIFICATION: "calibrated_log_loss",
        ModelFamily.RANKING: "ndcg_at_10",
    }
    assert len(selected) == len(config.expected_model_keys())
    for result in selected:
        assert result.selection_metric == expected_metrics[result.key.family]
        candidates = []
        for depth in (2, 4):
            parameters = _parameters(config, result.key.family)
            parameters["max_depth"] = depth
            parameters.pop("n_estimators")
            parameters.pop("early_stopping_rounds")
            candidates.append((fingerprint(parameters), depth))
        assert result.parameters["max_depth"] == min(candidates)[1]
        assert result.parameters["n_estimators"] == 150
        assert "early_stopping_rounds" not in result.parameters
        assert len(result.data_fingerprint) == 64


def test_inner_search_selection_consolidates_all_fold_trials() -> None:
    config = _config(search=True)
    references, evidence = _fold_sources(config, search=True)

    selected = _select(config, references, evidence)

    by_family = {value.key.family: value for value in selected}
    # Quantile and classifier minimize: aggregate depth-4 score is lower.
    assert by_family[ModelFamily.QUANTILE].parameters["max_depth"] == 4
    assert by_family[ModelFamily.CLASSIFICATION].parameters["max_depth"] == 4
    # Ranking maximizes: aggregate depth-4 score is higher.
    assert by_family[ModelFamily.RANKING].parameters["max_depth"] == 4
    assert by_family[ModelFamily.QUANTILE].selection_metric == (
        "inner_mean_pinball_loss"
    )
    assert by_family[ModelFamily.CLASSIFICATION].selection_metric == (
        "inner_raw_log_loss"
    )
    assert by_family[ModelFamily.RANKING].selection_metric == "inner_ndcg_at_k"


def test_selection_is_fold_order_independent() -> None:
    config = _config(search=True)
    references, evidence = _fold_sources(config, search=True)
    reversed_references, reversed_evidence = _fold_sources(
        config,
        search=True,
        reverse=True,
    )

    normal = _select(config, references, evidence)
    reversed_result = _select(config, reversed_references, reversed_evidence)

    assert normal == reversed_result


def test_locked_test_metrics_are_only_an_eligibility_gate() -> None:
    config = _config()
    references, evidence = _fold_sources(config, search=False)

    first = _select(config, references, evidence, test_shift=0.0)
    second = _select(config, references, evidence, test_shift=-10_000.0)

    assert first == second


def test_selector_rejects_missing_expected_fold() -> None:
    config = _config()
    references, evidence = _fold_sources(config, search=False)
    missing_key = config.expected_model_keys()[0]
    incomplete = tuple(
        value
        for value in references
        if not (
            value.key.family is missing_key.family
            and value.key.target_name == missing_key.target_name
            and value.key.horizon == missing_key.horizon
            and value.key.fold_id == 1
        )
    )

    with pytest.raises(ArtifactContractError, match="completed folds|identical"):
        _select(config, incomplete, evidence)


def test_recency_weighted_median_uses_later_completed_fold() -> None:
    config = _config(
        aggregation="recency_weighted_median",
        decay=2.0,
    )
    references, evidence = _fold_sources(config, search=False)

    selected = _select(config, references, evidence)

    assert all(value.parameters["n_estimators"] == 200 for value in selected)


def test_selector_rejects_non_final_or_failed_eligibility() -> None:
    config = _config()
    references, evidence = _fold_sources(config, search=False)
    evaluation_reference, run = _evaluation(config, references)
    rejected_reference = replace(
        evaluation_reference,
        acceptance_status=AcceptanceStatus.FAIL,
    )
    selector = ProductionParameterSelector(
        config,
        evaluation_reader=_EvaluationReader(run),
        evidence_reader=_EvidenceReader(evidence),
    )

    with pytest.raises(ArtifactContractError, match="final accepted"):
        selector.select_all(rejected_reference)


def test_feature_schema_freezes_stable_fold_frequency_and_rank() -> None:
    config = _config()
    references, _ = _fold_sources(config, search=False)
    feature_sets = _feature_sets(
        config,
        ("Alpha", "Beta", "FoldZeroOnly"),
        ("Beta", "Alpha", "FoldOneOnly"),
    )

    schemas = _select_schemas(config, references, feature_sets)

    assert len(schemas) == len(config.expected_model_keys())
    assert all(value.feature_columns == ("Alpha", "Beta") for value in schemas)
    assert all(value.feature_dtypes == ("float64", "float64") for value in schemas)
    assert all(value.source_fold_ids == (0, 1) for value in schemas)
    assert all(len(value.source_selection_references) == 2 for value in schemas)
    assert all(len(value.data_fingerprint) == 64 for value in schemas)


def test_feature_schema_recency_weighted_rank_prefers_later_fold() -> None:
    config = replace(
        _config(),
        feature_schema=ProductionFeatureSchemaConfig(
            minimum_fold_frequency=1.0,
            minimum_features=1,
            maximum_features=2,
            rank_aggregation="recency_weighted_mean",
            fold_recency_decay=2.0,
        ),
    )
    references, _ = _fold_sources(config, search=False)
    feature_sets = _feature_sets(
        config,
        ("OldLeader", "RecentLeader"),
        ("RecentLeader", "OldLeader"),
    )

    schemas = _select_schemas(config, references, feature_sets)

    assert all(
        value.feature_columns == ("RecentLeader", "OldLeader") for value in schemas
    )


def test_feature_schema_backfills_minimum_then_enforces_maximum() -> None:
    config = replace(
        _config(),
        feature_schema=ProductionFeatureSchemaConfig(
            minimum_fold_frequency=1.0,
            minimum_features=2,
            maximum_features=2,
            rank_aggregation="mean",
        ),
    )
    references, _ = _fold_sources(config, search=False)
    feature_sets = _feature_sets(
        config,
        ("Stable", "BackfillA"),
        ("Stable", "BackfillB"),
    )

    schemas = _select_schemas(config, references, feature_sets)

    assert all(value.feature_columns == ("Stable", "BackfillA") for value in schemas)


def test_feature_schema_selection_is_fold_order_independent() -> None:
    config = _config()
    references, _ = _fold_sources(config, search=False)
    reversed_references, _ = _fold_sources(config, search=False, reverse=True)
    feature_sets = _feature_sets(config, ("A", "B"), ("B", "A"))

    first = _select_schemas(config, references, feature_sets)
    second = _select_schemas(config, reversed_references, feature_sets)

    assert first == second


def test_feature_schema_rejects_family_task_mismatch() -> None:
    config = _config()
    references, _ = _fold_sources(config, search=False)
    feature_sets = _feature_sets(config, ("A", "B"), ("A", "B"))

    with pytest.raises(ArtifactContractError, match="production identity"):
        _select_schemas(config, references, feature_sets, wrong_task=True)


def test_feature_schema_rejects_dtype_drift_across_folds() -> None:
    config = _config()
    references, _ = _fold_sources(config, search=False)
    feature_sets = _feature_sets(config, ("A", "B"), ("A", "B"))
    first_key = config.expected_model_keys()[0]
    overrides = {
        (first_key.target_name, 0): {"A": "float64", "B": "float64"},
        (first_key.target_name, 1): {"A": "float32", "B": "float64"},
    }

    with pytest.raises(ArtifactContractError, match="inconsistent fold dtypes"):
        _select_schemas(
            config,
            references,
            feature_sets,
            dtype_overrides=overrides,
        )
