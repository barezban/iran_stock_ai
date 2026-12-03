"""Integration tests for combined Stage-A/Stage-B forecast evaluation."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import (
    AcceptanceDecision,
    AcceptanceEvaluationResult,
    AcceptancePhase,
    AcceptanceRuleResult,
    AcceptanceStatus,
    BaselineEvaluationResult,
    BaselinePredictionSet,
    BaselineStrategy,
    CombinedForecastEvaluator,
    ComparisonOperator,
    DiagnosticContextFrame,
    EvaluationConfig,
    EvaluationInputBundle,
    EvaluationKey,
    EvaluationMetricSet,
    EvaluationRunReference,
    MetricDirection,
    MetricValue,
    ModelEvaluationCoordinator,
    PredictionLabelAligner,
    PredictionLabelAlignmentResult,
)
from src.models import (
    ModelFamily,
    ModelKey,
    ModelPredictionSet,
    ModelStage,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionPartition,
    expected_prediction_columns,
)
from src.models.quantile import quantile_label
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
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


def _target_reference(schema_version: str = "1") -> TargetDatasetReference:
    marker = "combined-targets" if schema_version == "1" else "combined-targets-v2"
    return TargetDatasetReference(
        dataset_id=_digest(marker),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest(f"{marker}-manifest"),
        schema_version=schema_version,
        data_fingerprint=_digest(f"{marker}-values"),
    )


class _LoadedAlignmentEngine:
    def __init__(
        self,
        values: dict[EvaluationKey, PredictionLabelAlignmentResult],
        *,
        failing_key: EvaluationKey | None = None,
    ) -> None:
        self.values = values
        self.failing_key = failing_key

    def align(self, key, prediction_reference, target_reference):  # type: ignore[no-untyped-def]
        if key == self.failing_key:
            raise RuntimeError("configured alignment failure")
        result = self.values[key]
        assert result.aligned.prediction_reference == prediction_reference
        assert result.aligned.target_reference == target_reference
        return result


def _routes(config: TargetConfig) -> tuple[tuple[ModelFamily, str], ...]:
    columns = TargetNameSchema(config).for_horizon(5)
    return (
        *((ModelFamily.QUANTILE, value) for value in columns.quantile_regression),
        *((ModelFamily.CLASSIFICATION, value) for value in columns.classification),
        (ModelFamily.RANKING, TARGET_RELEVANCE),
    )


def _labels(family: ModelFamily, target: str) -> np.ndarray:
    if family is ModelFamily.CLASSIFICATION:
        return np.array([0, 0, 1, 0, 1, 1], dtype=np.int8)
    if family is ModelFamily.RANKING:
        return np.array([0, 1, 2, 0, 1, 2], dtype=np.int8)
    if target == TARGET_MAX_RETURN:
        return np.array([0.05, 0.10, 0.20, 0.08, 0.15, 0.25])
    if target == TARGET_MAX_DRAWDOWN:
        return np.array([0.03, 0.02, 0.01, 0.04, 0.02, 0.01])
    if target == TARGET_PRE_PEAK_DRAWDOWN:
        return np.array([0.03, 0.02, 0.01, 0.04, 0.02, 0.01])
    if target == TARGET_MAX_ADVERSE_EXCURSION:
        return np.array([0.05, 0.04, 0.03, 0.06, 0.04, 0.03])
    if target == TARGET_TIME_TO_PEAK:
        return np.array([3, 2, 1, 3, 2, 1], dtype=np.int8)
    raise AssertionError(target)


def _prediction_values(key: ModelKey, labels: np.ndarray) -> dict[str, object]:
    if key.family is ModelFamily.QUANTILE:
        if key.target_name == TARGET_TIME_TO_PEAK:
            lower = np.maximum(labels.astype(float) - 1.0, 1.0)
            median = labels.astype(float)
            upper = np.minimum(labels.astype(float) + 1.0, key.horizon)
        else:
            lower = labels.astype(float) - 0.01
            median = labels.astype(float)
            upper = labels.astype(float) + 0.01
        levels = tuple(quantile_label(value) for value in key.quantiles)
        values = (lower, median, upper)
        output: dict[str, object] = {
            f"Raw_{name}": value for name, value in zip(levels, values, strict=True)
        }
        output.update({name: value for name, value in zip(levels, values, strict=True)})
        output["QuantileProjected"] = np.zeros(len(labels), dtype=bool)
        return output
    if key.family is ModelFamily.CLASSIFICATION:
        raw = np.where(labels == 1, 0.70, 0.30)
        calibrated = np.where(labels == 1, 0.85, 0.15)
        return {"RawProbability": raw, "CalibratedProbability": calibrated}
    return {
        "RankingScore": labels.astype(float),
        "Rank": np.tile(np.array([3, 2, 1], dtype=np.int32), 2),
    }


def _model_alignment(
    tmp_path,
    *,
    family: ModelFamily,
    target: str,
    fold_id: int,
    date_offset: int,
    target_reference: TargetDatasetReference,
    target_config: TargetConfig,
) -> tuple[TrainedModelReference, tuple[PredictionLabelAlignmentResult, ...]]:
    stage = ModelStage.STAGE_B if family is ModelFamily.RANKING else ModelStage.STAGE_A
    key = ModelKey(
        stage,
        family,
        target,
        5,
        fold_id,
        quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
    )
    model_reference = _reference(
        ArtifactStage.MODELS,
        f"trained_model:{key.name}",
        f"combined-model-{key.name}",
    )
    prediction_reference = _reference(
        ArtifactStage.PREDICTIONS,
        f"model_predictions:{key.name}",
        f"combined-predictions-{key.name}",
    )
    dataset_reference = _reference(
        ArtifactStage.DATASETS,
        f"model_dataset:{target}:h5:f{fold_id}",
        f"combined-dataset-{key.name}",
    )
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"]) + pd.Timedelta(
        days=date_offset
    )
    symbols = ("AAA", "BBB", "CCC")
    observations = tuple((date, symbol) for date in dates for symbol in symbols)
    labels = _labels(family, target)
    prediction_values = _prediction_values(key, labels)
    rows: list[dict[str, object]] = []
    for partition in PredictionPartition:
        for number, (date, symbol) in enumerate(observations):
            row: dict[str, object] = {
                "Date": date,
                "Symbol": symbol,
                "Horizon": 5,
                "Fold": fold_id,
                "Partition": partition.value,
                "Target": target,
                "ModelFamily": family.value,
            }
            row.update(
                {
                    name: np.asarray(values)[number]
                    for name, values in prediction_values.items()
                }
            )
            rows.append(row)
    prediction_set = ModelPredictionSet(
        key=key,
        values=pd.DataFrame(rows).loc[
            :, (*IDENTITY_COLUMNS, *expected_prediction_columns(key))
        ],
        model_reference=model_reference,
        dataset_reference=dataset_reference,
        dataset_fingerprint=_digest(f"combined-dataset-values-{key.name}"),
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
                (
                    TARGET_RELEVANCE_GRADE if family is ModelFamily.RANKING else target
                ): labels[number],
            }
            for number, (date, symbol) in enumerate(observations)
        ]
    )
    label_column = TARGET_RELEVANCE_GRADE if family is ModelFamily.RANKING else target
    if family in (ModelFamily.CLASSIFICATION, ModelFamily.RANKING):
        targets[label_column] = targets[label_column].astype("int8")
    else:
        targets[label_column] = targets[label_column].astype("float32")
    aligner = PredictionLabelAligner(Paths(project_root=tmp_path))
    alignments = tuple(
        PredictionLabelAlignmentResult(
            aligner.align_loaded(
                EvaluationKey(key, partition),
                prediction_set,
                targets,
                prediction_reference=prediction_reference,
                target_reference=target_reference,
                target_config=target_config,
            )
        )
        for partition in PredictionPartition
    )
    source = TrainedModelReference(
        key=key,
        model_reference=model_reference,
        prediction_reference=prediction_reference,
        dataset_reference=dataset_reference,
        report_fingerprint=_digest(f"combined-report-{key.name}"),
        estimator_parameters_fingerprint=_digest(f"combined-params-{key.name}"),
    )
    return source, alignments


def _inputs_and_alignments(
    tmp_path,
    config: EvaluationConfig,
    *,
    folds: tuple[int, ...] = (0,),
    omit_route: tuple[ModelFamily, str] | None = None,
    target_config: TargetConfig | None = None,
) -> tuple[
    EvaluationInputBundle,
    dict[EvaluationKey, PredictionLabelAlignmentResult],
]:
    target_config = target_config or TargetConfig(horizons=(5,))
    target_reference = _target_reference(target_config.schema_version)
    sources: list[TrainedModelReference] = []
    alignments: dict[EvaluationKey, PredictionLabelAlignmentResult] = {}
    for fold_id in folds:
        for family, target in _routes(target_config):
            if (family, target) == omit_route:
                continue
            source, values = _model_alignment(
                tmp_path,
                family=family,
                target=target,
                fold_id=fold_id,
                date_offset=fold_id * 10,
                target_reference=target_reference,
                target_config=target_config,
            )
            sources.append(source)
            alignments.update({value.aligned.key: value for value in values})
    training_run = UnifiedModelTrainingRun(
        references=tuple(sources),
        plan_fingerprint=_digest("combined-plan"),
        model_configuration_fingerprint=_digest("combined-model-config"),
        target_configuration_fingerprint=configuration_fingerprint(target_config),
    )
    inputs = EvaluationInputBundle(
        training_run=training_run,
        target_reference=target_reference,
        configuration_fingerprint=configuration_fingerprint(config),
    )
    return inputs, alignments


def test_combined_evaluator_dispatches_all_models_and_builds_pooled_oof(
    tmp_path,
) -> None:
    config = EvaluationConfig()
    inputs, alignments = _inputs_and_alignments(tmp_path, config, folds=(0, 1))
    evaluator = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )

    result = evaluator.evaluate(inputs)

    assert len(result.model_results) == 24
    assert len(result.pooled_results) == 12
    assert not result.failures
    assert len(result.metrics_by_key) == 24
    assert len(result.pooled_metrics_by_key) == 12
    assert {value.key.model_key.family for value in result.model_results} == set(
        ModelFamily
    )
    assert all(value.key.fold_ids == (0, 1) for value in result.pooled_results)
    assert len(result.data_fingerprint) == 64


def test_schema_v2_evaluates_four_quantile_routes_independently(tmp_path) -> None:
    config = EvaluationConfig()
    target_config = TargetConfig(horizons=(5,), schema_version="2")
    inputs, alignments = _inputs_and_alignments(
        tmp_path,
        config,
        folds=(0, 1),
        target_config=target_config,
    )
    evaluator = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )

    result = evaluator.evaluate(inputs)

    assert len(result.model_results) == 28
    assert len(result.pooled_results) == 14
    quantile_targets = {
        value.key.model_key.target_name
        for value in result.model_results
        if value.key.model_key.family is ModelFamily.QUANTILE
    }
    assert quantile_targets == set(
        TargetNameSchema(target_config).for_horizon(5).quantile_regression
    )
    assert {
        TARGET_PRE_PEAK_DRAWDOWN,
        TARGET_MAX_ADVERSE_EXCURSION,
    }.issubset(quantile_targets)


def test_combined_evaluator_rejects_incomplete_stage_coverage(tmp_path) -> None:
    config = EvaluationConfig()
    target_config = TargetConfig(horizons=(5,))
    omitted = (ModelFamily.CLASSIFICATION, _routes(target_config)[3][1])
    inputs, alignments = _inputs_and_alignments(
        tmp_path,
        config,
        omit_route=omitted,
    )
    evaluator = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )

    with pytest.raises(
        ArtifactContractError,
        match="requires complete target-schema coverage",
    ):
        evaluator.evaluate(inputs)


def test_schema_v2_rejects_missing_maximum_adverse_excursion_route(tmp_path) -> None:
    config = EvaluationConfig()
    target_config = TargetConfig(horizons=(5,), schema_version="2")
    inputs, alignments = _inputs_and_alignments(
        tmp_path,
        config,
        omit_route=(ModelFamily.QUANTILE, TARGET_MAX_ADVERSE_EXCURSION),
        target_config=target_config,
    )
    evaluator = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )

    with pytest.raises(ArtifactContractError) as captured:
        evaluator.evaluate(inputs)

    assert "complete target-schema coverage" in str(captured.value)
    assert TARGET_MAX_ADVERSE_EXCURSION in str(captured.value)


def test_combined_evaluator_collects_fold_failure_with_complete_audit(
    tmp_path,
) -> None:
    config = EvaluationConfig(error_policy="collect")
    inputs, alignments = _inputs_and_alignments(tmp_path, config)
    failing_key = next(iter(alignments))
    evaluator = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments, failing_key=failing_key),
    )

    result = evaluator.evaluate(inputs)

    assert len(result.failures) == 1
    assert result.failures[0].key == failing_key
    assert result.failures[0].error_type == "RuntimeError"
    assert len(result.model_results) == 11
    assert len(result.pooled_results) == 11


def test_combined_evaluator_rejects_configuration_fingerprint_drift(
    tmp_path,
) -> None:
    config = EvaluationConfig()
    inputs, alignments = _inputs_and_alignments(tmp_path, config)
    evaluator = CombinedForecastEvaluator(
        EvaluationConfig(minimum_rows=2),
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )

    with pytest.raises(ArtifactContractError, match="configuration differs"):
        evaluator.evaluate(inputs)


class _CoordinatorBaselineEvaluator:
    def evaluate(self, observations, dataset_reference):  # type: ignore[no-untyped-def]
        key = observations.key
        values = observations.values.loc[
            :, (*IDENTITY_COLUMNS, *observations.prediction_columns)
        ].copy(deep=True)
        if key.model_key.family is ModelFamily.CLASSIFICATION:
            values["CalibratedProbability"] = values["RawProbability"].to_numpy()
        strategy = {
            ModelFamily.QUANTILE: BaselineStrategy.EMPIRICAL_QUANTILES,
            ModelFamily.CLASSIFICATION: BaselineStrategy.CLASS_PREVALENCE,
            ModelFamily.RANKING: BaselineStrategy.SYMBOL_MEAN_RELEVANCE,
        }[key.model_key.family]
        predictions = BaselinePredictionSet(
            key=key,
            strategy=strategy,
            values=values,
            dataset_reference=dataset_reference,
            dataset_fingerprint=_digest(f"coordinator-dataset-{key.name}"),
            training_cutoff=observations.values["Date"].min() - pd.Timedelta(days=5),
            training_rows=100,
            training_fingerprint=_digest(f"coordinator-training-{key.name}"),
            source_observation_fingerprint=observations.data_fingerprint,
            target_reference=observations.target_reference,
        )
        metric = MetricValue(
            "baseline_probe",
            1.0,
            MetricDirection.DIAGNOSTIC,
            observations=len(values),
        )
        metrics = EvaluationMetricSet(
            key=key,
            metrics={metric.name: metric},
            rows=len(values),
            dates=int(values["Date"].nunique()),
            start_date=values["Date"].min(),
            end_date=values["Date"].max(),
            observation_fingerprint=predictions.data_fingerprint,
        )
        return BaselineEvaluationResult(predictions, metrics)


class _DuplicateCoordinatorBaselineEvaluator:
    def __init__(self) -> None:
        self.delegate = _CoordinatorBaselineEvaluator()
        self.first: BaselineEvaluationResult | None = None

    def evaluate(self, observations, dataset_reference):  # type: ignore[no-untyped-def]
        value = self.delegate.evaluate(observations, dataset_reference)
        if self.first is None:
            self.first = value
        return self.first


class _CoordinatorContextLoader:
    def __init__(self, context: DiagnosticContextFrame) -> None:
        self.context = context

    def load(self, reference, *, regime_column, sector_column=None):  # type: ignore[no-untyped-def]
        assert reference == self.context.source_reference
        assert regime_column == self.context.regime_column
        assert sector_column == self.context.sector_column
        return self.context


class _CoordinatorAcceptanceEvaluator:
    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config
        self.metric_count = 0

    @staticmethod
    def _decision(phase: AcceptancePhase, name: str) -> AcceptanceDecision:
        return AcceptanceDecision(
            phase,
            (
                AcceptanceRuleResult(
                    rule_name=name,
                    metric_name="coverage",
                    status=AcceptanceStatus.PASS,
                    operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                    observed=1.0,
                    threshold=1.0,
                    message="Synthetic coordinator acceptance gate.",
                ),
            ),
        )

    def evaluate(self, metrics, baselines=()):  # type: ignore[no-untyped-def]
        metrics = tuple(metrics)
        baselines = tuple(baselines)
        self.metric_count = len(metrics)
        return AcceptanceEvaluationResult(
            candidate=self._decision(AcceptancePhase.CANDIDATE, "candidate_gate"),
            final=self._decision(AcceptancePhase.FINAL, "final_gate"),
            metric_fingerprints=tuple(value.data_fingerprint for value in metrics),
            baseline_fingerprints=tuple(value.data_fingerprint for value in baselines),
            configuration_fingerprint=configuration_fingerprint(self.config.acceptance),
        )


class _CoordinatorArtifactWriter:
    def __init__(self) -> None:
        self.run = None

    def write(self, run, *, code_version):  # type: ignore[no-untyped-def]
        self.run = run
        artifact = _reference(
            ArtifactStage.EVALUATION,
            "model_evaluation:run",
            f"coordinator-evaluation-{run.data_fingerprint}-{code_version}",
        )
        return SimpleNamespace(
            reference=EvaluationRunReference(
                artifact,
                run.data_fingerprint,
                run.acceptance.status,
            )
        )


class _NeverCombinedEvaluator:
    def evaluate_context(self, inputs):  # type: ignore[no-untyped-def]
        raise AssertionError("Combined evaluation must not start for invalid inputs.")


def test_model_evaluation_coordinator_executes_and_releases_complete_run(
    tmp_path,
) -> None:
    config = EvaluationConfig()
    inputs, alignments = _inputs_and_alignments(tmp_path, config)
    combined = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )
    identities = pd.concat(
        [
            value.aligned.values.loc[:, ["Date", "Symbol"]]
            for value in alignments.values()
        ],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)
    identities = identities.sort_values(
        ["Date", "Symbol"], kind="stable", ignore_index=True
    )
    identities["MarketRegime"] = np.where(
        identities["Date"].rank(method="dense").astype(int).mod(2).eq(0),
        "bull",
        "bear",
    )
    identities["Sector"] = identities["Symbol"].map(
        {"AAA": "metal", "BBB": "bank", "CCC": "chemical"}
    )
    context_reference = _reference(
        ArtifactStage.FEATURES,
        "cross_sectional_features:market",
        "coordinator-diagnostic-context",
    )
    diagnostic_context = DiagnosticContextFrame(
        identities,
        "MarketRegime",
        context_reference,
        "Sector",
    )
    acceptance = _CoordinatorAcceptanceEvaluator(config)
    writer = _CoordinatorArtifactWriter()
    coordinator = ModelEvaluationCoordinator(
        config,
        Paths(project_root=tmp_path),
        combined_evaluator=combined,
        baseline_evaluator=_CoordinatorBaselineEvaluator(),
        context_loader=_CoordinatorContextLoader(diagnostic_context),
        acceptance_evaluator=acceptance,
        artifact_writer=writer,
    )

    reference = coordinator.run(
        inputs,
        diagnostic_context_reference=context_reference,
        code_version="test-v1",
    )

    assert writer.run is not None
    assert reference.evaluation_fingerprint == writer.run.data_fingerprint
    assert reference.acceptance_status is AcceptanceStatus.PASS
    assert writer.run.context_reference == context_reference
    assert len(writer.run.baseline_fingerprints) == 12
    assert len(writer.run.diagnostic_fingerprints) == 24
    assert len(writer.run.top_k_fingerprints) == 4
    assert writer.run.acceptance_evidence_fingerprint is not None
    assert acceptance.metric_count == 24
    assert coordinator.last_summary is not None
    assert coordinator.last_summary.baseline_count == 12
    ranking_metrics = next(
        value.metrics
        for value in writer.run.model_results
        if value.key.model_key.family is ModelFamily.RANKING
    )
    assert any(name.startswith("signal__top_3_") for name in ranking_metrics.metrics)
    assert any(
        name.startswith("diagnostic__regime__worst__")
        for name in ranking_metrics.metrics
    )


def test_combined_evaluator_rejects_target_configuration_lineage_drift(
    tmp_path,
) -> None:
    config = EvaluationConfig()
    inputs, alignments = _inputs_and_alignments(tmp_path, config)
    drifted = replace(
        inputs,
        training_run=replace(
            inputs.training_run,
            target_configuration_fingerprint=_digest("wrong-target-configuration"),
        ),
    )
    evaluator = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )

    with pytest.raises(ArtifactContractError, match="differs from training lineage"):
        evaluator.evaluate(drifted)


def test_coordinator_rejects_duplicate_baseline_coverage(tmp_path) -> None:
    config = EvaluationConfig()
    inputs, alignments = _inputs_and_alignments(tmp_path, config)
    combined = CombinedForecastEvaluator(
        config,
        Paths(project_root=tmp_path),
        aligner=_LoadedAlignmentEngine(alignments),
    )
    context = combined.evaluate_context(inputs)
    coordinator = ModelEvaluationCoordinator(
        config,
        Paths(project_root=tmp_path),
        combined_evaluator=combined,
        baseline_evaluator=_DuplicateCoordinatorBaselineEvaluator(),
    )

    with pytest.raises(ArtifactContractError, match="exactly once"):
        coordinator._evaluate_baselines(context)


def test_model_evaluation_coordinator_fails_before_work_on_invalid_inputs(
    tmp_path,
) -> None:
    config = EvaluationConfig()
    inputs, _ = _inputs_and_alignments(tmp_path, config)
    context_reference = _reference(
        ArtifactStage.FEATURES,
        "cross_sectional_features:market",
        "coordinator-context-validation",
    )
    drifted = ModelEvaluationCoordinator(
        EvaluationConfig(minimum_rows=2),
        Paths(project_root=tmp_path),
        combined_evaluator=_NeverCombinedEvaluator(),
    )

    with pytest.raises(ArtifactContractError, match="configuration differs"):
        drifted.run(
            inputs,
            diagnostic_context_reference=context_reference,
            code_version="test-v1",
        )

    coordinator = ModelEvaluationCoordinator(
        config,
        Paths(project_root=tmp_path),
        combined_evaluator=_NeverCombinedEvaluator(),
    )
    with pytest.raises(ArtifactContractError, match="feature artifact"):
        coordinator.run(
            inputs,
            diagnostic_context_reference=_reference(
                ArtifactStage.MODELS,
                "trained_model:wrong-context",
                "wrong-coordinator-context",
            ),
            code_version="test-v1",
        )
