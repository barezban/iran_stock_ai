"""Focused tests for atomic, lineage-complete evaluation persistence."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from config.constants import TARGET_MAX_RETURN
from config.paths import Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.exceptions import ArtifactContractError
from src.evaluation import (
    AcceptanceDecision,
    AcceptancePhase,
    AcceptanceRuleResult,
    AcceptanceStatus,
    ComparisonOperator,
    EvaluationArtifactReader,
    EvaluationArtifactWriter,
    EvaluationFailure,
    EvaluationInputBundle,
    EvaluationKey,
    EvaluationMetricSet,
    EvaluationRun,
    MetricDirection,
    MetricValue,
    ModelEvaluationResult,
    PooledEvaluationKey,
    PooledEvaluationResult,
)
from src.models import (
    ModelArtifactWriter,
    ModelFamily,
    ModelKey,
    ModelStage,
    PredictionArtifactWriter,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.models.predictions import PredictionPartition
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetManifest,
    TargetDatasetReference,
    TargetNameSchema,
    TargetPartitionManifest,
)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _publish_core_artifact(
    paths: Paths,
    root: Path,
    *,
    stage: ArtifactStage,
    name: str,
    marker: str,
    source_artifacts: tuple[ArtifactReference, ...] = (),
    attributes: dict[str, object] | None = None,
) -> ArtifactReference:
    temporary = root / f"temporary-{marker}"
    temporary.mkdir(parents=True, exist_ok=True)
    payload = temporary / "payload.bin"
    payload.write_bytes(marker.encode("utf-8"))
    partition = ArtifactPartition(
        relative_path=payload.name,
        sha256=sha256_file(payload),
        size_bytes=payload.stat().st_size,
        rows=0,
        partition_values={},
    )
    manifest = ArtifactManifest.create(
        stage=stage,
        name=name,
        schema_version="1",
        storage_format="test",
        format_version="1",
        producer="evaluation-persistence-test",
        configuration_fingerprint=_digest("source-config"),
        data_fingerprint=_digest(f"source-data-{marker}"),
        code_version="test-v1",
        source_artifacts=source_artifacts,
        partitions=(partition,),
        rows=0,
        attributes=attributes or {},
    )
    generation = root / manifest.artifact_id
    temporary.rename(generation)
    manifest_path = generation / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest.reference(
        manifest_path=manifest_path.relative_to(Path(paths.data_dir)).as_posix(),
        manifest_sha256=sha256_file(manifest_path),
    )


def _publish_target(paths: Paths) -> TargetDatasetReference:
    dataset_id = _digest("evaluation-target-dataset")
    dataset_name = "market_targets"
    root = Path(paths.target_data_dir) / dataset_name / dataset_id
    root.mkdir(parents=True, exist_ok=True)
    payload = root / "targets.bin"
    payload.write_bytes(b"targets")
    data_fingerprint = _digest("evaluation-target-values")
    target_config = TargetConfig(horizons=(5,))
    target_schema = TargetNameSchema(target_config)
    manifest = TargetDatasetManifest(
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        format_version="1",
        schema_version="1",
        created_at_utc="2024-01-01T00:00:00+00:00",
        source_fingerprint=_digest("processed-sources"),
        source_artifacts=(),
        data_fingerprint=data_fingerprint,
        target_config=asdict(target_config),
        partition_by=("Horizon",),
        available_only=False,
        columns=(*target_schema.dataset_columns, TARGET_RELEVANCE_GRADE),
        rows=2,
        symbols=("AAA", "BBB"),
        horizons=(5,),
        start_date="2024-01-02",
        end_date="2024-01-02",
        partitions=(
            TargetPartitionManifest(
                relative_path=payload.name,
                partition_values={"Horizon": 5},
                rows=2,
                symbols=2,
                sha256=sha256_file(payload),
            ),
        ),
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return TargetDatasetReference(
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        manifest_path=manifest_path.relative_to(Path(paths.data_dir)).as_posix(),
        manifest_sha256=sha256_file(manifest_path),
        schema_version="1",
        data_fingerprint=data_fingerprint,
    )


def _key() -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        0,
        quantiles=(0.1, 0.5, 0.9),
    )


def _source_lineage(
    paths: Paths,
    *,
    disconnected_prediction: bool = False,
) -> TrainedModelReference:
    key = _key()
    selection = ArtifactReference(
        artifact_id=_digest("selection"),
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:evaluation-test",
        manifest_path="features/selection/manifest.json",
        manifest_sha256=_digest("selection-manifest"),
        schema_version="1",
    )
    dataset = _publish_core_artifact(
        paths,
        Path(paths.dataset_data_dir)
        / "model_specific"
        / f"target={key.target_name}"
        / f"horizon={key.horizon}"
        / f"fold={key.fold_id}",
        stage=ArtifactStage.DATASETS,
        name=f"model_dataset:{key.target_name}:h{key.horizon}:f{key.fold_id}",
        marker="dataset",
        source_artifacts=(selection,),
        attributes={
            "artifact_kind": "target_fold_model_dataset",
            "target_name": key.target_name,
            "horizon": key.horizon,
            "fold_id": key.fold_id,
        },
    )
    model = _publish_core_artifact(
        paths,
        ModelArtifactWriter(paths).key_root(key),
        stage=ArtifactStage.MODELS,
        name=f"trained_model:{key.name}",
        marker="model",
        source_artifacts=(dataset, selection),
        attributes={
            "artifact_kind": "trained_model",
            "model_key_fingerprint": key.data_fingerprint,
            "dataset_artifact_id": dataset.artifact_id,
            "target_name": key.target_name,
            "horizon": key.horizon,
            "fold_id": key.fold_id,
        },
    )
    prediction_sources = (
        (dataset, model) if disconnected_prediction else (model, dataset)
    )
    prediction = _publish_core_artifact(
        paths,
        PredictionArtifactWriter(paths).key_root(key),
        stage=ArtifactStage.PREDICTIONS,
        name=f"model_predictions:{key.name}",
        marker="prediction",
        source_artifacts=prediction_sources,
        attributes={
            "artifact_kind": "model_predictions",
            "model_key_fingerprint": key.data_fingerprint,
            "dataset_artifact_id": dataset.artifact_id,
            "target_name": key.target_name,
            "horizon": key.horizon,
            "fold_id": key.fold_id,
        },
    )
    return TrainedModelReference(
        key=key,
        model_reference=model,
        prediction_reference=prediction,
        dataset_reference=dataset,
        report_fingerprint=_digest("training-report"),
        estimator_parameters_fingerprint=_digest("estimator-parameters"),
        training_evidence_fingerprint=_digest("training-evidence"),
    )


def _acceptance() -> AcceptanceDecision:
    return AcceptanceDecision(
        AcceptancePhase.FINAL,
        (
            AcceptanceRuleResult(
                rule_name="final_pinball",
                metric_name="effective_mean_pinball_loss",
                status=AcceptanceStatus.PASS,
                operator=ComparisonOperator.LESS_THAN_OR_EQUAL,
                observed=0.10,
                threshold=0.15,
                message="Final locked-test pinball gate.",
            ),
        ),
    )


def _candidate_acceptance() -> AcceptanceDecision:
    return AcceptanceDecision(
        AcceptancePhase.CANDIDATE,
        (
            AcceptanceRuleResult(
                rule_name="candidate_pinball",
                metric_name="effective_mean_pinball_loss",
                status=AcceptanceStatus.PASS,
                operator=ComparisonOperator.LESS_THAN_OR_EQUAL,
                observed=0.12,
                threshold=0.15,
                message="Validation candidate pinball gate.",
            ),
        ),
    )


def _run(
    paths: Paths,
    *,
    disconnected_prediction: bool = False,
    include_pooled: bool = False,
) -> EvaluationRun:
    source = _source_lineage(
        paths,
        disconnected_prediction=disconnected_prediction,
    )
    training = UnifiedModelTrainingRun(
        references=(source,),
        plan_fingerprint=_digest("training-plan"),
        model_configuration_fingerprint=_digest("model-config"),
        target_configuration_fingerprint=_digest("target-config"),
    )
    target = _publish_target(paths)
    inputs = EvaluationInputBundle(
        training_run=training,
        target_reference=target,
        configuration_fingerprint=_digest("evaluation-config"),
    )
    results = []
    for partition, value in (
        (PredictionPartition.VALIDATION, 0.12),
        (PredictionPartition.TEST, 0.10),
    ):
        key = EvaluationKey(source.key, partition)
        metrics = EvaluationMetricSet(
            key=key,
            metrics={
                "effective_mean_pinball_loss": MetricValue(
                    "effective_mean_pinball_loss",
                    value,
                    MetricDirection.MINIMIZE,
                    observations=20,
                )
            },
            rows=20,
            dates=10,
            start_date="2024-01-02",
            end_date="2024-01-15",
            observation_fingerprint=_digest(f"observations-{partition.value}"),
        )
        results.append(
            ModelEvaluationResult(
                key,
                metrics,
                source.model_reference,
                source.prediction_reference,
                source.dataset_reference,
                target,
            )
        )
    pooled = ()
    if include_pooled:
        pooled_key = PooledEvaluationKey(
            ModelFamily.QUANTILE,
            TARGET_MAX_RETURN,
            5,
            PredictionPartition.TEST,
            (0,),
            quantiles=(0.1, 0.5, 0.9),
        )
        pooled_metrics = EvaluationMetricSet(
            key=pooled_key,
            metrics={
                "effective_mean_pinball_loss": MetricValue(
                    "effective_mean_pinball_loss",
                    0.10,
                    MetricDirection.MINIMIZE,
                    observations=20,
                )
            },
            rows=20,
            dates=10,
            start_date="2024-01-02",
            end_date="2024-01-15",
            observation_fingerprint=_digest("pooled-observations"),
        )
        pooled = (
            PooledEvaluationResult(
                pooled_key,
                pooled_metrics,
                tuple(
                    value
                    for value in results
                    if value.key.partition is PredictionPartition.TEST
                ),
            ),
        )
    return EvaluationRun(
        inputs,
        tuple(results),
        pooled,
        _acceptance(),
        candidate_acceptance=_candidate_acceptance(),
    )


def test_evaluation_artifact_round_trip_reuse_and_latest(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    run = _run(paths, include_pooled=True)
    writer = EvaluationArtifactWriter(paths)

    first = writer.write(run, code_version="test-v1")
    second = writer.write(run, code_version="test-v1")
    latest = EvaluationArtifactReader(paths).latest()
    loaded = EvaluationArtifactReader(paths).read(latest)

    assert not first.reused
    assert second.reused
    assert first.reference == second.reference == latest
    assert loaded.run == run
    assert loaded.run.data_fingerprint == run.data_fingerprint
    assert loaded.run.candidate_acceptance == _candidate_acceptance()
    assert loaded.manifest.source_artifacts == tuple(
        sorted(
            (
                run.inputs.trained_references[0].dataset_reference,
                run.inputs.trained_references[0].model_reference,
                run.inputs.trained_references[0].prediction_reference,
            ),
            key=lambda value: (value.stage.value, value.name, value.artifact_id),
        )
    )
    assert {value.relative_path for value in loaded.manifest.partitions} == {
        "run.json",
        "fold_metrics.json",
        "pooled_metrics.json",
        "acceptance.json",
    }
    assert loaded.manifest.attributes["fold_observation_rows"] == 40
    assert loaded.manifest.attributes["fold_observation_dates"] == 20
    assert loaded.manifest.attributes["pooled_observation_rows"] == 20
    assert loaded.manifest.attributes["pooled_observation_dates"] == 10
    assert not tuple(writer.root.glob(".tmp-*"))


def test_reader_rejects_payload_corruption(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    result = EvaluationArtifactWriter(paths).write(_run(paths), code_version="test-v1")
    (result.artifact_dir / "fold_metrics.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ArtifactContractError, match="size mismatch|checksum"):
        EvaluationArtifactReader(paths).read(result.reference)


def test_writer_rejects_disconnected_prediction_lineage(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    run = _run(paths, disconnected_prediction=True)

    with pytest.raises(ArtifactContractError, match="lineage"):
        EvaluationArtifactWriter(paths).write(run, code_version="test-v1")


def test_failed_publication_removes_temporary_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = Paths(project_root=tmp_path)
    run = _run(paths)
    writer = EvaluationArtifactWriter(paths)

    def fail_payload(*args: object, **kwargs: object) -> ArtifactPartition:
        raise OSError("simulated write failure")

    monkeypatch.setattr(writer, "_write_payload", fail_payload)
    with pytest.raises(OSError, match="simulated"):
        writer.write(run, code_version="test-v1")

    assert not tuple(writer.root.glob(".tmp-*"))
    assert not (writer.root / "LATEST.json").exists()


def test_reader_rejects_wrong_reference_type(tmp_path: Path) -> None:
    reader = EvaluationArtifactReader(Paths(project_root=tmp_path))

    with pytest.raises(TypeError, match="EvaluationRunReference"):
        reader.read(object())  # type: ignore[arg-type]


def test_collect_policy_failure_round_trip_is_lossless(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    complete = _run(paths)
    validation = next(
        value
        for value in complete.model_results
        if value.key.partition is PredictionPartition.VALIDATION
    )
    test_key = EvaluationKey(_key(), PredictionPartition.TEST)
    acceptance = AcceptanceDecision(
        AcceptancePhase.CANDIDATE,
        (
            AcceptanceRuleResult(
                rule_name="candidate_coverage",
                metric_name="coverage",
                status=AcceptanceStatus.INCONCLUSIVE,
                operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                observed=None,
                threshold=None,
                message="Test prediction artifact was unavailable.",
            ),
        ),
    )
    run = EvaluationRun(
        inputs=complete.inputs,
        model_results=(validation,),
        pooled_results=(),
        acceptance=acceptance,
        failures=(
            EvaluationFailure(
                test_key,
                "PredictionReadError",
                "Could not read test predictions.",
            ),
        ),
    )

    result = EvaluationArtifactWriter(paths).write(run, code_version="test-v1")
    loaded = EvaluationArtifactReader(paths).read(result.reference)

    assert loaded.run == run
    assert loaded.run.acceptance.status is AcceptanceStatus.INCONCLUSIVE
    assert loaded.manifest.attributes["failure_count"] == 1
