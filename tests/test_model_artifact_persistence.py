"""Focused tests for content-addressed trained-model persistence."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from config.constants import TARGET_MAX_RETURN
from config.paths import Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.models import (
    MODEL_NATIVE_PAYLOAD,
    MODEL_TRAINING_EVIDENCE_PAYLOAD,
    HyperparameterTrial,
    ModelArtifactAttachment,
    ModelArtifactReader,
    ModelArtifactWriter,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingSpec,
    ParameterSelectionSource,
    SearchDirection,
    TemporalSearchResult,
    XGBoostEstimatorAdapter,
)
from src.validation import InnerTemporalFold, InnerTemporalPlan


class _BinaryAdapter(XGBoostEstimatorAdapter):
    @classmethod
    def estimator_class(cls) -> type[xgb.XGBModel]:
        return xgb.XGBClassifier


class _OtherBinaryAdapter(_BinaryAdapter):
    pass


def _key(*, horizon: int = 5) -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.CLASSIFICATION,
        TARGET_MAX_RETURN,
        horizon,
        0,
    )


def _parameters() -> dict[str, object]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "n_estimators": 12,
        "learning_rate": 0.1,
        "max_depth": 2,
        "random_state": 19,
        "n_jobs": 1,
        "tree_method": "hist",
        "device": "cpu",
        "verbosity": 0,
    }


def _data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(29)
    first = rng.normal(size=64)
    second = rng.normal(size=64)
    X = pd.DataFrame({"FeatureA": first, "FeatureB": second})
    y = pd.Series(
        (first + 0.25 * second > 0.0).astype("int8"),
        name=TARGET_MAX_RETURN,
    )
    return X, y


def _publish_manifest(
    paths: Paths,
    *,
    relative_dir: str,
    stage: ArtifactStage,
    name: str,
    data_fingerprint: str,
    source_artifacts: tuple[ArtifactReference, ...] = (),
    attributes: dict[str, object],
) -> ArtifactReference:
    root = Path(paths.data_dir) / relative_dir
    root.mkdir(parents=True, exist_ok=True)
    payload = root / "payload.bin"
    payload.write_bytes(name.encode("utf-8"))
    partition = ArtifactPartition(
        payload.name,
        sha256_file(payload),
        payload.stat().st_size,
        0,
        {},
    )
    manifest = ArtifactManifest.create(
        stage=stage,
        name=name,
        schema_version="1",
        storage_format="test",
        format_version="1",
        producer="test",
        configuration_fingerprint="a" * 64,
        data_fingerprint=data_fingerprint,
        code_version="test-v1",
        source_artifacts=source_artifacts,
        partitions=(partition,),
        rows=0,
        attributes=attributes,
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest.reference(
        manifest_path=manifest_path.relative_to(Path(paths.data_dir)).as_posix(),
        manifest_sha256=sha256_file(manifest_path),
    )


def _spec(paths: Paths, key: ModelKey | None = None) -> ModelTrainingSpec:
    model_key = key or _key()
    selection = _publish_manifest(
        paths,
        relative_dir="features/test-selection",
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:test-selection",
        data_fingerprint="2" * 64,
        attributes={
            "artifact_kind": "supervised_feature_selection",
            "target_name": model_key.target_name,
            "horizon": model_key.horizon,
            "fold_id": model_key.fold_id,
        },
    )
    dataset_fingerprint = "3" * 64
    dataset = _publish_manifest(
        paths,
        relative_dir="datasets/test-model-dataset",
        stage=ArtifactStage.DATASETS,
        name=(
            f"model_dataset:{model_key.target_name}:"
            f"h{model_key.horizon}:f{model_key.fold_id}"
        ),
        data_fingerprint=dataset_fingerprint,
        source_artifacts=(selection,),
        attributes={
            "artifact_kind": "target_fold_model_dataset",
            "target_name": model_key.target_name,
            "model_target_name": model_key.target_name,
            "horizon": model_key.horizon,
            "fold_id": model_key.fold_id,
            "selection_artifact_id": selection.artifact_id,
            "feature_columns_json": json.dumps(("FeatureA", "FeatureB")),
        },
    )
    return ModelTrainingSpec(
        key=model_key,
        dataset_reference=dataset,
        selection_reference=selection,
        dataset_fingerprint=dataset_fingerprint,
        configuration_fingerprint="4" * 64,
        feature_columns=("FeatureA", "FeatureB"),
        model_target_name=model_key.target_name,
        training_cutoff="2025-01-01",
    )


def _fitted(key: ModelKey | None = None) -> tuple[_BinaryAdapter, pd.DataFrame]:
    X, y = _data()
    return _BinaryAdapter(key or _key(), _parameters()).fit(X, y), X


def test_model_artifact_round_trip_preserves_identity_lineage_and_predictions(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, X = _fitted()
    expected = adapter.predict(X)
    attachment = ModelArtifactAttachment(
        "isotonic-calibrator.joblib",
        b"opaque-calibrator-payload",
        "application/x-joblib",
    )

    result = ModelArtifactWriter(paths).write(
        adapter,
        specification,
        code_version="test-v1",
        attachments=(attachment,),
    )
    bundle = ModelArtifactReader(paths).read(result.reference, _BinaryAdapter)

    assert not result.reused
    assert result.reference.stage is ArtifactStage.MODELS
    assert result.manifest.source_artifacts == (
        specification.dataset_reference,
        specification.selection_reference,
    )
    assert result.manifest.attributes["training_spec_fingerprint"] == (
        specification.data_fingerprint
    )
    assert result.manifest.attributes["selection_artifact_id"] == (
        specification.selection_reference.artifact_id
    )
    assert (result.artifact_dir / MODEL_NATIVE_PAYLOAD).is_file()
    assert (result.artifact_dir / MODEL_TRAINING_EVIDENCE_PAYLOAD).is_file()
    assert bundle.adapter.model_key == specification.key
    assert bundle.adapter.feature_columns == specification.feature_columns
    assert bundle.attachments[attachment.name] == attachment.payload
    assert bundle.attachment_media_types[attachment.name] == attachment.media_type
    assert bundle.training_evidence == result.training_evidence
    assert bundle.training_evidence.selection_source is (
        ParameterSelectionSource.FAMILY_DEFAULTS
    )
    assert dict(bundle.training_evidence.selected_parameters) == dict(
        adapter.parameters
    )
    assert bundle.training_evidence.fit_report == adapter.last_fit_report
    assert (
        ModelArtifactReader(paths).read_training_evidence(result.reference)
        == bundle.training_evidence
    )
    np.testing.assert_array_equal(bundle.adapter.predict(X), expected)


def _search_result(specification: ModelTrainingSpec) -> TemporalSearchResult:
    train_dates = pd.bdate_range("2024-01-02", periods=10)
    validation_dates = pd.bdate_range("2024-01-18", periods=3)
    plan = InnerTemporalPlan(
        horizon=specification.key.horizon,
        outer_training_fingerprint="8" * 64,
        folds=(
            InnerTemporalFold(
                fold_id=0,
                horizon=specification.key.horizon,
                train_dates=train_dates,
                validation_dates=validation_dates,
                purge_sessions=2,
            ),
        ),
    )
    return TemporalSearchResult(
        key=specification.key,
        backend="deterministic_grid",
        objective_name="raw_log_loss",
        direction=SearchDirection.MINIMIZE,
        inner_plan=plan,
        dataset_fingerprint=specification.dataset_fingerprint,
        search_configuration_fingerprint="9" * 64,
        trials=(
            HyperparameterTrial(
                trial_id=0,
                parameters={"max_depth": 2},
                fold_scores=(0.42,),
                mean_score=0.42,
                score_std=0.0,
            ),
        ),
        failures=(),
        best_trial_id=0,
    )


def test_temporal_search_evidence_round_trip_preserves_complete_audit(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    search = _search_result(specification)

    result = ModelArtifactWriter(paths).write(
        adapter,
        specification,
        code_version="test-v1",
        search_result=search,
    )
    evidence = ModelArtifactReader(paths).read_training_evidence(result.reference)

    assert evidence.selection_source is ParameterSelectionSource.TEMPORAL_SEARCH
    assert evidence.temporal_search is not None
    assert evidence.temporal_search.data_fingerprint == search.data_fingerprint
    assert (
        evidence.temporal_search.inner_plan.data_fingerprint
        == search.inner_plan.data_fingerprint
    )
    assert evidence.search_result_fingerprint == search.data_fingerprint
    assert evidence.temporal_search.best_trial.parameters == {"max_depth": 2}
    assert evidence.selected_parameters["max_depth"] == 2
    assert evidence.selected_parameters_fingerprint == result.manifest.attributes[
        "estimator_parameters_fingerprint"
    ]


def test_writer_rejects_search_evidence_that_does_not_match_selected_parameters(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    search = _search_result(specification)
    mismatched_trial = HyperparameterTrial(
        trial_id=0,
        parameters={"max_depth": 7},
        fold_scores=(0.42,),
        mean_score=0.42,
        score_std=0.0,
    )

    with pytest.raises(ValueError, match="winning search overrides"):
        ModelArtifactWriter(paths).write(
            adapter,
            specification,
            code_version="test-v1",
            search_result=replace(search, trials=(mismatched_trial,)),
        )


def test_identical_publication_reuses_generation_and_latest_reference(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    writer = ModelArtifactWriter(paths)

    first = writer.write(adapter, specification, code_version="test-v1")
    second = writer.write(adapter, specification, code_version="test-v1")
    latest = ModelArtifactReader(paths).latest(specification.key)

    assert not first.reused
    assert second.reused
    assert second.artifact_dir == first.artifact_dir
    assert second.reference == first.reference
    assert latest == first.reference
    assert not tuple(first.artifact_dir.parent.glob(".tmp-*"))


def test_attachment_content_creates_a_new_generation_and_activates_it(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    writer = ModelArtifactWriter(paths)

    first = writer.write(
        adapter,
        specification,
        code_version="test-v1",
        attachments=(ModelArtifactAttachment("calibrator.bin", b"first"),),
    )
    second = writer.write(
        adapter,
        specification,
        code_version="test-v1",
        attachments=(ModelArtifactAttachment("calibrator.bin", b"second"),),
    )

    assert first.reference.artifact_id != second.reference.artifact_id
    assert ModelArtifactReader(paths).latest(specification.key) == second.reference


@pytest.mark.parametrize(
    "name",
    [
        "model.ubj",
        "training_evidence.json",
        "manifest.json",
        "../calibrator.bin",
        "nested/file.bin",
        "",
    ],
)
def test_attachment_contract_rejects_reserved_or_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError, match="attachment"):
        ModelArtifactAttachment(name, b"payload")


def test_writer_rejects_unfitted_or_mismatched_adapters(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    writer = ModelArtifactWriter(paths)

    with pytest.raises(ModelTrainingError, match="fitted"):
        writer.write(
            _BinaryAdapter(_key(), _parameters()),
            specification,
            code_version="test-v1",
        )
    wrong_key_adapter, _X = _fitted(_key(horizon=10))
    with pytest.raises(ArtifactContractError, match="identity"):
        writer.write(
            wrong_key_adapter,
            specification,
            code_version="test-v1",
        )


def test_writer_revalidates_persisted_dataset_lineage(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    dataset_payload = (
        specification.dataset_reference.resolve(Path(paths.data_dir)).parent
        / "payload.bin"
    )
    dataset_payload.write_bytes(b"corrupt")

    with pytest.raises(ArtifactContractError, match="mismatch"):
        ModelArtifactWriter(paths).write(
            adapter,
            specification,
            code_version="test-v1",
        )


def test_reader_detects_payload_corruption_before_native_loading(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    result = ModelArtifactWriter(paths).write(
        adapter,
        specification,
        code_version="test-v1",
        attachments=(ModelArtifactAttachment("calibrator.bin", b"payload"),),
    )
    (result.artifact_dir / "calibrator.bin").write_bytes(b"corrupt")

    with pytest.raises(ArtifactContractError, match="mismatch"):
        ModelArtifactReader(paths).read(result.reference, _BinaryAdapter)


def test_evidence_reader_detects_corruption_before_decoding(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    result = ModelArtifactWriter(paths).write(
        adapter,
        specification,
        code_version="test-v1",
    )
    (result.artifact_dir / MODEL_TRAINING_EVIDENCE_PAYLOAD).write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactContractError, match="mismatch"):
        ModelArtifactReader(paths).read_training_evidence(result.reference)


def test_reader_requires_explicit_matching_adapter_class(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    specification = _spec(paths)
    adapter, _X = _fitted()
    result = ModelArtifactWriter(paths).write(
        adapter,
        specification,
        code_version="test-v1",
    )

    with pytest.raises(ArtifactContractError, match="adapter class"):
        ModelArtifactReader(paths).read(result.reference, _OtherBinaryAdapter)
