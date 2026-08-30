"""Focused tests for lineage-complete model prediction artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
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
from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.dataset_builder import ModelDatasetKey, TargetFoldDataset
from src.models import (
    JointQuantileModelConfig,
    JointQuantilePrediction,
    ModelArtifactWriter,
    ModelFamily,
    ModelKey,
    ModelPredictionAssembler,
    ModelStage,
    ModelTrainingSpec,
    PredictionArtifactReader,
    PredictionArtifactEngine,
    PredictionArtifactWriter,
)
from src.validation import WalkForwardFold


def _selection_reference() -> ArtifactReference:
    return ArtifactReference(
        artifact_id="2" * 64,
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:prediction-test",
        manifest_path="features/selection/manifest.json",
        manifest_sha256="3" * 64,
        schema_version="1",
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


def _split(dates: pd.DatetimeIndex, offset: int) -> DatasetSplit:
    row_dates = np.repeat(dates.to_numpy(), 2)
    rows = len(row_dates)
    index = pd.RangeIndex(rows)
    signal = np.arange(offset, offset + rows, dtype=np.float64)
    return DatasetSplit(
        X=pd.DataFrame({"Signal": signal}, index=index),
        y=pd.Series(signal / 100.0, index=index, name=TARGET_MAX_RETURN),
        dates=pd.Series(row_dates, index=index, name="Date"),
        symbols=pd.Series(
            np.tile(["A", "B"], len(dates)),
            index=index,
            name="Symbol",
        ),
    )


def _dataset() -> TargetFoldDataset:
    train_dates = pd.bdate_range("2023-01-02", periods=4)
    validation_dates = pd.bdate_range("2023-02-01", periods=2)
    test_dates = pd.bdate_range("2023-03-01", periods=2)
    fold = WalkForwardFold(
        fold_id=0,
        horizon=5,
        train_dates=train_dates,
        validation_dates=validation_dates,
        test_dates=test_dates,
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(TARGET_MAX_RETURN, 5, 0),
        fold=fold,
        dataset=Dataset(
            train=_split(train_dates, 0),
            validation=_split(validation_dates, 20),
            test=_split(test_dates, 40),
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff=train_dates[-1],
            ),
        ),
        selected_features=("Signal",),
        selection_reference=_selection_reference(),
    )


def _publish(
    paths: Paths,
    root: Path,
    *,
    stage: ArtifactStage,
    name: str,
    data_fingerprint: str,
    source_artifacts: tuple[ArtifactReference, ...],
    attributes: dict[str, object],
) -> ArtifactReference:
    temporary = root / "temporary"
    temporary.mkdir(parents=True, exist_ok=True)
    payload = temporary / "payload.bin"
    payload.write_bytes(name.encode("utf-8"))
    partition = ArtifactPartition(
        payload.name,
        sha256_file(payload),
        payload.stat().st_size,
        0,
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
    generation = root / manifest.artifact_id
    temporary.rename(generation)
    manifest_path = generation / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest.reference(
        manifest_path=manifest_path.relative_to(Path(paths.data_dir)).as_posix(),
        manifest_sha256=sha256_file(manifest_path),
    )


def _lineage(
    paths: Paths,
    dataset: TargetFoldDataset,
) -> tuple[ModelTrainingSpec, ArtifactReference]:
    key = _key()
    selection = dataset.selection_reference
    dataset_root = (
        Path(paths.dataset_data_dir)
        / "model_specific"
        / f"target={key.target_name}"
        / f"horizon={key.horizon}"
        / f"fold={key.fold_id}"
    )
    dataset_reference = _publish(
        paths,
        dataset_root,
        stage=ArtifactStage.DATASETS,
        name=f"model_dataset:{key.target_name}:h5:f0",
        data_fingerprint=dataset.data_fingerprint,
        source_artifacts=(selection,),
        attributes={
            "artifact_kind": "target_fold_model_dataset",
            "target_name": key.target_name,
            "horizon": key.horizon,
            "fold_id": key.fold_id,
        },
    )
    model_root = ModelArtifactWriter(paths).key_root(key)
    model_reference = _publish(
        paths,
        model_root,
        stage=ArtifactStage.MODELS,
        name=f"trained_model:{key.name}",
        data_fingerprint="b" * 64,
        source_artifacts=(dataset_reference, selection),
        attributes={
            "artifact_kind": "trained_model",
            "model_key_fingerprint": key.data_fingerprint,
            "dataset_artifact_id": dataset_reference.artifact_id,
            "dataset_fingerprint": dataset.data_fingerprint,
            "stage": key.stage.value,
            "family": key.family.value,
            "target_name": key.target_name,
            "horizon": key.horizon,
            "fold_id": key.fold_id,
            "backend": key.backend.value,
            "quantiles_json": json.dumps(key.quantiles),
        },
    )
    specification = ModelTrainingSpec(
        key=key,
        dataset_reference=dataset_reference,
        selection_reference=selection,
        dataset_fingerprint=dataset.data_fingerprint,
        configuration_fingerprint=configuration_fingerprint(JointQuantileModelConfig()),
        feature_columns=dataset.selected_features,
        model_target_name=TARGET_MAX_RETURN,
        training_cutoff=dataset.dataset.metadata.training_cutoff,
    )
    return specification, model_reference


def _prediction(index: pd.Index, *, crossing: bool) -> JointQuantilePrediction:
    rows = len(index)
    raw_row = np.array([0.3, 0.1, 0.2]) if crossing else np.array([0.1, 0.2, 0.3])
    raw = np.tile(raw_row, (rows, 1))
    effective = np.tile(
        np.array([0.2, 0.2, 0.2]) if crossing else raw_row,
        (rows, 1),
    )
    columns = ["Q10", "Q50", "Q90"]
    return JointQuantilePrediction(
        values=pd.DataFrame(effective, index=index, columns=columns),
        raw_values=pd.DataFrame(raw, index=index, columns=columns),
        quantiles=(0.1, 0.5, 0.9),
        raw_crossing_rows=(rows if crossing else 0),
        maximum_raw_violation=(0.2 if crossing else 0.0),
        projected=True,
    )


def test_quantile_assembly_retains_raw_and_effective_values(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    dataset = _dataset()
    specification, model_reference = _lineage(paths, dataset)
    validation = _prediction(dataset.dataset.validation.X.index, crossing=True)
    test = _prediction(dataset.dataset.test.X.index, crossing=False)

    value = ModelPredictionAssembler().assemble_quantiles(
        specification,
        dataset,
        model_reference,
        validation=validation,
        test=test,
    )

    assert tuple(value.values.columns) == (
        "Date",
        "Symbol",
        "Horizon",
        "Fold",
        "Partition",
        "Target",
        "ModelFamily",
        "Raw_Q10",
        "Raw_Q50",
        "Raw_Q90",
        "Q10",
        "Q50",
        "Q90",
        "QuantileProjected",
    )
    validation_rows = value.values["Partition"].eq("validation")
    assert value.values.loc[validation_rows, "Raw_Q10"].eq(0.3).all()
    assert value.values.loc[validation_rows, "Q10"].eq(0.2).all()
    assert value.values.loc[validation_rows, "QuantileProjected"].all()
    assert value.values["Horizon"].eq(5).all()
    assert value.values["Fold"].eq(0).all()


def test_prediction_artifact_round_trip_and_complete_lineage(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    dataset = _dataset()
    specification, model_reference = _lineage(paths, dataset)
    value = ModelPredictionAssembler().assemble_quantiles(
        specification,
        dataset,
        model_reference,
        validation=_prediction(dataset.dataset.validation.X.index, crossing=True),
        test=_prediction(dataset.dataset.test.X.index, crossing=False),
    )
    writer = PredictionArtifactWriter(paths)
    first = PredictionArtifactEngine(paths).publish_quantiles(
        specification,
        dataset,
        model_reference,
        validation=_prediction(dataset.dataset.validation.X.index, crossing=True),
        test=_prediction(dataset.dataset.test.X.index, crossing=False),
        code_version="test-v1",
    )
    second = writer.write(value, code_version="test-v1")
    loaded = PredictionArtifactReader(paths).read(first.reference)

    assert not first.reused
    assert second.reused
    assert first.reference == PredictionArtifactReader(paths).latest(value.key)
    assert loaded.prediction_set.data_fingerprint == value.data_fingerprint
    pd.testing.assert_frame_equal(loaded.prediction_set.values, value.values)
    assert loaded.manifest.source_artifacts == (
        model_reference,
        specification.dataset_reference,
    )
    assert loaded.manifest.attributes["dataset_fingerprint"] == (
        dataset.data_fingerprint
    )
    assert loaded.manifest.attributes["selection_artifact_id"] == (
        dataset.selection_reference.artifact_id
    )


def test_prediction_writer_rejects_dataset_lineage_drift(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    dataset = _dataset()
    specification, model_reference = _lineage(paths, dataset)
    value = ModelPredictionAssembler().assemble_quantiles(
        specification,
        dataset,
        model_reference,
        validation=_prediction(dataset.dataset.validation.X.index, crossing=True),
        test=_prediction(dataset.dataset.test.X.index, crossing=False),
    )
    object.__setattr__(value, "dataset_fingerprint", "f" * 64)

    with pytest.raises(ArtifactContractError, match="lineage"):
        PredictionArtifactWriter(paths).write(value, code_version="test-v1")
