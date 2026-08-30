"""Focused tests for Stage A calibrated binary-classifier training."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression

from config.paths import Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.core.provenance import configuration_fingerprint
from src.dataset_builder import ModelDatasetKey, TargetFoldDataset
from src.models import (
    ISOTONIC_CALIBRATOR_ATTACHMENT,
    BinaryClassifierTrainer,
    BinaryClassifierTrainingPipeline,
    BinaryXGBoostClassifierAdapter,
    CalibratedClassifierArtifactReader,
    ClassifierModelConfig,
    IsotonicCalibrationConfig,
    IsotonicCalibrationModel,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    ModelTrainingPlan,
    ModelTrainingSpec,
    XGBoostConfig,
)
from src.targets import TargetConfig, TargetNameSchema
from src.validation import WalkForwardFold


TARGET_NAME = (
    TargetNameSchema(TargetConfig(horizons=(5,)))
    .for_horizon(5)
    .return_at_least_threshold
)


def _config(*, class_weight_policy: str = "balanced") -> ClassifierModelConfig:
    return ClassifierModelConfig(
        booster=XGBoostConfig(
            n_estimators=28,
            learning_rate=0.1,
            max_depth=2,
            early_stopping_rounds=4,
            random_state=37,
            n_jobs=1,
        ),
        calibration=IsotonicCalibrationConfig(
            minimum_samples=40,
            minimum_positives=8,
            minimum_negatives=8,
        ),
        class_weight_policy=class_weight_policy,  # type: ignore[arg-type]
    )


def _key() -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.CLASSIFICATION,
        TARGET_NAME,
        5,
        0,
    )


def _split(
    dates: pd.DatetimeIndex,
    *,
    seed: int,
    weighted: bool = False,
) -> DatasetSplit:
    rng = np.random.default_rng(seed)
    size = len(dates)
    first = rng.normal(size=size)
    second = rng.normal(size=size)
    index = pd.RangeIndex(size)
    score = first + 0.35 * second + rng.normal(scale=0.3, size=size)
    return DatasetSplit(
        X=pd.DataFrame({"FeatureA": first, "FeatureB": second}, index=index),
        y=pd.Series((score > 0.0).astype(np.int8), index=index, name=TARGET_NAME),
        dates=pd.Series(dates, index=index, name="Date"),
        symbols=pd.Series(["A"] * size, index=index, name="Symbol"),
        sample_weight=(
            pd.Series(np.linspace(0.4, 1.0, size), index=index) if weighted else None
        ),
    )


def _dataset_value(selection_reference: ArtifactReference) -> TargetFoldDataset:
    train_dates = pd.bdate_range("2022-01-03", periods=120)
    validation_dates = pd.bdate_range("2023-01-02", periods=60)
    test_dates = pd.bdate_range("2023-06-01", periods=40)
    fold = WalkForwardFold(
        fold_id=0,
        horizon=5,
        train_dates=train_dates,
        validation_dates=validation_dates,
        test_dates=test_dates,
    )
    dataset = Dataset(
        train=_split(train_dates, seed=10, weighted=True),
        validation=_split(validation_dates, seed=11),
        test=_split(test_dates, seed=12),
        metadata=DatasetMetadata(
            fold_id=0,
            forecast_horizon=5,
            training_cutoff=train_dates[-1],
        ),
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(TARGET_NAME, 5, 0),
        fold=fold,
        dataset=dataset,
        selected_features=("FeatureA", "FeatureB"),
        selection_reference=selection_reference,
    )


def _publish_manifest(
    paths: Paths,
    *,
    relative_dir: str,
    stage: ArtifactStage,
    name: str,
    data_fingerprint: str,
    attributes: dict[str, object],
    source_artifacts: tuple[ArtifactReference, ...] = (),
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


def _persisted_inputs(
    paths: Paths,
    config: ClassifierModelConfig,
    *,
    invert_test_target: bool = False,
) -> tuple[TargetFoldDataset, ModelTrainingSpec]:
    selection = _publish_manifest(
        paths,
        relative_dir="features/test-classifier-selection",
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:test-classifier",
        data_fingerprint="2" * 64,
        attributes={
            "artifact_kind": "supervised_feature_selection",
            "target_name": TARGET_NAME,
            "horizon": 5,
            "fold_id": 0,
        },
    )
    value = _dataset_value(selection)
    if invert_test_target:
        original = value.dataset.test
        inverted_test = DatasetSplit(
            X=original.X.copy(),
            y=(1 - original.y).astype("int8"),
            dates=original.dates.copy(),
            symbols=original.symbols.copy(),
        )
        value = TargetFoldDataset(
            key=value.key,
            fold=value.fold,
            dataset=Dataset(
                train=value.dataset.train,
                validation=value.dataset.validation,
                test=inverted_test,
                metadata=value.dataset.metadata,
            ),
            selected_features=value.selected_features,
            selection_reference=value.selection_reference,
        )
    dataset_reference = _publish_manifest(
        paths,
        relative_dir="datasets/test-classifier-dataset",
        stage=ArtifactStage.DATASETS,
        name=f"model_dataset:{TARGET_NAME}:h5:f0",
        data_fingerprint=value.data_fingerprint,
        source_artifacts=(selection,),
        attributes={
            "artifact_kind": "target_fold_model_dataset",
            "target_name": TARGET_NAME,
            "model_target_name": TARGET_NAME,
            "horizon": 5,
            "fold_id": 0,
            "selection_artifact_id": selection.artifact_id,
            "feature_columns_json": json.dumps(value.selected_features),
        },
    )
    specification = ModelTrainingSpec(
        key=_key(),
        dataset_reference=dataset_reference,
        selection_reference=selection,
        dataset_fingerprint=value.data_fingerprint,
        configuration_fingerprint=configuration_fingerprint(config),
        feature_columns=value.selected_features,
        model_target_name=TARGET_NAME,
        training_cutoff=value.dataset.metadata.training_cutoff,
    )
    return value, specification


class _DatasetReader:
    def __init__(self, value: TargetFoldDataset) -> None:
        self.value = value
        self.calls = 0

    def read(self, reference: ArtifactReference) -> TargetFoldDataset:
        self.calls += 1
        return self.value


class _PredictionEngine:
    def __init__(self) -> None:
        self.calls = 0

    def publish_classifier(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        **kwargs: object,
    ) -> object:
        self.calls += 1
        assert dataset.data_fingerprint == specification.dataset_fingerprint
        assert model_reference.name == f"trained_model:{specification.key.name}"
        assert {
            "raw_validation",
            "calibrated_validation",
            "raw_test",
            "calibrated_test",
            "code_version",
        }.issubset(kwargs)
        digest = "9" * 64
        reference = ArtifactReference(
            artifact_id=digest,
            stage=ArtifactStage.PREDICTIONS,
            name=f"model_predictions:{specification.key.name}",
            manifest_path="predictions/9/manifest.json",
            manifest_sha256=digest,
            schema_version="1",
        )
        return type("PredictionWriteResult", (), {"reference": reference})()


def test_binary_adapter_emits_probability_and_round_trips(tmp_path: Path) -> None:
    selection = ArtifactReference(
        artifact_id="2" * 64,
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:test",
        manifest_path="features/test/manifest.json",
        manifest_sha256="3" * 64,
        schema_version="1",
    )
    value = _dataset_value(selection)
    config = _config()
    adapter = BinaryXGBoostClassifierAdapter(
        _key(),
        config.estimator_parameters(),
    ).fit_with_validation(
        value.dataset.train.X,
        value.dataset.train.y,
        X_validation=value.dataset.validation.X,
        y_validation=value.dataset.validation.y,
        sample_weight=value.dataset.train.sample_weight,
    )
    expected = adapter.predict_probability(value.dataset.test.X)
    path = adapter.save(tmp_path / "classifier.ubj")
    loaded = BinaryXGBoostClassifierAdapter.load(path)

    assert expected.shape == (40,)
    assert ((expected >= 0.0) & (expected <= 1.0)).all()
    np.testing.assert_array_equal(
        loaded.predict_probability(value.dataset.test.X),
        expected,
    )


def test_isotonic_calibration_matches_round_trip_and_enforces_sufficiency() -> None:
    rng = np.random.default_rng(5)
    raw = np.linspace(0.01, 0.99, 60)
    target = (raw + rng.normal(scale=0.15, size=60) > 0.5).astype(np.int8)
    config = _config().calibration
    calibrator = IsotonicCalibrationModel.fit(
        raw,
        target,
        model_key=_key(),
        source_validation_fingerprint="4" * 64,
        config=config,
    )
    restored = IsotonicCalibrationModel.from_bytes(calibrator.to_bytes())
    sklearn_prediction = (
        IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            increasing=True,
            out_of_bounds="clip",
        )
        .fit(raw, target)
        .predict(raw)
    )

    assert restored == calibrator
    np.testing.assert_array_equal(restored.predict(raw), calibrator.predict(raw))
    np.testing.assert_allclose(restored.predict(raw), sklearn_prediction)
    assert np.all(np.diff(restored.predict(np.sort(raw))) >= 0.0)
    with pytest.raises(ValueError, match="sample limits"):
        IsotonicCalibrationModel.fit(
            raw[:10],
            target[:10],
            model_key=_key(),
            source_validation_fingerprint="4" * 64,
            config=config,
        )
    corrupted = json.loads(calibrator.to_bytes())
    corrupted["model_key_fingerprint"] = "f" * 64
    with pytest.raises(ValueError, match="identity"):
        IsotonicCalibrationModel.from_bytes(json.dumps(corrupted).encode("utf-8"))


def test_classifier_training_persists_and_reloads_calibrated_inference(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = _config()
    value, specification = _persisted_inputs(paths, config)
    reader = _DatasetReader(value)
    predictions = _PredictionEngine()
    result = BinaryClassifierTrainer(
        config,
        paths,
        dataset_reader=reader,  # type: ignore[arg-type]
        prediction_engine=predictions,  # type: ignore[arg-type]
    ).train(specification, code_version="test-v1")
    loaded = CalibratedClassifierArtifactReader(paths).read(result.artifact.reference)

    assert reader.calls == 1
    assert result.report.fit.training_rows == 120
    assert result.report.fit.validation_rows == 60
    assert result.report.calibration.samples == 60
    assert result.report.calibration.positives >= 8
    assert result.report.calibration.negatives >= 8
    assert result.report.raw_test.rows == 40
    assert result.report.calibrated_test.rows == 40
    assert (
        result.report.calibrated_validation.brier_score
        <= result.report.raw_validation.brier_score
    )
    assert ISOTONIC_CALIBRATOR_ATTACHMENT in loaded.artifact.attachments
    probability = loaded.model.predict_probability(value.dataset.test.X)
    assert probability.shape == (40,)
    assert ((probability >= 0.0) & (probability <= 1.0)).all()
    assert predictions.calls == 1
    assert result.prediction_reference is not None
    assert result.prediction_reference.stage is ArtifactStage.PREDICTIONS


def test_balanced_weights_compose_with_persisted_recency_weights() -> None:
    config = _config()
    trainer = BinaryClassifierTrainer(config)
    target = pd.Series([0] * 90 + [1] * 30, dtype="int8")
    recency = pd.Series(np.linspace(0.5, 1.0, len(target)))

    effective = trainer._training_weight(target, recency)

    assert effective is not None
    expected = recency.to_numpy() * np.where(
        target.to_numpy() == 1,
        120 / 60,
        120 / 180,
    )
    np.testing.assert_allclose(effective.to_numpy(), expected)


def test_test_targets_do_not_influence_classifier_or_calibrator(tmp_path: Path) -> None:
    config = _config()
    first_paths = Paths(project_root=tmp_path / "first")
    second_paths = Paths(project_root=tmp_path / "second")
    first_value, first_specification = _persisted_inputs(first_paths, config)
    second_value, second_specification = _persisted_inputs(
        second_paths,
        config,
        invert_test_target=True,
    )
    first_result = BinaryClassifierTrainer(
        config,
        first_paths,
        dataset_reader=_DatasetReader(first_value),  # type: ignore[arg-type]
    ).train(first_specification, code_version="test-v1")
    second_result = BinaryClassifierTrainer(
        config,
        second_paths,
        dataset_reader=_DatasetReader(second_value),  # type: ignore[arg-type]
    ).train(second_specification, code_version="test-v1")
    first_model = (
        CalibratedClassifierArtifactReader(first_paths)
        .read(first_result.artifact.reference)
        .model
    )
    second_model = (
        CalibratedClassifierArtifactReader(second_paths)
        .read(second_result.artifact.reference)
        .model
    )

    assert first_result.report.fit == second_result.report.fit
    assert first_model.calibrator == second_model.calibrator
    np.testing.assert_array_equal(
        first_model.predict_probability(first_value.dataset.test.X),
        second_model.predict_probability(first_value.dataset.test.X),
    )
    assert (
        first_result.report.calibrated_test.log_loss
        != second_result.report.calibrated_test.log_loss
    )


def test_classifier_rejects_identity_drift_and_single_class_training(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = _config()
    value, specification = _persisted_inputs(paths, config)
    trainer = BinaryClassifierTrainer(
        config,
        paths,
        dataset_reader=_DatasetReader(value),  # type: ignore[arg-type]
    )

    with pytest.raises(ArtifactContractError, match="configuration fingerprint"):
        trainer.train(
            replace(specification, configuration_fingerprint="f" * 64),
            code_version="test-v1",
        )
    target = pd.Series(np.zeros(20, dtype=np.int8))
    with pytest.raises(ModelTrainingError, match="both classes"):
        trainer._training_weight(target, None)


class _FailingTrainer:
    def train(self, specification: ModelTrainingSpec, *, code_version: str):
        raise RuntimeError(f"failed {specification.key.name} at {code_version}")


def test_classifier_pipeline_honors_skip_policy(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    classifier = _config()
    value, specification = _persisted_inputs(paths, classifier)
    del value
    config = ModelTrainingConfig(classifier=classifier, error_policy="skip")
    pipeline = BinaryClassifierTrainingPipeline(
        config,
        paths,
        trainer=_FailingTrainer(),  # type: ignore[arg-type]
    )

    run = pipeline.run(ModelTrainingPlan((specification,)), code_version="test-v1")

    assert not run.results
    assert len(run.failures) == 1
    assert run.failures[0].key == specification.key
    assert run.failures[0].error_type == "RuntimeError"
