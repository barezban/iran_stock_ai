"""Focused tests for the Stage A joint multi-quantile training pipeline."""

from __future__ import annotations

from dataclasses import replace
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
    JointQuantileModelTrainer,
    JointQuantileTrainingPipeline,
    JointQuantileXGBoostAdapter,
    ModelArtifactWriter,
    ModelArtifactWriteResult,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    ModelTrainingPlan,
    ModelTrainingSpec,
    XGBoostConfig,
)
from src.validation import WalkForwardFold


def _config(*, crossing_policy: str = "report_and_project") -> JointQuantileModelConfig:
    return JointQuantileModelConfig(
        booster=XGBoostConfig(
            n_estimators=24,
            learning_rate=0.1,
            max_depth=2,
            early_stopping_rounds=4,
            random_state=31,
            n_jobs=1,
        ),
        quantiles=(0.1, 0.5, 0.9),
        crossing_policy=crossing_policy,  # type: ignore[arg-type]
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


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = marker * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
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
    X = pd.DataFrame({"FeatureA": first, "FeatureB": second}, index=index)
    y = pd.Series(
        0.08 * first - 0.03 * second + rng.normal(scale=0.02, size=size),
        index=index,
        name=TARGET_MAX_RETURN,
    )
    return DatasetSplit(
        X=X,
        y=y,
        dates=pd.Series(dates, index=index, name="Date"),
        symbols=pd.Series(["A"] * size, index=index, name="Symbol"),
        sample_weight=(
            pd.Series(np.linspace(0.5, 1.0, size), index=index) if weighted else None
        ),
    )


def _dataset_value() -> TargetFoldDataset:
    train_dates = pd.bdate_range("2023-01-02", periods=80)
    validation_dates = pd.bdate_range("2024-01-02", periods=24)
    test_dates = pd.bdate_range("2024-04-01", periods=24)
    fold = WalkForwardFold(
        fold_id=0,
        horizon=5,
        train_dates=train_dates,
        validation_dates=validation_dates,
        test_dates=test_dates,
    )
    dataset = Dataset(
        train=_split(train_dates, seed=1, weighted=True),
        validation=_split(validation_dates, seed=2),
        test=_split(test_dates, seed=3),
        metadata=DatasetMetadata(
            fold_id=0,
            forecast_horizon=5,
            training_cutoff=train_dates[-1],
        ),
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(TARGET_MAX_RETURN, 5, 0),
        fold=fold,
        dataset=dataset,
        selected_features=("FeatureA", "FeatureB"),
        selection_reference=_reference(
            ArtifactStage.FEATURES,
            "supervised_selection:maximum-return-h5-f0",
            "2",
        ),
    )


def _spec(
    value: TargetFoldDataset, config: JointQuantileModelConfig
) -> ModelTrainingSpec:
    return ModelTrainingSpec(
        key=_key(),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{TARGET_MAX_RETURN}:h5:f0",
            "1",
        ),
        selection_reference=value.selection_reference,
        dataset_fingerprint=value.data_fingerprint,
        configuration_fingerprint=configuration_fingerprint(config),
        feature_columns=value.selected_features,
        model_target_name=TARGET_MAX_RETURN,
        training_cutoff=value.dataset.metadata.training_cutoff,
    )


class _DatasetReader:
    def __init__(self, value: TargetFoldDataset) -> None:
        self.value = value
        self.calls = 0

    def read(self, reference: ArtifactReference) -> TargetFoldDataset:
        self.calls += 1
        return self.value


class _ArtifactWriter:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.adapters: list[JointQuantileXGBoostAdapter] = []

    def write(
        self,
        adapter: JointQuantileXGBoostAdapter,
        specification: ModelTrainingSpec,
        *,
        code_version: str,
        search_result=None,
    ) -> ModelArtifactWriteResult:
        assert search_result is None
        self.adapters.append(adapter)
        generation = self.root / f"generation-{len(self.adapters)}"
        generation.mkdir(parents=True)
        model_path = adapter.save(generation / "model.ubj")
        partition = ArtifactPartition(
            model_path.name,
            sha256_file(model_path),
            model_path.stat().st_size,
            0,
            {},
        )
        manifest = ArtifactManifest.create(
            stage=ArtifactStage.MODELS,
            name=f"trained_model:{specification.key.name}",
            schema_version="1",
            storage_format="xgboost-native",
            format_version="1",
            producer="test",
            configuration_fingerprint=specification.configuration_fingerprint,
            data_fingerprint=specification.data_fingerprint,
            code_version=code_version,
            partitions=(partition,),
            rows=0,
        )
        manifest_path = generation / "manifest.json"
        manifest_path.write_text(manifest.to_json(), encoding="utf-8")
        reference = manifest.reference(
            manifest_path=f"models/test/{len(self.adapters)}/manifest.json",
            manifest_sha256=sha256_file(manifest_path),
        )
        return ModelArtifactWriteResult(
            generation,
            manifest_path,
            manifest,
            reference,
            False,
            ModelArtifactWriter._training_evidence(  # noqa: SLF001
                adapter,
                specification,
                None,
            ),
        )


class _PredictionEngine:
    def __init__(self) -> None:
        self.calls = 0

    def publish_quantiles(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        **kwargs: object,
    ) -> object:
        self.calls += 1
        assert dataset.data_fingerprint == specification.dataset_fingerprint
        assert model_reference.name == f"trained_model:{specification.key.name}"
        assert {"validation", "test", "code_version"}.issubset(kwargs)
        return type(
            "PredictionWriteResult",
            (),
            {
                "reference": _reference(
                    ArtifactStage.PREDICTIONS,
                    f"model_predictions:{specification.key.name}",
                    "9",
                )
            },
        )()


class _CrossingAdapter(JointQuantileXGBoostAdapter):
    def _predict_estimator(self, estimator, X: pd.DataFrame) -> object:
        return np.tile(np.array([3.0, 1.0, 2.0]), (len(X), 1))


def test_joint_adapter_fits_one_estimator_and_emits_labeled_quantiles() -> None:
    value = _dataset_value()
    config = _config()
    adapter = JointQuantileXGBoostAdapter(
        _key(),
        config.estimator_parameters(),
        crossing_policy=config.crossing_policy,
    )

    adapter.fit_with_validation(
        value.dataset.train.X,
        value.dataset.train.y,
        X_validation=value.dataset.validation.X,
        y_validation=value.dataset.validation.y,
        sample_weight=value.dataset.train.sample_weight,
    )
    prediction = adapter.predict_quantiles(value.dataset.test.X)

    assert prediction.values.shape == (24, 3)
    assert tuple(prediction.values.columns) == ("Q10", "Q50", "Q90")
    assert np.all(np.diff(prediction.values.to_numpy(), axis=1) >= 0.0)
    assert adapter.last_fit_report is not None
    assert adapter.last_fit_report.training_rows == 80
    assert adapter.last_fit_report.validation_rows == 24


def test_crossing_policy_reports_and_pava_projects_without_future_rows() -> None:
    value = _dataset_value()
    config = _config()
    projected = _CrossingAdapter(
        _key(),
        config.estimator_parameters(),
        crossing_policy="report_and_project",
    ).fit(value.dataset.train.X, value.dataset.train.y)
    reported = _CrossingAdapter(
        _key(),
        config.estimator_parameters(),
        crossing_policy="report",
    ).fit(value.dataset.train.X, value.dataset.train.y)

    projected_prediction = projected.predict_quantiles(value.dataset.test.X)
    reported_prediction = reported.predict_quantiles(value.dataset.test.X)

    assert projected_prediction.raw_crossing_rate == 1.0
    assert projected_prediction.maximum_raw_violation == 2.0
    np.testing.assert_allclose(projected_prediction.values, 2.0)
    np.testing.assert_array_equal(
        projected_prediction.raw_values.iloc[0].to_numpy(),
        np.array([3.0, 1.0, 2.0]),
    )
    np.testing.assert_array_equal(
        reported_prediction.values.iloc[0].to_numpy(),
        np.array([3.0, 1.0, 2.0]),
    )
    np.testing.assert_array_equal(
        reported_prediction.raw_values,
        reported_prediction.values,
    )


@pytest.mark.parametrize("policy", ["report", "report_and_project"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_crossing_diagnostics_use_contract_precision_without_changing_raw(
    monkeypatch, policy, dtype,
) -> None:
    from src.models.estimators import XGBoostEstimatorAdapter

    raw = np.array([[0.1, 0.001, 0.3], [0.001, 0.1, 0.3]], dtype=dtype)
    original = raw.copy()
    monkeypatch.setattr(XGBoostEstimatorAdapter, "predict", lambda self, X: raw)
    adapter = JointQuantileXGBoostAdapter(
        _key(), _config().estimator_parameters(), crossing_policy=policy,
    )
    X = pd.DataFrame({"feature": [1., 2.]}, index=pd.Index([20, 30], name="row"))
    prediction = adapter.predict_quantiles(X)
    expected = float(raw[0, 0]) - float(raw[0, 1])
    if dtype == np.float32:
        # Demonstrates why the original diagnostic violates the contract.
        assert abs(float(raw[0, 0] - raw[0, 1]) - expected) > 1e-12
    assert prediction.maximum_raw_violation == expected
    assert prediction.raw_crossing_rows == 1
    assert prediction.raw_crossing_rate == 0.5
    assert prediction.raw_values.index.equals(X.index)
    assert prediction.raw_values.to_numpy().dtype == dtype
    np.testing.assert_array_equal(prediction.raw_values.to_numpy(), original)
    np.testing.assert_array_equal(raw, original)
    if policy == "report":
        np.testing.assert_array_equal(prediction.values, original)
    else:
        assert (np.diff(prediction.values.to_numpy(), axis=1) >= 0).all()
    # A genuine diagnostic mismatch must still fail validation.
    with pytest.raises(ValueError, match="Raw crossing diagnostics"):
        replace(prediction, maximum_raw_violation=expected + 0.01)


def test_native_round_trip_preserves_crossing_policy(tmp_path: Path) -> None:
    value = _dataset_value()
    config = _config(crossing_policy="report")
    adapter = JointQuantileXGBoostAdapter(
        _key(),
        config.estimator_parameters(),
        crossing_policy=config.crossing_policy,
    ).fit(value.dataset.train.X, value.dataset.train.y)
    path = adapter.save(tmp_path / "quantile.ubj")

    loaded = JointQuantileXGBoostAdapter.load(path)

    assert loaded.crossing_policy == "report"
    np.testing.assert_array_equal(
        loaded.predict(value.dataset.test.X),
        adapter.predict(value.dataset.test.X),
    )


def test_quantile_trainer_uses_train_weights_and_held_out_partitions(
    tmp_path: Path,
) -> None:
    value = _dataset_value()
    config = _config()
    reader = _DatasetReader(value)
    writer = _ArtifactWriter(tmp_path)
    predictions = _PredictionEngine()
    trainer = JointQuantileModelTrainer(
        config,
        Paths(project_root=tmp_path),
        dataset_reader=reader,  # type: ignore[arg-type]
        artifact_writer=writer,  # type: ignore[arg-type]
        prediction_engine=predictions,  # type: ignore[arg-type]
    )

    result = trainer.train(_spec(value, config), code_version="test-v1")

    assert reader.calls == 1
    assert len(writer.adapters) == 1
    assert result.report.fit.training_rows == 80
    assert result.report.fit.validation_rows == 24
    assert result.report.validation.rows == 24
    assert result.report.test.rows == 24
    assert set(result.report.test.pinball_loss) == {"Q10", "Q50", "Q90"}
    assert 0.0 <= result.report.test.interval_coverage <= 1.0
    assert result.report.artifact_reference == result.artifact.reference
    assert predictions.calls == 1
    assert result.prediction_reference is not None
    assert result.prediction_reference.stage is ArtifactStage.PREDICTIONS


def test_quantile_trainer_reuses_coordinator_loaded_dataset(tmp_path: Path) -> None:
    value = _dataset_value()
    config = _config()
    reader = _DatasetReader(value)
    trainer = JointQuantileModelTrainer(
        config,
        Paths(project_root=tmp_path),
        dataset_reader=reader,  # type: ignore[arg-type]
        artifact_writer=_ArtifactWriter(tmp_path),  # type: ignore[arg-type]
    )

    trainer.train(
        _spec(value, config),
        code_version="test-v1",
        dataset=value,
        estimator_parameters=config.estimator_parameters(),
    )

    assert reader.calls == 0


def test_test_targets_never_influence_quantile_fitting(tmp_path: Path) -> None:
    first = _dataset_value()
    shifted_test = DatasetSplit(
        X=first.dataset.test.X.copy(),
        y=first.dataset.test.y.add(10.0),
        dates=first.dataset.test.dates.copy(),
        symbols=first.dataset.test.symbols.copy(),
    )
    second = TargetFoldDataset(
        key=first.key,
        fold=first.fold,
        dataset=Dataset(
            train=first.dataset.train,
            validation=first.dataset.validation,
            test=shifted_test,
            metadata=first.dataset.metadata,
        ),
        selected_features=first.selected_features,
        selection_reference=first.selection_reference,
    )
    config = _config()
    first_writer = _ArtifactWriter(tmp_path / "first")
    second_writer = _ArtifactWriter(tmp_path / "second")

    first_result = JointQuantileModelTrainer(
        config,
        Paths(project_root=tmp_path / "first-project"),
        dataset_reader=_DatasetReader(first),  # type: ignore[arg-type]
        artifact_writer=first_writer,  # type: ignore[arg-type]
    ).train(_spec(first, config), code_version="test-v1")
    second_result = JointQuantileModelTrainer(
        config,
        Paths(project_root=tmp_path / "second-project"),
        dataset_reader=_DatasetReader(second),  # type: ignore[arg-type]
        artifact_writer=second_writer,  # type: ignore[arg-type]
    ).train(_spec(second, config), code_version="test-v1")

    assert first_result.report.fit == second_result.report.fit
    np.testing.assert_array_equal(
        first_writer.adapters[0].predict(first.dataset.test.X),
        second_writer.adapters[0].predict(first.dataset.test.X),
    )
    assert (
        first_result.report.test.mean_pinball_loss
        != second_result.report.test.mean_pinball_loss
    )


def test_trainer_rejects_configuration_or_dataset_identity_drift(
    tmp_path: Path,
) -> None:
    value = _dataset_value()
    config = _config()
    trainer = JointQuantileModelTrainer(
        config,
        Paths(project_root=tmp_path),
        dataset_reader=_DatasetReader(value),  # type: ignore[arg-type]
        artifact_writer=_ArtifactWriter(tmp_path),  # type: ignore[arg-type]
    )
    specification = _spec(value, config)

    with pytest.raises(ArtifactContractError, match="configuration fingerprint"):
        trainer.train(
            replace(specification, configuration_fingerprint="f" * 64),
            code_version="test-v1",
        )
    with pytest.raises(ArtifactContractError, match="dataset"):
        trainer.train(
            replace(specification, dataset_fingerprint="e" * 64),
            code_version="test-v1",
        )


def test_trainer_recomputes_dataset_identity_before_fitting(tmp_path: Path) -> None:
    value = _dataset_value()
    config = _config()
    specification = _spec(value, config)
    value.dataset.test.X.iloc[0, 0] += 100.0
    trainer = JointQuantileModelTrainer(
        config,
        Paths(project_root=tmp_path),
        dataset_reader=_DatasetReader(value),  # type: ignore[arg-type]
        artifact_writer=_ArtifactWriter(tmp_path),  # type: ignore[arg-type]
    )

    with pytest.raises(ArtifactContractError, match="differs"):
        trainer.train(specification, code_version="test-v1")


class _FailingTrainer:
    def train(self, specification: ModelTrainingSpec, *, code_version: str):
        raise RuntimeError(f"failed {specification.key.name} at {code_version}")


def test_quantile_pipeline_honors_skip_policy_without_hiding_identity() -> None:
    value = _dataset_value()
    quantile = _config()
    configuration = ModelTrainingConfig(quantile=quantile, error_policy="skip")
    specification = _spec(value, quantile)
    pipeline = JointQuantileTrainingPipeline(
        configuration,
        trainer=_FailingTrainer(),  # type: ignore[arg-type]
    )

    run = pipeline.run(ModelTrainingPlan((specification,)), code_version="test-v1")

    assert not run.results
    assert len(run.failures) == 1
    assert run.failures[0].key == specification.key
    assert run.failures[0].error_type == "RuntimeError"
