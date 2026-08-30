"""Focused tests for Stage B date-grouped rank:ndcg training."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.constants import TARGET_RELEVANCE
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
from src.dataset_builder import (
    FoldRankingGroups,
    ModelDatasetKey,
    RankingGroup,
    RankingGroupSet,
    TargetFoldDataset,
)
from src.models import (
    ModelArtifactReader,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    ModelTrainingPlan,
    ModelTrainingSpec,
    NDCGRankingModelTrainer,
    NDCGRankingTrainingPipeline,
    RankingMetricEvaluator,
    RankingModelConfig,
    XGBoostConfig,
    XGBoostNDCGRankerAdapter,
)
from src.targets import TARGET_RELEVANCE_GRADE
from src.validation import WalkForwardFold


GROUP_SIZE = 8


def _config(maximum_relevance_grade: int = 31) -> RankingModelConfig:
    return RankingModelConfig(
        booster=XGBoostConfig(
            n_estimators=30,
            learning_rate=0.1,
            max_depth=3,
            early_stopping_rounds=4,
            random_state=41,
            n_jobs=1,
        ),
        top_k=5,
        pair_method="topk",
        pairs_per_sample=5,
        maximum_relevance_grade=maximum_relevance_grade,
    )


def _key() -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_B,
        ModelFamily.RANKING,
        TARGET_RELEVANCE,
        5,
        0,
    )


def _ranking_split(
    dates: pd.DatetimeIndex,
    *,
    seed: int,
    weighted: bool,
    reverse_target: bool = False,
) -> tuple[DatasetSplit, RankingGroupSet]:
    rng = np.random.default_rng(seed)
    rows = len(dates) * GROUP_SIZE
    qid = np.repeat(np.arange(len(dates), dtype=np.int64), GROUP_SIZE)
    grades = np.tile(np.arange(GROUP_SIZE, dtype=np.int8), len(dates))
    if reverse_target:
        grades = (GROUP_SIZE - 1 - grades).astype(np.int8)
    signal = grades.astype(np.float64) + rng.normal(scale=0.8, size=rows)
    index = pd.RangeIndex(rows)
    row_dates = np.repeat(dates.to_numpy(), GROUP_SIZE)
    row_weight = (
        pd.Series(
            np.repeat(np.linspace(0.5, 1.0, len(dates)), GROUP_SIZE),
            index=index,
            name="sample_weight",
        )
        if weighted
        else None
    )
    split = DatasetSplit(
        X=pd.DataFrame(
            {
                "Signal": signal,
                "Noise": rng.normal(size=rows),
            },
            index=index,
        ),
        y=pd.Series(grades, index=index, name=TARGET_RELEVANCE_GRADE),
        dates=pd.Series(row_dates, index=index, name="Date"),
        symbols=pd.Series(
            np.tile([f"S{value}" for value in range(GROUP_SIZE)], len(dates)),
            index=index,
            name="Symbol",
        ),
        sample_weight=row_weight,
        ranking_group=pd.Series(qid, index=index, name="qid"),
    )
    groups = RankingGroupSet(
        row_qid=pd.Series(qid, index=index, name="qid"),
        groups=tuple(
            RankingGroup(
                qid=group_id,
                date=date,
                horizon=5,
                start=group_id * GROUP_SIZE,
                size=GROUP_SIZE,
            )
            for group_id, date in enumerate(dates)
        ),
        minimum_group_size=2,
    )
    return split, groups


def _dataset_value(
    selection_reference: ArtifactReference,
    *,
    reverse_test_target: bool = False,
) -> TargetFoldDataset:
    train_dates = pd.bdate_range("2021-01-04", periods=24)
    validation_dates = pd.bdate_range("2022-01-03", periods=7)
    test_dates = pd.bdate_range("2022-04-04", periods=7)
    train, train_groups = _ranking_split(train_dates, seed=20, weighted=True)
    validation, validation_groups = _ranking_split(
        validation_dates,
        seed=21,
        weighted=False,
    )
    test, test_groups = _ranking_split(
        test_dates,
        seed=22,
        weighted=False,
        reverse_target=reverse_test_target,
    )
    fold = WalkForwardFold(
        fold_id=0,
        horizon=5,
        train_dates=train_dates,
        validation_dates=validation_dates,
        test_dates=test_dates,
    )
    dataset = Dataset(
        train=train,
        validation=validation,
        test=test,
        metadata=DatasetMetadata(
            fold_id=0,
            forecast_horizon=5,
            training_cutoff=train_dates[-1],
            task="ranking",
        ),
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(TARGET_RELEVANCE, 5, 0),
        fold=fold,
        dataset=dataset,
        selected_features=("Signal", "Noise"),
        selection_reference=selection_reference,
        ranking_groups=FoldRankingGroups(
            train=train_groups,
            validation=validation_groups,
            test=test_groups,
        ),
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
    config: RankingModelConfig,
    *,
    reverse_test_target: bool = False,
) -> tuple[TargetFoldDataset, ModelTrainingSpec]:
    selection = _publish_manifest(
        paths,
        relative_dir="features/test-ranking-selection",
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:test-ranking",
        data_fingerprint="2" * 64,
        attributes={
            "artifact_kind": "supervised_feature_selection",
            "target_name": TARGET_RELEVANCE,
            "horizon": 5,
            "fold_id": 0,
        },
    )
    value = _dataset_value(
        selection,
        reverse_test_target=reverse_test_target,
    )
    dataset_reference = _publish_manifest(
        paths,
        relative_dir="datasets/test-ranking-dataset",
        stage=ArtifactStage.DATASETS,
        name=f"model_dataset:{TARGET_RELEVANCE}:h5:f0",
        data_fingerprint=value.data_fingerprint,
        source_artifacts=(selection,),
        attributes={
            "artifact_kind": "target_fold_model_dataset",
            "target_name": TARGET_RELEVANCE,
            "model_target_name": TARGET_RELEVANCE_GRADE,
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
        model_target_name=TARGET_RELEVANCE_GRADE,
        training_cutoff=value.dataset.metadata.training_cutoff,
    )
    return value, specification


class _DatasetReader:
    def __init__(self, value: TargetFoldDataset) -> None:
        self.value = value

    def read(self, reference: ArtifactReference) -> TargetFoldDataset:
        return self.value


class _PredictionEngine:
    def __init__(self) -> None:
        self.calls = 0

    def publish_ranking(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        **kwargs: object,
    ) -> object:
        self.calls += 1
        assert dataset.data_fingerprint == specification.dataset_fingerprint
        assert model_reference.name == f"trained_model:{specification.key.name}"
        assert {"validation_score", "test_score", "code_version"}.issubset(kwargs)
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


def test_ranker_adapter_uses_group_qids_weights_and_round_trips(tmp_path: Path) -> None:
    selection = ArtifactReference(
        artifact_id="2" * 64,
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:test",
        manifest_path="features/test/manifest.json",
        manifest_sha256="3" * 64,
        schema_version="1",
    )
    value = _dataset_value(selection)
    groups = value.ranking_groups
    assert groups is not None
    config = _config()
    adapter = XGBoostNDCGRankerAdapter(
        _key(),
        config.estimator_parameters(),
    ).fit_with_groups(
        value.dataset.train.X,
        value.dataset.train.y,
        qid=groups.train.row_qid,
        X_validation=value.dataset.validation.X,
        y_validation=value.dataset.validation.y,
        validation_qid=groups.validation.row_qid,
        sample_weight=value.dataset.train.sample_weight,
    )
    expected = adapter.predict_score(value.dataset.test.X)
    path = adapter.save(tmp_path / "ranker.ubj")
    loaded = XGBoostNDCGRankerAdapter.load(path)

    assert expected.shape == (len(value.dataset.test.X),)
    assert adapter.last_fit_report is not None
    assert adapter.last_fit_report.training_rows == 24 * GROUP_SIZE
    np.testing.assert_array_equal(loaded.predict_score(value.dataset.test.X), expected)


def test_ranker_rejects_interleaved_qids_and_nonconstant_query_weights() -> None:
    selection = ArtifactReference(
        artifact_id="2" * 64,
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:test",
        manifest_path="features/test/manifest.json",
        manifest_sha256="3" * 64,
        schema_version="1",
    )
    value = _dataset_value(selection)
    groups = value.ranking_groups
    assert groups is not None
    config = _config()
    adapter = XGBoostNDCGRankerAdapter(_key(), config.estimator_parameters())
    interleaved = groups.train.row_qid.copy()
    interleaved.iloc[1] = 1

    with pytest.raises(ValueError, match="contiguous"):
        adapter.fit_with_groups(
            value.dataset.train.X,
            value.dataset.train.y,
            qid=interleaved,
            X_validation=value.dataset.validation.X,
            y_validation=value.dataset.validation.y,
            validation_qid=groups.validation.row_qid,
        )
    weights = value.dataset.train.sample_weight.copy()
    assert weights is not None
    weights.iloc[0] *= 0.5
    with pytest.raises(ValueError, match="constant within"):
        adapter.fit_with_groups(
            value.dataset.train.X,
            value.dataset.train.y,
            qid=groups.train.row_qid,
            X_validation=value.dataset.validation.X,
            y_validation=value.dataset.validation.y,
            validation_qid=groups.validation.row_qid,
            sample_weight=weights,
        )


def test_ranking_metrics_are_one_for_perfect_daily_orders() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    split, groups = _ranking_split(dates, seed=50, weighted=False)
    labels = split.y.astype(float)

    metrics = RankingMetricEvaluator(top_k=5).evaluate(labels, labels, groups)

    assert metrics.ndcg_at_k == pytest.approx(1.0)
    assert metrics.map_at_k == pytest.approx(1.0)
    assert metrics.precision_at_k == pytest.approx(1.0)
    assert metrics.spearman == pytest.approx(1.0)
    assert metrics.spearman_groups == 3
    assert metrics.maximum_relevance_grade == 31
    assert metrics.exponential_gain is True


def test_extended_relevance_grades_use_linear_ndcg_gain() -> None:
    selection = ArtifactReference(
        artifact_id="2" * 64,
        stage=ArtifactStage.FEATURES,
        name="supervised_selection:test",
        manifest_path="features/test/manifest.json",
        manifest_sha256="3" * 64,
        schema_version="1",
    )
    value = _dataset_value(selection)
    groups = value.ranking_groups
    assert groups is not None
    for split in (value.dataset.train, value.dataset.validation):
        split.y.iloc[:] = (split.y.astype("int16") * 8).astype("int8")
    config = _config(maximum_relevance_grade=63)

    adapter = XGBoostNDCGRankerAdapter(
        _key(),
        config.estimator_parameters(),
    ).fit_with_groups(
        value.dataset.train.X,
        value.dataset.train.y,
        qid=groups.train.row_qid,
        X_validation=value.dataset.validation.X,
        y_validation=value.dataset.validation.y,
        validation_qid=groups.validation.row_qid,
        sample_weight=value.dataset.train.sample_weight,
    )
    score = adapter.predict_score(value.dataset.validation.X)
    metrics = RankingMetricEvaluator(
        top_k=5,
        maximum_relevance_grade=config.maximum_relevance_grade,
        exponential_gain=config.exponential_gain,
    ).evaluate(value.dataset.validation.y, score, groups.validation)

    assert config.estimator_parameters()["ndcg_exp_gain"] is False
    assert metrics.maximum_relevance_grade == 63
    assert metrics.exponential_gain is False


def test_ranking_trainer_persists_model_and_reports_daily_metrics(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = _config()
    value, specification = _persisted_inputs(paths, config)
    predictions = _PredictionEngine()
    result = NDCGRankingModelTrainer(
        config,
        paths,
        dataset_reader=_DatasetReader(value),  # type: ignore[arg-type]
        prediction_engine=predictions,  # type: ignore[arg-type]
    ).train(specification, code_version="test-v1")
    loaded = ModelArtifactReader(paths).read(
        result.artifact.reference,
        XGBoostNDCGRankerAdapter,
    )

    assert result.report.training_groups == 24
    assert result.report.validation.groups == 7
    assert result.report.test.groups == 7
    assert 0.0 <= result.report.test.ndcg_at_k <= 1.0
    assert 0.0 <= result.report.test.precision_at_k <= 1.0
    assert result.report.validation.maximum_relevance_grade == 31
    assert result.report.validation.exponential_gain is True
    assert loaded.adapter.model_key == specification.key
    assert loaded.adapter.predict(value.dataset.test.X).shape == (
        len(value.dataset.test.X),
    )
    assert predictions.calls == 1
    assert result.prediction_reference is not None
    assert result.prediction_reference.stage is ArtifactStage.PREDICTIONS


def test_test_relevance_never_influences_ranker_fitting(tmp_path: Path) -> None:
    config = _config()
    first_paths = Paths(project_root=tmp_path / "first")
    second_paths = Paths(project_root=tmp_path / "second")
    first_value, first_specification = _persisted_inputs(first_paths, config)
    second_value, second_specification = _persisted_inputs(
        second_paths,
        config,
        reverse_test_target=True,
    )
    first = NDCGRankingModelTrainer(
        config,
        first_paths,
        dataset_reader=_DatasetReader(first_value),  # type: ignore[arg-type]
    ).train(first_specification, code_version="test-v1")
    second = NDCGRankingModelTrainer(
        config,
        second_paths,
        dataset_reader=_DatasetReader(second_value),  # type: ignore[arg-type]
    ).train(second_specification, code_version="test-v1")
    first_model = (
        ModelArtifactReader(first_paths)
        .read(
            first.artifact.reference,
            XGBoostNDCGRankerAdapter,
        )
        .adapter
    )
    second_model = (
        ModelArtifactReader(second_paths)
        .read(
            second.artifact.reference,
            XGBoostNDCGRankerAdapter,
        )
        .adapter
    )

    assert first.report.fit == second.report.fit
    np.testing.assert_array_equal(
        first_model.predict(first_value.dataset.test.X),
        second_model.predict(first_value.dataset.test.X),
    )
    assert first.report.test.ndcg_at_k != second.report.test.ndcg_at_k


def test_ranking_trainer_rejects_configuration_and_grade_drift(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    config = _config()
    value, specification = _persisted_inputs(paths, config)
    trainer = NDCGRankingModelTrainer(
        config,
        paths,
        dataset_reader=_DatasetReader(value),  # type: ignore[arg-type]
    )

    with pytest.raises(ArtifactContractError, match="configuration fingerprint"):
        trainer.train(
            replace(specification, configuration_fingerprint="f" * 64),
            code_version="test-v1",
        )
    invalid = value.dataset.train.y.astype(float)
    invalid.iloc[0] = 0.5
    with pytest.raises(ModelTrainingError, match="integer grades"):
        trainer._target(invalid, "training")
    invalid.iloc[0] = 32.0
    with pytest.raises(ModelTrainingError, match="zero through 31"):
        trainer._target(invalid, "training")

    compact_trainer = NDCGRankingModelTrainer(
        _config(maximum_relevance_grade=7),
        paths,
        dataset_reader=_DatasetReader(value),  # type: ignore[arg-type]
    )
    invalid.iloc[0] = 8.0
    with pytest.raises(ModelTrainingError, match="zero through 7"):
        compact_trainer._target(invalid, "training")


def test_ranking_trainer_revalidates_mutable_group_payloads(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    config = _config()
    value, specification = _persisted_inputs(paths, config)
    groups = value.ranking_groups
    assert groups is not None
    groups.train.row_qid.iloc[0] = 1

    trainer = NDCGRankingModelTrainer(
        config,
        paths,
        dataset_reader=_DatasetReader(value),  # type: ignore[arg-type]
    )
    with pytest.raises(ArtifactContractError, match="runtime revalidation"):
        trainer.train(specification, code_version="test-v1")


class _FailingTrainer:
    def train(self, specification: ModelTrainingSpec, *, code_version: str):
        raise RuntimeError(f"failed {specification.key.name} at {code_version}")


def test_ranking_pipeline_honors_skip_policy(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    ranking = _config()
    value, specification = _persisted_inputs(paths, ranking)
    del value
    config = ModelTrainingConfig(ranking=ranking, error_policy="skip")
    pipeline = NDCGRankingTrainingPipeline(
        config,
        paths,
        trainer=_FailingTrainer(),  # type: ignore[arg-type]
    )

    run = pipeline.run(ModelTrainingPlan((specification,)), code_version="test-v1")

    assert not run.results
    assert len(run.failures) == 1
    assert run.failures[0].key == specification.key
    assert run.failures[0].error_type == "RuntimeError"
