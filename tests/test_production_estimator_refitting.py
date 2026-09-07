"""Production quantile, classifier, ranker, and persistence lifecycle tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from config.constants import (
    TARGET_MAX_RETURN,
    TARGET_RELEVANCE,
)
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.core.provenance import configuration_fingerprint
from src.refit import (
    FrozenFeatureSchema,
    ProductionCalibrationSplitConfig,
    ProductionClassifierRefitter,
    ProductionModelArtifactReader,
    ProductionModelKey,
    ProductionObservationSet,
    ProductionQuantileRefitter,
    ProductionRankerRefitter,
    ProductionRankingRefitConfig,
    ProductionRefitConfig,
    ProductionRefitKey,
    ProductionTrainingSpec,
    SelectedParameterSet,
)
from src.models import (
    ClassifierModelConfig,
    IsotonicCalibrationConfig,
    JointQuantileModelConfig,
    ModelFamily,
    ModelTrainingConfig,
    RankingModelConfig,
    XGBoostConfig,
)
from src.registry import ProductionCandidateAcceptanceGate
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.targets import TARGET_RELEVANCE_GRADE, TargetConfig, TargetDatasetReference


def _artifact(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = marker * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _target_reference() -> TargetDatasetReference:
    digest = "b" * 64
    return TargetDatasetReference(
        dataset_id=digest,
        dataset_name="canonical-targets",
        manifest_path=f"targets/canonical-targets/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
        data_fingerprint=digest,
    )


def _config() -> ProductionRefitConfig:
    booster = XGBoostConfig(
        n_estimators=6,
        learning_rate=0.15,
        max_depth=2,
        min_child_weight=1.0,
        subsample=1.0,
        colsample_bytree=1.0,
        max_bin=64,
        early_stopping_rounds=2,
        random_state=17,
        n_jobs=1,
    )
    target = TargetConfig(horizons=(2,), relevance_grade_count=8)
    model = ModelTrainingConfig(
        quantile=JointQuantileModelConfig(booster=booster),
        classifier=ClassifierModelConfig(
            booster=booster,
            calibration=IsotonicCalibrationConfig(
                minimum_samples=8,
                minimum_positives=2,
                minimum_negatives=2,
            ),
        ),
        ranking=RankingModelConfig(
            booster=booster,
            top_k=3,
            pairs_per_sample=3,
            maximum_relevance_grade=7,
        ),
    )
    return ProductionRefitConfig(
        target=target,
        model=model,
        calibration_split=ProductionCalibrationSplitConfig(
            calibration_dates=3,
            minimum_training_dates=5,
            minimum_calibration_dates=2,
            minimum_samples=8,
            minimum_positives=2,
            minimum_negatives=2,
        ),
        ranking=ProductionRankingRefitConfig(minimum_group_size=4),
        recency_decay_lambda=0.01,
    )


def _key(config: ProductionRefitConfig, family: ModelFamily) -> ProductionModelKey:
    if family is ModelFamily.QUANTILE:
        return next(
            value
            for value in config.expected_model_keys()
            if value.family is family and value.target_name == TARGET_MAX_RETURN
        )
    return next(
        value for value in config.expected_model_keys() if value.family is family
    )


def _parameters(
    config: ProductionRefitConfig, family: ModelFamily
) -> dict[str, object]:
    family_config = {
        ModelFamily.QUANTILE: config.model.quantile,
        ModelFamily.CLASSIFICATION: config.model.classifier,
        ModelFamily.RANKING: config.model.ranking,
    }[family]
    values = family_config.estimator_parameters()
    values.pop("early_stopping_rounds")
    values["n_estimators"] = 6
    return values


def _lineage(config: ProductionRefitConfig, key: ProductionModelKey):
    feature_reference = _artifact(
        ArtifactStage.FEATURES,
        CROSS_SECTIONAL_ARTIFACT_NAME,
        "a",
    )
    target_reference = _target_reference()
    refit_key = ProductionRefitKey(
        as_of_date="2024-01-12",
        feature_artifact_id=feature_reference.artifact_id,
        target_dataset_id=target_reference.dataset_id,
        configuration_fingerprint=configuration_fingerprint(config),
    )
    parameter_set = SelectedParameterSet(
        key=key,
        parameters=_parameters(config, key.family),
        source_model_references=(
            _artifact(ArtifactStage.MODELS, "trained_model:fold-0", "1"),
            _artifact(ArtifactStage.MODELS, "trained_model:fold-1", "2"),
        ),
        source_fold_ids=(0, 1),
        selection_metric="validation_metric",
        configuration_fingerprint="c" * 64,
    )
    schema = FrozenFeatureSchema(
        key=key,
        feature_columns=("FeatureA", "FeatureB"),
        feature_dtypes=("float64", "float64"),
        source_selection_references=(
            _artifact(ArtifactStage.FEATURES, "supervised_selection:fold-0", "3"),
            _artifact(ArtifactStage.FEATURES, "supervised_selection:fold-1", "4"),
        ),
        source_fold_ids=(0, 1),
        configuration_fingerprint="d" * 64,
    )
    return refit_key, parameter_set, schema, feature_reference, target_reference


def _observation_and_spec(
    config: ProductionRefitConfig,
    family: ModelFamily,
) -> tuple[ProductionObservationSet, ProductionTrainingSpec]:
    key = _key(config, family)
    refit_key, parameter_set, schema, feature_reference, target_reference = _lineage(
        config, key
    )
    dates = pd.date_range("2024-01-01", periods=12)
    symbols = ("A", "B", "C", "D")
    rows = [(date, symbol) for date in dates for symbol in symbols]
    index = pd.RangeIndex(len(rows))
    date_series = pd.Series([value[0] for value in rows], index=index, name="Date")
    symbol_series = pd.Series(
        [value[1] for value in rows], index=index, name="Symbol", dtype="string"
    )
    first = np.linspace(-1.0, 1.0, len(rows))
    second = np.tile(np.array([-1.0, -0.25, 0.25, 1.0]), len(dates))
    X = pd.DataFrame({"FeatureA": first, "FeatureB": second}, index=index)
    if family is ModelFamily.QUANTILE:
        y = pd.Series(
            0.08 + 0.04 * first - 0.01 * second,
            index=index,
            name=key.target_name,
        )
    elif family is ModelFamily.CLASSIFICATION:
        y = pd.Series(
            (np.arange(len(rows)) % 2).astype("int8"),
            index=index,
            name=key.target_name,
        )
    else:
        y = pd.Series(
            np.tile(np.array([0, 2, 5, 7], dtype=np.int8), len(dates)),
            index=index,
            name=TARGET_RELEVANCE_GRADE,
            dtype="int8",
        )
    cutoff = pd.Timestamp(dates[-1])
    weights = pd.Series(
        np.exp(-config.recency_decay_lambda * (cutoff - date_series).dt.days),
        index=index,
        name="sample_weight",
    )
    observations = ProductionObservationSet(
        refit_key=refit_key,
        key=key,
        feature_schema=schema,
        feature_reference=feature_reference,
        target_reference=target_reference,
        X=X,
        y=y,
        dates=date_series,
        symbols=symbol_series,
        label_end_dates=date_series.copy().rename("LabelEndDate"),
        sample_weight=weights,
        recency_decay_lambda=config.recency_decay_lambda,
        training_cutoff=cutoff,
    )
    specification = ProductionTrainingSpec(
        refit_key=refit_key,
        key=key,
        parameter_set=parameter_set,
        feature_schema=schema,
        feature_reference=feature_reference,
        target_reference=target_reference,
        model_target_name=observations.model_target_name,
        training_cutoff=cutoff,
        configuration_fingerprint=configuration_fingerprint(config),
    )
    return observations, specification


def test_quantile_refit_uses_all_mature_rows_and_round_trips(tmp_path) -> None:
    config = _config()
    observations, specification = _observation_and_spec(config, ModelFamily.QUANTILE)
    paths = Paths(project_root=tmp_path)
    result = ProductionQuantileRefitter(config, paths).refit(
        specification,
        observations,
        code_version="test-v1",
    )
    loaded = ProductionModelArtifactReader(paths).read(result.reference)
    ProductionCandidateAcceptanceGate._validate_quantile(
        loaded,
        observations.X,
    )

    assert result.report.mature_rows == len(observations)
    assert result.report.base_training_rows == len(observations)
    assert result.report.fit.validation_rows == 0
    assert "early_stopping_rounds" not in result.report.selected_parameters
    assert result.report.selected_parameters["n_estimators"] == 6
    assert not hasattr(result.reference.key, "fold_id")
    np.testing.assert_allclose(
        loaded.adapter.predict(observations.X),
        ProductionModelArtifactReader(paths)
        .read(result.reference)
        .adapter.predict(observations.X),
    )


def test_classifier_refit_is_temporally_isolated_calibrated_and_reloadable(
    tmp_path,
) -> None:
    config = _config()
    observations, specification = _observation_and_spec(
        config, ModelFamily.CLASSIFICATION
    )
    paths = Paths(project_root=tmp_path)
    result = ProductionClassifierRefitter(config, paths).refit(
        specification,
        observations,
        code_version="test-v1",
    )
    loaded = ProductionModelArtifactReader(paths).read(result.reference)
    ProductionCandidateAcceptanceGate._validate_classifier(
        loaded,
        observations.X,
    )

    assert result.report.base_training_rows == 9 * 4
    assert result.report.calibration_rows == 3 * 4
    assert result.report.base_training_rows + result.report.calibration_rows == len(
        observations
    )
    assert result.report.fit.validation_rows == 0
    assert result.report.calibration_split_fingerprint is not None
    assert result.report.calibration_observation_fingerprint is not None
    assert result.report.calibrator_fingerprint is not None
    assert result.report.base_training_end == pd.Timestamp("2024-01-09")
    assert result.report.calibration_start == pd.Timestamp("2024-01-10")
    assert result.report.calibration_end == pd.Timestamp("2024-01-12")
    assert loaded.calibrated_classifier is not None
    first = loaded.calibrated_classifier.predict_probability(observations.X)
    second = loaded.calibrated_classifier.predict_probability(observations.X)
    np.testing.assert_array_equal(first, second)
    assert np.isfinite(first).all()
    assert ((first >= 0.0) & (first <= 1.0)).all()


def test_calibration_labels_never_influence_base_classifier_fit(tmp_path) -> None:
    config = _config()
    observations, specification = _observation_and_spec(
        config, ModelFamily.CLASSIFICATION
    )
    changed_target = observations.y.copy()
    calibration_mask = observations.dates >= pd.Timestamp("2024-01-10")
    changed_target.loc[calibration_mask] = 1 - changed_target.loc[calibration_mask]
    changed = replace(observations, y=changed_target)
    first_paths = Paths(project_root=tmp_path / "first")
    second_paths = Paths(project_root=tmp_path / "second")
    first = ProductionClassifierRefitter(config, first_paths).refit(
        specification,
        observations,
        code_version="test-v1",
    )
    second = ProductionClassifierRefitter(config, second_paths).refit(
        specification,
        changed,
        code_version="test-v1",
    )
    first_loaded = ProductionModelArtifactReader(first_paths).read(first.reference)
    second_loaded = ProductionModelArtifactReader(second_paths).read(second.reference)

    np.testing.assert_array_equal(
        first_loaded.adapter.predict(observations.X),
        second_loaded.adapter.predict(observations.X),
    )
    assert (
        first.report.fit.training_fingerprint == second.report.fit.training_fingerprint
    )
    assert first.report.calibrator_fingerprint != second.report.calibrator_fingerprint


def test_ranker_refit_uses_complete_daily_groups_and_query_weights(tmp_path) -> None:
    config = _config()
    observations, specification = _observation_and_spec(config, ModelFamily.RANKING)
    paths = Paths(project_root=tmp_path)
    result = ProductionRankerRefitter(config, paths).refit(
        specification,
        observations,
        code_version="test-v1",
    )
    loaded = ProductionModelArtifactReader(paths).read(result.reference)
    ProductionCandidateAcceptanceGate._validate_ranker(
        loaded,
        observations.X,
    )

    assert result.report.ranking_groups == 12
    assert result.report.ranking_group_fingerprint is not None
    assert result.report.base_training_rows == len(observations)
    scores = loaded.adapter.predict(observations.X)
    assert scores.shape == (len(observations),)
    assert np.isfinite(scores).all()


def test_ranker_rejects_incomplete_group_and_out_of_range_grade(tmp_path) -> None:
    config = _config()
    observations, specification = _observation_and_spec(config, ModelFamily.RANKING)
    keep = observations.dates.ne(observations.dates.iloc[-1]) | observations.symbols.ne(
        "D"
    )
    positions = np.flatnonzero(keep.to_numpy())
    incomplete = replace(
        observations,
        X=observations.X.iloc[positions].reset_index(drop=True),
        y=observations.y.iloc[positions].reset_index(drop=True),
        dates=observations.dates.iloc[positions].reset_index(drop=True),
        symbols=observations.symbols.iloc[positions].reset_index(drop=True),
        label_end_dates=observations.label_end_dates.iloc[positions].reset_index(
            drop=True
        ),
        sample_weight=observations.sample_weight.iloc[positions].reset_index(drop=True),
    )
    refitter = ProductionRankerRefitter(config, Paths(project_root=tmp_path))
    with pytest.raises(ModelTrainingError, match="at least 4"):
        refitter.refit(specification, incomplete, code_version="test-v1")

    invalid_y = observations.y.copy()
    invalid_y.iloc[0] = 8
    invalid = replace(observations, y=invalid_y)
    with pytest.raises(ModelTrainingError, match=r"\[0, 7\]"):
        refitter.refit(specification, invalid, code_version="test-v1")


def test_production_artifacts_are_immutable_reusable_and_checksum_verified(
    tmp_path,
) -> None:
    config = _config()
    observations, specification = _observation_and_spec(config, ModelFamily.QUANTILE)
    paths = Paths(project_root=tmp_path)
    refitter = ProductionQuantileRefitter(config, paths)
    first = refitter.refit(specification, observations, code_version="test-v1")
    second = refitter.refit(specification, observations, code_version="test-v1")

    assert first.reference == second.reference
    assert first.reused is False
    assert second.reused is True
    manifest = first.reference.reference.resolve(paths.data_dir)
    persisted = first.reference.reference.load(paths.data_dir, verify_partitions=True)
    assert tuple(column.dtype for column in persisted.columns) == (
        specification.feature_schema.feature_dtypes
    )
    native = manifest.parent / "model.ubj"
    native.write_bytes(native.read_bytes() + b"corrupt")
    with pytest.raises(ArtifactContractError, match="checksum|size"):
        ProductionModelArtifactReader(paths).read(first.reference)


def test_refit_rejects_disconnected_specification_and_observations(tmp_path) -> None:
    config = _config()
    observations, specification = _observation_and_spec(config, ModelFamily.QUANTILE)
    wrong = replace(specification, training_cutoff="2024-01-11")
    with pytest.raises(ArtifactContractError, match="disconnected"):
        ProductionQuantileRefitter(config, Paths(project_root=tmp_path)).refit(
            wrong,
            observations,
            code_version="test-v1",
        )
    assert specification.key.target_name == TARGET_MAX_RETURN
    assert _key(config, ModelFamily.RANKING).target_name == TARGET_RELEVANCE
