"""Focused tests for model configuration and identity contracts."""

from __future__ import annotations

from dataclasses import replace

import pytest

from config.constants import TARGET_MAX_RETURN, TARGET_RELEVANCE
from config.paths import Paths
from config.settings import Settings
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.models import (
    ClassifierModelConfig,
    IsotonicCalibrationConfig,
    JointQuantileModelConfig,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    ModelTrainingPlan,
    ModelTrainingSpec,
    RankingModelConfig,
    XGBoostConfig,
)
from src.targets import TARGET_RELEVANCE_GRADE


def _reference(
    stage: ArtifactStage,
    name: str,
    marker: str,
) -> ArtifactReference:
    digest = marker * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _key(
    family: ModelFamily = ModelFamily.QUANTILE,
) -> ModelKey:
    if family is ModelFamily.RANKING:
        return ModelKey(
            ModelStage.STAGE_B,
            family,
            TARGET_RELEVANCE,
            5,
            0,
        )
    return ModelKey(
        ModelStage.STAGE_A,
        family,
        TARGET_MAX_RETURN,
        5,
        0,
        quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
    )


def _spec(
    key: ModelKey | None = None,
    *,
    dataset_marker: str = "1",
) -> ModelTrainingSpec:
    model_key = key or _key()
    target = (
        TARGET_RELEVANCE_GRADE
        if model_key.family is ModelFamily.RANKING
        else model_key.target_name
    )
    return ModelTrainingSpec(
        key=model_key,
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            (
                f"model_dataset:{model_key.target_name}:"
                f"h{model_key.horizon}:f{model_key.fold_id}"
            ),
            dataset_marker,
        ),
        selection_reference=_reference(
            ArtifactStage.FEATURES,
            f"supervised_selection:{model_key.target_name}-h5-f0",
            "2",
        ),
        dataset_fingerprint="3" * 64,
        configuration_fingerprint="4" * 64,
        feature_columns=("FeatureA", "FeatureB"),
        model_target_name=target,
        training_cutoff="2024-12-30",
    )


def test_joint_quantile_configuration_emits_one_multi_quantile_objective() -> None:
    config = JointQuantileModelConfig(quantiles=(0.1, 0.5, 0.9))

    parameters = config.estimator_parameters()

    assert config.objective == "reg:quantileerror"
    assert parameters["quantile_alpha"] == (0.1, 0.5, 0.9)
    assert parameters["tree_method"] == "hist"
    assert parameters["objective"] == "reg:quantileerror"


@pytest.mark.parametrize(
    "quantiles",
    [(), (0.5,), (0.5, 0.1), (0.1, 0.1), (0.0, 0.5), (0.5, 1.0)],
)
def test_joint_quantile_configuration_rejects_invalid_levels(quantiles) -> None:
    with pytest.raises(ValueError):
        JointQuantileModelConfig(quantiles=quantiles)


def test_xgboost_configuration_rejects_unsafe_runtime_values() -> None:
    with pytest.raises(ValueError, match="n_jobs"):
        XGBoostConfig(n_jobs=0)
    with pytest.raises(ValueError, match="subsample"):
        XGBoostConfig(subsample=0.0)
    with pytest.raises(ValueError, match="device"):
        XGBoostConfig(device="metal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tree_method"):
        XGBoostConfig(tree_method="exact")  # type: ignore[arg-type]


def test_family_configs_own_non_overridable_objectives() -> None:
    classifier = ClassifierModelConfig()
    ranking = RankingModelConfig(top_k=10)

    assert classifier.estimator_parameters()["objective"] == "binary:logistic"
    assert classifier.calibration.method == "isotonic"
    assert ranking.estimator_parameters()["objective"] == "rank:ndcg"
    assert ranking.estimator_parameters()["eval_metric"] == "ndcg@10"
    assert ranking.estimator_parameters()["ndcg_exp_gain"] is True


def test_ranking_grade_contract_controls_xgboost_gain_policy() -> None:
    compact = RankingModelConfig(maximum_relevance_grade=7)
    extended = RankingModelConfig(maximum_relevance_grade=199)

    assert compact.exponential_gain is True
    assert compact.estimator_parameters()["ndcg_exp_gain"] is True
    assert extended.exponential_gain is False
    assert extended.estimator_parameters()["ndcg_exp_gain"] is False
    with pytest.raises(ValueError, match="maximum_relevance_grade"):
        RankingModelConfig(maximum_relevance_grade=0)


def test_isotonic_configuration_requires_sufficient_class_counts() -> None:
    with pytest.raises(ValueError, match="minimum_samples"):
        IsotonicCalibrationConfig(
            minimum_samples=50,
            minimum_positives=30,
            minimum_negatives=30,
        )


def test_training_configuration_is_derived_from_settings(tmp_path) -> None:
    settings = Settings(
        random_state=17,
        quantiles=(0.1, 0.5, 0.9),
        top_k=7,
        n_jobs=3,
        paths=Paths(project_root=tmp_path),
    )

    config = ModelTrainingConfig.from_settings(
        settings,
        relevance_grade_count=8,
        max_workers=2,
    )

    assert config.quantile.quantiles == settings.quantiles
    assert config.quantile.booster.random_state == 17
    assert config.classifier.booster.n_jobs == 3
    assert config.ranking.top_k == 7
    assert config.ranking.maximum_relevance_grade == 7
    assert config.max_workers == 2


def test_joint_quantile_model_key_represents_all_levels() -> None:
    key = _key()
    equivalent = _key()

    assert key.quantiles == (0.1, 0.5, 0.9)
    assert key.dataset_key.target_name == TARGET_MAX_RETURN
    assert "q0.1-0.5-0.9" in key.name
    assert key.data_fingerprint == equivalent.data_fingerprint


@pytest.mark.parametrize(
    "key",
    [
        lambda: ModelKey(
            ModelStage.STAGE_B,
            ModelFamily.QUANTILE,
            TARGET_MAX_RETURN,
            5,
            0,
            quantiles=(0.1, 0.5, 0.9),
        ),
        lambda: ModelKey(
            ModelStage.STAGE_A,
            ModelFamily.CLASSIFICATION,
            TARGET_MAX_RETURN,
            5,
            0,
            quantiles=(0.1, 0.5),
        ),
        lambda: ModelKey(
            ModelStage.STAGE_B,
            ModelFamily.RANKING,
            TARGET_MAX_RETURN,
            5,
            0,
        ),
    ],
)
def test_model_key_rejects_invalid_family_identity(key) -> None:
    with pytest.raises(ValueError):
        key()


def test_training_spec_links_dataset_selection_and_configuration() -> None:
    spec = _spec()
    repeated = _spec()

    assert spec.key.dataset_key.target_name == TARGET_MAX_RETURN
    assert spec.model_target_name == TARGET_MAX_RETURN
    assert spec.feature_columns == ("FeatureA", "FeatureB")
    assert len(spec.data_fingerprint) == 64
    assert spec.data_fingerprint == repeated.data_fingerprint


def test_ranking_training_spec_uses_relevance_grade_as_model_target() -> None:
    spec = _spec(_key(ModelFamily.RANKING))

    assert spec.key.target_name == TARGET_RELEVANCE
    assert spec.model_target_name == TARGET_RELEVANCE_GRADE


def test_training_spec_rejects_mismatched_dataset_and_feature_identity() -> None:
    valid = _spec()
    wrong_dataset = _reference(
        ArtifactStage.DATASETS,
        "model_dataset:OtherTarget:h5:f0",
        "5",
    )

    with pytest.raises(ValueError, match="dataset_reference"):
        replace(valid, dataset_reference=wrong_dataset)
    with pytest.raises(ValueError, match="feature_columns"):
        replace(valid, feature_columns=("FeatureA", " FeatureA "))
    with pytest.raises(ValueError, match="model_target_name"):
        replace(valid, model_target_name="OtherTarget")


def test_training_plan_orders_specs_and_rejects_duplicate_model_keys() -> None:
    fold_one_key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        1,
        quantiles=(0.1, 0.5, 0.9),
    )
    fold_one = _spec(fold_one_key, dataset_marker="5")
    fold_zero = _spec()

    plan = ModelTrainingPlan((fold_one, fold_zero))

    assert tuple(spec.key.fold_id for spec in plan.specifications) == (0, 1)
    assert len(plan.data_fingerprint) == 64
    with pytest.raises(ValueError, match="duplicate"):
        ModelTrainingPlan((fold_zero, fold_zero))
