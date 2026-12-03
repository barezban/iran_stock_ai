"""Focused tests for production-refit configuration and identity contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from config.constants import TARGET_MAX_RETURN, TARGET_RELEVANCE
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.provenance import configuration_fingerprint
from src.refit import (
    FrozenFeatureSchema,
    ProductionCalibrationSplitConfig,
    ProductionFeatureSchemaConfig,
    ProductionModelKey,
    ProductionModelReference,
    ProductionParameterSelectionConfig,
    ProductionRefitConfig,
    ProductionRefitKey,
    ProductionRefitPlan,
    ProductionRefitRun,
    ProductionTrainingSpec,
    SelectedParameterSet,
)
from src.models import ModelFamily, ModelTrainingConfig, RankingModelConfig
from src.targets import TARGET_RELEVANCE_GRADE, TargetConfig, TargetDatasetReference


def _artifact(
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


def _target_reference(marker: str = "b") -> TargetDatasetReference:
    digest = marker * 64
    return TargetDatasetReference(
        dataset_id=digest,
        dataset_name="canonical-targets",
        manifest_path=f"targets/canonical-targets/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
        data_fingerprint=digest,
    )


def _model_key(
    family: ModelFamily = ModelFamily.QUANTILE,
    *,
    target_name: str | None = None,
) -> ProductionModelKey:
    target = target_name or (
        TARGET_RELEVANCE if family is ModelFamily.RANKING else TARGET_MAX_RETURN
    )
    return ProductionModelKey(
        family=family,
        target_name=target,
        horizon=5,
        quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
    )


def _refit_key() -> ProductionRefitKey:
    return ProductionRefitKey(
        as_of_date="2025-08-30",
        feature_artifact_id="a" * 64,
        target_dataset_id="b" * 64,
        configuration_fingerprint="c" * 64,
    )


def _parameter_set(key: ProductionModelKey) -> SelectedParameterSet:
    return SelectedParameterSet(
        key=key,
        parameters={
            "n_estimators": 250,
            "objective": "reg:quantileerror",
            "quantile_alpha": (0.1, 0.5, 0.9),
        },
        source_model_references=(
            _artifact(ArtifactStage.MODELS, "trained_model:fold-0", "1"),
            _artifact(ArtifactStage.MODELS, "trained_model:fold-1", "2"),
        ),
        source_fold_ids=(0, 1),
        selection_metric="mean_pinball_loss",
        configuration_fingerprint="d" * 64,
    )


def _feature_schema(key: ProductionModelKey) -> FrozenFeatureSchema:
    return FrozenFeatureSchema(
        key=key,
        feature_columns=("FeatureA", "FeatureB"),
        feature_dtypes=("float64", "float64"),
        source_selection_references=(
            _artifact(
                ArtifactStage.FEATURES,
                "supervised_selection:fold-0",
                "3",
            ),
            _artifact(
                ArtifactStage.FEATURES,
                "supervised_selection:fold-1",
                "4",
            ),
        ),
        source_fold_ids=(0, 1),
        configuration_fingerprint="e" * 64,
    )


def _training_spec(
    key: ProductionModelKey,
    *,
    refit_key: ProductionRefitKey | None = None,
) -> ProductionTrainingSpec:
    refit = refit_key or _refit_key()
    return ProductionTrainingSpec(
        refit_key=refit,
        key=key,
        parameter_set=_parameter_set(key),
        feature_schema=_feature_schema(key),
        feature_reference=_artifact(
            ArtifactStage.FEATURES,
            "cross_sectional:market",
            "a",
        ),
        target_reference=_target_reference(),
        model_target_name=(
            TARGET_RELEVANCE_GRADE
            if key.family is ModelFamily.RANKING
            else key.target_name
        ),
        training_cutoff="2025-08-29",
        configuration_fingerprint="f" * 64,
    )


def _production_reference(
    spec: ProductionTrainingSpec,
) -> ProductionModelReference:
    return ProductionModelReference(
        refit_key=spec.refit_key,
        key=spec.key,
        reference=_artifact(
            ArtifactStage.MODELS,
            f"production_model:{spec.key.name}",
            "5",
        ),
        training_spec_fingerprint=spec.data_fingerprint,
        parameter_fingerprint=spec.parameter_set.data_fingerprint,
        feature_schema_fingerprint=spec.feature_schema.data_fingerprint,
        training_cutoff=spec.training_cutoff,
    )


def test_default_refit_configuration_defines_exact_bundle_coverage() -> None:
    config = ProductionRefitConfig()
    keys = config.expected_model_keys()

    assert config.horizons == (5, 10)
    assert len(keys) == 12
    for horizon in config.horizons:
        horizon_keys = tuple(key for key in keys if key.horizon == horizon)
        assert len(horizon_keys) == 6
        assert sum(key.family is ModelFamily.QUANTILE for key in horizon_keys) == 3
        assert (
            sum(key.family is ModelFamily.CLASSIFICATION for key in horizon_keys) == 2
        )
        assert sum(key.family is ModelFamily.RANKING for key in horizon_keys) == 1
    assert len(configuration_fingerprint(config)) == 64


def test_custom_target_configuration_propagates_horizons_and_grade_count() -> None:
    target = TargetConfig(horizons=(10,), relevance_grade_count=8)

    config = ProductionRefitConfig.from_target_config(target)

    assert config.horizons == (10,)
    assert config.model.ranking.maximum_relevance_grade == 7
    assert len(config.expected_model_keys()) == 6


def test_schema_v2_refit_configuration_expands_exact_bundle_coverage() -> None:
    target = TargetConfig(horizons=(5, 10), schema_version="2")

    config = ProductionRefitConfig.from_target_config(target)
    keys = config.expected_model_keys()

    assert len(keys) == 14
    for horizon in config.horizons:
        horizon_keys = tuple(key for key in keys if key.horizon == horizon)
        assert len(horizon_keys) == 7
        assert sum(key.family is ModelFamily.QUANTILE for key in horizon_keys) == 4
        assert (
            sum(key.family is ModelFamily.CLASSIFICATION for key in horizon_keys) == 2
        )
        assert sum(key.family is ModelFamily.RANKING for key in horizon_keys) == 1


def test_schema_v3_refit_configuration_uses_two_quantiles_and_no_time_target() -> None:
    target = TargetConfig(
        horizons=(5, 10),
        schema_version="3",
        relevance_formula_version="3",
    )

    config = ProductionRefitConfig.from_target_config(target)
    keys = config.expected_model_keys()

    assert len(keys) == 10
    assert config.quantile_targets == (
        "Target_MaxReturn",
        "Target_MaxAdverseExcursion",
    )
    assert "Target_TimeToPeak" not in {key.target_name for key in keys}
    for horizon in config.horizons:
        horizon_keys = tuple(key for key in keys if key.horizon == horizon)
        assert len(horizon_keys) == 5
        assert sum(key.family is ModelFamily.QUANTILE for key in horizon_keys) == 2
        assert sum(key.family is ModelFamily.CLASSIFICATION for key in horizon_keys) == 2
        assert sum(key.family is ModelFamily.RANKING for key in horizon_keys) == 1


def test_refit_configuration_rejects_inconsistent_ranking_grade_contract() -> None:
    with pytest.raises(ValueError, match="maximum_relevance_grade"):
        ProductionRefitConfig(
            target=TargetConfig(relevance_grade_count=8),
            model=ModelTrainingConfig(
                ranking=RankingModelConfig(maximum_relevance_grade=31)
            ),
        )


def test_nested_refit_configuration_validates_operational_boundaries() -> None:
    with pytest.raises(ValueError, match="minimum_features"):
        ProductionFeatureSchemaConfig(minimum_features=5, maximum_features=4)
    with pytest.raises(ValueError, match="minimum_calibration_dates"):
        ProductionCalibrationSplitConfig(
            calibration_dates=20,
            minimum_calibration_dates=21,
        )
    with pytest.raises(ValueError, match="validation_metrics"):
        ProductionParameterSelectionConfig(validation_metrics={"quantile": "loss"})


def test_production_model_key_has_no_fold_and_is_deterministic() -> None:
    key = _model_key()

    assert not hasattr(key, "fold_id")
    assert "-f" not in key.name
    assert key.stage.value == "stage_a"
    assert key == _model_key()
    assert key.data_fingerprint == _model_key().data_fingerprint


def test_production_model_key_enforces_family_contracts() -> None:
    with pytest.raises(ValueError, match="Only quantile"):
        ProductionModelKey(
            family=ModelFamily.CLASSIFICATION,
            target_name=TARGET_MAX_RETURN,
            horizon=5,
            quantiles=(0.1, 0.9),
        )
    with pytest.raises(ValueError, match="Target_Relevance"):
        ProductionModelKey(
            family=ModelFamily.RANKING,
            target_name=TARGET_MAX_RETURN,
            horizon=5,
        )


def test_refit_key_binds_as_of_date_and_canonical_generations() -> None:
    key = _refit_key()

    assert key.as_of_date.isoformat() == "2025-08-30T00:00:00"
    assert key.name.startswith("production-refit-2025-08-30-")
    with pytest.raises(ValueError, match="normalized"):
        replace(key, as_of_date="2025-08-30 12:00:00")


def test_selected_parameters_are_immutable_and_fold_aligned() -> None:
    parameters = _parameter_set(_model_key())

    assert parameters.parameters["n_estimators"] == 250
    with pytest.raises(TypeError):
        parameters.parameters["n_estimators"] = 5  # type: ignore[index]
    with pytest.raises(ValueError, match="source_fold_ids"):
        replace(parameters, source_fold_ids=(0,))
    with pytest.raises(ValueError, match="n_estimators"):
        replace(parameters, parameters={"learning_rate": 0.1})


def test_frozen_schema_preserves_exact_feature_order_and_sources() -> None:
    schema = _feature_schema(_model_key())

    assert schema.feature_columns == ("FeatureA", "FeatureB")
    assert schema.feature_dtypes == ("float64", "float64")
    with pytest.raises(ValueError, match="feature_columns"):
        replace(schema, feature_columns=("FeatureA", "FeatureA"))
    with pytest.raises(ValueError, match="feature_dtypes"):
        replace(schema, feature_dtypes=("float64",))
    with pytest.raises(ValueError, match="numeric or boolean"):
        replace(schema, feature_dtypes=("float64", "object"))
    assert (
        replace(schema, feature_dtypes=("float32", "float64")).data_fingerprint
        != schema.data_fingerprint
    )
    with pytest.raises(ValueError, match="source_fold_ids"):
        replace(schema, source_fold_ids=(1, 0))


def test_training_spec_requires_matching_keys_and_canonical_lineage() -> None:
    key = _model_key()
    spec = _training_spec(key)

    assert spec.parameter_set.key == key
    assert spec.feature_schema.key == key
    assert spec.feature_reference.artifact_id == spec.refit_key.feature_artifact_id
    assert spec.target_reference.dataset_id == spec.refit_key.target_dataset_id

    other_key = replace(key, horizon=10)
    with pytest.raises(ValueError, match="parameter_set"):
        replace(spec, key=other_key)
    with pytest.raises(ValueError, match="training_cutoff"):
        replace(spec, training_cutoff="2025-08-31")


def test_ranking_training_spec_uses_relevance_grade_label() -> None:
    spec = _training_spec(_model_key(ModelFamily.RANKING))

    assert spec.model_target_name == TARGET_RELEVANCE_GRADE
    with pytest.raises(ValueError, match="model_target_name"):
        replace(spec, model_target_name=TARGET_RELEVANCE)


def test_refit_plan_rejects_partial_or_duplicate_coverage() -> None:
    first = _training_spec(_model_key())
    second_key = replace(first.key, horizon=10)
    second = _training_spec(second_key, refit_key=first.refit_key)
    plan = ProductionRefitPlan(
        refit_key=first.refit_key,
        specifications=(second, first),
        required_keys=(first.key, second.key),
    )

    assert tuple(value.key for value in plan.specifications) == plan.required_keys
    with pytest.raises(ValueError, match="exactly cover"):
        replace(plan, specifications=(first,))
    with pytest.raises(ValueError, match="exactly cover"):
        replace(plan, required_keys=(first.key, first.key))


def test_refit_run_requires_complete_model_coverage_and_evaluation_lineage() -> None:
    spec = _training_spec(_model_key())
    model = _production_reference(spec)
    evaluation = _artifact(
        ArtifactStage.EVALUATION,
        "model_evaluation_run",
        "6",
    )
    run = ProductionRefitRun(
        refit_key=spec.refit_key,
        references=(model,),
        required_keys=(spec.key,),
        plan_fingerprint="7" * 64,
        configuration_fingerprint="8" * 64,
        evaluation_reference=evaluation,
    )

    assert run.references == (model,)
    assert run.evaluation_reference == evaluation
    with pytest.raises(ValueError, match="exactly cover"):
        replace(run, required_keys=(replace(spec.key, horizon=10),))
    with pytest.raises(ValueError, match="evaluation_reference"):
        replace(
            run,
            evaluation_reference=_artifact(
                ArtifactStage.BACKTEST,
                "portfolio_backtest",
                "9",
            ),
        )


def test_production_model_reference_rejects_fold_artifact_names() -> None:
    spec = _training_spec(_model_key())
    reference = _production_reference(spec)

    assert reference.key == spec.key
    with pytest.raises(ValueError, match="production model"):
        replace(
            reference,
            reference=_artifact(
                ArtifactStage.MODELS,
                f"trained_model:{spec.key.name}",
                "0",
            ),
        )


def test_target_reference_paths_remain_relative() -> None:
    reference = _target_reference()

    assert not Path(reference.manifest_path).is_absolute()
