from __future__ import annotations

from dataclasses import replace

import pytest

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_PRE_PEAK_DRAWDOWN,
)
from src.inference import DailyInferenceConfig, DailyInferenceOutputSchema
from src.models.contracts import ModelFamily
from src.targets import TargetConfig


def test_default_inference_policy_has_exact_two_horizon_coverage() -> None:
    config = DailyInferenceConfig()
    keys = config.expected_model_keys()

    assert config.horizons == (5, 10)
    assert config.quantiles == (0.1, 0.5, 0.9)
    assert config.strict_feature_isolation is True
    assert config.expected_models_per_horizon == 6
    assert len(keys) == 12
    for horizon in config.horizons:
        families = [key.family for key in keys if key.horizon == horizon]
        assert families.count(ModelFamily.QUANTILE) == 3
        assert families.count(ModelFamily.CLASSIFICATION) == 2
        assert families.count(ModelFamily.RANKING) == 1


def test_output_schema_is_wide_unique_and_stably_ordered() -> None:
    schema = DailyInferenceOutputSchema()

    assert schema.schema_version == "2"
    assert schema.columns[:3] == ("Date", "Symbol", "Horizon")
    assert len(schema.columns) == len(set(schema.columns))
    assert "MaximumReturnRawQ10" in schema.columns
    assert "MaximumReturnQ50" in schema.columns
    assert "ReturnAtLeast10PctCalibratedProbability" in schema.columns
    assert "RankingScore" in schema.columns
    assert "DailyRank" in schema.columns
    assert "RiskAdjustedForecastScore" in schema.columns
    assert "ChampionBundleId" in schema.columns
    assert "FeatureArtifactId" in schema.columns
    assert "InferenceConfigurationFingerprint" == schema.columns[-1]


def test_schema_v2_inference_policy_requires_four_quantile_models_per_horizon() -> None:
    target = TargetConfig(schema_version="2")
    config = DailyInferenceConfig.from_target_config(target)
    keys = config.expected_model_keys()

    assert config.target_schema_version == "2"
    assert config.expected_models_per_horizon == 7
    assert len(keys) == 14
    assert config.quantile_targets == (
        "Target_MaxReturn",
        TARGET_PRE_PEAK_DRAWDOWN,
        TARGET_MAX_ADVERSE_EXCURSION,
        "Target_TimeToPeak",
    )
    for horizon in config.horizons:
        families = [key.family for key in keys if key.horizon == horizon]
        assert families.count(ModelFamily.QUANTILE) == 4
        assert families.count(ModelFamily.CLASSIFICATION) == 2
        assert families.count(ModelFamily.RANKING) == 1
    assert config.output.schema_version == "3"
    assert "PrePeakDrawdownQ50" in config.output.columns
    assert "MaximumAdverseExcursionQ50" in config.output.columns
    assert (
        "MaxAdverseExcursionAtMost5PctCalibratedProbability"
        in config.output.columns
    )
    assert "PrePeakDrawdownModelArtifactId" in config.output.columns
    assert "MaximumAdverseExcursionModelArtifactId" in config.output.columns
    assert "MaxAdverseExcursionClassifierModelArtifactId" in config.output.columns


def test_inference_configuration_rejects_cross_schema_target_routes() -> None:
    with pytest.raises(ValueError, match="4 unique non-blank names"):
        DailyInferenceConfig(
            target_schema_version="2",
            quantile_targets=(
                "Target_MaxReturn",
                "Target_MaxDrawdown",
                "Target_TimeToPeak",
            ),
        )


def test_target_derived_inference_preserves_custom_threshold_identities() -> None:
    config = DailyInferenceConfig.from_target_config(
        TargetConfig(
            horizons=(10,),
            schema_version="2",
            return_threshold=0.15,
            maximum_drawdown_threshold=0.075,
        )
    )

    assert config.classification_targets == (
        "Target_ReturnAtLeast15Pct",
        "Target_MaxAdverseExcursionAtMost7p5Pct",
    )
    assert "ReturnAtLeast15PctCalibratedProbability" in config.output.columns
    assert (
        "MaxAdverseExcursionAtMost7p5PctCalibratedProbability"
        in config.output.columns
    )


def test_configuration_fingerprint_is_stable_and_policy_sensitive() -> None:
    baseline = DailyInferenceConfig()
    changed = replace(baseline, missing_value_policy="reject")

    assert (
        baseline.configuration_fingerprint
        == DailyInferenceConfig().configuration_fingerprint
    )
    assert baseline.configuration_fingerprint != changed.configuration_fingerprint


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"horizons": (10, 5)}, "horizons"),
        ({"quantiles": (0.1, 0.9)}, "Q10"),
        ({"risk_score_epsilon": 0.0}, "epsilon"),
        ({"feature_dtype_policy": "coerce"}, "feature_dtype_policy"),
        ({"date_selection_policy": "latest"}, "date_selection_policy"),
        ({"ranking_tie_method": "arbitrary"}, "ranking_tie_method"),
    ],
)
def test_inference_policy_rejects_ambiguous_or_unsafe_values(changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        DailyInferenceConfig(**changes)


def test_inference_policy_requires_boolean_strict_isolation() -> None:
    with pytest.raises(TypeError, match="strict_feature_isolation"):
        DailyInferenceConfig(strict_feature_isolation=1)  # type: ignore[arg-type]


def test_coordinator_rejects_training_configuration() -> None:
    from src.inference import DailyInferenceCoordinator
    from src.refit import ProductionRefitConfig

    with pytest.raises(TypeError, match="DailyInferenceConfig"):
        DailyInferenceCoordinator(config=ProductionRefitConfig())  # type: ignore[arg-type]
