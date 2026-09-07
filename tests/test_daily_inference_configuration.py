from __future__ import annotations

from dataclasses import replace

import pytest

from src.inference import DailyInferenceConfig, DailyInferenceOutputSchema
from src.models.contracts import ModelFamily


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
