"""Characterization tests for schema-v3 daily inference coverage."""

from src.inference import DailyInferenceConfig


def test_schema_v3_inference_has_five_models_and_no_removed_forecasts() -> None:
    config = DailyInferenceConfig(
        horizons=(5, 10),
        target_schema_version="3",
    )

    assert config.expected_models_per_horizon == 5
    assert config.output.schema_version == "4"
    assert config.quantile_targets == (
        "Target_MaxReturn",
        "Target_MaxAdverseExcursion",
    )
    assert config.classification_targets == (
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
    )
    assert len(config.expected_model_keys()) == 10
    assert not any("PrePeakDrawdown" in name for name in config.output.columns)
    assert not any("TimeToPeak" in name for name in config.output.columns)
    assert "MaximumAdverseExcursionQ50" in config.output.columns
    assert "MaximumAdverseExcursionModelArtifactId" in config.output.columns
