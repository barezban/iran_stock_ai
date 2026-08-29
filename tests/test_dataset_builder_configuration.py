"""Tests for dataset-builder configuration contracts."""

from __future__ import annotations

import pytest

from config.paths import Paths
from config.settings import Settings
from src.dataset_builder import DatasetBuilderConfig


def test_defaults_define_expanding_leakage_safe_policy() -> None:
    config = DatasetBuilderConfig()

    assert config.horizons == (5, 10)
    assert config.initial_train_years == 6
    assert config.validation_years == 1
    assert config.test_years == 1
    assert config.step_years == 1
    assert config.embargo_sessions == 0
    assert config.minimum_ranking_group_size == 2
    assert config.recency_half_life_years == pytest.approx(3.0)
    assert config.recency_weighting_enabled is True
    assert config.purge_overlapping_labels is True
    assert config.feature_columns is None
    assert config.require_complete_feature_coverage is True
    assert config.allow_partial_final_test is False
    assert config.max_folds is None


def test_from_settings_uses_application_horizons_and_windows(tmp_path) -> None:
    settings = Settings(
        forecast_horizons=(3, 7),
        train_years=4,
        validation_years=2,
        test_years=1,
        paths=Paths(project_root=tmp_path),
    )

    config = DatasetBuilderConfig.from_settings(
        settings,
        step_years=2,
        embargo_sessions=3,
    )

    assert config.horizons == (3, 7)
    assert config.initial_train_years == 4
    assert config.validation_years == 2
    assert config.test_years == 1
    assert config.step_years == 2
    assert config.embargo_sessions == 3


def test_from_settings_defaults_step_to_test_window(tmp_path) -> None:
    settings = Settings(
        test_years=2,
        paths=Paths(project_root=tmp_path),
    )

    config = DatasetBuilderConfig.from_settings(settings)

    assert config.step_years == 2


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"horizons": ()}, ValueError),
        ({"horizons": (5, 5)}, ValueError),
        ({"horizons": (10, 5)}, ValueError),
        ({"horizons": (True,)}, TypeError),
        ({"initial_train_years": 0}, ValueError),
        ({"validation_years": -1}, ValueError),
        ({"test_years": 1.5}, TypeError),
        ({"step_years": 0}, ValueError),
        ({"embargo_sessions": -1}, ValueError),
        ({"minimum_ranking_group_size": 1}, ValueError),
        ({"recency_half_life_years": 0.0}, ValueError),
        ({"recency_half_life_years": float("nan")}, ValueError),
        ({"recency_half_life_years": True}, TypeError),
        ({"drop_rows_with_missing_features": 1}, TypeError),
        ({"require_all_feature_symbols": 0}, TypeError),
        ({"require_complete_feature_coverage": 0}, TypeError),
        ({"allow_partial_final_test": 0}, TypeError),
        ({"max_folds": 0}, ValueError),
        ({"max_folds": True}, TypeError),
    ],
)
def test_rejects_invalid_scalar_configuration(kwargs, error) -> None:
    with pytest.raises(error):
        DatasetBuilderConfig(**kwargs)


def test_feature_column_selection_is_normalized_and_validated() -> None:
    config = DatasetBuilderConfig(feature_columns=(" ROC5 ", "ATR14"))

    assert config.feature_columns == ("ROC5", "ATR14")

    with pytest.raises(ValueError, match="duplicates"):
        DatasetBuilderConfig(feature_columns=("ROC5", "ROC5"))
    with pytest.raises(ValueError, match="target or label-audit"):
        DatasetBuilderConfig(feature_columns=("ROC5", "Target_MaxReturn"))
    with pytest.raises(ValueError, match="target or label-audit"):
        DatasetBuilderConfig(feature_columns=("LabelEndDate",))
    with pytest.raises(TypeError, match="tuple"):
        DatasetBuilderConfig(feature_columns="ROC5")  # type: ignore[arg-type]


def test_recency_weighting_can_be_disabled_explicitly() -> None:
    config = DatasetBuilderConfig(recency_half_life_years=None)

    assert config.recency_weighting_enabled is False


def test_from_settings_rejects_wrong_type_and_protected_overrides(tmp_path) -> None:
    settings = Settings(paths=Paths(project_root=tmp_path))

    with pytest.raises(TypeError, match="Settings"):
        DatasetBuilderConfig.from_settings(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cannot be overridden"):
        DatasetBuilderConfig.from_settings(settings, horizons=(2,))
