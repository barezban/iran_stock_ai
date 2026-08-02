"""Focused tests for feature configuration and registry integration."""

from __future__ import annotations

import pandas as pd
import pytest

from config.feature_registry import (
    FEATURE_GROUP_NAMES,
    FEATURE_GROUPS,
    FeatureSettings,
)
from config.settings import Settings
from src.core.exceptions import FeatureGenerationError
from src.features.base import BaseFeatureGenerator, FeatureMetadata
from src.features.pipeline import FeaturePipeline
from src.features.registry import FeatureRegistry


class DummyFeature(BaseFeatureGenerator):
    """Small generator used to verify configuration routing."""

    def __init__(self, category: str, name: str = "dummy") -> None:
        super().__init__(FeatureMetadata(name=name, category=category))
        self.executed = False

    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        self.executed = True
        result = df.copy()
        self.add_feature(
            result,
            f"{self.category}_dummy",
            pd.Series(1.0, index=result.index),
        )
        return result


class FailingFeature(DummyFeature):
    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        raise ValueError("indicator failed")


def test_all_declared_groups_are_enabled_by_default() -> None:
    settings = FeatureSettings()

    assert settings.enabled_groups == frozenset(FEATURE_GROUP_NAMES)
    assert all(FEATURE_GROUPS.values())


def test_feature_mapping_can_disable_selected_groups() -> None:
    settings = FeatureSettings.from_mapping(
        {"volume": False, "Price Action": False}
    )

    assert not settings.is_enabled("volume")
    assert not settings.is_enabled("price_action")
    assert settings.is_enabled("momentum")


def test_unknown_feature_group_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown feature groups: future_data"):
        FeatureSettings(frozenset({"future_data"}))


def test_non_boolean_mapping_value_is_rejected() -> None:
    with pytest.raises(TypeError, match="must be boolean"):
        FeatureSettings.from_mapping({"volume": 1})  # type: ignore[arg-type]


def test_environment_selects_enabled_feature_groups() -> None:
    settings = Settings.from_env(
        {"IRAN_STOCK_AI_FEATURE_GROUPS": "price_action, volume"}
    )

    assert settings.features.enabled_groups == frozenset(
        {"price_action", "volume"}
    )


def test_registry_does_not_register_disabled_generator() -> None:
    registry = FeatureRegistry(
        FeatureSettings(frozenset({"price_action"}))
    )
    disabled = DummyFeature(category="Volume")

    registered = registry.register(disabled)

    assert registered is False
    assert len(registry) == 0
    assert not disabled.executed


def test_pipeline_uses_feature_settings_during_registration() -> None:
    pipeline = FeaturePipeline(
        feature_settings=FeatureSettings(frozenset({"price_action"}))
    )
    enabled = DummyFeature(category="Price Action", name="enabled")
    disabled = DummyFeature(category="volume", name="disabled")

    pipeline.add(enabled)
    pipeline.add(disabled)

    assert pipeline.feature_generators == ["enabled"]
    assert pipeline.total_feature_groups == 1
    assert not disabled.executed


def test_pipeline_executes_only_enabled_groups() -> None:
    pipeline = FeaturePipeline(
        feature_settings=FeatureSettings(frozenset({"price_action"}))
    )
    enabled = DummyFeature(category="price_action", name="enabled")
    disabled = DummyFeature(category="volume", name="disabled")
    pipeline.add(enabled)
    pipeline.add(disabled)
    frame = pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5]}
    )

    result = pipeline.transform(frame)

    assert enabled.executed
    assert not disabled.executed
    assert "price_action_dummy" in result.dataframe
    assert "volume_dummy" not in result.dataframe
    assert result.feature_groups == {"price_action": ["price_action_dummy"]}


def test_pipeline_wraps_generator_failure_in_domain_error() -> None:
    pipeline = FeaturePipeline()
    pipeline.add(FailingFeature(category="price_action", name="failure"))
    frame = pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5]}
    )

    with pytest.raises(FeatureGenerationError, match="'failure' failed") as captured:
        pipeline.transform(frame)

    assert isinstance(captured.value.__cause__, ValueError)
