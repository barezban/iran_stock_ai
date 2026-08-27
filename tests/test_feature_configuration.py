"""Focused tests for feature configuration and registry integration."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
import warnings

import numpy as np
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
from src.features.candlestick import CandlestickConfig, CandlestickFeatures
from src.features.cross_sectional import CrossSectionalConfig
from src.features.consecutive import ConsecutiveFeatures
from src.features.expansion_contraction import (
    ExpansionContractionConfig,
    ExpansionContractionFeatures,
)
from src.features.gap import GapFeatures
from src.features.ichimoku import IchimokuConfig, IchimokuFeatures
from src.features.market_context import MarketContextConfig, MarketContextFeatures
from src.features.pipeline import FeaturePipeline
from src.features.price_action import PriceActionConfig, PriceActionFeatures
from src.features.registry import FeatureRegistry
from src.features.rolling_position import RollingPositionConfig, RollingPositionFeatures
from src.features.statistical import StatisticalConfig, StatisticalFeatures
from src.features.swing_structure import SwingStructureConfig, SwingStructureFeatures
from src.features.time_features import TimeFeaturesConfig
from src.features.trend import TrendConfig, TrendFeatures


SPLIT_PRICE_ACTION_GROUPS = (
    "consecutive",
    "statistical",
    "expansion_contraction",
    "gap",
    "rolling_position",
    "swing_structure",
)


class DummyFeature(BaseFeatureGenerator):
    """Small generator used to verify configuration routing."""

    def __init__(self, category: str, name: str = "dummy") -> None:
        super().__init__(FeatureMetadata(name=name, category=category))
        self.executed = False

    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        self.executed = True
        result = df.copy()
        self._add_feature(
            result,
            f"{self.category}_dummy",
            pd.Series(1.0, index=result.index),
        )
        return result


class FailingFeature(DummyFeature):
    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        raise ValueError("indicator failed")


class PolicyFeature(BaseFeatureGenerator):
    def __init__(self, config: CandlestickConfig) -> None:
        self.config = config
        super().__init__(
            FeatureMetadata(name="policy", category="price_action"),
            configuration=config,
        )

    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        if not self.enabled:
            return self.disabled_frame(df)
        result = df.copy()
        result["ConfiguredFloat"] = pd.Series(1.25, index=df.index, dtype="float64")
        return result


def test_all_declared_groups_are_enabled_by_default() -> None:
    settings = FeatureSettings()

    assert settings.enabled_groups == frozenset(FEATURE_GROUP_NAMES)
    assert all(FEATURE_GROUPS.values())


def test_split_price_action_groups_are_declared_and_enabled() -> None:
    settings = FeatureSettings()

    assert set(SPLIT_PRICE_ACTION_GROUPS).issubset(FEATURE_GROUP_NAMES)
    assert all(settings.is_enabled(group) for group in SPLIT_PRICE_ACTION_GROUPS)


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("expansion-contraction", "expansion_contraction"),
        ("rolling-position ", "rolling_position"),
        ("swing structure", "swing_structure"),
    ],
)
def test_split_group_categories_normalize_during_registration(
    category: str,
    expected: str,
) -> None:
    registry = FeatureRegistry()
    generator = DummyFeature(category=category, name=f"{expected}_generator")

    assert registry.register(generator)
    assert generator.category == expected


@pytest.mark.parametrize(
    "generator_type",
    [
        ConsecutiveFeatures,
        StatisticalFeatures,
        ExpansionContractionFeatures,
        GapFeatures,
        RollingPositionFeatures,
        SwingStructureFeatures,
    ],
)
def test_split_generators_register_with_default_settings(
    generator_type: type[BaseFeatureGenerator],
) -> None:
    registry = FeatureRegistry()

    assert registry.register(generator_type())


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


@pytest.mark.parametrize(
    "config_factory",
    [
        lambda: CandlestickConfig(enabled=1),
        lambda: TrendConfig(regression_windows=(10, 5)),
        lambda: RollingPositionConfig(position_windows=(5, 5)),
        lambda: ExpansionContractionConfig(expansion_windows=()),
        lambda: StatisticalConfig(statistical_windows=(20, 10)),
        lambda: SwingStructureConfig(swing_windows=(3, 3)),
        lambda: PriceActionConfig(doji_like_body_to_range_ratio=1.0),
        lambda: IchimokuConfig(tenkan=26, kijun=9, senkou=52),
        lambda: TimeFeaturesConfig(boundary_window=0),
        lambda: CrossSectionalConfig(minimum_symbols=1),
        lambda: CrossSectionalConfig(minimum_sector_symbols=1),
        lambda: CrossSectionalConfig(rank_method="first"),
        lambda: CrossSectionalConfig(enabled=1),
        lambda: CrossSectionalConfig(dtype="float16"),
        lambda: MarketContextConfig(trend_windows=()),
        lambda: CandlestickConfig(dtype="float16"),
    ],
)
def test_feature_configs_reject_ambiguous_values(config_factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        config_factory()


@pytest.mark.parametrize(
    ("config", "field_name", "expected"),
    [
        (TrendConfig(regression_windows=(3, 7)), "regression_windows", (3, 7)),
        (RollingPositionConfig(position_windows=(4, 8)), "position_windows", (4, 8)),
        (
            ExpansionContractionConfig(expansion_windows=(4, 8)),
            "expansion_windows",
            (4, 8),
        ),
        (
            StatisticalConfig(statistical_windows=(6, 12)),
            "statistical_windows",
            (6, 12),
        ),
        (SwingStructureConfig(swing_windows=(2, 4)), "swing_windows", (2, 4)),
    ],
)
def test_split_window_configs_are_real_immutable_fields(
    config: object,
    field_name: str,
    expected: tuple[int, ...],
) -> None:
    assert field_name in {item.name for item in fields(config)}
    assert getattr(config, field_name) == expected
    with pytest.raises(FrozenInstanceError):
        setattr(config, field_name, (99,))


def test_split_generators_use_their_configured_prefixes_and_windows() -> None:
    close = pd.Series(100.0 + np.arange(40) * 0.1)
    frame = pd.DataFrame(
        {
            "Open": close - 0.2,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = [
            PriceActionFeatures(PriceActionConfig(feature_prefix="Custom")).transform(frame),
            TrendFeatures(
                TrendConfig(regression_windows=(3,), feature_prefix="Custom")
            ).transform(frame),
            RollingPositionFeatures(
                RollingPositionConfig(position_windows=(4,), feature_prefix="Custom")
            ).transform(frame),
            ExpansionContractionFeatures(
                ExpansionContractionConfig(
                    expansion_windows=(4,), feature_prefix="Custom"
                )
            ).transform(frame),
            SwingStructureFeatures(
                SwingStructureConfig(swing_windows=(2,), feature_prefix="Custom")
            ).transform(frame),
            StatisticalFeatures(
                StatisticalConfig(statistical_windows=(6,), feature_prefix="Custom")
            ).transform(frame),
        ]

    expected_columns = (
        "Custom_Body",
        "Custom_Slope3",
        "Custom_PriorRangePosition4",
        "Custom_RangeVsMean4",
        "Custom_SwingHigh2",
        "Custom_MeanAbsReturn6",
    )
    assert all(column in result for column, result in zip(expected_columns, results))
    assert "Custom_Slope_5" not in results[1]


def test_generator_enabled_policy_applies_to_registry_and_direct_calls() -> None:
    disabled = PolicyFeature(CandlestickConfig(enabled=False, copy=True))
    registry = FeatureRegistry()

    assert registry.register(disabled) is False

    frame = pd.DataFrame({"Close": [1.0]})
    direct = CandlestickFeatures(CandlestickConfig(enabled=False)).transform(frame)
    assert direct is not frame
    pd.testing.assert_frame_equal(direct, frame)


def test_pipeline_applies_configured_floating_output_dtype() -> None:
    pipeline = FeaturePipeline()
    pipeline.add(PolicyFeature(CandlestickConfig(dtype="float32")))
    frame = pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5]}
    )

    result = pipeline.transform(frame)

    assert result.dataframe["ConfiguredFloat"].dtype == "float32"


def test_direct_generator_applies_configured_floating_output_dtype() -> None:
    close = pd.Series(100.0 + np.arange(60) * 0.1)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        }
    )

    result = IchimokuFeatures(IchimokuConfig(dtype="float64")).transform(frame)

    assert result["TenkanDistance"].dtype == "float64"


def test_generator_constructor_rejects_wrong_config_type() -> None:
    with pytest.raises(TypeError, match="config must be CandlestickConfig"):
        CandlestickFeatures({})  # type: ignore[arg-type]


def test_market_context_uses_overridden_column_names() -> None:
    config = MarketContextConfig(
        market_close_column="Market",
        equal_weight_column="Equal",
        advance_count_column="Advance",
        decline_count_column="Decline",
        up_volume_column="Up",
        down_volume_column="Down",
        market_turnover_column="Turnover",
        money_flow_column="Flow",
    )
    generator = MarketContextFeatures(config)
    stock = pd.DataFrame({"Close": [1.0], "Volume": [10.0]})
    market = pd.DataFrame(
        {
            "Market": [100.0],
            "Equal": [90.0],
            "Advance": [5.0],
            "Decline": [4.0],
            "Up": [1000.0],
            "Down": [800.0],
            "Turnover": [5000.0],
            "Flow": [200.0],
        }
    )

    generator._validate(stock, market)
    cache = generator._build_cache(stock, market)

    pd.testing.assert_series_equal(cache.market_close, market["Market"])
