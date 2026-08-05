"""Focused tests for the validated feature-generator identity contract."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pandas as pd
import pytest

from src.core.stage import PipelineStage
from src.features.base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
    FeatureSet,
)
from src.features.candlestick import CandlestickFeatures
from src.features.cross_sectional import CrossSectionalConfig, CrossSectionalFeatures
from src.features.price_action import PriceActionFeatures
from src.features.time_features import TimeFeatures


class ContractFeature(BaseFeatureGenerator):
    def __init__(self, window: int = 5) -> None:
        self.window = window
        super().__init__(
            FeatureMetadata(
                name="ContractFeature",
                category="Price Action",
                description="Contract fixture.",
                feature_prefix="Contract",
                tags=("test",),
            ),
            configuration={"window": self.window},
        )

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        self._validate_frame_contract(df)
        result = df.copy()
        self.add_feature(
            result,
            "ContractValue",
            pd.Series(float(self.window), index=result.index),
        )
        return result


def test_metadata_is_normalized_validated_and_immutable() -> None:
    metadata = FeatureMetadata(
        name=" Generator ",
        version=" 2 ",
        category="Price Action",
        dependencies=["VolumeFeatures"],  # type: ignore[arg-type]
        tags=[" Trend ", "PRICE"],  # type: ignore[arg-type]
    )

    assert metadata.name == "Generator"
    assert metadata.version == "2"
    assert metadata.category == "price_action"
    assert metadata.dependencies == ("VolumeFeatures",)
    assert metadata.tags == ("trend", "price")
    with pytest.raises(FrozenInstanceError):
        metadata.category = "volume"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "category": "price_action"},
        {"name": "Generator", "category": ""},
        {
            "name": "Generator",
            "category": "price_action",
            "dependencies": ("Generator",),
        },
        {
            "name": "Generator",
            "category": "price_action",
            "tags": ("same", "same"),
        },
    ],
)
def test_metadata_rejects_ambiguous_identity(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        FeatureMetadata(**kwargs)  # type: ignore[arg-type]


def test_generator_uses_core_stage_and_configuration_cache_identity() -> None:
    first = ContractFeature(window=5)
    second = ContractFeature(window=10)
    frame = pd.DataFrame({"Close": [100.0, 101.0]})

    assert isinstance(first, PipelineStage)
    assert first.name == "ContractFeature"
    assert first.category == "price_action"
    assert first.cache_version == "1.0.0"
    assert first.cache_identity(frame).digest != second.cache_identity(frame).digest


def test_fit_transform_marks_generator_fitted_and_adds_aligned_feature() -> None:
    frame = pd.DataFrame({"Close": [100.0, 101.0]}, index=[10, 11])
    generator = ContractFeature()

    result = generator.fit_transform(frame)

    assert generator.is_fitted
    assert generator.generated_features == ["ContractValue"]
    assert result["ContractValue"].tolist() == [5.0, 5.0]
    assert "ContractValue" not in frame


def test_add_feature_rejects_collisions_and_index_misalignment() -> None:
    frame = pd.DataFrame({"Existing": [1.0]}, index=[5])
    generator = ContractFeature()

    with pytest.raises(ValueError, match="already exists"):
        generator.add_feature(frame, "Existing", pd.Series([2.0], index=[5]))
    with pytest.raises(ValueError, match="index does not match"):
        generator.add_feature(frame, "New", pd.Series([2.0], index=[6]))


def test_feature_set_enforces_existing_columns_and_single_group_ownership() -> None:
    feature_set = FeatureSet(pd.DataFrame({"A": [1.0], "B": [2.0]}))
    feature_set.add_feature_group("Price Action", ["A", "A"])

    assert feature_set.feature_groups == {"price_action": ["A"]}
    assert feature_set.feature_columns == ["A"]
    with pytest.raises(ValueError, match="absent"):
        feature_set.add_feature_group("volume", ["Missing"])
    with pytest.raises(ValueError, match="another group"):
        feature_set.add_feature_group("volume", ["A"])


def test_existing_single_stock_generators_declare_explicit_metadata() -> None:
    generators = (
        CandlestickFeatures(),
        PriceActionFeatures(),
        TimeFeatures(),
    )

    assert all(isinstance(item, BaseFeatureGenerator) for item in generators)
    assert {item.category for item in generators} == {
        "candlestick",
        "price_action",
        "time_features",
    }
    assert all(item.name == type(item).__name__ for item in generators)


def test_no_feature_module_uses_removed_feature_generator_base() -> None:
    feature_root = Path(__file__).resolve().parents[1] / "src" / "features"
    offenders = [
        path.name
        for path in feature_root.glob("*.py")
        if "from .base import FeatureGenerator" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []


def test_cross_sectional_generator_uses_current_base_contract() -> None:
    config = CrossSectionalConfig(feature_prefix="Universe")
    generator = CrossSectionalFeatures(config)

    assert isinstance(generator, BaseFeatureGenerator)
    assert generator.name == "CrossSectionalFeatures"
    assert generator.category == "cross_sectional"
    assert generator.metadata.feature_prefix == "Universe"
    assert generator.output_dtype == "float32"
    assert generator.cache_parameters()["config"]["configuration"] == config
