"""Tests for typed component, model, and pipeline-stage contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.core.base import BaseComponent, BaseModel
from src.core.stage import PipelineStage


class ScaleComponent(BaseComponent[pd.DataFrame, pd.DataFrame]):
    def __init__(self) -> None:
        self.scale_: float | None = None

    def fit(self, data: pd.DataFrame):
        self.scale_ = float(data.abs().max().max())
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.scale_ is None:
            raise RuntimeError("not fitted")
        return data / self.scale_


class MeanModel(BaseModel[pd.DataFrame, pd.Series, pd.Series]):
    def __init__(self, mean: float | None = None) -> None:
        self.mean_ = mean
        self.sample_weight_: pd.Series | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        sample_weight: pd.Series | None = None,
    ):
        self.sample_weight_ = sample_weight
        self.mean_ = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.mean_ is None:
            raise RuntimeError("not fitted")
        return pd.Series(self.mean_, index=X.index, name="prediction")

    def save(self, path) -> Path:
        if self.mean_ is None:
            raise RuntimeError("not fitted")
        artifact = Path(path)
        artifact.write_text(json.dumps({"mean": self.mean_}), encoding="utf-8")
        return artifact

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(mean=float(values["mean"]))


class OffsetStage(PipelineStage[pd.DataFrame, pd.DataFrame]):
    def __init__(self, offset: float = 1.0) -> None:
        super().__init__(
            "offset",
            dependencies=("source",),
            cache=True,
            cache_version="2",
            cache_config={"offset": offset},
        )
        self.offset = offset
        self.fit_calls = 0

    def fit(self, data: pd.DataFrame):
        self.fit_calls += 1
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        return data + self.offset


def test_base_component_fit_transform_reuses_contract() -> None:
    component = ScaleComponent()
    data = pd.DataFrame({"value": [2.0, 4.0]})

    result = component.fit_transform(data)

    assert result["value"].tolist() == [0.5, 1.0]
    assert component.scale_ == 4.0


def test_abstract_contracts_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        BaseComponent()
    with pytest.raises(TypeError):
        BaseModel()
    with pytest.raises(TypeError):
        PipelineStage("abstract")


def test_model_supports_weights_prediction_and_classmethod_persistence(
    tmp_path: Path,
) -> None:
    X = pd.DataFrame({"feature": [1.0, 2.0]})
    y = pd.Series([0.2, 0.4], name="target")
    weights = pd.Series([1.0, 2.0], name="weight")
    model = MeanModel()

    returned = model.fit(X, y, sample_weight=weights)
    predictions = model.predict(X)
    artifact = model.save(tmp_path / "mean-model.json")
    restored = MeanModel.load(artifact)

    assert returned is model
    assert model.sample_weight_ is weights
    assert predictions.tolist() == pytest.approx([0.3, 0.3])
    assert restored.predict(X).tolist() == pytest.approx([0.3, 0.3])


def test_stage_fit_transform_marks_stage_fitted() -> None:
    stage = OffsetStage(offset=2.0)

    result = stage.fit_transform(pd.DataFrame({"value": [1.0]}))

    assert stage.is_fitted
    assert stage.fit_calls == 1
    assert result["value"].tolist() == [3.0]


def test_stage_dependencies_and_cache_config_are_immutable() -> None:
    stage = OffsetStage()
    parameters = stage.cache_parameters()

    assert stage.dependencies == ("source",)
    assert parameters["config"]["offset"] == 1.0
    with pytest.raises(TypeError):
        parameters["config"]["offset"] = 2.0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": " "}, "name cannot be blank"),
        ({"name": "stage", "dependencies": ("",)}, "dependencies"),
        ({"name": "stage", "cache_version": " "}, "cache_version"),
    ],
)
def test_stage_constructor_rejects_invalid_contract_values(kwargs, message: str) -> None:
    class ConcreteStage(PipelineStage):
        def fit(self, data):
            return self

        def transform(self, data):
            return data

    with pytest.raises(ValueError, match=message):
        ConcreteStage(**kwargs)
