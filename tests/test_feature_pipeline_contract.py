"""Tests for trustworthy feature identity and pipeline lifecycle handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from config.paths import Paths
from config.settings import Settings
from src.core.exceptions import FeatureGenerationError, PipelineDependencyError
from src.core.pipeline import Pipeline
from src.features.base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from src.features.ichimoku import IchimokuFeatures
from src.features.pipeline import FeaturePipeline, FeaturePipelineConfig
from src.features.universe_pipeline import (
    UniverseFeatureConfig,
    UniverseFeatureGenerationError,
    UniverseFeaturePipeline,
)


def _frame(rows: int = 4) -> pd.DataFrame:
    close = pd.Series(np.linspace(10.0, 12.0, rows))
    frame = pd.DataFrame(
        {
            OPEN: close - 0.2,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
        }
    )
    frame.attrs["source"] = "fixture"
    return frame


class DirectFeature(BaseFeatureGenerator):
    def __init__(
        self,
        *,
        name: str = "DirectFeature",
        category: str = "price_action",
        dependencies: tuple[str, ...] = (),
        output_name: str = "DirectValue",
    ) -> None:
        self.output_name = output_name
        super().__init__(
            FeatureMetadata(
                name=name,
                category=category,
                dependencies=dependencies,
            )
        )

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        result = df.copy()
        # Deliberately bypass add_feature: pipeline identity must still be exact.
        result[self.output_name] = 1.0
        return result


class MutatingFeature(DirectFeature):
    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        result = super().transform(df, context)
        result[CLOSE] *= 2.0
        return result


class IndexChangingFeature(DirectFeature):
    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        result = super().transform(df, context)
        result.index = result.index + 1
        return result


class EmptyFeature(DirectFeature):
    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        return df.copy()


class NonFrameFeature(DirectFeature):
    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        return [1.0]  # type: ignore[return-value]


class CountingFeature(DirectFeature):
    def __init__(self) -> None:
        super().__init__(name="CountingFeature", output_name="CountedValue")
        self.transform_calls = 0

    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        self.transform_calls += 1
        return super().transform(df, context)


class ContextIdentityFeature(DirectFeature):
    def __init__(self) -> None:
        super().__init__(
            name="ContextIdentityFeature",
            output_name="ContextValue",
        )
        self.transform_calls = 0

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        self.transform_calls += 1
        result = df.copy()
        if context is None:
            raise RuntimeError("context is required")
        result[self.output_name] = float(context.identity["value"])
        return result


def test_pipeline_derives_identity_from_actual_schema_delta() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    generator = DirectFeature()
    generator.generated_features[:] = ["stale_feature"]
    pipeline = FeaturePipeline()
    pipeline.add(generator)

    result = pipeline.transform(frame)

    assert result.feature_groups == {"price_action": ["DirectValue"]}
    assert result.feature_owners == {"DirectValue": "DirectFeature"}
    assert result.feature_columns == ["DirectValue"]
    assert generator.generated_features == ["DirectValue"]
    assert result.metadata["generator_order"] == ("DirectFeature",)
    assert result.dataframe.attrs["source"] == "fixture"
    pd.testing.assert_frame_equal(frame, original)
    assert pipeline.last_report is not None
    assert pipeline.last_report.success
    assert pipeline.last_report.stages[0].generated_features == ("DirectValue",)


def test_pipeline_uses_core_cache_and_exposes_cache_metadata(tmp_path) -> None:
    generator = CountingFeature()
    pipeline = FeaturePipeline(
        paths=Paths(project_root=tmp_path),
        config=FeaturePipelineConfig(cached_generators=(generator.name,)),
    )
    pipeline.add(generator)

    first = pipeline.transform(_frame())
    second = pipeline.transform(_frame())

    assert isinstance(pipeline, Pipeline)
    assert generator.transform_calls == 1
    pd.testing.assert_frame_equal(first.dataframe, second.dataframe)
    assert pipeline.last_run is not None
    assert pipeline.last_run.success
    assert pipeline.history[0].cached
    assert pipeline.history[0].cache_namespace == "feature_generator"
    assert pipeline.last_report is not None
    assert pipeline.last_report.stages[0].cached
    assert pipeline.last_report.stages[0].cache_status == "hit"
    assert pipeline.last_report.stages[0].cache_identity


def test_output_affecting_context_participates_in_cache_identity(tmp_path) -> None:
    context = FeatureContext(identity={"value": 1.0})
    generator = ContextIdentityFeature()
    pipeline = FeaturePipeline(
        context=context,
        paths=Paths(project_root=tmp_path),
        config=FeaturePipelineConfig(cached_generators=(generator.name,)),
    )
    pipeline.add(generator)

    first = pipeline.transform(_frame())
    first_identity = pipeline.history[0].cache_identity
    context.identity["value"] = 2.0
    second = pipeline.transform(_frame())

    assert generator.transform_calls == 2
    assert first.dataframe["ContextValue"].eq(1.0).all()
    assert second.dataframe["ContextValue"].eq(2.0).all()
    assert pipeline.history[0].cache_status == "miss"
    assert pipeline.history[0].cache_identity != first_identity


def test_repeated_runs_reset_generator_feature_state() -> None:
    generator = DirectFeature()
    pipeline = FeaturePipeline()
    pipeline.add(generator)

    first = pipeline.transform(_frame())
    second = pipeline.transform(_frame())

    assert first.feature_columns == ["DirectValue"]
    assert second.feature_columns == ["DirectValue"]
    assert generator.generated_features == ["DirectValue"]


def test_pipeline_detects_real_ichimoku_outputs_without_internal_registration() -> None:
    rows = 100
    close = pd.Series(100.0 + np.arange(rows) * 0.1)
    frame = pd.DataFrame(
        {OPEN: close, HIGH: close + 1.0, LOW: close - 1.0, CLOSE: close}
    )
    generator = IchimokuFeatures()
    pipeline = FeaturePipeline()
    pipeline.add(generator)

    result = pipeline.transform(frame)

    assert len(result.feature_groups["ichimoku"]) == 38
    assert tuple(generator.generated_features) == tuple(result.feature_columns)
    assert result.feature_owners["TenkanDistance"] == "IchimokuFeatures"


def test_declared_dependencies_must_exist_and_precede_dependents() -> None:
    dependent = DirectFeature(
        name="Dependent",
        category="support_resistance",
        dependencies=("Foundation",),
        output_name="DependentValue",
    )
    missing_pipeline = FeaturePipeline()
    missing_pipeline.add(dependent)

    with pytest.raises(PipelineDependencyError, match="unknown dependencies"):
        missing_pipeline.transform(_frame())
    assert missing_pipeline.last_report is not None
    assert not missing_pipeline.last_report.success

    foundation = DirectFeature(
        name="Foundation",
        category="volume",
        output_name="FoundationValue",
    )
    wrong_order = FeaturePipeline()
    wrong_order.add(dependent)
    wrong_order.add(foundation)
    with pytest.raises(PipelineDependencyError, match="out of dependency order"):
        wrong_order.transform(_frame())

    correct = FeaturePipeline()
    correct.add(foundation)
    correct.add(dependent)
    result = correct.transform(_frame())
    assert result.metadata["generator_order"] == ("Foundation", "Dependent")


@pytest.mark.parametrize(
    ("generator", "message"),
    [
        (MutatingFeature(), "modified existing columns"),
        (IndexChangingFeature(), "changed the input index"),
        (EmptyFeature(), "produced no features"),
        (NonFrameFeature(), "expected DataFrame"),
    ],
)
def test_pipeline_rejects_generator_contract_violations(
    generator: BaseFeatureGenerator,
    message: str,
) -> None:
    pipeline = FeaturePipeline()
    pipeline.add(generator)

    with pytest.raises(FeatureGenerationError, match=message):
        pipeline.transform(_frame())

    assert pipeline.last_report is not None
    assert not pipeline.last_report.success
    assert pipeline.last_report.error_type == "FeatureGenerationError"


def test_pipeline_requires_at_least_one_enabled_generator() -> None:
    pipeline = FeaturePipeline()

    with pytest.raises(FeatureGenerationError, match="at least one"):
        pipeline.transform(_frame())

    assert pipeline.last_report is not None
    assert not pipeline.last_report.success


def test_universe_pipeline_is_bounded_ordered_and_symbol_isolated(tmp_path) -> None:
    settings = Settings(n_jobs=2, paths=Paths(project_root=tmp_path))
    universe = {
        "B": _frame(),
        "A": _frame(),
        "C": _frame(),
    }
    pipeline = UniverseFeaturePipeline(
        (ContextIdentityFeature,),
        settings=settings,
        pipeline_config=FeaturePipelineConfig(
            cached_generators=("ContextIdentityFeature",)
        ),
        context_factory=lambda symbol: FeatureContext(
            identity={"value": float(ord(symbol) - ord("A") + 1)}
        ),
    )

    result = pipeline.transform_with_report(universe)

    assert tuple(result.feature_sets) == ("B", "A", "C")
    assert result.report.requested_symbols == ("B", "A", "C")
    assert result.report.completed_symbols == ("B", "A", "C")
    assert result.report.workers == 2
    assert result.report.success
    assert result.feature_sets["A"].dataframe["ContextValue"].eq(1.0).all()
    assert result.feature_sets["B"].dataframe["ContextValue"].eq(2.0).all()
    assert result.feature_sets["C"].dataframe["ContextValue"].eq(3.0).all()

    cached = pipeline.transform_with_report(universe)
    assert cached.report.cache_hits == 3


def test_universe_pipeline_reports_failures_and_honors_policy(tmp_path) -> None:
    settings = Settings(n_jobs=2, paths=Paths(project_root=tmp_path))
    invalid = _frame().drop(columns=[HIGH])
    universe = {"valid": _frame(), "invalid": invalid}
    skipping = UniverseFeaturePipeline(
        (DirectFeature,),
        settings=settings,
        config=UniverseFeatureConfig(max_workers=2, error_policy="skip"),
    )

    partial = skipping.transform(universe)

    assert tuple(partial) == ("valid",)
    assert skipping.last_report is not None
    assert not skipping.last_report.success
    assert skipping.last_report.failures[0].symbol == "invalid"

    raising = UniverseFeaturePipeline(
        (DirectFeature,),
        settings=settings,
        config=UniverseFeatureConfig(max_workers=2, error_policy="raise"),
    )
    with pytest.raises(UniverseFeatureGenerationError) as captured:
        raising.transform(universe)
    assert tuple(captured.value.result.feature_sets) == ("valid",)
