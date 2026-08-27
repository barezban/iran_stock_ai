"""Tests for trustworthy feature identity and pipeline lifecycle handling."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from pandas.errors import PerformanceWarning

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


class InPlaceFeature(DirectFeature):
    def __init__(self, *, mutate_source: bool = False) -> None:
        super().__init__(name="InPlaceFeature", output_name="InPlaceValue")
        self.copy_input = False
        self.mutate_source = mutate_source

    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        if self.mutate_source:
            df[CLOSE] *= 2.0
        df[self.output_name] = 1.0
        return df


class PreparedFeature(DirectFeature):
    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        result = self.prepare_frame(df, context)
        self._add_feature(
            result,
            self.output_name,
            pd.Series(1.0, index=result.index),
        )
        return result


class BatchedFeature(DirectFeature):
    def __init__(self, feature_count: int = 150) -> None:
        super().__init__(name="BatchedFeature", output_name="unused")
        self.feature_count = feature_count

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        result = self.prepare_frame(df, context)
        for number in range(self.feature_count):
            self._add_feature(
                result,
                f"BatchedValue{number}",
                pd.Series(float(number), index=result.index),
            )
        return self.finalize_frame(result, tuple(df.columns))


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


class ScaledFeature(BaseFeatureGenerator):
    def __init__(self, scale: float) -> None:
        self.scale = scale
        super().__init__(
            FeatureMetadata(name="ScaledFeature", category="price_action"),
            configuration={"scale": scale},
        )

    def transform(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        result = df.copy()
        self._add_feature(result, "ScaledClose", result[CLOSE] * self.scale)
        return result


def test_pipeline_derives_identity_from_actual_schema_delta() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    generator = DirectFeature()
    generator.feature_names[:] = ["stale_feature"]
    pipeline = FeaturePipeline()
    pipeline.add(generator)

    result = pipeline.transform(frame)

    assert result.feature_groups == {"price_action": ["DirectValue"]}
    assert result.feature_owners == {"DirectValue": "DirectFeature"}
    assert result.feature_columns == ["DirectValue"]
    assert generator.feature_names == ["DirectValue"]
    assert result.metadata["generator_order"] == ("DirectFeature",)
    assert result.dataframe.attrs["source"] == "fixture"
    pd.testing.assert_frame_equal(frame, original)
    assert pipeline.last_report is not None
    assert pipeline.last_report.success
    assert pipeline.last_report.stages[0].generated_features == ("DirectValue",)


def test_pipeline_avoids_duplicate_deep_copy_for_copying_generator(
    monkeypatch,
) -> None:
    frame = _frame()
    copy_calls = 0
    original_copy = pd.DataFrame.copy

    def counted_copy(self, deep=True):
        nonlocal copy_calls
        if deep:
            copy_calls += 1
        return original_copy(self, deep=deep)

    monkeypatch.setattr(pd.DataFrame, "copy", counted_copy)
    result = FeaturePipeline().add_stage(DirectFeature()).transform(frame)

    assert copy_calls == 1
    assert "DirectValue" in result.dataframe


def test_pipeline_managed_generators_share_copy_on_write_frame(monkeypatch) -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    generators = (
        PreparedFeature(name="PreparedOne", output_name="PreparedValue1"),
        PreparedFeature(name="PreparedTwo", output_name="PreparedValue2"),
        PreparedFeature(name="PreparedThree", output_name="PreparedValue3"),
    )
    deep_copy_calls = 0
    original_copy = pd.DataFrame.copy

    def counted_copy(self, deep=True):
        nonlocal deep_copy_calls
        if deep:
            deep_copy_calls += 1
        return original_copy(self, deep=deep)

    monkeypatch.setattr(pd.DataFrame, "copy", counted_copy)
    pipeline = FeaturePipeline()
    for generator in generators:
        pipeline.add(generator)

    result = pipeline.transform(frame)

    assert deep_copy_calls == 0
    assert result.feature_columns == [
        "PreparedValue1",
        "PreparedValue2",
        "PreparedValue3",
    ]
    pd.testing.assert_frame_equal(frame, original)


def test_pipeline_assembles_many_features_without_fragmentation_warning() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    pipeline = FeaturePipeline().add_stage(BatchedFeature())

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", PerformanceWarning)
        result = pipeline.transform(frame)

    assert not [item for item in captured if item.category is PerformanceWarning]
    assert result.num_features == 150
    assert result.dataframe.columns[-1] == "BatchedValue149"
    assert result.dataframe._mgr.nblocks <= frame._mgr.nblocks + 1
    pd.testing.assert_frame_equal(frame, original)

    legacy = FeaturePipeline(
        config=FeaturePipelineConfig(batch_feature_assembly=False)
    ).add_stage(BatchedFeature())
    with warnings.catch_warnings(record=True) as legacy_warnings:
        warnings.simplefilter("always", PerformanceWarning)
        legacy_result = legacy.transform(frame)

    assert any(item.category is PerformanceWarning for item in legacy_warnings)
    assert legacy_result.dataframe._mgr.nblocks > result.dataframe._mgr.nblocks


def test_pipeline_defensively_copies_explicit_in_place_generator() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    pipeline = FeaturePipeline().add_stage(InPlaceFeature())

    result = pipeline.transform(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert "InPlaceValue" in result.dataframe


def test_in_place_generator_cannot_hide_source_column_mutation() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    pipeline = FeaturePipeline().add_stage(InPlaceFeature(mutate_source=True))

    with pytest.raises(FeatureGenerationError, match="modified existing columns"):
        pipeline.transform(frame)

    pd.testing.assert_frame_equal(frame, original)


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
    assert generator.feature_names == ["DirectValue"]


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

    assert result.feature_groups["ichimoku"]
    assert tuple(generator.feature_names) == tuple(result.feature_columns)
    assert all(
        column.startswith("ICH_")
        for column in result.feature_groups["ichimoku"]
    )
    assert result.feature_owners["ICH_TenkanDistance"] == "IchimokuFeatures"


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
    assert result.report.cache_misses == 3
    assert result.report.cache_regenerations == 0

    cached = pipeline.transform_with_report(universe)
    assert cached.report.cache_hits == 3
    assert cached.report.symbol_cache_hits == 3
    assert cached.report.cache_misses == 0
    assert cached.report.stage_cache_hits == 0
    assert cached.feature_sets["A"].metadata["symbol_cache_status"] == "hit"


def test_symbol_cache_invalidates_only_changed_input(tmp_path) -> None:
    settings = Settings(n_jobs=2, paths=Paths(project_root=tmp_path))
    pipeline = UniverseFeaturePipeline((DirectFeature,), settings=settings)
    universe = {"A": _frame(), "B": _frame()}

    pipeline.transform_with_report(universe)
    changed = {"A": _frame(), "B": _frame()}
    changed["B"].loc[0, CLOSE] += 0.5
    result = pipeline.transform_with_report(changed)

    assert result.report.cache_hits == 1
    assert result.report.cache_misses == 1
    assert result.feature_sets["A"].metadata["symbol_cache_status"] == "hit"
    assert result.feature_sets["B"].metadata["symbol_cache_status"] == "miss"


def test_symbol_cache_identity_includes_generator_configuration(tmp_path) -> None:
    settings = Settings(n_jobs=1, paths=Paths(project_root=tmp_path))
    first = UniverseFeaturePipeline((lambda: ScaledFeature(1.0),), settings=settings)
    second = UniverseFeaturePipeline((lambda: ScaledFeature(2.0),), settings=settings)

    first_result = first.transform_with_report({"A": _frame()})
    second_result = second.transform_with_report({"A": _frame()})

    assert first_result.report.cache_misses == 1
    assert second_result.report.cache_misses == 1
    assert second_result.report.cache_hits == 0
    assert (
        second_result.feature_sets["A"]
        .dataframe["ScaledClose"]
        .equals(_frame()[CLOSE] * 2.0)
    )


def test_symbol_cache_can_be_disabled_or_refreshed(tmp_path) -> None:
    settings = Settings(n_jobs=1, paths=Paths(project_root=tmp_path))
    disabled = UniverseFeaturePipeline(
        (DirectFeature,),
        settings=settings,
        config=UniverseFeatureConfig(max_workers=1, cache_enabled=False),
    )
    disabled_result = disabled.transform_with_report({"A": _frame()})

    assert not disabled_result.report.cache_enabled
    assert disabled_result.report.cache_hits == 0
    assert disabled_result.report.cache_misses == 0
    assert (
        disabled_result.feature_sets["A"].metadata["symbol_cache_status"] == "disabled"
    )

    cached = UniverseFeaturePipeline((DirectFeature,), settings=settings)
    cached.transform_with_report({"A": _frame()})
    refreshing = UniverseFeaturePipeline(
        (DirectFeature,),
        settings=settings,
        config=UniverseFeatureConfig(max_workers=1, refresh_cache=True),
    )
    refreshed = refreshing.transform_with_report({"A": _frame()})

    assert refreshed.report.cache_regenerations == 1
    assert refreshed.report.cache_hits == 0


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
