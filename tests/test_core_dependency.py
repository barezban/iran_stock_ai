"""Tests for core pipeline dependency graph validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config.paths import Paths
from src.core.dependency import DependencyManager
from src.core.exceptions import PipelineDependencyError
from src.core.pipeline import Pipeline
from src.core.stage import PipelineStage


class FakeStage:
    def __init__(
        self,
        name: str,
        dependencies: tuple[str, ...] = (),
    ) -> None:
        self.name = name
        self.dependencies = dependencies


class ExecutableStage(PipelineStage):
    def __init__(self, name: str, dependencies: tuple[str, ...] = ()) -> None:
        super().__init__(name, dependencies=dependencies)
        self.executed = False

    def fit(self, data):
        return self

    def transform(self, data):
        self.executed = True
        return data


def _close_logger(pipeline: Pipeline) -> None:
    for handler in list(pipeline.logger.handlers):
        pipeline.logger.removeHandler(handler)
        handler.close()


def test_valid_ordered_graph_is_accepted() -> None:
    stages = (
        FakeStage("load"),
        FakeStage("clean", ("load",)),
        FakeStage("features", ("clean",)),
        FakeStage("targets", ("clean",)),
        FakeStage("dataset", ("features", "targets")),
    )

    assert DependencyManager.validate(stages) == stages


def test_duplicate_stage_names_are_rejected() -> None:
    with pytest.raises(PipelineDependencyError, match="Duplicate.*load"):
        DependencyManager.validate((FakeStage("load"), FakeStage("load")))


def test_unknown_dependency_is_rejected() -> None:
    with pytest.raises(PipelineDependencyError, match="unknown dependencies: missing"):
        DependencyManager.validate((FakeStage("features", ("missing",)),))


def test_self_dependency_is_rejected() -> None:
    with pytest.raises(PipelineDependencyError, match="depend on itself"):
        DependencyManager.validate((FakeStage("features", ("features",)),))


def test_duplicate_dependency_is_rejected() -> None:
    stages = (
        FakeStage("load"),
        FakeStage("features", ("load", "load")),
    )

    with pytest.raises(PipelineDependencyError, match="repeats dependencies: load"):
        DependencyManager.validate(stages)


def test_cycle_is_rejected_with_participants() -> None:
    stages = (
        FakeStage("features", ("targets",)),
        FakeStage("targets", ("features",)),
    )

    with pytest.raises(PipelineDependencyError, match="cycle.*features, targets"):
        DependencyManager.validate(stages)


def test_out_of_order_graph_is_rejected_for_execution() -> None:
    stages = (
        FakeStage("features", ("clean",)),
        FakeStage("clean", ("load",)),
        FakeStage("load"),
    )

    with pytest.raises(PipelineDependencyError, match="out of dependency order"):
        DependencyManager.validate(stages)


def test_topological_sort_is_stable_for_independent_stages() -> None:
    features = FakeStage("features", ("clean",))
    targets = FakeStage("targets", ("clean",))
    clean = FakeStage("clean", ("load",))
    load = FakeStage("load")

    ordered = DependencyManager.topological_sort(
        (targets, features, clean, load)
    )

    assert tuple(stage.name for stage in ordered) == (
        "load",
        "clean",
        "targets",
        "features",
    )


def test_pipeline_validates_before_any_stage_executes(tmp_path: Path) -> None:
    pipeline = Pipeline(paths=Paths(project_root=tmp_path))
    dependent = ExecutableStage("dependent", ("source",))
    source = ExecutableStage("source")
    pipeline.add_stage(dependent).add_stage(source)

    try:
        with pytest.raises(PipelineDependencyError, match="out of dependency order"):
            pipeline.fit_transform(pd.DataFrame({"value": [1]}))
    finally:
        _close_logger(pipeline)

    assert not dependent.executed
    assert not source.executed
