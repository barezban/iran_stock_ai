"""Tests for explicit core pipeline fit and transform semantics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config.paths import Paths
from src.core.exceptions import PipelineNotFittedError
from src.core.pipeline import Pipeline
from src.core.stage import PipelineStage


class CenterStage(PipelineStage):
    def __init__(self, *, cache: bool = False) -> None:
        super().__init__("center", cache=cache, cache_version="1")
        self.mean_: float | None = None
        self.fit_calls = 0
        self.transform_calls = 0

    def fit(self, data: pd.DataFrame):
        self.fit_calls += 1
        self.mean_ = float(data["value"].mean())
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None:
            raise RuntimeError("CenterStage is not fitted.")
        self.transform_calls += 1
        result = data.copy()
        result["value"] = result["value"] - self.mean_
        return result

    def fitted_state(self):
        return {"mean": self.mean_}


class ObserveInputStage(PipelineStage):
    def __init__(self) -> None:
        super().__init__("observe", dependencies=("center",))
        self.fitted_values: list[float] = []

    def fit(self, data: pd.DataFrame):
        self.fitted_values = data["value"].tolist()
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        return data.copy()


class FailingRefitStage(CenterStage):
    def __init__(self) -> None:
        super().__init__()
        self.fail = False

    def fit(self, data: pd.DataFrame):
        if self.fail:
            raise RuntimeError("refit failed")
        return super().fit(data)


class ScalarStage(PipelineStage):
    def __init__(self) -> None:
        super().__init__("scalar")

    def fit(self, data):
        return self

    def transform(self, data: int) -> int:
        return data + 1


class FailingTransformStage(PipelineStage):
    def __init__(self) -> None:
        super().__init__("failure")

    def fit(self, data):
        return self

    def transform(self, data):
        raise RuntimeError("transform failed")


def _pipeline(tmp_path: Path) -> Pipeline:
    return Pipeline(paths=Paths(project_root=tmp_path))


def _close_logger(pipeline: Pipeline) -> None:
    for handler in list(pipeline.logger.handlers):
        pipeline.logger.removeHandler(handler)
        handler.close()


def test_transform_before_fit_fails_fast(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    pipeline.add_stage(CenterStage())

    try:
        with pytest.raises(PipelineNotFittedError, match="center"):
            pipeline.transform(pd.DataFrame({"value": [1.0]}))
    finally:
        _close_logger(pipeline)


def test_fit_returns_pipeline_and_marks_stages_fitted(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    stage = CenterStage()
    pipeline.add_stage(stage)

    try:
        returned = pipeline.fit(pd.DataFrame({"value": [1.0, 3.0]}))
    finally:
        _close_logger(pipeline)

    assert returned is pipeline
    assert pipeline.is_fitted
    assert stage.is_fitted
    assert stage.fit_calls == 1
    assert pipeline.history[-1].operation == "fit"
    assert pipeline.history[-1].fitted


def test_downstream_stage_fits_on_upstream_transformed_data(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    center = CenterStage()
    observer = ObserveInputStage()
    pipeline.add_stage(center).add_stage(observer)

    try:
        pipeline.fit(pd.DataFrame({"value": [1.0, 3.0]}))
    finally:
        _close_logger(pipeline)

    assert observer.fitted_values == [-1.0, 1.0]


def test_fit_transform_and_transform_have_explicit_semantics(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    stage = CenterStage()
    pipeline.add_stage(stage)

    try:
        training = pipeline.fit_transform(pd.DataFrame({"value": [1.0, 3.0]}))
        inference = pipeline.transform(pd.DataFrame({"value": [5.0]}))
    finally:
        _close_logger(pipeline)

    assert training["value"].tolist() == [-1.0, 1.0]
    assert inference["value"].tolist() == [3.0]
    assert stage.fit_calls == 1
    assert stage.transform_calls == 2
    assert pipeline.history[-1].operation == "transform"
    assert not pipeline.history[-1].fitted


def test_run_fits_once_then_only_transforms(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    stage = CenterStage()
    pipeline.add_stage(stage)

    try:
        pipeline.run(pd.DataFrame({"value": [1.0, 3.0]}))
        result = pipeline.run(pd.DataFrame({"value": [4.0]}))
    finally:
        _close_logger(pipeline)

    assert result["value"].tolist() == [2.0]
    assert stage.fit_calls == 1
    assert pipeline.history[-1].operation == "transform"


def test_cache_identity_includes_learned_stage_state(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    first_pipeline = Pipeline(paths=paths)
    second_pipeline = Pipeline(paths=paths)
    first_stage = CenterStage(cache=True)
    second_stage = CenterStage(cache=True)
    first_pipeline.add_stage(first_stage)
    second_pipeline.add_stage(second_stage)
    inference = pd.DataFrame({"value": [10.0]})

    try:
        first_pipeline.fit(pd.DataFrame({"value": [1.0, 3.0]}))
        second_pipeline.fit(pd.DataFrame({"value": [10.0, 20.0]}))
        first_result = first_pipeline.transform(inference)
        second_result = second_pipeline.transform(inference)
    finally:
        _close_logger(first_pipeline)
        _close_logger(second_pipeline)

    assert first_result["value"].tolist() == [8.0]
    assert second_result["value"].tolist() == [-5.0]
    assert (
        first_pipeline.history[-1].cache_identity
        != second_pipeline.history[-1].cache_identity
    )


def test_failed_refit_revokes_previous_fitted_state(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    stage = FailingRefitStage()
    pipeline.add_stage(stage)

    try:
        pipeline.fit(pd.DataFrame({"value": [1.0, 3.0]}))
        stage.fail = True
        with pytest.raises(RuntimeError, match="refit failed"):
            pipeline.fit(pd.DataFrame({"value": [2.0, 4.0]}))
        assert not pipeline.is_fitted
        assert not stage.is_fitted
        with pytest.raises(PipelineNotFittedError):
            pipeline.transform(pd.DataFrame({"value": [5.0]}))
    finally:
        _close_logger(pipeline)


def test_unsized_inputs_use_optional_row_counts(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    pipeline.add_stage(ScalarStage())

    try:
        result = pipeline.fit_transform(10)
    finally:
        _close_logger(pipeline)

    assert result == 11
    assert pipeline.history[0].rows_before is None
    assert pipeline.history[0].rows_after is None
    assert pipeline.last_run is not None
    assert pipeline.last_run.rows_before is None
    assert pipeline.last_run.rows_after is None


def test_history_represents_latest_run_and_run_history_is_traceable(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    pipeline.add_stage(CenterStage())

    try:
        pipeline.fit_transform(pd.DataFrame({"value": [1.0, 3.0]}))
        first_run = pipeline.last_run
        pipeline.transform(pd.DataFrame({"value": [5.0]}))
        second_run = pipeline.last_run
    finally:
        _close_logger(pipeline)

    assert first_run is not None and second_run is not None
    assert first_run.run_id != second_run.run_id
    assert len(pipeline.history) == 1
    assert len(pipeline.run_history) == 2
    assert second_run.stages == tuple(pipeline.history)
    assert second_run.stages[0].run_id == second_run.run_id
    assert second_run.stages[0].stage_index == 0
    assert second_run.start_time.tzinfo is not None
    assert second_run.end_time is not None
    assert second_run.end_time.tzinfo is not None
    assert second_run.duration_seconds >= 0
    assert second_run.stages[0].duration_seconds >= 0


def test_run_history_retention_is_bounded(tmp_path: Path) -> None:
    pipeline = Pipeline(
        paths=Paths(project_root=tmp_path),
        max_run_history=2,
    )
    pipeline.add_stage(CenterStage())

    try:
        pipeline.fit_transform(pd.DataFrame({"value": [1.0, 3.0]}))
        pipeline.transform(pd.DataFrame({"value": [4.0]}))
        pipeline.transform(pd.DataFrame({"value": [5.0]}))
    finally:
        _close_logger(pipeline)

    assert len(pipeline.run_history) == 2
    assert pipeline.last_run is pipeline.run_history[-1]


def test_failure_is_recorded_at_stage_and_run_levels(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    pipeline.add_stage(FailingTransformStage())

    try:
        with pytest.raises(RuntimeError, match="transform failed"):
            pipeline.fit_transform(pd.DataFrame({"value": [1.0]}))
    finally:
        _close_logger(pipeline)

    assert len(pipeline.history) == 1
    stage_metadata = pipeline.history[0]
    assert not stage_metadata.success
    assert stage_metadata.error_type == "RuntimeError"
    assert stage_metadata.message == "transform failed"
    assert pipeline.last_run is not None
    assert not pipeline.last_run.success
    assert pipeline.last_run.error_type == "RuntimeError"
    assert pipeline.last_run.message == "transform failed"
    assert pipeline.last_run.stage_count == 1


def test_clear_history_removes_stage_and_run_metadata(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    pipeline.add_stage(ScalarStage())

    try:
        pipeline.fit_transform(1)
        pipeline.clear_history()
    finally:
        _close_logger(pipeline)

    assert pipeline.history == []
    assert pipeline.run_history == []
    assert pipeline.last_run is None
