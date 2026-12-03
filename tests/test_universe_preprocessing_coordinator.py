"""Tests for full-universe preprocessing followed by publication."""

from __future__ import annotations

import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from config.paths import Paths
from src.core import ArtifactReference, StockData
from src.preprocessing import (
    ProcessedDataReader,
    UniversePreprocessingConfig,
    UniversePreprocessingCoordinator,
    PreprocessingPipeline,
    StockDataPreprocessor,
    UniversePreprocessingError,
)
from src.preprocessing.progress import (
    PreprocessingProgressEvent,
    PreprocessingProgressStatus,
)


def _stock(symbol: str, offset: float = 0.0) -> StockData:
    frame = pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2025-01-01", periods=3, freq="D"),
            JALALI_DATE_COLUMN: ["1403/10/12", "1403/10/13", "1403/10/14"],
            WEEKDAY_COLUMN: ["Wed", "Thu", "Fri"],
            VALUE: [1_000.0, 1_100.0, 1_200.0],
            VOLUME: [100.0, 110.0, 120.0],
            OPEN: [10.0 + offset, 11.0 + offset, 12.0 + offset],
            HIGH: [11.0 + offset, 12.0 + offset, 13.0 + offset],
            LOW: [9.0 + offset, 10.0 + offset, 11.0 + offset],
            CLOSE: [10.5 + offset, 11.5 + offset, 12.5 + offset],
            FINAL: [10.4 + offset, 11.4 + offset, 12.4 + offset],
        }
    )
    return StockData(symbol, frame)


def _long_stock(symbol: str, rows: int = 200) -> StockData:
    dates = pd.date_range("2025-01-01", periods=rows, freq="D")
    close = pd.Series(range(100, 100 + rows), dtype="float64")
    frame = pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: ["1403/10/12"] * rows,
            WEEKDAY_COLUMN: dates.day_name(),
            VALUE: close * 1_000.0,
            VOLUME: close * 10.0,
            OPEN: close - 0.25,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
            FINAL: close,
        }
    )
    return StockData(symbol, frame)


class _SelectiveFailureStage(StockDataPreprocessor):
    def __init__(self) -> None:
        super().__init__(name="selective_failure")

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame

    def transform_frame_for_stock(
        self,
        frame: pd.DataFrame,
        stock: StockData,
    ) -> pd.DataFrame:
        if stock.symbol == "BAD":
            raise ValueError("intentional BAD symbol")
        if stock.symbol == "SHORT":
            return frame.iloc[:-1]
        return frame


def _custom_factory(paths: Paths):
    return lambda: PreprocessingPipeline(
        paths=paths,
        stages=[_SelectiveFailureStage()],
    )


def test_coordinator_materializes_all_stocks_then_persists_outputs(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    stocks = (_stock(f"S{index}", float(index)) for index in range(3))
    coordinator = UniversePreprocessingCoordinator(
        paths,
        config=UniversePreprocessingConfig(max_workers=2, min_processed_rows=3),
    )

    result = coordinator.run(stocks)

    assert tuple(result.artifacts) == ("S0", "S1", "S2")
    assert result.report.success
    assert result.report.workers == 2
    assert result.report.input_rows == 9
    assert result.report.output_rows == 9
    assert all(isinstance(value, ArtifactReference) for value in result.artifacts.values())
    assert all(not hasattr(value, "data") for value in result.symbols)
    assert len(list(paths.processed_data_dir.rglob("processed.joblib"))) == 3


def test_coordinator_isolates_failures_under_skip_policy(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator = UniversePreprocessingCoordinator(
        paths,
        config=UniversePreprocessingConfig(
            max_workers=2,
            error_policy="skip",
            min_processed_rows=3,
        ),
        pipeline_factory=_custom_factory(paths),
        pipeline_identity={"stages": ("selective_failure",)},
        pipeline_code_version="test-selective-v1",
    )

    result = coordinator.run([_stock("GOOD"), _stock("BAD", 1.0)])

    assert tuple(result.artifacts) == ("GOOD",)
    assert not result.report.success
    assert result.report.failures[0].symbol == "BAD"
    assert result.report.failures[0].error_type == "PreprocessingExecutionError"
    assert "intentional BAD symbol" in result.report.failures[0].message


def test_coordinator_raises_after_batch_with_result_attached(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator = UniversePreprocessingCoordinator(
        paths,
        config=UniversePreprocessingConfig(error_policy="raise"),
        pipeline_factory=_custom_factory(paths),
        pipeline_identity={"stages": ("selective_failure",)},
        pipeline_code_version="test-selective-v1",
    )

    with pytest.raises(UniversePreprocessingError) as captured:
        coordinator.run([_stock("BAD")])

    assert captured.value.result.report.failures[0].symbol == "BAD"


@pytest.mark.parametrize(
    "kwargs",
    (
        {"max_workers": 0},
        {"min_processed_rows": False},
        {"min_processed_rows": 0},
        {"maximum_input_rows": False},
        {"maximum_input_rows": 0},
        {"min_processed_rows": 100, "maximum_input_rows": 99},
        {"error_policy": "invalid"},
    ),
)
def test_universe_configuration_rejects_invalid_values(kwargs) -> None:
    with pytest.raises((TypeError, ValueError)):
        UniversePreprocessingConfig(**kwargs)


def test_history_gate_counts_rows_after_cleaning(tmp_path):
    paths = Paths(project_root=tmp_path)
    coordinator = UniversePreprocessingCoordinator(
        paths, config=UniversePreprocessingConfig(min_processed_rows=3),
        pipeline_factory=_custom_factory(paths), pipeline_identity="trim",
        pipeline_code_version="test",
    )
    result = coordinator.run([_stock("SHORT"), _stock("GOOD")])
    assert result.report.excluded_symbols == ("SHORT",)
    assert tuple(result.artifacts) == ("GOOD",)
    assert result.run_reference is not None
    with pytest.raises(ValueError, match="no processed collection"):
        coordinator.run([_stock("SHORT")])


def test_history_cap_keeps_only_most_recent_rows_before_preprocessing(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source = _long_stock("LONG", rows=200)
    coordinator = UniversePreprocessingCoordinator(
        paths,
        config=UniversePreprocessingConfig(
            min_processed_rows=100,
            maximum_input_rows=150,
        ),
    )

    result = coordinator.run([source])
    loaded = ProcessedDataReader(paths).read(result.artifacts["LONG"])

    assert len(loaded.dataframe) == 150
    assert loaded.dataframe[DATE_COLUMN].iloc[0] == source.data[DATE_COLUMN].iloc[-150]
    assert loaded.dataframe[DATE_COLUMN].iloc[-1] == source.data[DATE_COLUMN].iloc[-1]
    assert result.symbols[0].rows_before == 150
    assert result.symbols[0].rows_after == 150
    assert result.report.input_rows == 200
    assert result.report.output_rows == 150


class _ProgressRecorder:
    def __init__(self) -> None:
        self.events: list[PreprocessingProgressEvent] = []

    def report(self, event: PreprocessingProgressEvent) -> None:
        self.events.append(event)


def test_coordinator_reports_processing_and_publication_progress(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    progress = _ProgressRecorder()
    coordinator = UniversePreprocessingCoordinator(
        paths,
        config=UniversePreprocessingConfig(max_workers=2, min_processed_rows=3),
        progress=progress,
    )

    coordinator.run([_stock("A"), _stock("B", 1.0)])

    processing = [event for event in progress.events if event.task_id == "processing"]
    publication = [event for event in progress.events if event.task_id == "publication"]
    assert processing[0].status is PreprocessingProgressStatus.STARTED
    assert processing[-1].status is PreprocessingProgressStatus.COMPLETED
    assert processing[-1].completed == processing[-1].total == 2
    assert publication[0].status is PreprocessingProgressStatus.STARTED
    assert publication[-1].status is PreprocessingProgressStatus.COMPLETED
    assert publication[-1].completed == publication[-1].total == 2
