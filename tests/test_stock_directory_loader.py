"""Tests for bounded parallel stock-directory ingestion."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock, current_thread
from time import sleep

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
from src.core.stock_data import StockData
from src.loaders import (
    BatchLoadError,
    EmptySourceError,
    SourceAccessError,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
)


def _stock(symbol: str) -> StockData:
    frame = pd.DataFrame(
        {
            DATE_COLUMN: pd.to_datetime(["2025-01-01"]),
            JALALI_DATE_COLUMN: ["1403-10-12"],
            WEEKDAY_COLUMN: ["Wednesday"],
            VALUE: [1_000.0],
            VOLUME: [100.0],
            OPEN: [100.0],
            HIGH: [110.0],
            LOW: [95.0],
            CLOSE: [105.0],
            FINAL: [104.0],
        }
    )
    return StockData(symbol=symbol, data=frame)


class ControlledLoader:
    def __init__(
        self,
        *,
        failures: set[str] | None = None,
        symbols: dict[str, str] | None = None,
    ) -> None:
        self.failures = failures or set()
        self.symbols = symbols or {}
        self.attempted: list[str] = []
        self.thread_names: set[str] = set()
        self._lock = Lock()

    def load(self, source: Path) -> StockData:
        with self._lock:
            self.attempted.append(source.stem)
            self.thread_names.add(current_thread().name)
        sleep(0.005)
        if source.stem in self.failures:
            raise ValueError(f"invalid {source.stem}")
        return _stock(self.symbols.get(source.stem, source.stem))


def _files(directory: Path, names: tuple[str, ...]) -> None:
    for name in names:
        (directory / f"{name}.csv").write_text("placeholder", encoding="utf-8")


def test_parallel_loading_is_bounded_and_output_is_deterministic(tmp_path: Path) -> None:
    _files(tmp_path, ("D", "B", "A", "C"))
    controlled = ControlledLoader()
    loader = StockDirectoryLoader(
        loader=controlled,  # type: ignore[arg-type]
        config=StockDirectoryLoaderConfig(max_workers=3),
    )

    result = loader.load_with_report(tmp_path)

    assert tuple(result.stocks) == ("A", "B", "C", "D")
    assert result.report.loaded_symbols == ("A", "B", "C", "D")
    assert result.report.workers == 3
    assert result.report.discovered_count == 4
    assert result.report.success
    assert len(controlled.thread_names) >= 2
    assert sorted(controlled.attempted) == ["A", "B", "C", "D"]


def test_batch_processes_all_files_then_raises_with_partial_result(tmp_path: Path) -> None:
    _files(tmp_path, ("A", "B", "C"))
    controlled = ControlledLoader(failures={"B"})
    loader = StockDirectoryLoader(
        loader=controlled,  # type: ignore[arg-type]
        config=StockDirectoryLoaderConfig(max_workers=2, error_policy="raise"),
    )

    with pytest.raises(BatchLoadError, match="1 of 3") as captured:
        loader.load(tmp_path)

    result = captured.value.result
    assert tuple(result.stocks) == ("A", "C")
    assert result.report.failure_count == 1
    assert result.report.failures[0].symbol == "B"
    assert result.report.failures[0].error_type == "ValueError"
    assert sorted(controlled.attempted) == ["A", "B", "C"]
    assert loader.last_report is result.report


def test_skip_policy_returns_valid_stocks_and_logs_summary(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _files(tmp_path, ("A", "B"))
    controlled = ControlledLoader(failures={"B"})
    logger = logging.getLogger("test.stock-directory")
    loader = StockDirectoryLoader(
        loader=controlled,  # type: ignore[arg-type]
        config=StockDirectoryLoaderConfig(error_policy="skip"),
        logger=logger,
    )

    with caplog.at_level(logging.WARNING, logger=logger.name):
        stocks = loader.load(tmp_path)

    assert tuple(stocks) == ("A",)
    assert "Skipped 1 invalid stock files" in caplog.text


def test_normalized_symbol_collision_is_reported(tmp_path: Path) -> None:
    _files(tmp_path, ("A", "B"))
    controlled = ControlledLoader(symbols={"A": "FOLD", "B": " fold "})
    loader = StockDirectoryLoader(
        loader=controlled,  # type: ignore[arg-type]
        config=StockDirectoryLoaderConfig(error_policy="raise"),
    )

    with pytest.raises(BatchLoadError) as captured:
        loader.load(tmp_path)

    result = captured.value.result
    assert tuple(result.stocks) == ("FOLD",)
    assert result.report.failures[0].error_type == "DuplicateSymbolError"
    assert "collides" in result.report.failures[0].message


def test_empty_directory_is_rejected_by_default(tmp_path: Path) -> None:
    with pytest.raises(EmptySourceError, match="No .csv"):
        StockDirectoryLoader().load(tmp_path)


def test_empty_directory_can_be_explicitly_allowed(tmp_path: Path) -> None:
    loader = StockDirectoryLoader(
        config=StockDirectoryLoaderConfig(allow_empty=True)
    )

    result = loader.load_with_report(tmp_path)

    assert result.stocks == {}
    assert result.report.discovered_count == 0
    assert result.report.workers == 0


def test_missing_directory_and_file_source_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceAccessError, match="does not exist"):
        StockDirectoryLoader().load(tmp_path / "missing")
    file_path = tmp_path / "not-a-directory"
    file_path.write_text("content", encoding="utf-8")
    with pytest.raises(SourceAccessError, match="not a directory"):
        StockDirectoryLoader().load(file_path)


def test_worker_count_never_exceeds_files_or_configuration() -> None:
    config = StockDirectoryLoaderConfig(max_workers=4)

    assert config.worker_count(0) == 0
    assert config.worker_count(2) == 2
    assert config.worker_count(10) == 4


def test_invalid_directory_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        StockDirectoryLoaderConfig(max_workers=0)
    with pytest.raises(ValueError, match="error_policy"):
        StockDirectoryLoaderConfig(error_policy="ignore")  # type: ignore[arg-type]
