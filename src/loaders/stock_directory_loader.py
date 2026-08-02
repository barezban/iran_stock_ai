"""Bounded parallel loading for a directory of stock CSV files."""

from __future__ import annotations

import logging
import os
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

from config.constants import CSV_EXTENSION, N_JOBS
from config.paths import DEFAULT_PATHS, Paths
from src.core.stock_data import StockData
from src.core.provenance import SourceProvenance
from src.core.types import PathLikeValue, StockDictionary

from .base_loader import BaseLoader
from .csv_loader import CSVLoader
from .exceptions import (
    BatchLoadError,
    DuplicateSymbolError,
    EmptySourceError,
    SourceAccessError,
)
from .error_boundary import loader_error_boundary


ErrorPolicy = Literal["raise", "skip"]


@dataclass(frozen=True, slots=True)
class StockDirectoryLoaderConfig:
    """Parallelism and failure policy for stock-directory ingestion."""

    max_workers: int = N_JOBS
    error_policy: ErrorPolicy = "raise"
    allow_empty: bool = False
    file_extension: str = CSV_EXTENSION

    def __post_init__(self) -> None:
        if self.max_workers == 0 or self.max_workers < -1:
            raise ValueError("max_workers must be -1 or a positive integer.")
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")
        extension = self.file_extension.strip().lower()
        if not extension.startswith(".") or len(extension) == 1:
            raise ValueError("file_extension must begin with a dot.")
        object.__setattr__(self, "file_extension", extension)

    def worker_count(self, file_count: int) -> int:
        """Resolve bounded workers for the current batch size."""
        if file_count <= 0:
            return 0
        if self.max_workers == -1:
            configured = os.cpu_count() or 1
        else:
            configured = self.max_workers
        return max(1, min(configured, file_count))


@dataclass(frozen=True, slots=True)
class FileLoadFailure:
    """Structured failure for one source file."""

    source: Path
    symbol: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class DirectoryLoadReport:
    """Summary of one completed directory-loading attempt."""

    source_directory: Path
    discovered_files: tuple[Path, ...]
    loaded_symbols: tuple[str, ...]
    failures: tuple[FileLoadFailure, ...]
    duration_seconds: float
    workers: int
    loaded_provenance: tuple[SourceProvenance, ...] = ()

    @property
    def discovered_count(self) -> int:
        return len(self.discovered_files)

    @property
    def loaded_count(self) -> int:
        return len(self.loaded_symbols)

    @property
    def failure_count(self) -> int:
        return len(self.failures)

    @property
    def success(self) -> bool:
        return not self.failures

    @property
    def provenance_count(self) -> int:
        """Return the number of loaded stocks carrying source provenance."""
        return len(self.loaded_provenance)


@dataclass(frozen=True, slots=True)
class DirectoryLoadResult:
    """Successfully loaded stocks and the complete batch report."""

    stocks: StockDictionary
    report: DirectoryLoadReport


class StockDirectoryLoader(
    BaseLoader[PathLikeValue | None, StockDictionary],
):
    """Load all stock CSV files with deterministic bounded parallelism."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        loader: BaseLoader[PathLikeValue, StockData] | None = None,
        config: StockDirectoryLoaderConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.loader = loader or CSVLoader()
        self.paths = paths
        self.config = config or StockDirectoryLoaderConfig()
        self.logger = logger or logging.getLogger(__name__)
        self.last_report: DirectoryLoadReport | None = None

    @loader_error_boundary
    def load(self, source: PathLikeValue | None = None) -> StockDictionary:
        """Load stocks, raising after the batch when configured to do so."""
        result = self.load_with_report(source)
        if result.report.failures:
            if self.config.error_policy == "raise":
                raise BatchLoadError(
                    f"Failed to load {result.report.failure_count} of "
                    f"{result.report.discovered_count} stock files.",
                    result,
                )
            self.logger.warning(
                "Skipped %d invalid stock files while loading %s.",
                result.report.failure_count,
                result.report.source_directory,
            )
        return result.stocks

    @loader_error_boundary
    def load_with_report(
        self,
        source: PathLikeValue | None = None,
    ) -> DirectoryLoadResult:
        """Load a complete batch and always return its structured report."""
        started = perf_counter()
        directory = self._resolve_directory(source)
        files = tuple(sorted(directory.glob(f"*{self.config.file_extension}")))
        if not files and not self.config.allow_empty:
            raise EmptySourceError(
                f"No {self.config.file_extension} stock files found in {directory}."
            )

        workers = self.config.worker_count(len(files))
        loaded_by_path: dict[Path, StockData] = {}
        failures_by_path: dict[Path, FileLoadFailure] = {}

        if files:
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="stock-loader",
            ) as executor:
                futures: dict[Future[StockData], Path] = {
                    executor.submit(self.loader.load, path): path for path in files
                }
                for future in as_completed(futures):
                    path = futures[future]
                    try:
                        loaded_by_path[path] = future.result()
                    except Exception as error:
                        failures_by_path[path] = FileLoadFailure(
                            source=path,
                            symbol=path.stem,
                            error_type=type(error).__name__,
                            message=str(error),
                        )

        stocks: StockDictionary = {}
        normalized_symbols: dict[str, tuple[str, Path]] = {}
        for path in files:
            stock = loaded_by_path.get(path)
            if stock is None:
                continue
            normalized = self._normalize_symbol(stock.symbol)
            if normalized in normalized_symbols:
                existing_symbol, existing_path = normalized_symbols[normalized]
                collision_error = DuplicateSymbolError(
                    f"Symbol {stock.symbol!r} from {path} collides with "
                    f"{existing_symbol!r} from {existing_path}."
                )
                failures_by_path[path] = FileLoadFailure(
                    source=path,
                    symbol=stock.symbol,
                    error_type=type(collision_error).__name__,
                    message=str(collision_error),
                )
                continue
            normalized_symbols[normalized] = (stock.symbol, path)
            stocks[stock.symbol] = stock

        failures = tuple(
            failures_by_path[path]
            for path in files
            if path in failures_by_path
        )
        report = DirectoryLoadReport(
            source_directory=directory,
            discovered_files=files,
            loaded_symbols=tuple(stocks),
            failures=failures,
            duration_seconds=perf_counter() - started,
            workers=workers,
            loaded_provenance=tuple(
                stock.provenance
                for stock in stocks.values()
                if stock.provenance is not None
            ),
        )
        self.last_report = report
        self.logger.info(
            "Loaded %d/%d stock files from %s with %d workers in %.3fs.",
            report.loaded_count,
            report.discovered_count,
            directory,
            workers,
            report.duration_seconds,
        )
        return DirectoryLoadResult(stocks=stocks, report=report)

    def _resolve_directory(self, source: PathLikeValue | None) -> Path:
        directory = Path(
            source if source is not None else self.paths.raw_data_dir
        ).expanduser().resolve()
        if not directory.exists():
            raise SourceAccessError(f"Stock directory does not exist: {directory}.")
        if not directory.is_dir():
            raise SourceAccessError(f"Stock source is not a directory: {directory}.")
        return directory

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        return unicodedata.normalize("NFC", symbol).strip().casefold()
