"""Full-universe preprocessing orchestration with disk-backed publication."""

from __future__ import annotations

import logging
import os
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Literal, TypeAlias
from uuid import uuid4

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.run_manifest import RunManifestStore, RunReference
from src.core.provenance import configuration_fingerprint
from src.core.stock_data import StockData
from .artifact_writer import ProcessedDataWriter
from .progress import (
    NullPreprocessingProgressReporter,
    PreprocessingProgressEvent,
    PreprocessingProgressReporter,
    PreprocessingProgressStatus,
)
from .preprocessing_pipeline import (
    PreprocessingPipeline,
    PreprocessingPipelineConfig,
    PreprocessingRunReport,
)


ErrorPolicy = Literal["raise", "skip"]
PreprocessingInput: TypeAlias = Iterable[StockData] | Mapping[str, StockData]
PipelineFactory: TypeAlias = Callable[[], PreprocessingPipeline]


@dataclass(frozen=True, slots=True)
class UniversePreprocessingConfig:
    """Parallelism and failure policy for an all-symbol invocation."""

    max_workers: int = 1
    error_policy: ErrorPolicy = "raise"
    min_processed_rows: int = 1000
    maximum_input_rows: int | None = None

    def __post_init__(self) -> None:
        if type(self.min_processed_rows) is not int or self.min_processed_rows < 1:
            raise ValueError("min_processed_rows must be a positive integer.")
        if self.maximum_input_rows is not None:
            if (
                type(self.maximum_input_rows) is not int
                or self.maximum_input_rows < 1
            ):
                raise ValueError(
                    "maximum_input_rows must be None or a positive integer."
                )
            if self.maximum_input_rows < self.min_processed_rows:
                raise ValueError(
                    "maximum_input_rows cannot be smaller than min_processed_rows."
                )
        if not isinstance(self.max_workers, int) or isinstance(self.max_workers, bool):
            raise TypeError("max_workers must be an integer.")
        if self.max_workers == 0 or self.max_workers < -1:
            raise ValueError("max_workers must be -1 or a positive integer.")
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")

    def worker_count(self, symbol_count: int) -> int:
        configured = (os.cpu_count() or 1) if self.max_workers == -1 else self.max_workers
        return max(1, min(configured, symbol_count))


@dataclass(frozen=True, slots=True)
class SymbolPreprocessingResult:
    symbol: str
    reference: ArtifactReference
    rows_before: int
    rows_after: int
    artifact_reused: bool
    report: PreprocessingRunReport


@dataclass(frozen=True, slots=True)
class SymbolPreprocessingFailure:
    symbol: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class UniversePreprocessingReport:
    requested_symbols: tuple[str, ...]
    completed_symbols: tuple[str, ...]
    failures: tuple[SymbolPreprocessingFailure, ...]
    workers: int
    duration_seconds: float
    input_rows: int
    output_rows: int
    artifacts_reused: int
    excluded_symbols: tuple[str, ...] = ()

    @property
    def eligible_symbols(self) -> tuple[str, ...]:
        excluded = set(self.excluded_symbols)
        return tuple(symbol for symbol in self.requested_symbols if symbol not in excluded)

    @property
    def success(self) -> bool:
        return not self.failures


@dataclass(frozen=True, slots=True)
class UniversePreprocessingResult:
    artifacts: Mapping[str, ArtifactReference]
    symbols: tuple[SymbolPreprocessingResult, ...]
    report: UniversePreprocessingReport
    run_reference: RunReference | None = None

    def __post_init__(self) -> None:
        artifacts = dict(self.artifacts)
        if tuple(artifacts) != self.report.completed_symbols:
            raise ValueError("Artifact order must match completed symbols.")
        object.__setattr__(self, "artifacts", MappingProxyType(artifacts))


class UniversePreprocessingError(RuntimeError):
    def __init__(self, result: UniversePreprocessingResult) -> None:
        self.result = result
        super().__init__(
            f"Preprocessing failed for {len(result.report.failures)} of "
            f"{len(result.report.requested_symbols)} symbols."
        )


@dataclass(frozen=True, slots=True)
class _ProcessedStock:
    source: StockData
    processed: StockData
    report: PreprocessingRunReport


@dataclass(frozen=True, slots=True)
class _ProcessingOutcome:
    value: _ProcessedStock | None
    error: Exception | None


class UniversePreprocessingCoordinator:
    """Read all stocks, process the full universe, then publish every output."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        pipeline_config: PreprocessingPipelineConfig | None = None,
        config: UniversePreprocessingConfig | None = None,
        writer: ProcessedDataWriter | None = None,
        pipeline_factory: PipelineFactory | None = None,
        pipeline_identity: object | None = None,
        pipeline_code_version: str | None = None,
        logger: logging.Logger | None = None,
        progress: PreprocessingProgressReporter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.pipeline_config = pipeline_config or PreprocessingPipelineConfig()
        self.config = config or UniversePreprocessingConfig()
        if not isinstance(self.pipeline_config, PreprocessingPipelineConfig):
            raise TypeError("pipeline_config must be PreprocessingPipelineConfig.")
        if not isinstance(self.config, UniversePreprocessingConfig):
            raise TypeError("config must be UniversePreprocessingConfig.")
        self.writer = writer or ProcessedDataWriter(paths)
        if pipeline_factory is None:
            self.pipeline_factory: PipelineFactory = lambda: PreprocessingPipeline(
                paths=self.paths, config=self.pipeline_config
            )
            identity = self.pipeline_config
            code_version = pipeline_code_version or self._implementation_fingerprint()
        else:
            if not callable(pipeline_factory):
                raise TypeError("pipeline_factory must be callable.")
            if pipeline_identity is None or pipeline_code_version is None:
                raise ValueError(
                    "Custom pipeline factories require pipeline_identity and pipeline_code_version."
                )
            self.pipeline_factory = pipeline_factory
            identity = pipeline_identity
            code_version = pipeline_code_version
        self.pipeline_code_version = str(code_version).strip()
        if not self.pipeline_code_version:
            raise ValueError("pipeline_code_version must be non-blank.")
        self.configuration_fingerprint = configuration_fingerprint({
            "pipeline": identity,
            "min_processed_rows": self.config.min_processed_rows,
            "maximum_input_rows": self.config.maximum_input_rows,
        })
        self.logger = logger or logging.getLogger(__name__)
        self.progress = (
            progress
            if progress is not None
            else NullPreprocessingProgressReporter()
        )
        if not isinstance(self.progress, PreprocessingProgressReporter):
            raise TypeError(
                "progress must implement PreprocessingProgressReporter.report"
            )
        self.last_report: UniversePreprocessingReport | None = None

    def run(self, stocks: PreprocessingInput) -> UniversePreprocessingResult:
        """Materialize all inputs before processing; write only after processing ends."""
        self.last_report = None
        started = perf_counter()
        progress_run_id = uuid4().hex
        universe = self._stocks(stocks)
        requested = tuple(stock.symbol for stock in universe)
        workers = self.config.worker_count(len(universe))
        outcomes: dict[str, _ProcessingOutcome] = {}
        self._progress(
            progress_run_id,
            started,
            task_id="processing",
            status=PreprocessingProgressStatus.STARTED,
            completed=0,
            total=len(universe),
            operation="preprocessing stocks",
        )
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="universe-preprocessing") as executor:
            futures: dict[Future[_ProcessingOutcome], str] = {
                executor.submit(self._process_symbol, stock): stock.symbol
                for stock in universe
            }
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    outcomes[symbol] = future.result()
                except Exception as error:
                    outcomes[symbol] = _ProcessingOutcome(None, error)
                failures_so_far = sum(
                    outcome.error is not None for outcome in outcomes.values()
                )
                self._progress(
                    progress_run_id,
                    started,
                    task_id="processing",
                    status=PreprocessingProgressStatus.RUNNING,
                    completed=len(outcomes),
                    total=len(universe),
                    operation="preprocessing stocks",
                    symbol=symbol,
                    message=f"Failed stocks: {failures_so_far}",
                )

        failures = tuple(
            SymbolPreprocessingFailure(symbol, type(outcomes[symbol].error).__name__, str(outcomes[symbol].error))
            for symbol in requested if outcomes[symbol].error is not None
        )
        self._progress(
            progress_run_id,
            started,
            task_id="processing",
            status=(
                PreprocessingProgressStatus.FAILED
                if failures
                else PreprocessingProgressStatus.COMPLETED
            ),
            completed=len(outcomes),
            total=len(universe),
            operation="stock preprocessing finished",
            message=f"Failed stocks: {len(failures)}",
        )
        if failures and self.config.error_policy == "raise":
            report = UniversePreprocessingReport(
                requested, (), failures, workers, perf_counter() - started,
                sum(stock.row_count for stock in universe), 0, 0,
            )
            result = UniversePreprocessingResult({}, (), report)
            self.last_report = report
            raise UniversePreprocessingError(result)

        symbol_results: list[SymbolPreprocessingResult] = []
        excluded: list[str] = []
        eligible_total = sum(
            outcome.value is not None
            and outcome.value.processed.row_count >= self.config.min_processed_rows
            for outcome in outcomes.values()
        )
        self._progress(
            progress_run_id,
            started,
            task_id="publication",
            status=PreprocessingProgressStatus.STARTED,
            completed=0,
            total=eligible_total,
            operation="publishing processed stocks",
        )
        for symbol in requested:
            outcome = outcomes[symbol]
            if outcome.value is None:
                continue
            value = outcome.value
            if value.processed.row_count < self.config.min_processed_rows:
                excluded.append(symbol)
                continue
            written = self.writer.write(
                value.processed,
                configuration_fingerprint=self.configuration_fingerprint,
                code_version=self.pipeline_code_version,
            )
            symbol_results.append(
                SymbolPreprocessingResult(
                    symbol, written.reference, value.source.row_count,
                    value.processed.row_count, written.reused, value.report,
                )
            )
            self._progress(
                progress_run_id,
                started,
                task_id="publication",
                status=PreprocessingProgressStatus.RUNNING,
                completed=len(symbol_results),
                total=eligible_total,
                operation="publishing processed stocks",
                symbol=symbol,
                message=(
                    f"Reused artifacts: "
                    f"{sum(item.artifact_reused for item in symbol_results)}"
                ),
            )
        artifacts = {value.symbol: value.reference for value in symbol_results}
        report = UniversePreprocessingReport(
            requested_symbols=requested,
            completed_symbols=tuple(artifacts),
            failures=failures,
            workers=workers,
            duration_seconds=perf_counter() - started,
            input_rows=sum(stock.row_count for stock in universe),
            output_rows=sum(value.rows_after for value in symbol_results),
            artifacts_reused=sum(value.artifact_reused for value in symbol_results),
            excluded_symbols=tuple(excluded),
        )
        run_reference = None
        if report.success:
            if not artifacts:
                self.last_report = report
                raise ValueError(
                    f"No stocks have at least {self.config.min_processed_rows} cleaned rows; "
                    "no processed collection was published."
                )
            run_reference = RunManifestStore(
                Path(self.paths.data_dir), Path(self.paths.processed_data_dir) / "runs"
            ).publish_collection(
                "preprocessing", artifacts, expected_symbols=report.eligible_symbols,
                stage=ArtifactStage.PROCESSED,
                configuration_fingerprint=self.configuration_fingerprint,
                code_version=self.pipeline_code_version,
            )
        self._progress(
            progress_run_id,
            started,
            task_id="publication",
            status=(
                PreprocessingProgressStatus.COMPLETED
                if report.success
                else PreprocessingProgressStatus.FAILED
            ),
            completed=len(symbol_results),
            total=eligible_total,
            operation="processed collection publication finished",
            message=f"Excluded stocks: {len(excluded)}; reused artifacts: {report.artifacts_reused}",
        )
        result = UniversePreprocessingResult(
            artifacts, tuple(symbol_results), report, run_reference
        )
        self.last_report = report
        del universe, outcomes
        return result

    def _progress(
        self,
        run_id: str,
        started: float,
        *,
        task_id: str,
        status: PreprocessingProgressStatus,
        completed: int,
        total: int,
        operation: str,
        symbol: str | None = None,
        message: str | None = None,
    ) -> None:
        """Emit observational progress without affecting preprocessing results."""
        try:
            self.progress.report(
                PreprocessingProgressEvent(
                    run_id=run_id,
                    task_id=task_id,
                    status=status,
                    completed=completed,
                    total=total,
                    operation=operation,
                    symbol=symbol,
                    message=message,
                    elapsed_seconds=perf_counter() - started,
                )
            )
        except Exception:
            self.logger.warning(
                "Preprocessing progress output failed; computation continues.",
                exc_info=True,
            )

    def _process_symbol(self, stock: StockData) -> _ProcessingOutcome:
        pipeline = self.pipeline_factory()
        try:
            bounded = self._bounded_input(stock)
            processed = pipeline.run(bounded)
            report = pipeline.last_report
            if report is None or not report.success:
                raise RuntimeError("Preprocessing pipeline produced no success report.")
            return _ProcessingOutcome(
                _ProcessedStock(bounded, processed, report),
                None,
            )
        except Exception as error:
            return _ProcessingOutcome(None, error)

    def _bounded_input(self, stock: StockData) -> StockData:
        """Keep the most recent configured rows before expensive preprocessing."""
        maximum = self.config.maximum_input_rows
        if maximum is None or stock.row_count <= maximum:
            return stock
        return stock.with_data(stock.data.tail(maximum).copy())

    @staticmethod
    def _stocks(stocks: PreprocessingInput) -> tuple[StockData, ...]:
        if isinstance(stocks, Mapping):
            values = tuple(stocks.values())
            for key, stock in stocks.items():
                if not isinstance(key, str) or not isinstance(stock, StockData) or key != stock.symbol:
                    raise ValueError("Preprocessing mapping keys must match StockData symbols.")
        else:
            values = tuple(stocks)
        if not values or any(not isinstance(value, StockData) for value in values):
            raise ValueError("Preprocessing inputs must contain StockData values.")
        normalized = [unicodedata.normalize("NFC", value.symbol).casefold() for value in values]
        if len(normalized) != len(set(normalized)):
            raise ValueError("Preprocessing symbols must be unique.")
        return values

    @staticmethod
    def _implementation_fingerprint() -> str:
        digest = sha256()
        for path in sorted(Path(__file__).resolve().parent.glob("*.py"), key=str):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
        return digest.hexdigest()
