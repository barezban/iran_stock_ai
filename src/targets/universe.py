"""Bounded parallel target generation for a complete stock universe."""

from __future__ import annotations
from contextvars import copy_context
from .progress import symbol_scope

import logging
import os
import unicodedata
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, TypeAlias

import pandas as pd

from config.paths import Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.exceptions import TargetGenerationError
from src.core.stock_data import StockData

from .configuration import TargetConfig
from .forward_path import ForwardPathInput
from .generator import (
    TargetGenerationReport,
    TargetGenerationStageName,
    TargetGenerator,
)
from .persistence import TargetPersistence, TargetPersistenceConfig
from .validation import TargetSet


ErrorPolicy: TypeAlias = Literal["raise", "skip"]
UniverseTargetInput: TypeAlias = Mapping[str, ForwardPathInput]


@dataclass(frozen=True, slots=True)
class UniverseTargetConfig:
    """Parallel execution, failure, and per-symbol cache policy."""

    max_workers: int = -1
    error_policy: ErrorPolicy = "raise"
    cache_enabled: bool = True
    refresh_cache: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.max_workers, int) or isinstance(self.max_workers, bool):
            raise TypeError("max_workers must be an integer.")
        if self.max_workers == 0 or self.max_workers < -1:
            raise ValueError("max_workers must be -1 or a positive integer.")
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")
        if not isinstance(self.cache_enabled, bool):
            raise TypeError("cache_enabled must be boolean.")
        if not isinstance(self.refresh_cache, bool):
            raise TypeError("refresh_cache must be boolean.")

    def worker_count(self, symbol_count: int) -> int:
        """Resolve a positive worker count bounded by the universe size."""
        if not isinstance(symbol_count, int) or isinstance(symbol_count, bool):
            raise TypeError("symbol_count must be an integer.")
        if symbol_count < 0:
            raise ValueError("symbol_count cannot be negative.")
        if symbol_count == 0:
            return 0
        configured = (
            (os.cpu_count() or 1) if self.max_workers == -1 else self.max_workers
        )
        return max(1, min(configured, symbol_count))


@dataclass(frozen=True, slots=True)
class SymbolTargetFailure:
    """One symbol's isolated target-generation failure."""

    symbol: str
    error_type: str
    message: str
    failed_stage: TargetGenerationStageName | None = None


@dataclass(frozen=True, slots=True)
class UniverseTargetReport:
    """Deterministic audit report for one universe invocation."""

    requested_symbols: tuple[str, ...]
    completed_symbols: tuple[str, ...]
    failures: tuple[SymbolTargetFailure, ...]
    workers: int
    duration_seconds: float
    input_rows: int
    output_rows: int
    available_rows: int
    unavailable_rows: int
    cache_hits: int
    cache_misses: int
    cache_regenerations: int
    cache_disabled: int
    cache_enabled: bool

    @property
    def success(self) -> bool:
        """Whether every requested symbol completed successfully."""
        return not self.failures

    @property
    def requested_count(self) -> int:
        """Number of symbols supplied by the caller."""
        return len(self.requested_symbols)

    @property
    def completed_count(self) -> int:
        """Number of successfully generated symbols."""
        return len(self.completed_symbols)


@dataclass(frozen=True, slots=True)
class UniverseTargetResult:
    """Successful per-symbol target sets and the complete batch report."""

    target_sets: dict[str, TargetSet]
    report: UniverseTargetReport


class UniverseTargetGenerationError(TargetGenerationError):
    """Raised after a universe run containing one or more symbol failures."""

    def __init__(self, message: str, result: UniverseTargetResult) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True, slots=True)
class _SymbolTargetOutcome:
    target_set: TargetSet | None
    report: TargetGenerationReport | None
    error: Exception | None


class UniverseTargetPipeline:
    """Generate validated targets concurrently for the complete stock universe.

    A fresh :class:`TargetGenerator` is created per submitted symbol so its
    mutable ``last_report`` slot is never shared between workers. The immutable
    target configuration and thread-safe persistence boundary are shared.
    Results and failures are returned in the caller's original symbol order,
    independent of worker completion order.
    """

    def __init__(
        self,
        target_config: TargetConfig | None = None,
        *,
        settings: Settings = DEFAULT_SETTINGS,
        paths: Paths | None = None,
        config: UniverseTargetConfig | None = None,
        persistence: TargetPersistence | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        if target_config is not None and not isinstance(target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig when provided.")
        if paths is not None and not isinstance(paths, Paths):
            raise TypeError("paths must be Paths when provided.")
        if config is not None and not isinstance(config, UniverseTargetConfig):
            raise TypeError("config must be UniverseTargetConfig when provided.")
        if persistence is not None and not isinstance(
            persistence, TargetPersistence
        ):
            raise TypeError("persistence must be TargetPersistence when provided.")
        if logger is not None and not isinstance(logger, logging.Logger):
            raise TypeError("logger must be logging.Logger when provided.")

        self.settings = settings
        self.target_config = target_config or TargetConfig.from_settings(settings)
        self.paths = paths or (persistence.paths if persistence else settings.paths)
        if config is None:
            self.config = UniverseTargetConfig(
                max_workers=settings.n_jobs,
                cache_enabled=(
                    persistence.config.enabled if persistence is not None else True
                ),
                refresh_cache=(
                    persistence.config.refresh_cache
                    if persistence is not None
                    else False
                ),
            )
        else:
            self.config = config

        if persistence is None:
            persistence = TargetPersistence(
                self.paths,
                config=TargetPersistenceConfig(
                    enabled=self.config.cache_enabled,
                    refresh_cache=self.config.refresh_cache,
                ),
            )
        elif (
            persistence.config.enabled != self.config.cache_enabled
            or persistence.config.refresh_cache != self.config.refresh_cache
        ):
            raise ValueError(
                "Universe cache policy must match the injected TargetPersistence."
            )
        self.persistence = persistence
        self.logger = logger or logging.getLogger(__name__)
        self.last_report: UniverseTargetReport | None = None

    def generate(self, universe: UniverseTargetInput) -> dict[str, TargetSet]:
        """Generate targets, raising after the batch when configured."""
        result = self.generate_with_report(universe)
        if result.report.failures and self.config.error_policy == "raise":
            raise UniverseTargetGenerationError(
                f"Target generation failed for {len(result.report.failures)} of "
                f"{result.report.requested_count} symbols.",
                result,
            )
        return result.target_sets

    def transform(self, universe: UniverseTargetInput) -> dict[str, TargetSet]:
        """Pipeline-compatible alias for :meth:`generate`."""
        return self.generate(universe)

    def run(self, universe: UniverseTargetInput) -> dict[str, TargetSet]:
        """Execution alias for :meth:`generate`."""
        return self.generate(universe)

    def generate_with_report(
        self,
        universe: UniverseTargetInput,
    ) -> UniverseTargetResult:
        """Run all symbols and return successes plus a complete audit report."""
        started = perf_counter()
        items = self._validated_items(universe)
        symbols = tuple(symbol for symbol, _ in items)
        workers = self.config.worker_count(len(items))
        outcomes: dict[str, _SymbolTargetOutcome] = {}

        if items:
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="stock-targets",
            ) as executor:
                futures: dict[Future[_SymbolTargetOutcome], str] = {
                    executor.submit(copy_context().run, self._generate_symbol, symbol, value): symbol
                    for symbol, value in items
                }
                for future in as_completed(futures):
                    symbol = futures[future]
                    try:
                        outcomes[symbol] = future.result()
                    except Exception as error:  # defensive executor boundary
                        outcomes[symbol] = _SymbolTargetOutcome(None, None, error)

        target_sets = {
            symbol: outcome.target_set
            for symbol in symbols
            if (outcome := outcomes[symbol]).target_set is not None
        }
        successful_reports = tuple(
            outcome.report
            for symbol in symbols
            if (outcome := outcomes[symbol]).target_set is not None
            and outcome.report is not None
        )
        all_reports = tuple(
            outcome.report
            for symbol in symbols
            if (outcome := outcomes[symbol]).report is not None
        )
        failures = tuple(
            self._failure(symbol, outcomes[symbol])
            for symbol in symbols
            if outcomes[symbol].error is not None
        )
        cache_statuses = tuple(report.cache_status for report in successful_reports)
        report = UniverseTargetReport(
            requested_symbols=symbols,
            completed_symbols=tuple(target_sets),
            failures=failures,
            workers=workers,
            duration_seconds=perf_counter() - started,
            input_rows=sum(item.input_rows or 0 for item in all_reports),
            output_rows=sum(item.output_rows or 0 for item in successful_reports),
            available_rows=sum(item.available_rows for item in successful_reports),
            unavailable_rows=sum(
                item.unavailable_rows for item in successful_reports
            ),
            cache_hits=cache_statuses.count("hit"),
            cache_misses=cache_statuses.count("miss"),
            cache_regenerations=cache_statuses.count("regenerated"),
            cache_disabled=cache_statuses.count("disabled"),
            cache_enabled=self.config.cache_enabled,
        )
        self.last_report = report
        self.logger.info(
            "Generated targets for %d/%d symbols with %d workers in %.3fs.",
            report.completed_count,
            report.requested_count,
            report.workers,
            report.duration_seconds,
        )
        return UniverseTargetResult(target_sets=target_sets, report=report)

    def transform_with_report(
        self,
        universe: UniverseTargetInput,
    ) -> UniverseTargetResult:
        """Pipeline-compatible alias for :meth:`generate_with_report`."""
        return self.generate_with_report(universe)

    @symbol_scope
    def _generate_symbol(
        self,
        symbol: str,
        value: ForwardPathInput,
    ) -> _SymbolTargetOutcome:
        generator = TargetGenerator(
            self.target_config,
            logger=self.logger,
            persistence=self.persistence,
        )
        try:
            result = generator.generate_with_report(value, symbol=symbol)
        except Exception as error:
            return _SymbolTargetOutcome(None, generator.last_report, error)
        return _SymbolTargetOutcome(result.target_set, result.report, None)

    @staticmethod
    def _failure(
        symbol: str,
        outcome: _SymbolTargetOutcome,
    ) -> SymbolTargetFailure:
        error = outcome.error
        if error is None:
            raise RuntimeError("A successful outcome cannot become a failure.")
        return SymbolTargetFailure(
            symbol=symbol,
            error_type=type(error).__name__,
            message=str(error),
            failed_stage=(
                outcome.report.failed_stage if outcome.report is not None else None
            ),
        )

    @staticmethod
    def _validated_items(
        universe: UniverseTargetInput,
    ) -> tuple[tuple[str, ForwardPathInput], ...]:
        if not isinstance(universe, Mapping):
            raise TypeError("universe must be a symbol-to-data mapping.")
        items: list[tuple[str, ForwardPathInput]] = []
        normalized_symbols: set[str] = set()
        for raw_symbol, value in universe.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise ValueError("Universe symbols must be non-blank strings.")
            symbol = unicodedata.normalize("NFC", raw_symbol).strip()
            duplicate_key = symbol.casefold()
            if duplicate_key in normalized_symbols:
                raise ValueError(f"Duplicate normalized universe symbol: {symbol!r}.")
            normalized_symbols.add(duplicate_key)
            if not isinstance(value, (pd.DataFrame, StockData)):
                raise TypeError(
                    f"Universe value for {symbol!r} must be DataFrame or StockData."
                )
            if isinstance(value, StockData):
                stock_symbol = unicodedata.normalize("NFC", value.symbol).strip()
                if stock_symbol != symbol:
                    raise ValueError(
                        f"Universe key {symbol!r} does not match StockData symbol "
                        f"{value.symbol!r}."
                    )
            items.append((symbol, value))
        return tuple(items)
