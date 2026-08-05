"""Bounded parallel feature generation for a complete stock universe."""

from __future__ import annotations

import logging
import os
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, TypeAlias

import pandas as pd

from config.feature_registry import FeatureSettings
from config.paths import Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.exceptions import FeatureGenerationError
from src.core.stock_data import StockData

from .base import BaseFeatureGenerator, FeatureContext, FeatureSet
from .pipeline import FeaturePipeline, FeaturePipelineConfig


ErrorPolicy = Literal["raise", "skip"]
FeatureInput: TypeAlias = pd.DataFrame | StockData
GeneratorFactory: TypeAlias = Callable[[], BaseFeatureGenerator]
ContextFactory: TypeAlias = Callable[[str], FeatureContext]


@dataclass(frozen=True, slots=True)
class UniverseFeatureConfig:
    """Bounded worker count and symbol-level failure policy."""

    max_workers: int = -1
    error_policy: ErrorPolicy = "raise"

    def __post_init__(self) -> None:
        if self.max_workers == 0 or self.max_workers < -1:
            raise ValueError("max_workers must be -1 or a positive integer.")
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")

    def worker_count(self, symbol_count: int) -> int:
        """Resolve a positive worker count bounded by the current universe."""
        if symbol_count <= 0:
            return 0
        configured = (
            os.cpu_count() or 1
            if self.max_workers == -1
            else self.max_workers
        )
        return max(1, min(configured, symbol_count))


@dataclass(frozen=True, slots=True)
class SymbolFeatureFailure:
    """One symbol's isolated feature-generation failure."""

    symbol: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class UniverseFeatureReport:
    """Deterministic report for one parallel universe invocation."""

    requested_symbols: tuple[str, ...]
    completed_symbols: tuple[str, ...]
    failures: tuple[SymbolFeatureFailure, ...]
    workers: int
    duration_seconds: float
    cache_hits: int

    @property
    def success(self) -> bool:
        return not self.failures

    @property
    def requested_count(self) -> int:
        return len(self.requested_symbols)

    @property
    def completed_count(self) -> int:
        return len(self.completed_symbols)


@dataclass(frozen=True, slots=True)
class UniverseFeatureResult:
    """Generated feature sets together with the complete batch report."""

    feature_sets: dict[str, FeatureSet]
    report: UniverseFeatureReport


class UniverseFeatureGenerationError(FeatureGenerationError):
    """Raised after a configured fail-fast universe run has completed."""

    def __init__(self, message: str, result: UniverseFeatureResult) -> None:
        super().__init__(message)
        self.result = result


class UniverseFeaturePipeline:
    """Generate features in parallel with isolated per-symbol pipelines.

    Generator factories must return fresh instances. This prevents mutable
    generator state and :class:`FeatureContext` scratch data from crossing stock
    boundaries while the validated core cache remains shared on disk.
    """

    def __init__(
        self,
        generator_factories: Sequence[GeneratorFactory],
        *,
        settings: Settings = DEFAULT_SETTINGS,
        paths: Paths | None = None,
        feature_settings: FeatureSettings | None = None,
        pipeline_config: FeaturePipelineConfig | None = None,
        config: UniverseFeatureConfig | None = None,
        context_factory: ContextFactory | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if not isinstance(settings, Settings):
            raise TypeError("settings must be Settings.")
        factories = tuple(generator_factories)
        if not factories or any(not callable(factory) for factory in factories):
            raise ValueError("generator_factories must contain callable factories.")
        self.generator_factories = factories
        self.settings = settings
        self.paths = paths or settings.paths
        self.feature_settings = feature_settings
        self.pipeline_config = pipeline_config or FeaturePipelineConfig()
        self.config = config or UniverseFeatureConfig(max_workers=settings.n_jobs)
        self.context_factory = context_factory or (lambda _symbol: FeatureContext())
        if not callable(self.context_factory):
            raise TypeError("context_factory must be callable.")
        self.logger = logger or logging.getLogger(__name__)
        self.last_report: UniverseFeatureReport | None = None

    def transform(
        self,
        universe: Mapping[str, FeatureInput],
    ) -> dict[str, FeatureSet]:
        """Return generated symbols, raising after the batch when configured."""
        result = self.transform_with_report(universe)
        if result.report.failures and self.config.error_policy == "raise":
            raise UniverseFeatureGenerationError(
                f"Feature generation failed for {len(result.report.failures)} of "
                f"{result.report.requested_count} symbols.",
                result,
            )
        return result.feature_sets

    def transform_with_report(
        self,
        universe: Mapping[str, FeatureInput],
    ) -> UniverseFeatureResult:
        """Run the complete batch and always return successful results/report."""
        started = perf_counter()
        items = self._validated_items(universe)
        symbols = tuple(symbol for symbol, _ in items)
        workers = self.config.worker_count(len(items))
        completed: dict[str, FeatureSet] = {}
        failures: dict[str, SymbolFeatureFailure] = {}
        cache_hits: dict[str, int] = {}

        if items:
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="stock-features",
            ) as executor:
                futures: dict[Future[tuple[FeatureSet, int]], str] = {
                    executor.submit(self._generate_symbol, symbol, value): symbol
                    for symbol, value in items
                }
                for future in as_completed(futures):
                    symbol = futures[future]
                    try:
                        feature_set, hits = future.result()
                    except Exception as error:
                        failures[symbol] = SymbolFeatureFailure(
                            symbol=symbol,
                            error_type=type(error).__name__,
                            message=str(error),
                        )
                    else:
                        completed[symbol] = feature_set
                        cache_hits[symbol] = hits

        ordered_results = {
            symbol: completed[symbol]
            for symbol in symbols
            if symbol in completed
        }
        ordered_failures = tuple(
            failures[symbol] for symbol in symbols if symbol in failures
        )
        report = UniverseFeatureReport(
            requested_symbols=symbols,
            completed_symbols=tuple(ordered_results),
            failures=ordered_failures,
            workers=workers,
            duration_seconds=perf_counter() - started,
            cache_hits=sum(cache_hits.values()),
        )
        self.last_report = report
        self.logger.info(
            "Generated features for %d/%d symbols with %d workers in %.3fs.",
            report.completed_count,
            report.requested_count,
            report.workers,
            report.duration_seconds,
        )
        return UniverseFeatureResult(ordered_results, report)

    def _generate_symbol(
        self,
        symbol: str,
        value: FeatureInput,
    ) -> tuple[FeatureSet, int]:
        frame = value.data if isinstance(value, StockData) else value
        context = self.context_factory(symbol)
        if not isinstance(context, FeatureContext):
            raise TypeError("context_factory must return FeatureContext.")
        configured_symbol = context.identity.get("symbol")
        if configured_symbol is not None and configured_symbol != symbol:
            raise ValueError(
                f"Context identity symbol {configured_symbol!r} does not match "
                f"universe symbol {symbol!r}."
            )
        context.identity["symbol"] = symbol
        context.metadata.setdefault("symbol", symbol)
        pipeline = FeaturePipeline(
            context=context,
            logger=self.logger,
            feature_settings=self.feature_settings,
            settings=self.settings,
            paths=self.paths,
            config=self.pipeline_config,
        )
        for factory in self.generator_factories:
            generator = factory()
            if not isinstance(generator, BaseFeatureGenerator):
                raise TypeError(
                    "Every generator factory must return BaseFeatureGenerator."
                )
            pipeline.add(generator)
        result = pipeline.transform(frame)
        hits = sum(stage.cached for stage in pipeline.history)
        return result, hits

    @staticmethod
    def _validated_items(
        universe: Mapping[str, FeatureInput],
    ) -> tuple[tuple[str, FeatureInput], ...]:
        if not isinstance(universe, Mapping):
            raise TypeError("universe must be a symbol-to-data mapping.")
        items: list[tuple[str, FeatureInput]] = []
        normalized_symbols: set[str] = set()
        for raw_symbol, value in universe.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise ValueError("Universe symbols must be non-blank strings.")
            symbol = unicodedata.normalize("NFC", raw_symbol).strip()
            normalized = symbol.casefold()
            if normalized in normalized_symbols:
                raise ValueError(f"Duplicate normalized universe symbol: {symbol!r}.")
            normalized_symbols.add(normalized)
            if not isinstance(value, (pd.DataFrame, StockData)):
                raise TypeError(
                    f"Universe value for {symbol!r} must be DataFrame or StockData."
                )
            stock_symbol = (
                unicodedata.normalize("NFC", value.symbol).strip()
                if isinstance(value, StockData)
                else symbol
            )
            if isinstance(value, StockData) and stock_symbol != symbol:
                raise ValueError(
                    f"Universe key {symbol!r} does not match StockData symbol "
                    f"{value.symbol!r}."
                )
            items.append((symbol, value))
        return tuple(items)
