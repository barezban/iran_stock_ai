"""Parallel feature generation for a complete in-memory stock universe."""

from __future__ import annotations

import logging
import os
import platform
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
from inspect import getsourcefile
from pathlib import Path
from time import perf_counter
from typing import Literal, TypeAlias

import pandas as pd

from config.feature_registry import FeatureSettings
from config.paths import Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.cache import CacheIdentity, CacheManager, fingerprint
from src.core.exceptions import (
    CacheCorruptionError,
    CacheMissError,
    FeatureGenerationError,
)
from src.core.stock_data import StockData

from .base import BaseFeatureGenerator, FeatureContext, FeatureSet
from .pipeline import FeaturePipeline, FeaturePipelineConfig


ErrorPolicy = Literal["raise", "skip"]
FeatureInput: TypeAlias = pd.DataFrame | StockData
GeneratorFactory: TypeAlias = Callable[[], BaseFeatureGenerator]
ContextFactory: TypeAlias = Callable[[str], FeatureContext]


@dataclass(frozen=True, slots=True)
class UniverseFeatureConfig:
    """Parallel execution, failure policy, and final feature-set caching."""

    max_workers: int = -1
    error_policy: ErrorPolicy = "raise"
    cache_enabled: bool = True
    refresh_cache: bool = False

    def __post_init__(self) -> None:
        if self.max_workers == 0 or self.max_workers < -1:
            raise ValueError("max_workers must be -1 or a positive integer.")
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")
        if not isinstance(self.cache_enabled, bool):
            raise TypeError("cache_enabled must be bool.")
        if not isinstance(self.refresh_cache, bool):
            raise TypeError("refresh_cache must be bool.")

    def worker_count(self, symbol_count: int) -> int:
        """Resolve a positive worker count for the complete universe."""
        if symbol_count <= 0:
            return 0
        configured = os.cpu_count() or 1 if self.max_workers == -1 else self.max_workers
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
    symbol_cache_hits: int = 0
    cache_misses: int = 0
    cache_regenerations: int = 0
    stage_cache_hits: int = 0
    cache_enabled: bool = True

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


@dataclass(frozen=True, slots=True)
class _SymbolGenerationResult:
    feature_set: FeatureSet
    cache_status: Literal["disabled", "hit", "miss", "regenerated"]
    stage_cache_hits: int = 0


class UniverseFeatureGenerationError(FeatureGenerationError):
    """Raised after a configured fail-fast universe run has completed."""

    def __init__(self, message: str, result: UniverseFeatureResult) -> None:
        super().__init__(message)
        self.result = result


class UniverseFeaturePipeline:
    """Generate features for every supplied symbol with isolated pipelines.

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
        self.cache = CacheManager(self.paths.cache_data_dir)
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
        cache_results: dict[str, _SymbolGenerationResult] = {}

        if items:
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="stock-features",
            ) as executor:
                futures: dict[Future[_SymbolGenerationResult], str] = {
                    executor.submit(self._generate_symbol, symbol, value): symbol
                    for symbol, value in items
                }
                for future in as_completed(futures):
                    symbol = futures[future]
                    try:
                        generation = future.result()
                    except Exception as error:
                        failures[symbol] = SymbolFeatureFailure(
                            symbol=symbol,
                            error_type=type(error).__name__,
                            message=str(error),
                        )
                    else:
                        completed[symbol] = generation.feature_set
                        cache_results[symbol] = generation

        ordered_results = {
            symbol: completed[symbol] for symbol in symbols if symbol in completed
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
            cache_hits=sum(
                result.cache_status == "hit" for result in cache_results.values()
            )
            + sum(result.stage_cache_hits for result in cache_results.values()),
            symbol_cache_hits=sum(
                result.cache_status == "hit" for result in cache_results.values()
            ),
            cache_misses=sum(
                result.cache_status == "miss" for result in cache_results.values()
            ),
            cache_regenerations=sum(
                result.cache_status == "regenerated"
                for result in cache_results.values()
            ),
            stage_cache_hits=sum(
                result.stage_cache_hits for result in cache_results.values()
            ),
            cache_enabled=self.config.cache_enabled,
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
    ) -> _SymbolGenerationResult:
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
        generators = self._create_generators()
        identity = self._symbol_cache_identity(symbol, frame, context, generators)

        if self.config.cache_enabled and not self.config.refresh_cache:
            try:
                cached = self.cache.load(identity)
                self._validate_cached_feature_set(cached, frame)
            except CacheMissError:
                pass
            except (CacheCorruptionError, TypeError, ValueError) as error:
                self.logger.warning(
                    "Regenerating invalid feature cache for %s: %s", symbol, error
                )
                self.cache.invalidate(identity)
                return self._generate_and_cache(
                    symbol, frame, context, generators, identity, "regenerated"
                )
            else:
                cached.metadata = dict(cached.metadata)
                cached.metadata.update(
                    symbol_cache_status="hit",
                    symbol_cache_identity=identity.digest,
                )
                return _SymbolGenerationResult(cached, "hit")

        status: Literal["disabled", "miss", "regenerated"]
        if not self.config.cache_enabled:
            status = "disabled"
        elif self.config.refresh_cache:
            self.cache.invalidate(identity)
            status = "regenerated"
        else:
            status = "miss"
        return self._generate_and_cache(
            symbol, frame, context, generators, identity, status
        )

    def _generate_and_cache(
        self,
        symbol: str,
        frame: pd.DataFrame,
        context: FeatureContext,
        generators: tuple[BaseFeatureGenerator, ...],
        identity: CacheIdentity,
        status: Literal["disabled", "miss", "regenerated"],
    ) -> _SymbolGenerationResult:
        pipeline = FeaturePipeline(
            context=context,
            logger=self.logger,
            feature_settings=self.feature_settings,
            settings=self.settings,
            paths=self.paths,
            config=self.pipeline_config,
        )
        for generator in generators:
            pipeline.add(generator)
        result = pipeline.transform(frame)
        result.metadata.update(
            symbol=symbol,
            symbol_cache_status=status,
            symbol_cache_identity=identity.digest,
        )
        if self.config.cache_enabled:
            self.cache.save(identity, result)
        return _SymbolGenerationResult(
            result,
            status,
            sum(stage.cached for stage in pipeline.history),
        )

    def _create_generators(self) -> tuple[BaseFeatureGenerator, ...]:
        generators = tuple(factory() for factory in self.generator_factories)
        if any(not isinstance(item, BaseFeatureGenerator) for item in generators):
            raise TypeError("Every generator factory must return BaseFeatureGenerator.")
        return generators

    def _symbol_cache_identity(
        self,
        symbol: str,
        frame: pd.DataFrame,
        context: FeatureContext,
        generators: tuple[BaseFeatureGenerator, ...],
    ) -> CacheIdentity:
        """Build a complete identity for one symbol's final feature matrix."""
        enabled_groups = (
            sorted(self.feature_settings.enabled_groups)
            if self.feature_settings is not None
            else None
        )
        return CacheIdentity.create(
            namespace="symbol_feature_set",
            name=symbol,
            version="1",
            input_data=frame,
            config={
                "symbol": symbol,
                "context_identity": context.identity,
                "generators": [item.cache_parameters() for item in generators],
                "generator_order": [item.name for item in generators],
                "enabled_feature_groups": enabled_groups,
                "pipeline": self.pipeline_config,
                "runtime": self._runtime_identity(),
            },
            code_version=self._implementation_fingerprint(generators),
        )

    @staticmethod
    def _implementation_fingerprint(
        generators: tuple[BaseFeatureGenerator, ...],
    ) -> str:
        """Fingerprint source files whose code determines cached feature values."""
        root_classes = {BaseFeatureGenerator, FeaturePipeline}
        root_classes.update(type(generator) for generator in generators)
        classes = {
            ancestor
            for class_ in root_classes
            for ancestor in class_.__mro__
            if ancestor is not object
        }
        sources: dict[str, Path] = {}
        fallback: list[str] = []
        for class_ in classes:
            qualified_name = f"{class_.__module__}.{class_.__qualname__}"
            try:
                source = getsourcefile(class_)
            except TypeError:
                source = None
            if source and Path(source).is_file():
                sources[qualified_name] = Path(source).resolve()
            else:
                fallback.append(qualified_name)
        feature_dir = Path(__file__).resolve().parent
        for module_name in ("causality", "configuration", "registry"):
            path = feature_dir / f"{module_name}.py"
            if path.is_file():
                sources[f"src.features.{module_name}"] = path
        digest = sha256()
        for qualified_name, path in sorted(sources.items()):
            digest.update(qualified_name.encode("utf-8"))
            digest.update(path.read_bytes())
        digest.update(fingerprint(sorted(fallback)).encode("ascii"))
        return digest.hexdigest()

    @staticmethod
    def _runtime_identity() -> dict[str, str]:
        packages = {}
        for package in ("numpy", "pandas", "pandas-ta"):
            try:
                packages[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                packages[package] = "not-installed"
        return {"python": platform.python_version(), **packages}

    @staticmethod
    def _validate_cached_feature_set(cached: object, source: pd.DataFrame) -> None:
        if not isinstance(cached, FeatureSet):
            raise CacheCorruptionError("Cached artifact is not a FeatureSet.")
        frame = cached.dataframe
        if not frame.index.equals(source.index) or len(frame) != len(source):
            raise CacheCorruptionError("Cached FeatureSet row identity is invalid.")
        if not frame.columns.is_unique:
            raise CacheCorruptionError("Cached FeatureSet columns are not unique.")
        missing_sources = [column for column in source if column not in frame]
        missing_features = [
            column for column in cached.feature_columns if column not in frame
        ]
        if missing_sources or missing_features:
            raise CacheCorruptionError("Cached FeatureSet schema is incomplete.")
        registered = set(cached.feature_columns)
        if set(cached.feature_owners) != registered:
            raise CacheCorruptionError("Cached FeatureSet ownership is inconsistent.")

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
