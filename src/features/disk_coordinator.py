"""Full-universe disk orchestration for per-symbol feature generation."""

from __future__ import annotations

import logging
import os
import platform
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
from inspect import getsourcefile
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Literal, Mapping, TypeAlias

from config.feature_registry import FeatureSettings
from config.paths import DEFAULT_PATHS, Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.provenance import configuration_fingerprint
from src.core.run_manifest import RunManifestStore, RunReference
from src.preprocessing import ProcessedDataReader
from src.utils.progress import NullProgressReporter, ProgressReporter, ProgressStatus
from .progress import phase, progress, reported_run, symbol_scope

from .artifact_io import FeatureDataWriteResult, FeatureDataWriter
from .base import BaseFeatureGenerator, FeatureContext, FeatureSet
from .pipeline import FeaturePipeline, FeaturePipelineConfig, FeaturePipelineReport


ErrorPolicy = Literal["raise", "skip"]
GeneratorFactory: TypeAlias = Callable[[], BaseFeatureGenerator]
ContextFactory: TypeAlias = Callable[[str], FeatureContext]


@dataclass(frozen=True, slots=True)
class DiskFeatureCoordinatorConfig:
    """Parallelism and error policy for an all-symbol feature invocation."""

    max_workers: int = 1
    error_policy: ErrorPolicy = "raise"

    def __post_init__(self) -> None:
        if not isinstance(self.max_workers, int) or isinstance(self.max_workers, bool):
            raise TypeError("max_workers must be an integer.")
        if self.max_workers == 0 or self.max_workers < -1:
            raise ValueError("max_workers must be -1 or a positive integer.")
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")

    def worker_count(self, symbol_count: int) -> int:
        """Resolve workers without imposing an input batch size."""
        configured = os.cpu_count() or 1 if self.max_workers == -1 else self.max_workers
        return max(1, min(configured, symbol_count))


@dataclass(frozen=True, slots=True)
class SymbolFeatureArtifactResult:
    """Lightweight successful result for one persisted symbol feature set."""

    symbol: str
    source_reference: ArtifactReference
    feature_reference: ArtifactReference
    rows: int
    feature_count: int
    artifact_reused: bool
    report: FeaturePipelineReport


@dataclass(frozen=True, slots=True)
class SymbolFeatureArtifactFailure:
    """One isolated disk-backed feature-generation failure."""

    symbol: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class DiskFeatureGenerationReport:
    """Audit summary for one all-symbol processed-to-feature invocation."""

    requested_symbols: tuple[str, ...]
    completed_symbols: tuple[str, ...]
    failures: tuple[SymbolFeatureArtifactFailure, ...]
    workers: int
    duration_seconds: float
    rows: int
    generated_features: int
    artifacts_reused: int

    @property
    def success(self) -> bool:
        return not self.failures


@dataclass(frozen=True, slots=True)
class DiskFeatureGenerationResult:
    """Feature references and reports without any retained market DataFrames."""

    artifacts: Mapping[str, ArtifactReference]
    symbols: tuple[SymbolFeatureArtifactResult, ...]
    report: DiskFeatureGenerationReport
    run_reference: RunReference | None = None

    def __post_init__(self) -> None:
        artifacts = dict(self.artifacts)
        if tuple(artifacts) != self.report.completed_symbols:
            raise ValueError("Artifact order must match completed symbols.")
        if tuple(value.symbol for value in self.symbols) != tuple(artifacts):
            raise ValueError("Symbol results must match feature artifacts.")
        if any(
            artifacts[value.symbol] != value.feature_reference
            for value in self.symbols
        ):
            raise ValueError("Symbol results contain disconnected feature references.")
        object.__setattr__(self, "artifacts", MappingProxyType(artifacts))


class DiskFeatureGenerationError(RuntimeError):
    """Raised after a disk-backed batch under the ``raise`` error policy."""

    def __init__(self, result: DiskFeatureGenerationResult) -> None:
        self.result = result
        super().__init__(
            f"Feature generation failed for {len(result.report.failures)} of "
            f"{len(result.report.requested_symbols)} processed symbols."
        )


@dataclass(frozen=True, slots=True)
class _SymbolOutcome:
    generated: _GeneratedSymbol | None
    error: Exception | None


@dataclass(frozen=True, slots=True)
class _GeneratedSymbol:
    symbol: str
    source_reference: ArtifactReference
    feature_set: FeatureSet
    configuration_fingerprint: str
    report: FeaturePipelineReport


class DiskBackedFeatureCoordinator:
    """Read all processed artifacts, generate all features, then publish.

    This coordinator follows the existing pipeline boundary and therefore accepts
    per-symbol generators only. ``CrossSectionalFeaturePipeline`` remains a
    separate universe-level phase because its input and partitioning contract is
    fundamentally different.
    """

    def __init__(
        self,
        generator_factories: Sequence[GeneratorFactory],
        *,
        paths: Paths = DEFAULT_PATHS,
        settings: Settings = DEFAULT_SETTINGS,
        feature_settings: FeatureSettings | None = None,
        pipeline_config: FeaturePipelineConfig | None = None,
        config: DiskFeatureCoordinatorConfig | None = None,
        processed_reader: ProcessedDataReader | None = None,
        feature_writer: FeatureDataWriter | None = None,
        context_factory: ContextFactory | None = None,
        logger: logging.Logger | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        factories = tuple(generator_factories)
        if not factories or any(not callable(value) for value in factories):
            raise ValueError("generator_factories must contain callable factories.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        self.generator_factories = factories
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        self.paths = paths
        self.settings = settings
        self.feature_settings = feature_settings or settings.features
        self.pipeline_config = pipeline_config or FeaturePipelineConfig()
        self.config = config or DiskFeatureCoordinatorConfig()
        if not isinstance(self.feature_settings, FeatureSettings):
            raise TypeError("feature_settings must be FeatureSettings.")
        if not isinstance(self.pipeline_config, FeaturePipelineConfig):
            raise TypeError("pipeline_config must be FeaturePipelineConfig.")
        if not isinstance(self.config, DiskFeatureCoordinatorConfig):
            raise TypeError("config must be DiskFeatureCoordinatorConfig.")
        self.processed_reader = processed_reader or ProcessedDataReader(paths)
        self.feature_writer = feature_writer or FeatureDataWriter(paths)
        if not isinstance(self.processed_reader, ProcessedDataReader):
            raise TypeError("processed_reader must be ProcessedDataReader.")
        if not isinstance(self.feature_writer, FeatureDataWriter):
            raise TypeError("feature_writer must be FeatureDataWriter.")
        if (
            self.processed_reader.paths.data_dir != paths.data_dir
            or self.feature_writer.paths.data_dir != paths.data_dir
        ):
            raise ValueError("Coordinator readers and writers must share data_dir.")
        self.context_factory = context_factory or (lambda _symbol: FeatureContext())
        if not callable(self.context_factory):
            raise TypeError("context_factory must be callable.")
        self.logger = logger or logging.getLogger(__name__)
        prototypes = self._create_generators()
        if any(value.category == "cross_sectional" for value in prototypes):
            raise ValueError(
                "Cross-sectional generators require the disk-backed panel phase."
            )
        self._base_configuration_identity = {
            "pipeline": self.pipeline_config,
            "feature_settings": self.feature_settings,
            "generators": tuple(value.cache_parameters() for value in prototypes),
            "generator_order": tuple(value.name for value in prototypes),
            "runtime": self._runtime_identity(),
        }
        self.code_version = self._implementation_fingerprint(prototypes)
        self.last_report: DiskFeatureGenerationReport | None = None
        del prototypes

    @reported_run("per_symbol_features")
    def run(
        self,
        references: Iterable[ArtifactReference] | None = None,
    ) -> DiskFeatureGenerationResult:
        """Load the full universe before processing and publish after it completes."""
        self.last_report = None
        started = perf_counter()
        phase("discovering processed inputs")
        source_references = tuple(
            self.processed_reader.latest_references()
            if references is None
            else references
        )
        if not source_references:
            raise ValueError("No processed feature inputs were supplied.")
        reporting = progress()
        assert reporting is not None
        reporting.total = len(source_references)
        reporting.overall(ProgressStatus.STARTED)
        requested: list[str] = []
        outcomes: dict[str, _SymbolOutcome] = {}
        seen: set[str] = set()
        loaded_inputs = {}
        for reference in source_references:
            phase("reading processed inputs", task="reading", symbol=reference.name,
                  completed=len(loaded_inputs), total=len(source_references), unit="stocks")
            self._validate_reference(reference)
            normalized = unicodedata.normalize("NFC", reference.name).casefold()
            if normalized in seen:
                raise ValueError(f"Duplicate normalized processed symbol: {reference.name!r}.")
            seen.add(normalized)
            requested.append(reference.name)
            loaded_inputs[reference.name] = (
                reference,
                self.processed_reader.read(reference),
            )
        workers = self.config.worker_count(len(source_references))
        phase("processed inputs loaded", task="reading", completed=len(loaded_inputs),
              total=len(source_references), unit="stocks", status=ProgressStatus.COMPLETED)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="universe-stock-features") as executor:
            futures: dict[Future[_SymbolOutcome], str] = {
                executor.submit(copy_context().run, self._generate_symbol, reference, loaded): symbol
                for symbol, (reference, loaded) in loaded_inputs.items()
            }
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    outcomes[symbol] = future.result()
                except Exception as error:
                    outcomes[symbol] = _SymbolOutcome(None, error)
                successful = sum(outcome.error is None for outcome in outcomes.values())
                phase("stocks with all features generated", task="generation",
                      completed=successful, total=len(source_references), unit="stocks",
                      symbol=symbol, message=f"Failed stocks: {len(outcomes) - successful}",
                      status=ProgressStatus.RUNNING)
        successful = sum(outcome.error is None for outcome in outcomes.values())
        phase("stock computations finished", task="generation", completed=successful,
              total=len(source_references), unit="stocks",
              status=ProgressStatus.FAILED if any(o.error for o in outcomes.values()) else ProgressStatus.COMPLETED)
        failures = tuple(
            SymbolFeatureArtifactFailure(
                symbol=symbol,
                error_type=type(outcome.error).__name__,
                message=str(outcome.error),
            )
            for symbol in requested
            if (outcome := outcomes[symbol]).error is not None
        )
        if failures and self.config.error_policy == "raise":
            report = DiskFeatureGenerationReport(
                requested_symbols=tuple(requested), completed_symbols=(),
                failures=failures, workers=workers,
                duration_seconds=perf_counter() - started, rows=0,
                generated_features=0, artifacts_reused=0,
            )
            result = DiskFeatureGenerationResult({}, (), report)
            self.last_report = report
            raise DiskFeatureGenerationError(result)

        persisted: list[SymbolFeatureArtifactResult] = []
        for symbol in requested:
            generated = outcomes[symbol].generated
            if generated is None:
                continue
            phase("publishing per-symbol artifact", symbol=symbol, task="writing")
            write_result: FeatureDataWriteResult = self.feature_writer.write(
                generated.symbol,
                generated.feature_set,
                source_reference=generated.source_reference,
                configuration_fingerprint=generated.configuration_fingerprint,
                code_version=self.code_version,
            )
            persisted.append(SymbolFeatureArtifactResult(
                symbol=generated.symbol,
                source_reference=generated.source_reference,
                feature_reference=write_result.reference,
                rows=len(generated.feature_set.dataframe),
                feature_count=generated.feature_set.num_features,
                artifact_reused=write_result.reused,
                report=generated.report,
            ))
            reporting.published += 1
            reporting.reused += int(write_result.reused)
            phase("per-symbol artifact published", symbol=symbol, task="writing",
                  status=ProgressStatus.REUSED if write_result.reused else ProgressStatus.COMPLETED)
            reporting.overall()
        typed_successes = tuple(persisted)
        artifacts = {value.symbol: value.feature_reference for value in typed_successes}
        report = DiskFeatureGenerationReport(
            requested_symbols=tuple(requested),
            completed_symbols=tuple(artifacts),
            failures=failures,
            workers=workers,
            duration_seconds=perf_counter() - started,
            rows=sum(value.rows for value in typed_successes),
            generated_features=sum(
                value.feature_count for value in typed_successes
            ),
            artifacts_reused=sum(value.artifact_reused for value in typed_successes),
        )
        run_reference = None
        if report.success:
            phase("publishing completed feature collection")
            run_reference = RunManifestStore(
                Path(self.paths.data_dir), Path(self.paths.feature_data_dir) / "runs"
            ).publish_collection(
                "per_symbol_features", artifacts, expected_symbols=tuple(requested),
                stage=ArtifactStage.FEATURES,
                configuration_fingerprint=configuration_fingerprint(self._base_configuration_identity),
                code_version=self.code_version,
                sources={reference.name: reference for reference in source_references},
            )
        result = DiskFeatureGenerationResult(artifacts, typed_successes, report, run_reference)
        self.last_report = report
        self.logger.info(
            "Generated and published features for %d/%d processed symbols in %.3fs.",
            len(artifacts),
            len(requested),
            report.duration_seconds,
        )
        del loaded_inputs, outcomes, persisted
        return result

    @symbol_scope
    def _generate_symbol(self, reference: ArtifactReference, processed: object) -> _SymbolOutcome:
        feature_set = None
        pipeline = None
        try:
            context = self.context_factory(processed.symbol)
            if not isinstance(context, FeatureContext):
                raise TypeError("context_factory must return FeatureContext.")
            configured_symbol = context.identity.get("symbol")
            if configured_symbol is not None and configured_symbol != processed.symbol:
                raise ValueError("Feature context symbol does not match its artifact.")
            context.identity["symbol"] = processed.symbol
            context.metadata.setdefault("symbol", processed.symbol)
            pipeline = FeaturePipeline(
                context=context,
                logger=self.logger,
                feature_settings=self.feature_settings,
                settings=self.settings,
                paths=self.paths,
                config=self.pipeline_config,
            )
            for generator in self._create_generators():
                pipeline.add(generator)
            feature_set = pipeline.transform(processed.dataframe)
            report = pipeline.last_report
            if report is None or not report.success:
                raise RuntimeError("Feature pipeline produced no success report.")
            feature_configuration = configuration_fingerprint(
                {
                    "base": self._base_configuration_identity,
                    "context_identity": context.identity,
                }
            )
            return _SymbolOutcome(
                _GeneratedSymbol(
                    symbol=processed.symbol,
                    source_reference=reference,
                    feature_set=feature_set,
                    configuration_fingerprint=feature_configuration,
                    report=report,
                ),
                None,
            )
        except Exception as error:
            return _SymbolOutcome(None, error)
        finally:
            if pipeline is not None:
                del pipeline

    def _create_generators(self) -> tuple[BaseFeatureGenerator, ...]:
        generators = tuple(factory() for factory in self.generator_factories)
        if any(not isinstance(value, BaseFeatureGenerator) for value in generators):
            raise TypeError("Every generator factory must return BaseFeatureGenerator.")
        return generators

    @staticmethod
    def _validate_reference(reference: ArtifactReference) -> None:
        if not isinstance(reference, ArtifactReference):
            raise TypeError("references must contain ArtifactReference values.")
        if reference.stage is not ArtifactStage.PROCESSED:
            raise ValueError("Feature inputs must reference processed artifacts.")

    @staticmethod
    def _runtime_identity() -> dict[str, str]:
        packages: dict[str, str] = {}
        for package in ("numpy", "pandas", "pandas-ta"):
            try:
                packages[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                packages[package] = "not-installed"
        return {"python": platform.python_version(), **packages}

    @staticmethod
    def _implementation_fingerprint(
        generators: tuple[BaseFeatureGenerator, ...],
    ) -> str:
        classes = {
            ancestor
            for root in (BaseFeatureGenerator, FeaturePipeline, *(type(x) for x in generators))
            for ancestor in root.__mro__
            if ancestor is not object
        }
        sources: dict[str, Path] = {}
        fallbacks: list[str] = []
        for class_ in classes:
            qualified = f"{class_.__module__}.{class_.__qualname__}"
            try:
                source_name = getsourcefile(class_)
            except TypeError:
                source_name = None
            if source_name is None or not Path(source_name).is_file():
                fallbacks.append(qualified)
            else:
                sources[qualified] = Path(source_name).resolve()
        feature_dir = Path(__file__).resolve().parent
        for name in ("shared_cache.py", "utils.py", "configuration.py"):
            source = feature_dir / name
            if source.is_file():
                sources[f"src.features.{source.stem}"] = source
        digest = sha256()
        for qualified, source in sorted(sources.items()):
            digest.update(qualified.encode("utf-8"))
            digest.update(source.read_bytes())
        for qualified in sorted(fallbacks):
            digest.update(qualified.encode("utf-8"))
        return digest.hexdigest()
