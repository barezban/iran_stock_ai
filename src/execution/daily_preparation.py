"""Isolated raw-to-cross-sectional preparation for daily inference.

This coordinator owns only daily market-data preparation. It deliberately has
no dependency on targets, datasets, model training, evaluation, refitting, or
registry promotion.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from typing import Literal, TypeVar

from config.paths import DEFAULT_PATHS, Paths
from config.settings import Settings
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint
from src.core.run_manifest import RunManifest, RunManifestStore, RunReference

from .run_manifest import preparation_stages
from src.core.types import PathLikeValue
from src.features import (
    DiskBackedCrossSectionalCoordinator,
    DiskBackedFeatureCoordinator,
    DiskCrossSectionalReport,
    DiskFeatureCoordinatorConfig,
    DiskFeatureGenerationReport,
    DiskFeatureGenerationResult,
)
from src.features.disk_coordinator import GeneratorFactory
from src.loaders import (
    DirectoryLoadReport,
    DirectoryLoadResult,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
)
from src.preprocessing import (
    UniversePreprocessingConfig,
    UniversePreprocessingCoordinator,
    UniversePreprocessingReport,
    UniversePreprocessingResult,
)


DailyPreparationStageName = Literal[
    "run_publication",
    "ingestion",
    "preprocessing",
    "per_symbol_features",
    "cross_sectional_features",
]

DAILY_PREPARATION_STAGE_ORDER: tuple[DailyPreparationStageName, ...] = (
    "ingestion",
    "preprocessing",
    "per_symbol_features",
    "cross_sectional_features",
)


@dataclass(frozen=True, slots=True)
class DailyPreparationStageReport:
    """Timing record for one completed daily preparation stage."""

    name: DailyPreparationStageName
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.name not in DAILY_PREPARATION_STAGE_ORDER:
            raise ValueError(f"Unsupported daily preparation stage: {self.name!r}.")
        if self.duration_seconds < 0.0:
            raise ValueError("duration_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class DailyPreparationReport:
    """Complete audit report without retaining market DataFrames."""

    stages: tuple[DailyPreparationStageReport, ...]
    duration_seconds: float
    ingestion: DirectoryLoadReport
    preprocessing: UniversePreprocessingReport
    per_symbol_features: DiskFeatureGenerationReport
    cross_sectional_features: DiskCrossSectionalReport

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        if tuple(value.name for value in stages) != DAILY_PREPARATION_STAGE_ORDER:
            raise ValueError("Daily preparation stages must be complete and ordered.")
        if self.duration_seconds < sum(value.duration_seconds for value in stages):
            raise ValueError("Total duration cannot be shorter than its stages.")
        object.__setattr__(self, "stages", stages)


@dataclass(frozen=True, slots=True)
class DailyPreparationResult:
    """Lightweight artifact graph for one daily feature generation."""

    run_id: str
    processed_artifacts: Mapping[str, ArtifactReference]
    per_symbol_feature_artifacts: Mapping[str, ArtifactReference]
    cross_sectional_reference: ArtifactReference
    report: DailyPreparationReport
    run_reference: RunReference | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or len(self.run_id) != 64:
            raise ValueError("run_id must be a SHA-256 fingerprint.")
        processed = dict(self.processed_artifacts)
        features = dict(self.per_symbol_feature_artifacts)
        if not processed or tuple(processed) != tuple(features):
            raise ValueError(
                "Processed and feature artifacts must be non-empty and symbol-aligned."
            )
        if any(
            value.stage is not ArtifactStage.PROCESSED
            for value in processed.values()
        ):
            raise ValueError("processed_artifacts must contain processed references.")
        if any(
            value.stage is not ArtifactStage.FEATURES for value in features.values()
        ):
            raise ValueError("per_symbol_feature_artifacts must contain feature references.")
        if (
            not isinstance(self.cross_sectional_reference, ArtifactReference)
            or self.cross_sectional_reference.stage is not ArtifactStage.FEATURES
        ):
            raise ValueError("cross_sectional_reference must be a feature reference.")
        if not isinstance(self.report, DailyPreparationReport):
            raise TypeError("report must be DailyPreparationReport.")
        object.__setattr__(self, "processed_artifacts", MappingProxyType(processed))
        object.__setattr__(
            self,
            "per_symbol_feature_artifacts",
            MappingProxyType(features),
        )


class DailyPreparationError(RuntimeError):
    """Identify the failed daily preparation stage and completed stages."""

    def __init__(
        self,
        stage: DailyPreparationStageName,
        completed_stages: tuple[DailyPreparationStageReport, ...],
        cause: Exception,
    ) -> None:
        self.stage = stage
        self.completed_stages = tuple(completed_stages)
        self.cause = cause
        super().__init__(
            f"Daily preparation failed during {stage!r} after "
            f"{len(completed_stages)} completed stages: {cause}"
        )


_T = TypeVar("_T")


class DailyPreparationCoordinator:
    """Prepare one isolated daily cross-sectional feature generation."""

    def __init__(
        self,
        generator_factories: Sequence[GeneratorFactory] | None = None,
        *,
        paths: Paths = DEFAULT_PATHS,
        daily_paths: Paths | None = None,
        settings: Settings | None = None,
        loader: StockDirectoryLoader | None = None,
        preprocessing: UniversePreprocessingCoordinator | None = None,
        feature_generation: DiskBackedFeatureCoordinator | None = None,
        cross_sectional: DiskBackedCrossSectionalCoordinator | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        runtime_settings = settings or Settings.from_env(paths=paths)
        if not isinstance(runtime_settings, Settings):
            raise TypeError("settings must be a Settings instance or None.")
        if runtime_settings.paths.data_dir != paths.data_dir:
            raise ValueError("Settings and base paths must share data_dir.")
        resolved_daily = daily_paths or paths.for_daily_inference()
        if not isinstance(resolved_daily, Paths):
            raise TypeError("daily_paths must be a Paths instance or None.")
        self.base_paths = paths
        self.paths = resolved_daily
        self._validate_path_profile()
        self.settings = (
            runtime_settings
            if runtime_settings.paths == resolved_daily
            else replace(runtime_settings, paths=resolved_daily)
        )
        self.loader = loader or StockDirectoryLoader(
            resolved_daily,
            config=StockDirectoryLoaderConfig(max_workers=runtime_settings.n_jobs),
        )
        self.preprocessing = preprocessing or UniversePreprocessingCoordinator(
            resolved_daily,
            config=UniversePreprocessingConfig(max_workers=runtime_settings.n_jobs),
        )
        if feature_generation is None:
            factories = tuple(generator_factories or ())
            if not factories:
                raise ValueError(
                    "generator_factories are required when feature_generation "
                    "is not supplied."
                )
            self.feature_generation = DiskBackedFeatureCoordinator(
                factories,
                paths=resolved_daily,
                settings=self.settings,
                config=DiskFeatureCoordinatorConfig(
                    max_workers=runtime_settings.n_jobs
                ),
            )
        else:
            if generator_factories is not None:
                raise ValueError(
                    "Supply generator_factories or feature_generation, not both."
                )
            self.feature_generation = feature_generation
        self.cross_sectional = cross_sectional or DiskBackedCrossSectionalCoordinator(
            paths=resolved_daily,
            settings=self.settings,
        )
        self.logger = logger or logging.getLogger(__name__)
        self._validate_dependencies()
        self.run_store = RunManifestStore(
            Path(self.paths.data_dir), Path(self.paths.feature_data_dir) / "runs"
        )
        self._run_lock = Lock()
        self.last_result: DailyPreparationResult | None = None

    def run(
        self,
        raw_source: PathLikeValue | None = None,
    ) -> DailyPreparationResult:
        """Execute the four stages using explicit artifact references."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This daily preparation coordinator is already running.")
        started = perf_counter()
        stages: list[DailyPreparationStageReport] = []
        self.last_result = None
        try:
            loaded = self._stage(
                "ingestion",
                lambda: self._load_universe(raw_source),
                stages,
            )
            ingestion_report = loaded.report
            preprocessed = self._stage(
                "preprocessing",
                partial(self._preprocess_universe, loaded),
                stages,
            )
            del loaded
            generated = self._stage(
                "per_symbol_features",
                lambda: self._generate_per_symbol_features(
                    tuple(preprocessed.artifacts.values())
                ),
                stages,
            )
            cross_sectional = self._stage(
                "cross_sectional_features",
                lambda: self._generate_cross_sectional_features(
                    tuple(generated.artifacts.values())
                ),
                stages,
            )
            result = DailyPreparationResult(
                run_id=fingerprint(
                    {
                        "processed": tuple(
                            value.artifact_id
                            for value in preprocessed.artifacts.values()
                        ),
                        "features": tuple(
                            value.artifact_id for value in generated.artifacts.values()
                        ),
                        "cross_sectional": (
                            cross_sectional.output_reference.artifact_id
                        ),
                    }
                ),
                processed_artifacts=preprocessed.artifacts,
                per_symbol_feature_artifacts=generated.artifacts,
                cross_sectional_reference=cross_sectional.output_reference,
                report=DailyPreparationReport(
                    stages=tuple(stages),
                    duration_seconds=perf_counter() - started,
                    ingestion=ingestion_report,
                    preprocessing=preprocessed.report,
                    per_symbol_features=generated.report,
                    cross_sectional_features=cross_sectional,
                ),
            )
            manifest = RunManifest(
                "daily_preparation", DAILY_PREPARATION_STAGE_ORDER,
                preparation_stages(result), tuple(result.processed_artifacts),
                configuration_fingerprint(self.settings),
                sha256(Path(__file__).read_bytes()).hexdigest(),
                {"execution_id": result.run_id},
            )
            try:
                result = replace(result, run_reference=self.run_store.publish(manifest))
            except Exception as error:
                raise DailyPreparationError("run_publication", tuple(stages), error) from error
            self.last_result = result
            self.logger.info(
                "Daily preparation %s published features for %d symbols in %.3fs.",
                result.run_id[:12],
                len(result.per_symbol_feature_artifacts),
                result.report.duration_seconds,
            )
            return result
        finally:
            self._run_lock.release()

    def _load_universe(self, raw_source: PathLikeValue | None) -> DirectoryLoadResult:
        result = self.loader.load_with_report(raw_source)
        if result.report.failures:
            raise RuntimeError(
                f"Ingestion reported {len(result.report.failures)} failed source files."
            )
        if not result.stocks:
            raise RuntimeError("Ingestion produced an empty stock universe.")
        return result

    def _preprocess_universe(
        self,
        loaded: DirectoryLoadResult,
    ) -> UniversePreprocessingResult:
        result = self.preprocessing.run(loaded.stocks)
        if not result.report.success:
            raise RuntimeError(
                f"Preprocessing reported {len(result.report.failures)} symbol failures."
            )
        if tuple(result.artifacts) != result.report.requested_symbols:
            raise RuntimeError(
                "Preprocessing did not publish the complete ingested universe."
            )
        return result

    def _generate_per_symbol_features(
        self,
        processed_references: tuple[ArtifactReference, ...],
    ) -> DiskFeatureGenerationResult:
        result = self.feature_generation.run(processed_references)
        if not result.report.success:
            raise RuntimeError(
                "Per-symbol feature generation reported "
                f"{len(result.report.failures)} failures."
            )
        expected = tuple(value.name for value in processed_references)
        if tuple(result.artifacts) != expected:
            raise RuntimeError(
                "Per-symbol feature outputs do not cover every processed symbol."
            )
        return result

    def _generate_cross_sectional_features(
        self,
        feature_references: tuple[ArtifactReference, ...],
    ) -> DiskCrossSectionalReport:
        report = self.cross_sectional.run(feature_references)
        expected_ids = tuple(
            value.artifact_id
            for value in sorted(feature_references, key=lambda item: item.name)
        )
        if report.input_artifact_ids != expected_ids:
            raise RuntimeError(
                "Cross-sectional lineage does not match per-symbol feature outputs."
            )
        return report

    def _stage(
        self,
        name: DailyPreparationStageName,
        operation: Callable[[], _T],
        completed: list[DailyPreparationStageReport],
    ) -> _T:
        started = perf_counter()
        self.logger.info("Starting daily preparation stage %s.", name)
        try:
            result = operation()
        except Exception as error:
            self.logger.exception("Daily preparation stage %s failed.", name)
            raise DailyPreparationError(name, tuple(completed), error) from error
        report = DailyPreparationStageReport(name, perf_counter() - started)
        completed.append(report)
        self.logger.info(
            "Completed daily preparation stage %s in %.3fs.",
            name,
            report.duration_seconds,
        )
        return result

    def _validate_path_profile(self) -> None:
        if self.paths.data_dir != self.base_paths.data_dir:
            raise ValueError("Daily and base paths must share data_dir.")
        isolated_names = (
            "raw_data_dir",
            "processed_data_dir",
            "feature_data_dir",
            "cache_data_dir",
        )
        isolated = tuple(getattr(self.paths, name) for name in isolated_names)
        offline = tuple(getattr(self.base_paths, name) for name in isolated_names)
        if len(set(isolated)) != len(isolated) or any(
            daily == training for daily, training in zip(isolated, offline, strict=True)
        ):
            raise ValueError(
                "Daily raw, processed, feature, and cache paths must be distinct "
                "from each other and from their offline counterparts."
            )
        for name in (
            "model_data_dir",
            "prediction_data_dir",
            "target_data_dir",
            "dataset_data_dir",
            "evaluation_data_dir",
            "backtest_data_dir",
        ):
            if getattr(self.paths, name) != getattr(self.base_paths, name):
                raise ValueError(f"Daily preparation must preserve shared {name}.")

    def _validate_dependencies(self) -> None:
        for dependency in (
            self.loader,
            self.preprocessing,
            self.feature_generation,
            self.cross_sectional,
        ):
            if getattr(dependency, "paths", None) != self.paths:
                raise ValueError(
                    "Every daily preparation dependency must use the daily path profile."
                )
        for dependency, method in (
            (self.loader, "load_with_report"),
            (self.preprocessing, "run"),
            (self.feature_generation, "run"),
            (self.cross_sectional, "run"),
        ):
            if not callable(getattr(dependency, method, None)):
                raise TypeError(
                    f"Daily preparation dependency must provide {method}()."
                )


__all__ = [
    "DAILY_PREPARATION_STAGE_ORDER",
    "DailyPreparationCoordinator",
    "DailyPreparationError",
    "DailyPreparationReport",
    "DailyPreparationResult",
    "DailyPreparationStageName",
    "DailyPreparationStageReport",
]
