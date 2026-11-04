"""Full-universe processed-to-target orchestration."""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from config.paths import DEFAULT_PATHS, Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, TargetGenerationError
from src.preprocessing import ProcessedDataReader
from src.utils.progress import NullProgressReporter, ProgressReporter, ProgressStatus
from .progress import current_progress, phase, reported_run

from .assembly import (
    UniverseAssemblyConfig,
    UniverseAssemblyReport,
    UniverseTargetAssembler,
)
from .configuration import TargetConfig
from .dataset_writer import (
    PartitionedTargetDatasetWriter,
    TargetDatasetWriteResult,
)
from .universe import (
    UniverseTargetConfig,
    UniverseTargetPipeline,
    UniverseTargetReport,
    UniverseTargetResult,
)
from .validation import TargetSet


@dataclass(frozen=True, slots=True)
class DiskTargetCoordinatorConfig:
    """All-universe target execution policy.

    The stage intentionally exposes no batch-size setting: every processed
    artifact is loaded before target generation begins.
    """


@dataclass(frozen=True, slots=True)
class DiskTargetGenerationResult:
    """Persisted output and audits without retained target DataFrames."""

    source_references: tuple[ArtifactReference, ...]
    write_result: TargetDatasetWriteResult
    generation_report: UniverseTargetReport
    assembly_report: UniverseAssemblyReport

    def __post_init__(self) -> None:
        if self.write_result.manifest.source_artifacts != self.source_references:
            raise ValueError("Target manifest lineage is disconnected from its result.")
        if tuple(value.name for value in self.source_references) != (
            self.generation_report.completed_symbols
        ):
            raise ValueError("Completed symbols do not match processed lineage.")
        if self.assembly_report.symbols != self.generation_report.completed_symbols:
            raise ValueError("Assembly symbols do not match generated symbols.")


class DiskTargetGenerationError(TargetGenerationError):
    """Raised when strict disk-backed universe generation cannot publish."""

    def __init__(self, report: UniverseTargetReport) -> None:
        self.report = report
        super().__init__(
            f"Target generation failed for {len(report.failures)} of "
            f"{report.requested_count} processed symbols; no universe dataset "
            "was published."
        )


class DiskBackedTargetUniverseCoordinator:
    """Load all processed artifacts, generate all targets, then publish them."""

    def __init__(
        self,
        target_config: TargetConfig | None = None,
        *,
        paths: Paths = DEFAULT_PATHS,
        settings: Settings = DEFAULT_SETTINGS,
        universe_config: UniverseTargetConfig | None = None,
        config: DiskTargetCoordinatorConfig | None = None,
        processed_reader: ProcessedDataReader | None = None,
        target_writer: PartitionedTargetDatasetWriter | None = None,
        logger: logging.Logger | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        self.paths = paths
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        self.settings = settings
        self.target_config = target_config or TargetConfig.from_settings(settings)
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        self.universe_config = universe_config or UniverseTargetConfig(
            max_workers=settings.n_jobs
        )
        self.config = config or DiskTargetCoordinatorConfig()
        if not isinstance(self.universe_config, UniverseTargetConfig):
            raise TypeError("universe_config must be UniverseTargetConfig.")
        if not isinstance(self.config, DiskTargetCoordinatorConfig):
            raise TypeError("config must be DiskTargetCoordinatorConfig.")
        self.processed_reader = processed_reader or ProcessedDataReader(paths)
        self.target_writer = target_writer or PartitionedTargetDatasetWriter(paths)
        if not isinstance(self.processed_reader, ProcessedDataReader):
            raise TypeError("processed_reader must be ProcessedDataReader.")
        if not isinstance(self.target_writer, PartitionedTargetDatasetWriter):
            raise TypeError("target_writer must be PartitionedTargetDatasetWriter.")
        if (
            self.processed_reader.paths.data_dir != paths.data_dir
            or self.target_writer.paths.data_dir != paths.data_dir
        ):
            raise ValueError("Coordinator reader and writer must share data_dir.")
        self.logger = logger or logging.getLogger(__name__)
        self.last_report: UniverseTargetReport | None = None

    @reported_run
    def run(
        self,
        references: Iterable[ArtifactReference] | None = None,
    ) -> DiskTargetGenerationResult:
        """Generate, grade, persist, and release a processed-symbol universe."""
        phase("discovering and validating processed inputs")
        sources = self._validate_references(
            self.processed_reader.latest_references()
            if references is None
            else tuple(references)
        )
        pipeline = UniverseTargetPipeline(
            self.target_config,
            settings=self.settings,
            paths=self.paths,
            config=self.universe_config,
            logger=self.logger,
        )
        reporting = current_progress()
        assert reporting is not None
        reporting.total = len(sources) * len(self.target_config.horizons)
        reporting.generation(ProgressStatus.STARTED)
        universe = {}
        for reference in sources:
            phase("reading processed stocks", task="reading", symbol=reference.name,
                  completed=len(universe), total=len(sources), unit="stocks")
            loaded = self.processed_reader.read(reference)
            universe[loaded.symbol] = loaded.dataframe
        phase("processed stocks loaded", task="reading", completed=len(universe),
              total=len(sources), unit="stocks", status=ProgressStatus.COMPLETED)
        generated = pipeline.generate_with_report(universe)
        target_sets: dict[str, TargetSet] = generated.target_sets
        report = generated.report
        self.last_report = report
        reporting.generation(ProgressStatus.COMPLETED if report.success else ProgressStatus.FAILED)
        if report.failures and self.universe_config.error_policy == "raise":
            del target_sets, pipeline
            raise DiskTargetGenerationError(report)
        if not target_sets:
            del pipeline
            raise DiskTargetGenerationError(report)

        completed_sources = tuple(
            reference for reference in sources if reference.name in target_sets
        )
        assembler = UniverseTargetAssembler(
            self.target_config,
            config=UniverseAssemblyConfig(
                allow_partial_universe=self.universe_config.error_policy == "skip"
            ),
        )
        phase("assembling universe and grading relevance")
        assembled_result = assembler.assemble_with_report(
            UniverseTargetResult(target_sets, report)
        )
        phase("validating and publishing market target dataset")
        write_result = self.target_writer.write(
            assembled_result.target_set,
            source_references=completed_sources,
        )
        result = DiskTargetGenerationResult(
            source_references=completed_sources,
            write_result=write_result,
            generation_report=report,
            assembly_report=assembled_result.report,
        )
        del assembled_result, assembler, target_sets, pipeline, generated, universe
        return result

    @staticmethod
    def _validate_references(
        references: tuple[ArtifactReference, ...],
    ) -> tuple[ArtifactReference, ...]:
        if not references:
            raise ValueError("No processed artifacts were supplied.")
        if any(
            not isinstance(value, ArtifactReference)
            or value.stage is not ArtifactStage.PROCESSED
            for value in references
        ):
            raise ArtifactContractError(
                "Target universe inputs must be processed artifact references."
            )
        normalized = [unicodedata.normalize("NFC", value.name).casefold() for value in references]
        if len(normalized) != len(set(normalized)):
            raise ArtifactContractError("Processed target symbols must be unique.")
        return tuple(sorted(references, key=lambda value: value.name))
