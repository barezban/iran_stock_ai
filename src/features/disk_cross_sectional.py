"""Full-universe disk orchestration for cross-sectional market features."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from inspect import getsourcefile
from pathlib import Path
from time import perf_counter

from config.paths import DEFAULT_PATHS, Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.utils.progress import NullProgressReporter, ProgressReporter, ProgressStatus
from .progress import phase, progress, reported_run

from .artifact_io import FeatureDataReader
from .base import FeatureSet
from .cross_sectional import CrossSectionalFeatures
from .cross_sectional_artifact import (
    CrossSectionalArtifactWriteResult,
    CrossSectionalArtifactWriter,
)
from .cross_sectional_pipeline import CrossSectionalFeaturePipeline
from .pipeline import FeaturePipelineConfig


@dataclass(frozen=True, slots=True)
class DiskCrossSectionalConfig:
    """Full-panel execution policy.

    The empty configuration is intentional: the stage always reads and
    processes the entire persisted per-symbol feature universe at once.
    """


@dataclass(frozen=True, slots=True)
class DiskCrossSectionalReport:
    """Audit summary for one complete market-wide generation."""

    symbols: tuple[str, ...]
    input_artifact_ids: tuple[str, ...]
    output_reference: ArtifactReference
    dates: int
    partitions: int
    rows: int
    feature_count: int
    history_rows: int
    duration_seconds: float
    artifact_reused: bool


class DiskBackedCrossSectionalCoordinator:
    """Load every symbol feature set, transform one panel, and write one file."""

    def __init__(
        self,
        generator: CrossSectionalFeatures | None = None,
        *,
        paths: Paths = DEFAULT_PATHS,
        settings: Settings = DEFAULT_SETTINGS,
        pipeline_config: FeaturePipelineConfig | None = None,
        config: DiskCrossSectionalConfig | None = None,
        feature_reader: FeatureDataReader | None = None,
        artifact_writer: CrossSectionalArtifactWriter | None = None,
        logger: logging.Logger | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        self.generator = generator or CrossSectionalFeatures()
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        if not isinstance(self.generator, CrossSectionalFeatures):
            raise TypeError("generator must be CrossSectionalFeatures.")
        self.paths = paths
        self.settings = settings
        self.pipeline_config = pipeline_config or FeaturePipelineConfig()
        self.config = config or DiskCrossSectionalConfig()
        if not isinstance(self.pipeline_config, FeaturePipelineConfig):
            raise TypeError("pipeline_config must be FeaturePipelineConfig.")
        if not isinstance(self.config, DiskCrossSectionalConfig):
            raise TypeError("config must be DiskCrossSectionalConfig.")
        self.feature_reader = feature_reader or FeatureDataReader(paths)
        self.artifact_writer = artifact_writer or CrossSectionalArtifactWriter(paths)
        if not isinstance(self.feature_reader, FeatureDataReader):
            raise TypeError("feature_reader must be FeatureDataReader.")
        if not isinstance(self.artifact_writer, CrossSectionalArtifactWriter):
            raise TypeError("artifact_writer must be CrossSectionalArtifactWriter.")
        if (
            self.feature_reader.paths.data_dir != paths.data_dir
            or self.artifact_writer.paths.data_dir != paths.data_dir
        ):
            raise ValueError("Coordinator reader and writer must share data_dir.")
        self.logger = logger or logging.getLogger(__name__)
        self.history_rows = self._required_history_rows(self.generator)
        self.code_version = self._implementation_fingerprint()
        self.last_report: DiskCrossSectionalReport | None = None

    @reported_run("cross_sectional_features")
    def run(
        self,
        references: Iterable[ArtifactReference] | None = None,
    ) -> DiskCrossSectionalReport:
        """Read all feature artifacts, process the full panel, then publish it."""
        started = perf_counter()
        phase("discovering and validating per-symbol inputs")
        sources = self._validate_references(
            self.feature_reader.latest_references()
            if references is None
            else tuple(references)
        )
        if len(sources) < self.generator.config.minimum_symbols:
            raise ArtifactContractError(
                "Persisted universe contains fewer symbols than minimum_symbols."
            )

        universe: dict[str, FeatureSet] = {}
        reporting = progress()
        assert reporting is not None
        reporting.total = 1
        reporting.overall(ProgressStatus.STARTED)
        for reference in sources:
            phase("reading per-symbol features", task="reading", symbol=reference.name,
                  completed=len(universe), total=len(sources), unit="stocks")
            loaded = self.feature_reader.read(reference)
            universe[reference.name] = loaded.feature_set
            phase("per-symbol features read", task="reading", symbol=reference.name,
                  completed=len(universe), total=len(sources), unit="stocks",
                  status=ProgressStatus.RUNNING)
        phase("per-symbol features loaded", task="reading", completed=len(universe),
              total=len(sources), unit="stocks", status=ProgressStatus.COMPLETED)
        pipeline = CrossSectionalFeaturePipeline(
            self.generator,
            settings=self.settings,
            paths=self.paths,
            pipeline_config=self.pipeline_config,
            logger=self.logger,
        )
        phase("assembling and validating full market panel")
        output = pipeline.transform(universe)
        phase("validating output identity and preparing publication")
        date_column = self.generator.config.date_column
        market_dates = output.dataframe[date_column]
        config_identity = configuration_fingerprint(
            {
                "execution_policy": "full_universe_single_file",
                "generator": self.generator.cache_parameters(),
                "pipeline": self.pipeline_config,
            }
        )
        phase("publishing cross-sectional artifact")
        written: CrossSectionalArtifactWriteResult = self.artifact_writer.write(
            output,
            source_references=sources,
            configuration_fingerprint=config_identity,
            code_version=self.code_version,
            date_column=date_column,
            symbol_column=self.generator.config.symbol_column,
        )
        report = DiskCrossSectionalReport(
            symbols=tuple(value.name for value in sources),
            input_artifact_ids=tuple(value.artifact_id for value in sources),
            output_reference=written.reference,
            dates=int(market_dates.nunique()),
            partitions=len(written.manifest.partitions),
            rows=written.manifest.rows,
            feature_count=int(written.manifest.attributes["feature_count"]),
            history_rows=0,
            duration_seconds=perf_counter() - started,
            artifact_reused=written.reused,
        )
        self.last_report = report
        reporting.published = 1
        reporting.reused = int(written.reused)
        phase("cross-sectional artifact published", status=ProgressStatus.REUSED
              if written.reused else ProgressStatus.COMPLETED)
        del universe, pipeline, output, market_dates
        return report

    @staticmethod
    def _validate_references(
        references: tuple[ArtifactReference, ...],
    ) -> tuple[ArtifactReference, ...]:
        if not references:
            raise ValueError("No per-symbol feature artifacts were supplied.")
        if any(
            not isinstance(value, ArtifactReference)
            or value.stage is not ArtifactStage.FEATURES
            for value in references
        ):
            raise ArtifactContractError(
                "Cross-sectional inputs must reference feature artifacts."
            )
        normalized = tuple(value.name.casefold() for value in references)
        if len(normalized) != len(set(normalized)):
            raise ArtifactContractError("Cross-sectional symbols must be unique.")
        return tuple(sorted(references, key=lambda value: value.name))

    @staticmethod
    def _required_history_rows(generator: CrossSectionalFeatures) -> int:
        """Compatibility helper; full-panel execution needs no overlap rows."""
        if not isinstance(generator, CrossSectionalFeatures):
            raise TypeError("generator must be CrossSectionalFeatures.")
        return 0

    def _implementation_fingerprint(self) -> str:
        classes = (
            type(self),
            type(self.generator),
            CrossSectionalFeaturePipeline,
            CrossSectionalArtifactWriter,
        )
        paths: set[Path] = {Path(__file__).resolve()}
        for class_ in classes:
            source = getsourcefile(class_)
            if source is not None:
                paths.add(Path(source).resolve())
        digest = sha256()
        for path in sorted(paths, key=str):
            digest.update(str(path).encode("utf-8"))
            digest.update(path.read_bytes())
        return digest.hexdigest()
