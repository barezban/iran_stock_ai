"""Canonical end-to-end production training and evaluation orchestration.

This module composes the project's disk-backed stage coordinators.  It does
not reimplement loading, preprocessing, feature engineering, target
generation, selection, dataset construction, or model fitting. Each stage
receives explicit references from its direct predecessor so a run cannot
accidentally mix ``LATEST`` artifacts from unrelated executions.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from typing import Literal, TypeVar

from config.paths import DEFAULT_PATHS, Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.backtest import (
    BacktestConfig,
    BacktestCoordinator,
    BacktestInputBundle,
    BacktestKey,
    BacktestRunReference,
    TradingSessionCalendar,
    backtest_implementation_fingerprint,
)
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint
from src.core.run_manifest import RunManifest, RunManifestStore, RunOutput, RunReference, RunStage

from .run_manifest import training_stages
from src.core.types import PathLikeValue
from src.dataset_builder import (
    ModelDatasetBuildReport,
    ModelDatasetKey,
    SupervisedWalkForwardDatasetBuilder,
)
from src.features import (
    CrossSectionalArtifactReader,
    DiskBackedCrossSectionalCoordinator,
    DiskBackedFeatureCoordinator,
    DiskCrossSectionalReport,
    DiskFeatureCoordinatorConfig,
    DiskFeatureGenerationResult,
    DiskFeatureGenerationReport,
)
from src.features.disk_coordinator import GeneratorFactory
from src.feature_selection import (
    SupervisedSelectionReport,
    TwoStageFeatureSelectionCoordinator,
)
from src.evaluation import (
    EvaluationConfig,
    EvaluationInputBundle,
    EvaluationRunReference,
    ModelEvaluationCoordinator,
    evaluation_implementation_fingerprint,
)
from src.loaders import (
    DirectoryLoadReport,
    DirectoryLoadResult,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
)
from src.models import (
    ModelDatasetInputLoader,
    ModelKey,
    ModelTargetRouter,
    ModelTrainingConfig,
    UnifiedModelTrainingCoordinator,
    UnifiedModelTrainingRun,
)
from src.preprocessing import (
    UniversePreprocessingConfig,
    UniversePreprocessingCoordinator,
    UniversePreprocessingReport,
    UniversePreprocessingResult,
)
from src.targets import (
    DiskBackedTargetUniverseCoordinator,
    DiskTargetGenerationResult,
    PartitionedTargetDatasetReader,
    TargetDatasetReference,
    UniverseAssemblyReport,
    UniverseTargetReport,
)
from src.validation import (
    DatasetBuilderConfig,
    ExpandingWindowSplitResult,
    ExpandingWindowSplitReport,
    ExpandingWindowSplitter,
    FeatureTargetJoinReport,
    FeatureTargetJoiner,
)


ProductionStageName = Literal[
    "run_publication",
    "ingestion",
    "preprocessing",
    "per_symbol_features",
    "cross_sectional_features",
    "targets",
    "walk_forward_planning",
    "feature_selection",
    "dataset_building",
    "model_training",
    "model_evaluation",
    "portfolio_backtesting",
]

PRODUCTION_STAGE_ORDER: tuple[ProductionStageName, ...] = (
    "ingestion",
    "preprocessing",
    "per_symbol_features",
    "cross_sectional_features",
    "targets",
    "walk_forward_planning",
    "feature_selection",
    "dataset_building",
    "model_training",
    "model_evaluation",
)
FOLD_MODEL_TRAINING_STAGE_ORDER: tuple[ProductionStageName, ...] = (
    PRODUCTION_STAGE_ORDER[:-1]
)
PRODUCTION_OPTIONAL_STAGE_ORDER: tuple[ProductionStageName, ...] = (
    "portfolio_backtesting",
)
_ALL_PRODUCTION_STAGES = (*PRODUCTION_STAGE_ORDER, *PRODUCTION_OPTIONAL_STAGE_ORDER)


@dataclass(frozen=True, slots=True)
class ProductionStageReport:
    """Timing record for one successfully completed production stage."""

    name: ProductionStageName
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.name not in _ALL_PRODUCTION_STAGES:
            raise ValueError(f"Unsupported production stage: {self.name!r}.")
        if self.duration_seconds < 0.0:
            raise ValueError("duration_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class FoldModelTrainingReport:
    """Lightweight audit for the raw-to-fold-model training graph."""

    stages: tuple[ProductionStageReport, ...]
    duration_seconds: float
    ingestion: DirectoryLoadReport
    preprocessing: UniversePreprocessingReport
    per_symbol_features: DiskFeatureGenerationReport
    cross_sectional_features: DiskCrossSectionalReport
    target_generation: UniverseTargetReport
    target_assembly: UniverseAssemblyReport
    observation_join: FeatureTargetJoinReport
    walk_forward: ExpandingWindowSplitReport
    supervised_selection: tuple[SupervisedSelectionReport, ...]
    datasets: tuple[ModelDatasetBuildReport, ...]
    model_training: UnifiedModelTrainingRun

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        if tuple(value.name for value in stages) != FOLD_MODEL_TRAINING_STAGE_ORDER:
            raise ValueError("Fold-model training stages must be complete and ordered.")
        if self.duration_seconds < sum(value.duration_seconds for value in stages):
            raise ValueError("Total duration cannot be shorter than its stages.")
        if not isinstance(self.model_training, UnifiedModelTrainingRun):
            raise TypeError("model_training must be UnifiedModelTrainingRun.")
        object.__setattr__(self, "stages", stages)
        object.__setattr__(
            self, "supervised_selection", tuple(self.supervised_selection)
        )
        object.__setattr__(self, "datasets", tuple(self.datasets))


@dataclass(frozen=True, slots=True)
class FoldModelTrainingResult:
    """Immutable artifact graph produced before evaluation or backtesting."""

    run_id: str
    processed_artifacts: Mapping[str, ArtifactReference]
    per_symbol_feature_artifacts: Mapping[str, ArtifactReference]
    cross_sectional_reference: ArtifactReference
    target_reference: TargetDatasetReference
    selection_artifacts: Mapping[ModelDatasetKey, ArtifactReference]
    dataset_artifacts: Mapping[ModelDatasetKey, ArtifactReference]
    model_training: UnifiedModelTrainingRun
    report: FoldModelTrainingReport
    run_reference: RunReference | None = None
    model_references: Mapping[ModelKey, ArtifactReference] = field(init=False)
    prediction_references: Mapping[ModelKey, ArtifactReference] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or len(self.run_id) != 64:
            raise ValueError("run_id must be a SHA-256 fingerprint.")
        processed = dict(self.processed_artifacts)
        features = dict(self.per_symbol_feature_artifacts)
        selections = dict(self.selection_artifacts)
        datasets = dict(self.dataset_artifacts)
        if not processed or tuple(processed) != tuple(features):
            raise ValueError(
                "Processed and per-symbol feature universes must be non-empty and aligned."
            )
        if not selections or not datasets or set(selections) != set(datasets):
            raise ValueError(
                "Selection and dataset artifact keys must be non-empty and identical."
            )
        if not isinstance(self.model_training, UnifiedModelTrainingRun):
            raise TypeError("model_training must be UnifiedModelTrainingRun.")
        if not isinstance(self.report, FoldModelTrainingReport):
            raise TypeError("report must be FoldModelTrainingReport.")
        if self.report.model_training != self.model_training:
            raise ValueError(
                "Fold-training result and report must reference the same training run."
            )
        trained = self.model_training.references
        trained_dataset_keys = {value.key.dataset_key for value in trained}
        if trained_dataset_keys != set(datasets):
            raise ValueError(
                "Model-training coverage must exactly match the model datasets."
            )
        for value in trained:
            if value.dataset_reference != datasets[value.key.dataset_key]:
                raise ValueError(
                    "A trained model references a different production dataset."
                )
        object.__setattr__(self, "processed_artifacts", MappingProxyType(processed))
        object.__setattr__(
            self, "per_symbol_feature_artifacts", MappingProxyType(features)
        )
        object.__setattr__(self, "selection_artifacts", MappingProxyType(selections))
        object.__setattr__(self, "dataset_artifacts", MappingProxyType(datasets))
        object.__setattr__(
            self,
            "model_references",
            MappingProxyType({value.key: value.model_reference for value in trained}),
        )
        object.__setattr__(
            self,
            "prediction_references",
            MappingProxyType(
                {value.key: value.prediction_reference for value in trained}
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionExecutionReport:
    """Complete lightweight audit for a successful production execution."""

    stages: tuple[ProductionStageReport, ...]
    duration_seconds: float
    ingestion: DirectoryLoadReport
    preprocessing: UniversePreprocessingReport
    per_symbol_features: DiskFeatureGenerationReport
    cross_sectional_features: DiskCrossSectionalReport
    target_generation: UniverseTargetReport
    target_assembly: UniverseAssemblyReport
    observation_join: FeatureTargetJoinReport
    walk_forward: ExpandingWindowSplitReport
    supervised_selection: tuple[SupervisedSelectionReport, ...]
    datasets: tuple[ModelDatasetBuildReport, ...]
    model_training: UnifiedModelTrainingRun
    model_evaluation: EvaluationRunReference
    portfolio_backtests: tuple[BacktestRunReference, ...] = ()

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        backtests = tuple(self.portfolio_backtests)
        expected_stages = PRODUCTION_STAGE_ORDER + (
            PRODUCTION_OPTIONAL_STAGE_ORDER if backtests else ()
        )
        if tuple(value.name for value in stages) != expected_stages:
            raise ValueError("Production stages must be complete and ordered.")
        if self.duration_seconds < sum(value.duration_seconds for value in stages):
            raise ValueError("Total duration cannot be shorter than its stages.")
        object.__setattr__(self, "stages", stages)
        object.__setattr__(
            self, "supervised_selection", tuple(self.supervised_selection)
        )
        object.__setattr__(self, "datasets", tuple(self.datasets))
        object.__setattr__(self, "portfolio_backtests", backtests)
        if not isinstance(self.model_training, UnifiedModelTrainingRun):
            raise TypeError("model_training must be UnifiedModelTrainingRun.")
        if not isinstance(self.model_evaluation, EvaluationRunReference):
            raise TypeError("model_evaluation must be EvaluationRunReference.")
        if any(not isinstance(value, BacktestRunReference) for value in backtests):
            raise TypeError(
                "portfolio_backtests must contain BacktestRunReference values."
            )
        horizons = tuple(value.key.horizon for value in backtests)
        if len(horizons) != len(set(horizons)) or tuple(sorted(horizons)) != horizons:
            raise ValueError(
                "portfolio_backtests must have unique increasing horizons."
            )


@dataclass(frozen=True, slots=True)
class ProductionExecutionResult:
    """Immutable artifact graph produced by one complete execution."""

    run_id: str
    processed_artifacts: Mapping[str, ArtifactReference]
    per_symbol_feature_artifacts: Mapping[str, ArtifactReference]
    cross_sectional_reference: ArtifactReference
    target_reference: TargetDatasetReference
    selection_artifacts: Mapping[ModelDatasetKey, ArtifactReference]
    dataset_artifacts: Mapping[ModelDatasetKey, ArtifactReference]
    model_training: UnifiedModelTrainingRun
    evaluation_reference: EvaluationRunReference
    report: ProductionExecutionReport
    run_reference: RunReference | None = None
    backtest_references: Mapping[int, BacktestRunReference] = field(
        default_factory=dict
    )
    model_references: Mapping[ModelKey, ArtifactReference] = field(init=False)
    prediction_references: Mapping[ModelKey, ArtifactReference] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or len(self.run_id) != 64:
            raise ValueError("run_id must be a SHA-256 fingerprint.")
        processed = dict(self.processed_artifacts)
        features = dict(self.per_symbol_feature_artifacts)
        selections = dict(self.selection_artifacts)
        datasets = dict(self.dataset_artifacts)
        backtests = dict(self.backtest_references)
        if not isinstance(self.model_training, UnifiedModelTrainingRun):
            raise TypeError("model_training must be UnifiedModelTrainingRun.")
        if not isinstance(self.evaluation_reference, EvaluationRunReference):
            raise TypeError("evaluation_reference must be EvaluationRunReference.")
        if not isinstance(self.report, ProductionExecutionReport):
            raise TypeError("report must be ProductionExecutionReport.")
        if self.report.model_training != self.model_training:
            raise ValueError(
                "Production result and report must reference the same training run."
            )
        if self.report.model_evaluation != self.evaluation_reference:
            raise ValueError(
                "Production result and report must reference the same evaluation run."
            )
        if tuple(backtests.values()) != self.report.portfolio_backtests:
            raise ValueError(
                "Production result and report must reference the same backtests."
            )
        if tuple(backtests) != tuple(sorted(backtests)) or any(
            not isinstance(horizon, int)
            or isinstance(horizon, bool)
            or horizon <= 0
            or not isinstance(reference, BacktestRunReference)
            or reference.key.horizon != horizon
            for horizon, reference in backtests.items()
        ):
            raise ValueError("backtest_references contain invalid horizon lineage.")
        if not processed or tuple(processed) != tuple(features):
            raise ValueError(
                "Processed and per-symbol feature universes must be non-empty and aligned."
            )
        if not selections or not datasets or set(selections) != set(datasets):
            raise ValueError(
                "Selection and dataset artifact keys must be non-empty and identical."
            )
        object.__setattr__(self, "processed_artifacts", MappingProxyType(processed))
        object.__setattr__(
            self, "per_symbol_feature_artifacts", MappingProxyType(features)
        )
        object.__setattr__(self, "selection_artifacts", MappingProxyType(selections))
        object.__setattr__(self, "dataset_artifacts", MappingProxyType(datasets))
        object.__setattr__(self, "backtest_references", MappingProxyType(backtests))
        trained = self.model_training.references
        trained_dataset_keys = {value.key.dataset_key for value in trained}
        if trained_dataset_keys != set(datasets):
            raise ValueError(
                "Model-training coverage must exactly match the model datasets."
            )
        for value in trained:
            if value.dataset_reference != datasets[value.key.dataset_key]:
                raise ValueError(
                    "A trained model references a different production dataset."
                )
        object.__setattr__(
            self,
            "model_references",
            MappingProxyType({value.key: value.model_reference for value in trained}),
        )
        object.__setattr__(
            self,
            "prediction_references",
            MappingProxyType(
                {value.key: value.prediction_reference for value in trained}
            ),
        )


class ProductionExecutionError(RuntimeError):
    """Identify the failed stage while preserving the original exception."""

    def __init__(
        self,
        stage: ProductionStageName,
        completed_stages: tuple[ProductionStageReport, ...],
        cause: Exception,
    ) -> None:
        self.stage = stage
        self.completed_stages = tuple(completed_stages)
        self.cause = cause
        super().__init__(
            f"Production execution failed during {stage!r} after "
            f"{len(completed_stages)} completed stages: {cause}"
        )


_T = TypeVar("_T")


class ProductionExecutionCoordinator:
    """Execute the canonical raw-to-evaluated-model workflow exactly once.

    Generator factories are required only when a preconfigured
    :class:`DiskBackedFeatureCoordinator` is not injected.  This keeps feature
    choice explicit while providing production defaults for every other stage.
    The same coordinator instance rejects concurrent runs; sequential reruns
    remain safe because stage writers use immutable, content-addressed outputs.
    """

    def __init__(
        self,
        generator_factories: Sequence[GeneratorFactory] | None = None,
        *,
        paths: Paths = DEFAULT_PATHS,
        settings: Settings = DEFAULT_SETTINGS,
        dataset_config: DatasetBuilderConfig | None = None,
        loader: StockDirectoryLoader | None = None,
        preprocessing: UniversePreprocessingCoordinator | None = None,
        feature_generation: DiskBackedFeatureCoordinator | None = None,
        cross_sectional: DiskBackedCrossSectionalCoordinator | None = None,
        target_generation: DiskBackedTargetUniverseCoordinator | None = None,
        selection: TwoStageFeatureSelectionCoordinator | None = None,
        dataset_builder: SupervisedWalkForwardDatasetBuilder | None = None,
        feature_reader: CrossSectionalArtifactReader | None = None,
        target_reader: PartitionedTargetDatasetReader | None = None,
        joiner: FeatureTargetJoiner | None = None,
        splitter: ExpandingWindowSplitter | None = None,
        model_config: ModelTrainingConfig | None = None,
        model_input: ModelDatasetInputLoader | None = None,
        model_router: ModelTargetRouter | None = None,
        model_training: UnifiedModelTrainingCoordinator | None = None,
        model_code_version: str | None = None,
        evaluation_config: EvaluationConfig | None = None,
        model_evaluation: ModelEvaluationCoordinator | None = None,
        evaluation_code_version: str | None = None,
        backtest_calendar: TradingSessionCalendar | None = None,
        backtest_config: BacktestConfig | None = None,
        portfolio_backtesting: BacktestCoordinator | None = None,
        backtest_benchmark_reference: ArtifactReference | None = None,
        backtest_code_version: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        self.paths = paths
        self.settings = settings
        self.dataset_config = dataset_config or DatasetBuilderConfig.from_settings(
            settings
        )
        if not isinstance(self.dataset_config, DatasetBuilderConfig):
            raise TypeError("dataset_config must be DatasetBuilderConfig.")

        self.loader = loader or StockDirectoryLoader(
            paths,
            config=StockDirectoryLoaderConfig(max_workers=settings.n_jobs),
        )
        self.preprocessing = preprocessing or UniversePreprocessingCoordinator(
            paths,
            config=UniversePreprocessingConfig(max_workers=settings.n_jobs),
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
                paths=paths,
                settings=settings,
                config=DiskFeatureCoordinatorConfig(max_workers=settings.n_jobs),
            )
        else:
            if generator_factories is not None:
                raise ValueError(
                    "Supply generator_factories or feature_generation, not both."
                )
            self.feature_generation = feature_generation
        self.cross_sectional = cross_sectional or DiskBackedCrossSectionalCoordinator(
            paths=paths,
            settings=settings,
        )
        self.target_generation = (
            target_generation
            or DiskBackedTargetUniverseCoordinator(paths=paths, settings=settings)
        )
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)
        self.target_reader = target_reader or PartitionedTargetDatasetReader(paths)
        self.joiner = joiner or FeatureTargetJoiner(self.dataset_config)
        self.splitter = splitter or ExpandingWindowSplitter(self.dataset_config)
        self.selection = selection or TwoStageFeatureSelectionCoordinator(
            paths,
            target_reader=self.target_reader,
        )
        self.dataset_builder = dataset_builder or SupervisedWalkForwardDatasetBuilder(
            paths,
            config=self.dataset_config,
            feature_reader=self.feature_reader,
            target_reader=self.target_reader,
        )
        inferred_model_config = getattr(model_training, "config", None)
        self.model_config = model_config or (
            inferred_model_config
            if isinstance(inferred_model_config, ModelTrainingConfig)
            else ModelTrainingConfig.from_settings(
                settings,
                relevance_grade_count=(
                    self.target_generation.target_config.relevance_grade_count
                ),
            )
        )
        if not isinstance(self.model_config, ModelTrainingConfig):
            raise TypeError("model_config must be ModelTrainingConfig.")
        self.model_input = model_input or ModelDatasetInputLoader(paths)
        self.model_router = model_router or ModelTargetRouter(self.model_config)
        self.model_training = model_training or UnifiedModelTrainingCoordinator(
            self.model_config,
            self.target_generation.target_config,
            paths,
        )
        if model_code_version is not None and (
            not isinstance(model_code_version, str) or not model_code_version.strip()
        ):
            raise ValueError("model_code_version must be a non-blank string or None.")
        self.model_code_version = (
            model_code_version.strip()
            if model_code_version is not None
            else self._model_implementation_fingerprint()
        )
        inferred_evaluation_config = getattr(model_evaluation, "config", None)
        self.evaluation_config = evaluation_config or (
            inferred_evaluation_config
            if isinstance(inferred_evaluation_config, EvaluationConfig)
            else EvaluationConfig.from_settings(
                settings,
                model_config=self.model_config,
            )
        )
        if not isinstance(self.evaluation_config, EvaluationConfig):
            raise TypeError("evaluation_config must be EvaluationConfig.")
        self.model_evaluation = model_evaluation or ModelEvaluationCoordinator(
            self.evaluation_config,
            paths,
        )
        if evaluation_code_version is not None and (
            not isinstance(evaluation_code_version, str)
            or not evaluation_code_version.strip()
        ):
            raise ValueError(
                "evaluation_code_version must be a non-blank string or None."
            )
        self.evaluation_code_version = (
            evaluation_code_version.strip()
            if evaluation_code_version is not None
            else evaluation_implementation_fingerprint()
        )
        if backtest_calendar is not None and not isinstance(
            backtest_calendar,
            TradingSessionCalendar,
        ):
            raise TypeError(
                "backtest_calendar must be TradingSessionCalendar or None."
            )
        inferred_backtest_config = getattr(portfolio_backtesting, "config", None)
        self.backtest_config = backtest_config or (
            inferred_backtest_config
            if isinstance(inferred_backtest_config, BacktestConfig)
            else BacktestConfig.from_settings(settings)
        )
        if not isinstance(self.backtest_config, BacktestConfig):
            raise TypeError("backtest_config must be BacktestConfig.")
        if portfolio_backtesting is None:
            self.portfolio_backtesting = (
                None
                if backtest_calendar is None
                else BacktestCoordinator(
                    backtest_calendar,
                    self.backtest_config,
                    paths,
                )
            )
        else:
            self.portfolio_backtesting = portfolio_backtesting
            coordinator_calendar = getattr(portfolio_backtesting, "calendar", None)
            if (
                backtest_calendar is not None
                and coordinator_calendar != backtest_calendar
            ):
                raise ValueError(
                    "Injected backtest coordinator and calendar differ."
                )
        if backtest_config is not None and self.portfolio_backtesting is None:
            raise ValueError(
                "backtest_config requires a calendar or backtest coordinator."
            )
        if backtest_benchmark_reference is not None and not isinstance(
            backtest_benchmark_reference,
            ArtifactReference,
        ):
            raise TypeError(
                "backtest_benchmark_reference must be ArtifactReference or None."
            )
        self.backtest_benchmark_reference = backtest_benchmark_reference
        explicit_benchmark = self.backtest_config.benchmark.kind == "explicit_artifact"
        if explicit_benchmark != (backtest_benchmark_reference is not None):
            raise ValueError(
                "Explicit backtest benchmark configuration and artifact reference "
                "must be supplied together."
            )
        if backtest_code_version is not None and (
            not isinstance(backtest_code_version, str)
            or not backtest_code_version.strip()
        ):
            raise ValueError(
                "backtest_code_version must be a non-blank string or None."
            )
        self.backtest_code_version = (
            backtest_code_version.strip()
            if backtest_code_version is not None
            else backtest_implementation_fingerprint()
        )
        self.logger = logger or logging.getLogger(__name__)
        self._validate_dependencies()
        self.run_store = RunManifestStore(Path(paths.data_dir), Path(paths.data_dir) / "runs")
        self._run_lock = Lock()
        self.last_training_result: FoldModelTrainingResult | None = None
        self.last_result: ProductionExecutionResult | None = None

    def run_fold_training(
        self,
        raw_source: PathLikeValue | None = None,
    ) -> FoldModelTrainingResult:
        """Run the canonical graph through fold-model training only.

        Evaluation, backtesting, production refitting, and registry promotion are
        intentionally outside this entry point.
        """
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This production coordinator is already running.")
        try:
            self.last_result = None
            self.last_training_result = None
            result = self._execute_fold_training(raw_source)
            self.last_training_result = result
            self.logger.info(
                "Fold-model training %s published %d models and predictions in %.3fs.",
                result.run_id[:12],
                len(result.model_references),
                result.report.duration_seconds,
            )
            return result
        finally:
            self._run_lock.release()

    def run(
        self,
        raw_source: PathLikeValue | None = None,
    ) -> ProductionExecutionResult:
        """Run all stages with explicit artifact hand-offs and fail-fast errors."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This production coordinator is already running.")
        started = perf_counter()
        try:
            self.last_result = None
            self.last_training_result = None
            training = self._execute_fold_training(raw_source, started=started)
            self.last_training_result = training
            stage_reports = list(training.report.stages)
            evaluation_reference = self._stage(
                "model_evaluation",
                partial(
                    self._evaluate_models,
                    training.model_training,
                    training.target_reference,
                    training.cross_sectional_reference,
                ),
                stage_reports,
            )
            backtest_references: Mapping[int, BacktestRunReference] = {}
            if self.portfolio_backtesting is not None:
                backtest_references = self._stage(
                    "portfolio_backtesting",
                    partial(
                        self._backtest_models,
                        evaluation_reference,
                        training.processed_artifacts,
                        training.cross_sectional_reference,
                        training.model_training,
                    ),
                    stage_reports,
                )

            result = ProductionExecutionResult(
                run_id=fingerprint(
                    {
                        "processed": tuple(
                            value.artifact_id
                            for value in training.processed_artifacts.values()
                        ),
                        "features": tuple(
                            value.artifact_id
                            for value in training.per_symbol_feature_artifacts.values()
                        ),
                        "cross_sectional": training.cross_sectional_reference.artifact_id,
                        "targets": training.target_reference.dataset_id,
                        "selections": tuple(
                            training.selection_artifacts[key].artifact_id
                            for key in sorted(training.selection_artifacts)
                        ),
                        "datasets": tuple(
                            training.dataset_artifacts[key].artifact_id
                            for key in sorted(training.dataset_artifacts)
                        ),
                        "model_training": training.model_training.data_fingerprint,
                        "model_evaluation": (
                            evaluation_reference.evaluation_fingerprint
                        ),
                        "portfolio_backtests": tuple(
                            backtest_references[horizon].backtest_fingerprint
                            for horizon in sorted(backtest_references)
                        ),
                    }
                ),
                processed_artifacts=training.processed_artifacts,
                per_symbol_feature_artifacts=training.per_symbol_feature_artifacts,
                cross_sectional_reference=training.cross_sectional_reference,
                target_reference=training.target_reference,
                selection_artifacts=training.selection_artifacts,
                dataset_artifacts=training.dataset_artifacts,
                model_training=training.model_training,
                evaluation_reference=evaluation_reference,
                backtest_references=backtest_references,
                report=ProductionExecutionReport(
                    stages=tuple(stage_reports),
                    duration_seconds=perf_counter() - started,
                    ingestion=training.report.ingestion,
                    preprocessing=training.report.preprocessing,
                    per_symbol_features=training.report.per_symbol_features,
                    cross_sectional_features=training.report.cross_sectional_features,
                    target_generation=training.report.target_generation,
                    target_assembly=training.report.target_assembly,
                    observation_join=training.report.observation_join,
                    walk_forward=training.report.walk_forward,
                    supervised_selection=training.report.supervised_selection,
                    datasets=training.report.datasets,
                    model_training=training.model_training,
                    model_evaluation=evaluation_reference,
                    portfolio_backtests=tuple(
                        backtest_references[horizon]
                        for horizon in sorted(backtest_references)
                    ),
                ),
            )
            assert training.run_reference is not None
            training_manifest = self.run_store.read(training.run_reference)
            completion_stages = (
                *training_manifest.stages,
                RunStage("model_evaluation", {
                    "evaluation": RunOutput.artifact(evaluation_reference.reference),
                }, {"acceptance_status": evaluation_reference.acceptance_status.value}),
            )
            workflow = "offline_evaluation"
            expected_stages = PRODUCTION_STAGE_ORDER
            if self.portfolio_backtesting is not None:
                workflow = "offline_backtest"
                expected_stages += PRODUCTION_OPTIONAL_STAGE_ORDER
                completion_stages += (RunStage("portfolio_backtesting", {
                    str(horizon): RunOutput.artifact(ref.reference)
                    for horizon, ref in backtest_references.items()
                }),)
            manifest = RunManifest(
                workflow, expected_stages, completion_stages,
                tuple(result.processed_artifacts),
                configuration_fingerprint({
                    "training": training_manifest.configuration_fingerprint,
                    "evaluation": self.evaluation_config,
                    "backtest": self.backtest_config,
                }),
                fingerprint({"execution": self._execution_code_version(),
                             "evaluation": self.evaluation_code_version,
                             "backtest": self.backtest_code_version}),
                {"execution_id": result.run_id, "training_run_id": training.run_reference.run_id},
            )
            try:
                result = replace(result, run_reference=self.run_store.publish(manifest))
            except Exception as error:
                raise ProductionExecutionError("run_publication", tuple(stage_reports), error) from error
            self.last_result = result
            self.logger.info(
                "Production execution %s published %d models, predictions, and "
                "evaluation %s and %d backtests in %.3fs.",
                result.run_id[:12],
                len(result.model_references),
                result.evaluation_reference.evaluation_fingerprint[:12],
                len(result.backtest_references),
                result.report.duration_seconds,
            )
            return result
        finally:
            self._run_lock.release()

    def _execute_fold_training(
        self,
        raw_source: PathLikeValue | None,
        *,
        started: float | None = None,
    ) -> FoldModelTrainingResult:
        """Execute the shared nine-stage graph while the run lock is held."""
        execution_started = perf_counter() if started is None else started
        stage_reports: list[ProductionStageReport] = []
        loaded = self._stage(
            "ingestion",
            lambda: self._load_universe(raw_source),
            stage_reports,
        )
        ingestion_report = loaded.report
        preprocessed = self._stage(
            "preprocessing",
            partial(self._preprocess_universe, loaded),
            stage_reports,
        )
        del loaded
        processed_references = tuple(preprocessed.artifacts.values())
        generated_features = self._stage(
            "per_symbol_features",
            lambda: self._generate_per_symbol_features(processed_references),
            stage_reports,
        )
        cross_report = self._stage(
            "cross_sectional_features",
            lambda: self._generate_cross_sectional_features(
                tuple(generated_features.artifacts.values())
            ),
            stage_reports,
        )
        generated_targets, target_reference = self._stage(
            "targets",
            lambda: self._generate_targets(processed_references),
            stage_reports,
        )
        join_report, split_result = self._stage(
            "walk_forward_planning",
            lambda: self._build_walk_forward_plans(
                cross_report.output_reference,
                target_reference,
            ),
            stage_reports,
        )
        plans = tuple(split_result.plans.values())
        selected = self._stage(
            "feature_selection",
            partial(
                self.selection.run,
                plans=plans,
                feature_reference=cross_report.output_reference,
                target_reference=target_reference,
            ),
            stage_reports,
        )
        selection_artifacts = {
            ModelDatasetKey(*key): value.write_result.schema.reference
            for key, value in selected.supervised.items()
        }
        datasets = self._stage(
            "dataset_building",
            lambda: self.dataset_builder.build_all(
                tuple(selection_artifacts[key] for key in sorted(selection_artifacts))
            ),
            stage_reports,
        )
        trained_models = self._stage(
            "model_training",
            partial(self._train_models, datasets.artifacts),
            stage_reports,
        )
        result = FoldModelTrainingResult(
            run_id=fingerprint(
                {
                    "processed": tuple(
                        value.artifact_id for value in preprocessed.artifacts.values()
                    ),
                    "features": tuple(
                        value.artifact_id
                        for value in generated_features.artifacts.values()
                    ),
                    "cross_sectional": cross_report.output_reference.artifact_id,
                    "targets": target_reference.dataset_id,
                    "selections": tuple(
                        selection_artifacts[key].artifact_id
                        for key in sorted(selection_artifacts)
                    ),
                    "datasets": tuple(
                        datasets.artifacts[key].artifact_id
                        for key in sorted(datasets.artifacts)
                    ),
                    "model_training": trained_models.data_fingerprint,
                }
            ),
            processed_artifacts=preprocessed.artifacts,
            per_symbol_feature_artifacts=generated_features.artifacts,
            cross_sectional_reference=cross_report.output_reference,
            target_reference=target_reference,
            selection_artifacts=selection_artifacts,
            dataset_artifacts=datasets.artifacts,
            model_training=trained_models,
            report=FoldModelTrainingReport(
                stages=tuple(stage_reports),
                duration_seconds=perf_counter() - execution_started,
                ingestion=ingestion_report,
                preprocessing=preprocessed.report,
                per_symbol_features=generated_features.report,
                cross_sectional_features=cross_report,
                target_generation=generated_targets.generation_report,
                target_assembly=generated_targets.assembly_report,
                observation_join=join_report,
                walk_forward=split_result.report,
                supervised_selection=tuple(
                    selected.supervised[key].report
                    for key in sorted(selected.supervised)
                ),
                datasets=datasets.reports,
                model_training=trained_models,
            ),
        )
        manifest = RunManifest(
            "fold_training", FOLD_MODEL_TRAINING_STAGE_ORDER,
            training_stages(
                result,
                candidate_artifacts={
                    key: value.write_result.schema.reference
                    for key, value in selected.unsupervised.items()
                },
                planning_details={
                    "plan_fingerprint": split_result.report.plan_fingerprint,
                    "total_folds": str(split_result.report.total_folds),
                    "horizons": ",".join(map(str, self.dataset_config.horizons)),
                    "joined_rows": str(join_report.joined_rows),
                },
            ),
            tuple(result.processed_artifacts),
            configuration_fingerprint({"dataset": self.dataset_config, "models": self.model_config}),
            self._execution_code_version(), {"execution_id": result.run_id},
        )
        try:
            result = replace(result, run_reference=self.run_store.publish(manifest))
        except Exception as error:
            raise ProductionExecutionError("run_publication", tuple(stage_reports), error) from error
        del plans, selected, datasets, trained_models
        return result

    def _execution_code_version(self) -> str:
        """Include application composition as well as the trained model version."""
        digest = sha256(self.model_code_version.encode("utf-8"))
        for path in (Path(__file__), Path(__file__).with_name("run_manifest.py")):
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def _backtest_models(
        self,
        evaluation_reference: EvaluationRunReference,
        processed_references: Mapping[str, ArtifactReference],
        diagnostic_context_reference: ArtifactReference,
        training_run: UnifiedModelTrainingRun,
    ) -> Mapping[int, BacktestRunReference]:
        """Backtest every configured horizon using only explicit run lineage."""
        coordinator = self.portfolio_backtesting
        if coordinator is None:
            raise RuntimeError("Portfolio backtesting is not enabled.")
        references: dict[int, BacktestRunReference] = {}
        for horizon in self.backtest_config.horizons:
            folds = tuple(
                sorted(
                    {
                        value.key.fold_id
                        for value in training_run.references
                        if value.key.horizon == horizon
                    }
                )
            )
            if not folds:
                raise RuntimeError(
                    f"No trained model folds cover backtest horizon {horizon}."
                )
            key = BacktestKey(
                strategy_name=self.backtest_config.strategy_name,
                horizon=horizon,
                partition=self.backtest_config.partition,
                fold_ids=folds,
            )
            inputs = BacktestInputBundle(
                key=key,
                evaluation_reference=evaluation_reference,
                processed_market_references=processed_references,
                diagnostic_context_reference=diagnostic_context_reference,
                benchmark_reference=self.backtest_benchmark_reference,
                configuration_fingerprint=configuration_fingerprint(
                    self.backtest_config
                ),
            )
            reference = coordinator.run(
                inputs,
                code_version=self.backtest_code_version,
            )
            if (
                not isinstance(reference, BacktestRunReference)
                or reference.key != key
            ):
                raise RuntimeError(
                    "Backtest coordinator returned disconnected horizon lineage."
                )
            references[horizon] = reference
        return MappingProxyType(references)

    def _build_walk_forward_plans(
        self,
        feature_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
    ) -> tuple[FeatureTargetJoinReport, ExpandingWindowSplitResult]:
        features = self.feature_reader.read(feature_reference)
        targets = self.target_reader.read_reference(target_reference)
        joined = self.joiner.join_with_report(features, targets)
        split = self.splitter.split_with_report(joined.observations)
        report = joined.report
        del features, targets, joined
        return report, split

    def _train_models(
        self,
        dataset_references: Mapping[ModelDatasetKey, ArtifactReference],
    ) -> UnifiedModelTrainingRun:
        """Validate, route, train, and publish every production model output."""
        catalog = self.model_input.inspect_all(dataset_references)
        plan = self.model_router.route(catalog)
        result = self.model_training.run(
            plan,
            code_version=self.model_code_version,
        )
        if not isinstance(result, UnifiedModelTrainingRun):
            raise TypeError(
                "Unified model training must return UnifiedModelTrainingRun."
            )
        expected = dict(dataset_references)
        observed = {value.key.dataset_key: value for value in result.references}
        if set(observed) != set(expected):
            raise RuntimeError(
                "Unified model training did not cover every production dataset."
            )
        if any(
            value.dataset_reference != expected[key] for key, value in observed.items()
        ):
            raise RuntimeError(
                "Unified model training returned disconnected dataset lineage."
            )
        del catalog, plan
        return result

    def _evaluate_models(
        self,
        training_run: UnifiedModelTrainingRun,
        target_reference: TargetDatasetReference,
        diagnostic_context_reference: ArtifactReference,
    ) -> EvaluationRunReference:
        """Evaluate the complete training run against explicit production lineage."""
        inputs = EvaluationInputBundle(
            training_run=training_run,
            target_reference=target_reference,
            configuration_fingerprint=configuration_fingerprint(self.evaluation_config),
            partitions=self.evaluation_config.partitions,
        )
        reference = self.model_evaluation.run(
            inputs,
            diagnostic_context_reference=diagnostic_context_reference,
            code_version=self.evaluation_code_version,
        )
        if not isinstance(reference, EvaluationRunReference):
            raise TypeError("Model evaluation must return EvaluationRunReference.")
        return reference

    def _load_universe(
        self,
        raw_source: PathLikeValue | None,
    ) -> DirectoryLoadResult:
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

    def _generate_targets(
        self,
        processed_references: tuple[ArtifactReference, ...],
    ) -> tuple[DiskTargetGenerationResult, TargetDatasetReference]:
        result = self.target_generation.run(processed_references)
        if not result.generation_report.success:
            raise RuntimeError(
                f"Target generation reported {len(result.generation_report.failures)} "
                "symbol failures."
            )
        expected_sources = tuple(
            sorted(processed_references, key=lambda item: item.name)
        )
        if result.source_references != expected_sources:
            raise RuntimeError("Target lineage does not match the processed universe.")
        reference = self.target_reader.reference(result.write_result.manifest_path)
        return result, reference

    def _stage(
        self,
        name: ProductionStageName,
        operation: Callable[[], _T],
        completed: list[ProductionStageReport],
    ) -> _T:
        started = perf_counter()
        self.logger.info("Starting production stage %s.", name)
        try:
            result = operation()
        except Exception as error:
            self.logger.exception("Production stage %s failed.", name)
            raise ProductionExecutionError(name, tuple(completed), error) from error
        report = ProductionStageReport(name, perf_counter() - started)
        completed.append(report)
        self.logger.info(
            "Completed production stage %s in %.3fs.",
            name,
            report.duration_seconds,
        )
        return result

    def _validate_dependencies(self) -> None:
        dependencies = (
            self.loader,
            self.preprocessing,
            self.feature_generation,
            self.cross_sectional,
            self.target_generation,
            self.feature_reader,
            self.target_reader,
            self.selection,
            self.dataset_builder,
            self.model_input,
            self.model_training,
            self.model_evaluation,
            *(
                ()
                if self.portfolio_backtesting is None
                else (self.portfolio_backtesting,)
            ),
        )
        for dependency in dependencies:
            dependency_paths = getattr(dependency, "paths", None)
            if (
                dependency_paths is None
                or dependency_paths.data_dir != self.paths.data_dir
            ):
                raise ValueError(
                    "Every production dependency must share the configured data root."
                )
        if (
            self.target_generation.target_config.horizons
            != self.dataset_config.horizons
        ):
            raise ValueError(
                "Target-generation and dataset-builder horizons must match exactly."
            )
        if self.dataset_builder.config != self.dataset_config:
            raise ValueError(
                "The dataset builder must use the production dataset configuration."
            )
        if self.joiner.config != self.dataset_config:
            raise ValueError(
                "The joiner must use the production dataset configuration."
            )
        if self.splitter.config != self.dataset_config:
            raise ValueError(
                "The splitter must use the production dataset configuration."
            )
        if self.model_router.config != self.model_config:
            raise ValueError(
                "The model router must use the production model configuration."
            )
        if self.model_training.config != self.model_config:
            raise ValueError(
                "The model trainer must use the production model configuration."
            )
        if self.model_training.target_config != self.target_generation.target_config:
            raise ValueError(
                "Model training and target generation must use the same target "
                "configuration."
            )
        if self.model_evaluation.config != self.evaluation_config:
            raise ValueError(
                "The model evaluator must use the production evaluation configuration."
            )
        if self.portfolio_backtesting is not None:
            if getattr(self.portfolio_backtesting, "config", None) != self.backtest_config:
                raise ValueError(
                    "The backtest coordinator must use the production backtest "
                    "configuration."
                )
            if self.backtest_config.horizons != self.settings.forecast_horizons:
                raise ValueError(
                    "Backtest and production forecast horizons must match exactly."
                )
            if not callable(getattr(self.portfolio_backtesting, "run", None)):
                raise TypeError("Backtest coordinator must provide run().")
        for dependency, method in (
            (self.model_input, "inspect_all"),
            (self.model_router, "route"),
            (self.model_training, "run"),
            (self.model_evaluation, "run"),
        ):
            if not callable(getattr(dependency, method, None)):
                raise TypeError(f"Model dependency must provide {method}().")
        supervised = getattr(self.selection, "supervised", None)
        supervised_config = getattr(supervised, "config", None)
        if (
            supervised_config is not None
            and supervised_config.minimum_ranking_group_size
            != self.dataset_config.minimum_ranking_group_size
        ):
            raise ValueError(
                "Feature selection and dataset building must use the same "
                "minimum ranking-group size."
            )

    @staticmethod
    def _model_implementation_fingerprint() -> str:
        """Hash the complete model package used to publish trained artifacts."""
        model_root = Path(__file__).resolve().parents[1] / "models"
        sources = tuple(sorted(model_root.rglob("*.py")))
        if not sources:
            raise RuntimeError("Cannot fingerprint an empty model implementation.")
        digest = sha256()
        for source in sources:
            digest.update(source.relative_to(model_root).as_posix().encode("utf-8"))
            digest.update(source.read_bytes())
        return digest.hexdigest()
