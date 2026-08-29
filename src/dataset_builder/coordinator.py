"""Unified orchestration for complete walk-forward dataset construction."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, TypeVar

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import DatasetBuildError
from src.targets import UniverseTargetSet
from src.features.selection import SupervisedSelectionSchema
from src.validation import (
    DatasetBuilderConfig,
    ExpandingWindowSplitReport,
    ExpandingWindowSplitter,
    FeatureJoinInput,
    FeatureTargetJoinReport,
    FeatureTargetJoiner,
    WalkForwardPlan,
)

from .artifact_writer import FoldDatasetArtifactWriter
from .contracts import HorizonFoldDataset
from .model_contracts import ModelDatasetKey
from .leakage import LeakageAuditReport, LeakageGuard
from .materializer import (
    FoldDatasetMaterializationReport,
    FoldDatasetMaterializer,
)
from .ranking_groups import RankingGroupBuildReport, RankingGroupBuilder
from .selected_feature_input import SelectedFeatureInputLoader

if TYPE_CHECKING:
    from .supervised_dataset import SupervisedDatasetBuildResult


ResultT = TypeVar("ResultT")


@dataclass(frozen=True, slots=True)
class FoldDatasetBuildReport:
    """Fingerprint-linked audit trail for one horizon/fold build."""

    fold_id: int
    horizon: int
    leakage: LeakageAuditReport
    ranking_groups: RankingGroupBuildReport
    materialization: FoldDatasetMaterializationReport
    dataset_fingerprint: str

    def __post_init__(self) -> None:
        for name in ("fold_id", "horizon"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if not isinstance(self.leakage, LeakageAuditReport):
            raise TypeError("leakage must be LeakageAuditReport.")
        if not isinstance(self.ranking_groups, RankingGroupBuildReport):
            raise TypeError("ranking_groups must be RankingGroupBuildReport.")
        if not isinstance(
            self.materialization,
            FoldDatasetMaterializationReport,
        ):
            raise TypeError(
                "materialization must be FoldDatasetMaterializationReport."
            )
        identities = (
            (self.leakage.fold_id, self.leakage.horizon),
            (self.ranking_groups.fold_id, self.ranking_groups.horizon),
            (self.materialization.fold_id, self.materialization.horizon),
        )
        if any(value != (self.fold_id, self.horizon) for value in identities):
            raise ValueError("Component reports must match the fold identity.")
        if (
            self.leakage.result_fingerprint
            != self.ranking_groups.source_fingerprint
            or self.leakage.result_fingerprint
            != self.materialization.source_fingerprint
        ):
            raise ValueError("Leakage-safe source fingerprints are disconnected.")
        if (
            self.ranking_groups.result_fingerprint
            != self.materialization.ranking_group_fingerprint
        ):
            raise ValueError("Ranking-group fingerprints are disconnected.")
        if (
            not isinstance(self.dataset_fingerprint, str)
            or len(self.dataset_fingerprint) != 64
            or self.dataset_fingerprint != self.materialization.result_fingerprint
        ):
            raise ValueError("Dataset fingerprint must match materialization output.")


@dataclass(frozen=True, slots=True)
class WalkForwardDatasetBuildReport:
    """Complete audit for one universe-wide walk-forward build."""

    horizons: tuple[int, ...]
    total_folds: int
    duration_seconds: float
    configuration_fingerprint: str
    feature_target_join: FeatureTargetJoinReport
    expanding_window_split: ExpandingWindowSplitReport
    folds: tuple[FoldDatasetBuildReport, ...]
    result_fingerprint: str

    def __post_init__(self) -> None:
        horizons = tuple(self.horizons)
        folds = tuple(self.folds)
        if not horizons or tuple(sorted(set(horizons))) != horizons:
            raise ValueError("horizons must be unique and increasing.")
        if not isinstance(self.total_folds, int) or isinstance(self.total_folds, bool):
            raise TypeError("total_folds must be an integer.")
        if self.total_folds <= 0 or self.total_folds != len(folds):
            raise ValueError("total_folds must match the fold reports.")
        if (
            not isinstance(self.duration_seconds, (int, float))
            or isinstance(self.duration_seconds, bool)
            or not math.isfinite(float(self.duration_seconds))
            or self.duration_seconds < 0.0
        ):
            raise ValueError("duration_seconds must be finite and non-negative.")
        object.__setattr__(self, "duration_seconds", float(self.duration_seconds))
        if not isinstance(self.feature_target_join, FeatureTargetJoinReport):
            raise TypeError("feature_target_join must be FeatureTargetJoinReport.")
        if not isinstance(
            self.expanding_window_split,
            ExpandingWindowSplitReport,
        ):
            raise TypeError(
                "expanding_window_split must be ExpandingWindowSplitReport."
            )
        if any(not isinstance(value, FoldDatasetBuildReport) for value in folds):
            raise TypeError("folds must contain FoldDatasetBuildReport instances.")
        if self.expanding_window_split.horizons != horizons:
            raise ValueError("Split-report horizons must match build horizons.")
        if self.expanding_window_split.total_folds != self.total_folds:
            raise ValueError("Split and build fold counts must agree.")
        if (
            self.feature_target_join.data_fingerprint
            != self.expanding_window_split.data_fingerprint
        ):
            raise ValueError("Join and split observation fingerprints are disconnected.")
        expected_identities = tuple(
            (horizon, fold_id)
            for horizon in horizons
            for fold_id in range(
                next(
                    summary.fold_count
                    for summary in self.expanding_window_split.summaries
                    if summary.horizon == horizon
                )
            )
        )
        observed_identities = tuple((value.horizon, value.fold_id) for value in folds)
        if observed_identities != expected_identities:
            raise ValueError(
                "Fold reports must follow horizon order and contiguous fold IDs."
            )
        if any(
            value.leakage.source_fingerprint
            != self.feature_target_join.data_fingerprint
            for value in folds
        ):
            raise ValueError(
                "Every fold leakage report must reference the joined observations."
            )
        for name in ("configuration_fingerprint", "result_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "folds", folds)

    @property
    def dataset_fingerprints(self) -> tuple[str, ...]:
        return tuple(value.dataset_fingerprint for value in self.folds)


@dataclass(frozen=True, slots=True)
class WalkForwardDatasetBuildResult:
    """Immutable plans and datasets produced by the unified coordinator."""

    plans: Mapping[int, WalkForwardPlan]
    datasets: Mapping[int, tuple[HorizonFoldDataset, ...]]
    report: WalkForwardDatasetBuildReport

    def __post_init__(self) -> None:
        plans = dict(self.plans)
        datasets = {
            horizon: tuple(values) for horizon, values in self.datasets.items()
        }
        if not isinstance(self.report, WalkForwardDatasetBuildReport):
            raise TypeError("report must be WalkForwardDatasetBuildReport.")
        if tuple(plans) != self.report.horizons or tuple(datasets) != self.report.horizons:
            raise ValueError("Plan and dataset horizons must match the build report.")
        flattened_fingerprints: list[str] = []
        for horizon in self.report.horizons:
            plan = plans[horizon]
            horizon_datasets = datasets[horizon]
            if not isinstance(plan, WalkForwardPlan) or plan.horizon != horizon:
                raise TypeError("plans must map horizons to WalkForwardPlan instances.")
            if not horizon_datasets or any(
                not isinstance(value, HorizonFoldDataset)
                for value in horizon_datasets
            ):
                raise TypeError(
                    "datasets must map horizons to non-empty fold-dataset tuples."
                )
            if len(horizon_datasets) != len(plan.folds):
                raise ValueError("Every planned fold must have one materialized dataset.")
            for planned_fold, dataset in zip(
                plan.folds,
                horizon_datasets,
                strict=True,
            ):
                if dataset.fold.data_fingerprint != planned_fold.data_fingerprint:
                    raise ValueError("Materialized dataset does not match its planned fold.")
                flattened_fingerprints.append(dataset.data_fingerprint)
        if tuple(flattened_fingerprints) != self.report.dataset_fingerprints:
            raise ValueError("Materialized dataset fingerprints do not match the report.")
        identity = fingerprint(
            {
                "configuration": self.report.configuration_fingerprint,
                "observations": self.report.feature_target_join.data_fingerprint,
                "plans": self.report.expanding_window_split.plan_fingerprint,
                "datasets": flattened_fingerprints,
            }
        )
        if identity != self.report.result_fingerprint:
            raise ValueError("Unified dataset result fingerprint is inconsistent.")
        object.__setattr__(self, "plans", MappingProxyType(plans))
        object.__setattr__(self, "datasets", MappingProxyType(datasets))

    @property
    def data_fingerprint(self) -> str:
        return self.report.result_fingerprint

    def for_horizon(self, horizon: int) -> tuple[HorizonFoldDataset, ...]:
        """Return the materialized folds for one configured horizon."""
        if not isinstance(horizon, int) or isinstance(horizon, bool):
            raise TypeError("horizon must be an integer.")
        try:
            return self.datasets[horizon]
        except KeyError as cause:
            raise ValueError(f"horizon {horizon} is absent from this build.") from cause


@dataclass(frozen=True, slots=True)
class PersistedWalkForwardDatasetBuildResult:
    """Plans, fold references, and reports without retained dataset matrices."""

    plans: Mapping[int, WalkForwardPlan]
    artifacts: Mapping[int, tuple[ArtifactReference, ...]]
    report: WalkForwardDatasetBuildReport

    def __post_init__(self) -> None:
        plans = dict(self.plans)
        artifacts = {key: tuple(value) for key, value in self.artifacts.items()}
        if tuple(plans) != self.report.horizons or tuple(artifacts) != self.report.horizons:
            raise ValueError("Persisted horizons must match the build report.")
        for horizon in self.report.horizons:
            if len(artifacts[horizon]) != len(plans[horizon].folds):
                raise ValueError("Every planned fold must have one artifact reference.")
            if any(value.stage is not ArtifactStage.DATASETS for value in artifacts[horizon]):
                raise ValueError("Fold references must use the datasets stage.")
        object.__setattr__(self, "plans", MappingProxyType(plans))
        object.__setattr__(self, "artifacts", MappingProxyType(artifacts))


class WalkForwardDatasetBuilder:
    """Coordinate join, split, purge, grouping, and materialization stages."""

    def __init__(
        self,
        config: DatasetBuilderConfig | None = None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config or DatasetBuilderConfig()
        if not isinstance(self.config, DatasetBuilderConfig):
            raise TypeError("config must be DatasetBuilderConfig.")
        if logger is not None and not isinstance(logger, logging.Logger):
            raise TypeError("logger must be logging.Logger when provided.")
        self.logger = logger or logging.getLogger(__name__)
        self.last_report: WalkForwardDatasetBuildReport | None = None

    def build(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
    ) -> Mapping[int, tuple[HorizonFoldDataset, ...]]:
        """Return materialized datasets keyed by forecast horizon."""
        return self.build_with_report(features, targets).datasets

    def transform(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
    ) -> Mapping[int, tuple[HorizonFoldDataset, ...]]:
        """Pipeline-compatible alias for :meth:`build`."""
        return self.build(features, targets)

    def build_from_artifacts(
        self,
        targets: UniverseTargetSet,
        *,
        paths: Paths = DEFAULT_PATHS,
        selection_reference: ArtifactReference | None = None,
        selection_name: str = "default",
    ) -> Mapping[int, tuple[ArtifactReference, ...]]:
        """Build using only values named by a persisted selection artifact."""
        return self.build_from_artifacts_with_report(
            targets,
            paths=paths,
            selection_reference=selection_reference,
            selection_name=selection_name,
        ).artifacts

    def build_from_artifacts_with_report(
        self,
        targets: UniverseTargetSet,
        *,
        paths: Paths = DEFAULT_PATHS,
        selection_reference: ArtifactReference | None = None,
        selection_name: str = "default",
    ) -> PersistedWalkForwardDatasetBuildResult:
        """Resolve selected values and persist each materialized fold immediately."""
        loaded = SelectedFeatureInputLoader(paths).load(
            selection_reference,
            selection_name=selection_name,
        )
        configured = self.config.feature_columns
        selected = loaded.selection.selected_features
        if isinstance(loaded.selection, SupervisedSelectionSchema):
            raise DatasetBuildError(
                "A target-specific supervised schema cannot be expanded across all "
                "targets and folds. Use build_from_supervised_artifacts()."
            )
        if configured is not None and configured != selected:
            raise DatasetBuildError(
                "DatasetBuilderConfig.feature_columns conflicts with the persisted "
                "selected-feature schema."
            )
        try:
            return self.build_and_persist_with_report(
                loaded.features,
                targets,
                paths=paths,
                source_references=(loaded.selection.reference,),
            )
        finally:
            del loaded

    def build_from_supervised_artifacts(
        self,
        *,
        paths: Paths = DEFAULT_PATHS,
        selection_references: tuple[ArtifactReference, ...] | None = None,
    ) -> Mapping[ModelDatasetKey, ArtifactReference]:
        """Build every target/horizon/fold dataset from supervised schemas."""
        return self.build_all_from_supervised_artifacts(
            paths=paths,
            selection_references=selection_references,
        ).artifacts

    def build_all_from_supervised_artifacts(
        self,
        *,
        paths: Paths = DEFAULT_PATHS,
        selection_references: tuple[ArtifactReference, ...] | None = None,
    ) -> SupervisedDatasetBuildResult:
        """Return the complete persisted target-specific build result."""
        from .supervised_dataset import SupervisedWalkForwardDatasetBuilder

        return SupervisedWalkForwardDatasetBuilder(
            paths,
            config=self.config,
        ).build_all(selection_references)

    def build_and_persist_with_report(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
        *,
        paths: Paths = DEFAULT_PATHS,
        source_references: tuple[ArtifactReference, ...] = (),
    ) -> PersistedWalkForwardDatasetBuildResult:
        """Build every fold in memory, then publish the complete result set."""
        started = perf_counter()
        built = self.build_with_report(features, targets)
        writer = FoldDatasetArtifactWriter(paths)
        configuration_identity = fingerprint(asdict(self.config))
        code_version = fingerprint(
            {"dataset_builder": "walk-forward-full-universe-v2", "schema": 1}
        )
        artifacts: dict[int, tuple[ArtifactReference, ...]] = {}
        for horizon, datasets in built.datasets.items():
            horizon_references: list[ArtifactReference] = []
            for dataset in datasets:
                fold = dataset.fold
                self.logger.info(
                    "Publishing horizon=%s fold=%s", horizon, fold.fold_id
                )
                written = self._run_fold_stage(
                    "persistence",
                    horizon,
                    fold.fold_id,
                    lambda: writer.write(
                        dataset,
                        configuration_fingerprint=configuration_identity,
                        code_version=code_version,
                        source_references=source_references,
                        observation_fingerprint=built.report.feature_target_join.data_fingerprint,
                        target_fingerprint=targets.data_fingerprint,
                    ),
                )
                horizon_references.append(written.reference)
            artifacts[horizon] = tuple(horizon_references)
        report = WalkForwardDatasetBuildReport(
            horizons=built.report.horizons,
            total_folds=built.report.total_folds,
            duration_seconds=perf_counter() - started,
            configuration_fingerprint=built.report.configuration_fingerprint,
            feature_target_join=built.report.feature_target_join,
            expanding_window_split=built.report.expanding_window_split,
            folds=built.report.folds,
            result_fingerprint=built.report.result_fingerprint,
        )
        result = PersistedWalkForwardDatasetBuildResult(
            plans=built.plans,
            artifacts=artifacts,
            report=report,
        )
        self.last_report = report
        return result

    def build_and_persist(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
        *,
        paths: Paths = DEFAULT_PATHS,
        source_references: tuple[ArtifactReference, ...] = (),
    ) -> Mapping[int, tuple[ArtifactReference, ...]]:
        """Return fold references after building and publishing all folds."""
        return self.build_and_persist_with_report(
            features,
            targets,
            paths=paths,
            source_references=source_references,
        ).artifacts

    def build_with_report(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
    ) -> WalkForwardDatasetBuildResult:
        """Run the complete leakage-safe dataset workflow atomically."""
        started = perf_counter()
        self.last_report = None
        join_result = FeatureTargetJoiner(self.config).join_with_report(
            features,
            targets,
        )
        split_result = ExpandingWindowSplitter(self.config).split_with_report(
            join_result.observations
        )
        leakage_guard = LeakageGuard(self.config)
        ranking_builder = RankingGroupBuilder(self.config)
        materializer = FoldDatasetMaterializer(self.config)
        datasets: dict[int, tuple[HorizonFoldDataset, ...]] = {}
        fold_reports: list[FoldDatasetBuildReport] = []

        for horizon, plan in split_result.plans.items():
            horizon_datasets: list[HorizonFoldDataset] = []
            for fold in plan.folds:
                self.logger.info(
                    "Building walk-forward dataset horizon=%s fold=%s",
                    horizon,
                    fold.fold_id,
                )
                leakage_result = self._run_fold_stage(
                    "leakage_guard",
                    horizon,
                    fold.fold_id,
                    lambda: leakage_guard.apply_with_report(
                        join_result.observations,
                        fold,
                    ),
                )
                ranking_result = self._run_fold_stage(
                    "ranking_groups",
                    horizon,
                    fold.fold_id,
                    lambda: ranking_builder.build_with_report(
                        leakage_result.safe_fold
                    ),
                )
                materialization_result = self._run_fold_stage(
                    "materialization",
                    horizon,
                    fold.fold_id,
                    lambda: materializer.materialize_with_report(
                        leakage_result.safe_fold,
                        ranking_result.groups,
                    ),
                )
                dataset = materialization_result.dataset
                horizon_datasets.append(dataset)
                fold_reports.append(
                    FoldDatasetBuildReport(
                        fold_id=fold.fold_id,
                        horizon=horizon,
                        leakage=leakage_result.report,
                        ranking_groups=ranking_result.report,
                        materialization=materialization_result.report,
                        dataset_fingerprint=dataset.data_fingerprint,
                    )
                )
            datasets[horizon] = tuple(horizon_datasets)

        configuration_fingerprint = fingerprint(asdict(self.config))
        dataset_fingerprints = [
            dataset.data_fingerprint
            for horizon_datasets in datasets.values()
            for dataset in horizon_datasets
        ]
        result_fingerprint = fingerprint(
            {
                "configuration": configuration_fingerprint,
                "observations": join_result.observations.data_fingerprint,
                "plans": split_result.report.plan_fingerprint,
                "datasets": dataset_fingerprints,
            }
        )
        report = WalkForwardDatasetBuildReport(
            horizons=tuple(datasets),
            total_folds=len(fold_reports),
            duration_seconds=perf_counter() - started,
            configuration_fingerprint=configuration_fingerprint,
            feature_target_join=join_result.report,
            expanding_window_split=split_result.report,
            folds=tuple(fold_reports),
            result_fingerprint=result_fingerprint,
        )
        result = WalkForwardDatasetBuildResult(
            plans=split_result.plans,
            datasets=datasets,
            report=report,
        )
        self.last_report = report
        self.logger.info(
            "Completed walk-forward dataset build horizons=%s folds=%s "
            "duration=%.3fs",
            report.horizons,
            report.total_folds,
            report.duration_seconds,
        )
        return result

    @staticmethod
    def _run_fold_stage(
        stage: str,
        horizon: int,
        fold_id: int,
        operation: Callable[[], ResultT],
    ) -> ResultT:
        try:
            return operation()
        except Exception as cause:
            raise DatasetBuildError(
                f"Walk-forward {stage} failed for horizon={horizon}, "
                f"fold={fold_id}: {cause}"
            ) from cause
