"""Coordinator for fold-specific target-aware selection from candidates."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from .progress import operation, reported_schema
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path

import pandas as pd

from config.constants import TARGET_RELEVANCE
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.core.provenance import configuration_fingerprint
from src.targets import (
    PartitionedTargetDatasetReader,
    TARGET_RELEVANCE_GRADE,
    TargetDatasetReference,
    TargetNameSchema,
    UniverseTargetSet,
)
from src.validation import (
    DatasetBuilderConfig,
    FeatureTargetJoinReport,
    FeatureTargetJoiner,
    WalkForwardFold,
)

from src.features.cross_sectional_artifact import CrossSectionalArtifactReader, VerifiedFeaturePanel

from .feature_selector import (
    FeatureSelectorConfig,
    PredictionTask,
    SelectionFitContext,
    SelectionResult,
)
from .artifacts import (
    SupervisedSelectionArtifactWriter,
    SupervisedSelectionWriteResult,
    UnsupervisedSelectionArtifactReader,
)
from .supervised import (
    SupervisedFeatureSelectionPipeline,
    SupervisedFeatureSelectorConfig,
)
from .sampling import DeterministicTrainingSampler, SelectionSamplingConfig


@dataclass(frozen=True, slots=True)
class SupervisedSelectionCoordinatorConfig:
    """Target artifact and target-aware selector policy."""

    target_dataset_name: str = "market_targets"
    selector: SupervisedFeatureSelectorConfig | FeatureSelectorConfig = field(
        default_factory=SupervisedFeatureSelectorConfig
    )
    code_version: str | None = None
    minimum_ranking_group_size: int = 2
    sampling: SelectionSamplingConfig = field(default_factory=SelectionSamplingConfig)
    max_parallel_target_fits: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.target_dataset_name, str) or not self.target_dataset_name.strip():
            raise ValueError("target_dataset_name must be non-blank.")
        selector = self.selector
        if isinstance(selector, FeatureSelectorConfig):
            selector = SupervisedFeatureSelectorConfig.from_legacy(selector)
        if not isinstance(selector, SupervisedFeatureSelectorConfig):
            raise TypeError("selector must be SupervisedFeatureSelectorConfig.")
        if self.code_version is not None and (
            not isinstance(self.code_version, str) or not self.code_version.strip()
        ):
            raise ValueError("code_version must be a non-blank string or None.")
        if (
            not isinstance(self.minimum_ranking_group_size, int)
            or isinstance(self.minimum_ranking_group_size, bool)
            or self.minimum_ranking_group_size < 2
        ):
            raise ValueError("minimum_ranking_group_size must be at least two.")
        if not isinstance(self.sampling, SelectionSamplingConfig):
            raise TypeError("sampling must be SelectionSamplingConfig.")
        if (
            not isinstance(self.max_parallel_target_fits, int)
            or isinstance(self.max_parallel_target_fits, bool)
            or self.max_parallel_target_fits <= 0
        ):
            raise ValueError("max_parallel_target_fits must be a positive integer.")
        if self.max_parallel_target_fits > 1 and selector.xgb_n_jobs == -1:
            raise ValueError(
                "Parallel target fitting requires a bounded selector xgb_n_jobs."
            )
        object.__setattr__(self, "target_dataset_name", self.target_dataset_name.strip())
        object.__setattr__(self, "selector", selector)


@dataclass(frozen=True, slots=True)
class SupervisedSelectionReport:
    target_name: str
    prediction_task: PredictionTask
    horizon: int
    fold_id: int
    training_rows: int
    eligible_training_rows: int
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    purged_overlapping_labels: int
    ranking_groups: int | None
    ranking_rows_removed: int
    sampling_strategy: str
    sample_fingerprint: str
    candidate_features: int
    selected_features: int
    feature_reference: ArtifactReference
    candidate_reference: ArtifactReference
    target_reference: TargetDatasetReference
    selection_reference: ArtifactReference
    join_report: FeatureTargetJoinReport


@dataclass(frozen=True, slots=True)
class SupervisedSelectionResult:
    write_result: SupervisedSelectionWriteResult
    selection: SelectionResult
    report: SupervisedSelectionReport


@dataclass(frozen=True, slots=True)
class PreparedFoldSelectionData:
    """Reusable, leakage-safe training data for every target in one fold.

    The frame owns the joined candidate features and all target columns after
    label-availability filtering, fold selection, overlap purging, and stable
    Date/Symbol ordering.  Callers must treat ``training`` as read-only so the
    same allocation can be reused by every target-specific selector.
    """

    fold: WalkForwardFold
    training: pd.DataFrame = field(repr=False)
    candidate_features: tuple[str, ...]
    feature_reference: ArtifactReference
    candidate_reference: ArtifactReference
    target_reference: TargetDatasetReference
    target_schema: TargetNameSchema
    join_report: FeatureTargetJoinReport
    validation_start: pd.Timestamp
    purged_overlapping_labels: int

    def __post_init__(self) -> None:
        if not isinstance(self.fold, WalkForwardFold):
            raise TypeError("fold must be WalkForwardFold.")
        if not isinstance(self.training, pd.DataFrame) or self.training.empty:
            raise ValueError("training must be a non-empty pandas DataFrame.")
        features = tuple(self.candidate_features)
        if not features or len(set(features)) != len(features):
            raise ValueError("candidate_features must be non-empty and unique.")
        missing = [name for name in features if name not in self.training.columns]
        if missing:
            raise ValueError(f"Prepared training data is missing features: {missing}.")
        if not isinstance(self.feature_reference, ArtifactReference):
            raise TypeError("feature_reference must be ArtifactReference.")
        if not isinstance(self.candidate_reference, ArtifactReference):
            raise TypeError("candidate_reference must be ArtifactReference.")
        if not isinstance(self.target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        if not isinstance(self.target_schema, TargetNameSchema):
            raise TypeError("target_schema must be TargetNameSchema.")
        if not isinstance(self.join_report, FeatureTargetJoinReport):
            raise TypeError("join_report must be FeatureTargetJoinReport.")
        validation_start = pd.Timestamp(self.validation_start)
        if validation_start != pd.Timestamp(self.fold.validation_dates[0]):
            raise ValueError("validation_start must match the prepared fold.")
        if (
            not isinstance(self.purged_overlapping_labels, int)
            or isinstance(self.purged_overlapping_labels, bool)
            or self.purged_overlapping_labels < 0
        ):
            raise ValueError("purged_overlapping_labels must be non-negative.")
        schema = self.target_schema
        required = {
            schema.date,
            schema.symbol,
            schema.horizon,
            schema.label_available,
            schema.label_end_date,
            TARGET_RELEVANCE_GRADE,
            *schema.all_target_columns,
        }
        absent = sorted(required.difference(self.training.columns))
        if absent:
            raise ValueError(f"Prepared training data is missing columns: {absent}.")
        if not self.training.index.equals(pd.RangeIndex(len(self.training))):
            raise ValueError("Prepared training data must use a zero-based RangeIndex.")
        if not self.training[schema.label_available].all():
            raise DataValidationError("Prepared training data contains unavailable labels.")
        if not self.training[schema.horizon].eq(self.fold.horizon).all():
            raise DataValidationError("Prepared training data contains another horizon.")
        if not self.training[schema.date].isin(self.fold.train_dates).all():
            raise DataValidationError("Prepared training data escaped the training fold.")
        if (self.training[schema.label_end_date] >= validation_start).any():
            raise DataValidationError("Prepared training data contains overlapping labels.")
        keys = [schema.date, schema.symbol]
        expected = self.training.sort_values(keys, kind="stable", ignore_index=True)
        if not self.training.loc[:, keys].equals(expected.loc[:, keys]):
            raise DataValidationError("Prepared training data is not deterministically sorted.")
        object.__setattr__(self, "candidate_features", features)
        object.__setattr__(self, "validation_start", validation_start)


class SupervisedFeatureSelectionCoordinator:
    """Fit target-aware selectors only on a candidate schema and fold train rows."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: SupervisedSelectionCoordinatorConfig | None = None,
        feature_reader: CrossSectionalArtifactReader | None = None,
        target_reader: PartitionedTargetDatasetReader | None = None,
        candidate_reader: UnsupervisedSelectionArtifactReader | None = None,
        selection_writer: SupervisedSelectionArtifactWriter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.config = config or SupervisedSelectionCoordinatorConfig()
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)
        self.target_reader = target_reader or PartitionedTargetDatasetReader(paths)
        self.candidate_reader = candidate_reader or UnsupervisedSelectionArtifactReader(paths)
        self.selection_writer = selection_writer or SupervisedSelectionArtifactWriter(paths)
        self.sampler = DeterministicTrainingSampler(self.config.sampling)
        roots = (
            self.feature_reader.paths.data_dir,
            self.target_reader.paths.data_dir,
            self.candidate_reader.paths.data_dir,
            self.selection_writer.paths.data_dir,
        )
        if any(root != paths.data_dir for root in roots):
            raise ValueError("Coordinator dependencies must share the configured data root.")
        self.last_report: SupervisedSelectionReport | None = None

    def run(
        self,
        *,
        fold: WalkForwardFold,
        target_name: str,
        candidate_reference: ArtifactReference,
        target_reference: TargetDatasetReference | None = None,
        selection_name: str | None = None,
    ) -> SupervisedSelectionResult:
        """Prepare one fold and fit one target.

        This compatibility API is convenient for isolated fits.  Multi-target
        callers should call :meth:`prepare` once and :meth:`run_prepared` for
        each target to avoid repeated artifact reads and joins.
        """
        prepared = self.prepare(
            fold=fold,
            candidate_reference=candidate_reference,
            target_reference=target_reference,
        )
        return self.run_prepared(
            prepared,
            target_name=target_name,
            selection_name=selection_name,
        )

    def prepare(
        self,
        *,
        fold: WalkForwardFold,
        candidate_reference: ArtifactReference,
        target_reference: TargetDatasetReference | None = None,
        target_set: UniverseTargetSet | None = None,
        panel: VerifiedFeaturePanel | None = None,
    ) -> PreparedFoldSelectionData:
        """Load, join, sort, and purge one fold exactly once.

        ``target_set`` allows an orchestrator that already validated the target
        artifact to reuse that in-memory generation.  Its fingerprint must
        match the explicit target reference.
        """
        if not isinstance(fold, WalkForwardFold):
            raise TypeError("fold must be WalkForwardFold.")
        candidate = self.candidate_reader.read(candidate_reference)
        panel = panel or self.feature_reader.open_verified(candidate.source_feature_reference)
        if panel.reference != candidate.source_feature_reference:
            raise DataValidationError("Pinned panel differs from candidate lineage.")
        features = panel.read_feature_set(fold.train_dates, candidate.selected_features)
        resolved_target = target_reference or self.target_reader.latest_reference(
            self.config.target_dataset_name
        )
        if target_set is None:
            targets = self.target_reader.read_reference(resolved_target)
        else:
            if not isinstance(target_set, UniverseTargetSet):
                raise TypeError("target_set must be UniverseTargetSet or None.")
            if target_set.data_fingerprint != resolved_target.data_fingerprint:
                raise DataValidationError(
                    "Prepared target data does not match the target reference."
                )
            targets = target_set
        if fold.horizon not in targets.horizons:
            raise DataValidationError(f"Horizon {fold.horizon} is absent from targets.")
        schema = TargetNameSchema(targets.config)
        joined = FeatureTargetJoiner(
            DatasetBuilderConfig(
                horizons=(fold.horizon,),
                feature_columns=candidate.selected_features,
            )
        ).join_with_report(features, targets, dates=fold.train_dates)
        observations = joined.observations.dataframe
        training = observations.loc[observations[schema.label_available]]
        if training.empty:
            raise DataValidationError("Fold contains no available training labels.")
        validation_start = pd.Timestamp(fold.validation_dates[0])
        overlap = training[schema.label_end_date] >= validation_start
        purged = int(overlap.sum())
        training = training.loc[~overlap].sort_values(
            [schema.date, schema.symbol], kind="stable", ignore_index=True
        )
        if training.empty:
            raise DataValidationError("Purging removed every training observation.")
        return PreparedFoldSelectionData(
            fold=fold,
            training=training,
            candidate_features=candidate.selected_features,
            feature_reference=candidate.source_feature_reference,
            candidate_reference=candidate.reference,
            target_reference=resolved_target,
            target_schema=schema,
            join_report=joined.report,
            validation_start=validation_start,
            purged_overlapping_labels=purged,
        )

    def run_prepared(
        self,
        prepared: PreparedFoldSelectionData,
        *,
        target_name: str,
        selection_name: str | None = None,
    ) -> SupervisedSelectionResult:
        """Fit one target using an already validated fold preparation."""
        result = self._fit_prepared(
            prepared,
            target_name=target_name,
            selection_name=selection_name,
        )
        self.last_report = result.report
        return result

    def run_prepared_many(
        self,
        prepared: PreparedFoldSelectionData,
        *,
        target_names: tuple[str, ...],
    ) -> dict[str, SupervisedSelectionResult]:
        """Fit independent targets concurrently within one prepared fold.

        A thread pool shares the read-only prepared frame and therefore avoids
        the frame duplication of process-based parallelism. Results retain the
        caller's deterministic target order regardless of completion order.
        """
        if not isinstance(prepared, PreparedFoldSelectionData):
            raise TypeError("prepared must be PreparedFoldSelectionData.")
        names = tuple(
            value.strip() if isinstance(value, str) else "" for value in target_names
        )
        if not names or any(not value for value in names):
            raise ValueError("target_names must contain non-blank strings.")
        if len(set(names)) != len(names):
            raise ValueError("target_names must be unique.")
        unknown = sorted(set(names).difference(prepared.target_schema.all_target_columns))
        if unknown:
            raise DataValidationError(f"Unsupported targets: {unknown}.")
        workers = min(self.config.max_parallel_target_fits, len(names))
        if workers == 1:
            results = {
                name: self._fit_prepared(prepared, target_name=name)
                for name in names
            }
        else:
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="feature-selection",
            ) as executor:
                futures: dict[str, Future[SupervisedSelectionResult]] = {
                    name: executor.submit(
                        copy_context().run,
                        self._fit_prepared,
                        prepared,
                        target_name=name,
                    )
                    for name in names
                }
                try:
                    results = {name: futures[name].result() for name in names}
                except BaseException:
                    for future in futures.values():
                        future.cancel()
                    raise
        self.last_report = results[names[-1]].report
        return results

    @reported_schema("supervised")
    def _fit_prepared(
        self,
        prepared: PreparedFoldSelectionData,
        *,
        target_name: str,
        selection_name: str | None = None,
    ) -> SupervisedSelectionResult:
        """Perform one fit without mutating coordinator-level report state."""
        if not isinstance(prepared, PreparedFoldSelectionData):
            raise TypeError("prepared must be PreparedFoldSelectionData.")
        if not isinstance(target_name, str) or not target_name.strip():
            raise ValueError("target_name must be non-blank.")
        target_name = target_name.strip()
        schema = prepared.target_schema
        if target_name not in set(schema.all_target_columns):
            raise DataValidationError(f"Unsupported target {target_name!r}.")
        fold = prepared.fold
        task = self._prediction_task(schema, fold.horizon, target_name)
        selector_config = replace(self.config.selector, prediction_task=task)
        training = prepared.training
        y = training[target_name]
        if y.isna().any():
            raise DataValidationError("Available training labels contain missing values.")
        if task == "classification" and y.nunique(dropna=False) < 2:
            raise DataValidationError("Classification selection requires both classes.")
        relevance_grade: pd.Series | None = None
        qid: pd.Series | None = None
        ranking_rows_removed = 0
        if task == "ranking":
            input_ranking_rows = len(training)
            group_sizes = training.groupby(schema.date, sort=False)[schema.symbol].transform(
                "size"
            )
            training = training.loc[
                group_sizes >= self.config.minimum_ranking_group_size
            ].reset_index(drop=True)
            if training.empty:
                raise DataValidationError(
                    "Ranking-group filtering removed every training observation."
                )
            ranking_rows_removed = input_ranking_rows - len(training)
        eligible_training_rows = len(training)
        sampled = self.sampler.sample(
            training,
            task=task,
            date_column=schema.date,
            symbol_column=schema.symbol,
            target_column=target_name,
        )
        training = sampled.frame
        X = training.loc[:, prepared.candidate_features]
        y = training[target_name]
        if task == "classification" and y.nunique(dropna=False) < 2:
            raise DataValidationError(
                "Classification sampling must preserve both classes."
            )
        if task == "ranking":
            relevance_grade = training[TARGET_RELEVANCE_GRADE]
            qid = pd.Series(
                pd.factorize(training[schema.date], sort=False)[0],
                index=training.index,
                dtype="int64",
                name="qid",
            )
        context = SelectionFitContext(
            fold_id=f"h{fold.horizon}-fold{fold.fold_id}",
            partition="train",
            split_strategy="expanding_walk_forward",
            metadata={
                "horizon": fold.horizon,
                "target_name": target_name,
                "prediction_task": task,
                "fold_fingerprint": fold.data_fingerprint,
                "feature_artifact_id": prepared.feature_reference.artifact_id,
                "candidate_artifact_id": prepared.candidate_reference.artifact_id,
                "target_dataset_id": prepared.target_reference.dataset_id,
                "validation_start": prepared.validation_start.isoformat(),
                "purged_overlapping_labels": prepared.purged_overlapping_labels,
                "selection_sampling_strategy": sampled.strategy,
                "sampling_maximum_rows": self.config.sampling.maximum_rows,
                "sampling_random_state": self.config.sampling.random_state,
                "sampling_time_bins": self.config.sampling.time_bins,
                "selection_sampling_input_rows": sampled.input_rows,
                "selection_sampling_rows": sampled.sampled_rows,
                "selection_sampling_dates": sampled.sampled_dates,
                "selection_sampling_applied": sampled.sampled,
                "selection_sampling_fingerprint": sampled.sample_fingerprint,
                "selection_sampling_class_counts": dict(sampled.class_counts),
                "selection_sampling_configuration_fingerprint": (
                    configuration_fingerprint(self.config.sampling)
                ),
                "minimum_ranking_group_size": (
                    self.config.minimum_ranking_group_size
                    if task == "ranking"
                    else None
                ),
                "ranking_target_fingerprint": (
                    fingerprint(relevance_grade)
                    if relevance_grade is not None
                    else None
                ),
                "ranking_group_fingerprint": (
                    fingerprint(qid) if qid is not None else None
                ),
            },
        )
        pipeline = SupervisedFeatureSelectionPipeline(selector_config).fit(
            X,
            y,
            fit_context=context,
            relevance_grade=relevance_grade,
            qid=qid,
        )
        decision = pipeline.get_result()
        name = selection_name or f"{target_name}_h{fold.horizon}_fold{fold.fold_id}"
        operation("persisting supervised schema")
        written = self.selection_writer.write_pipeline(
            pipeline,
            candidate_reference=prepared.candidate_reference,
            target_reference=prepared.target_reference,
            target_name=target_name,
            fold=fold,
            prediction_task=task,
            selection_name=name,
            code_version=self.config.code_version or self._implementation_fingerprint(),
            configuration_identity={
                "selector": pipeline.config,
                "sampling": self.config.sampling,
                "minimum_ranking_group_size": self.config.minimum_ranking_group_size,
            },
        )
        report = SupervisedSelectionReport(
            target_name=target_name,
            prediction_task=task,
            horizon=fold.horizon,
            fold_id=fold.fold_id,
            training_rows=len(training),
            eligible_training_rows=eligible_training_rows,
            training_start=pd.Timestamp(training[schema.date].min()),
            training_end=pd.Timestamp(training[schema.date].max()),
            purged_overlapping_labels=prepared.purged_overlapping_labels,
            ranking_groups=int(qid.nunique()) if qid is not None else None,
            ranking_rows_removed=ranking_rows_removed,
            sampling_strategy=sampled.strategy,
            sample_fingerprint=sampled.sample_fingerprint,
            candidate_features=len(prepared.candidate_features),
            selected_features=len(decision.selected_features),
            feature_reference=prepared.feature_reference,
            candidate_reference=prepared.candidate_reference,
            target_reference=prepared.target_reference,
            selection_reference=written.schema.reference,
            join_report=prepared.join_report,
        )
        return SupervisedSelectionResult(written, decision, report)

    @staticmethod
    def _prediction_task(
        schema: TargetNameSchema, horizon: int, target_name: str
    ) -> PredictionTask:
        if target_name == TARGET_RELEVANCE:
            return "ranking"
        if target_name in set(schema.for_horizon(horizon).classification):
            return "classification"
        return "regression"

    @staticmethod
    def _implementation_fingerprint() -> str:
        digest = sha256()
        root = Path(__file__).resolve().parent
        for name in (
            "feature_selector.py",
            "sampling.py",
            "supervised.py",
            "supervised_coordinator.py",
            "artifacts.py",
        ):
            digest.update(name.encode("utf-8"))
            digest.update((root / name).read_bytes())
        return digest.hexdigest()
