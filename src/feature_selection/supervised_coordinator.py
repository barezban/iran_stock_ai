"""Coordinator for fold-specific target-aware selection from candidates."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path

import pandas as pd

from config.constants import TARGET_RELEVANCE
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.targets import (
    PartitionedTargetDatasetReader,
    TARGET_RELEVANCE_GRADE,
    TargetDatasetReference,
    TargetNameSchema,
)
from src.validation import (
    DatasetBuilderConfig,
    FeatureTargetJoinReport,
    FeatureTargetJoiner,
    WalkForwardFold,
)

from src.features.cross_sectional_artifact import CrossSectionalArtifactReader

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


@dataclass(frozen=True, slots=True)
class SupervisedSelectionCoordinatorConfig:
    """Target artifact and target-aware selector policy."""

    target_dataset_name: str = "market_targets"
    selector: SupervisedFeatureSelectorConfig | FeatureSelectorConfig = field(
        default_factory=SupervisedFeatureSelectorConfig
    )
    code_version: str | None = None
    minimum_ranking_group_size: int = 2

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
        object.__setattr__(self, "target_dataset_name", self.target_dataset_name.strip())
        object.__setattr__(self, "selector", selector)


@dataclass(frozen=True, slots=True)
class SupervisedSelectionReport:
    target_name: str
    prediction_task: PredictionTask
    horizon: int
    fold_id: int
    training_rows: int
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    purged_overlapping_labels: int
    ranking_groups: int | None
    ranking_rows_removed: int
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
        if not isinstance(fold, WalkForwardFold):
            raise TypeError("fold must be WalkForwardFold.")
        if not isinstance(target_name, str) or not target_name.strip():
            raise ValueError("target_name must be non-blank.")
        target_name = target_name.strip()
        candidate = self.candidate_reader.read(candidate_reference)
        features = self.feature_reader.read(candidate.source_feature_reference)
        resolved_target = target_reference or self.target_reader.latest_reference(
            self.config.target_dataset_name
        )
        targets = self.target_reader.read_reference(resolved_target)
        if fold.horizon not in targets.horizons:
            raise DataValidationError(f"Horizon {fold.horizon} is absent from targets.")
        schema = TargetNameSchema(targets.config)
        if target_name not in set(schema.all_target_columns):
            raise DataValidationError(f"Unsupported target {target_name!r}.")
        task = self._prediction_task(schema, fold.horizon, target_name)
        selector_config = replace(self.config.selector, prediction_task=task)
        joined = FeatureTargetJoiner(
            DatasetBuilderConfig(
                horizons=(fold.horizon,),
                feature_columns=candidate.selected_features,
            )
        ).join_with_report(features, targets)
        observations = joined.observations.dataframe
        available = observations.loc[observations[schema.label_available]].copy()
        training = available.loc[available[schema.date].isin(fold.train_dates)].copy()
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
        if (
            not training[schema.label_available].all()
            or not training[schema.date].isin(fold.train_dates).all()
            or training[schema.date].isin(fold.validation_dates).any()
            or training[schema.date].isin(fold.test_dates).any()
            or (training[schema.label_end_date] >= validation_start).any()
        ):
            raise DataValidationError("Training isolation violated fold boundaries.")
        X = training.loc[:, candidate.selected_features]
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
            X = training.loc[:, candidate.selected_features]
            y = training[target_name]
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
                "feature_artifact_id": candidate.source_feature_reference.artifact_id,
                "candidate_artifact_id": candidate.reference.artifact_id,
                "target_dataset_id": resolved_target.dataset_id,
                "validation_start": validation_start.isoformat(),
                "purged_overlapping_labels": purged,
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
        written = self.selection_writer.write_pipeline(
            pipeline,
            candidate_reference=candidate.reference,
            target_reference=resolved_target,
            target_name=target_name,
            fold=fold,
            prediction_task=task,
            selection_name=name,
            code_version=self.config.code_version or self._implementation_fingerprint(),
        )
        report = SupervisedSelectionReport(
            target_name=target_name,
            prediction_task=task,
            horizon=fold.horizon,
            fold_id=fold.fold_id,
            training_rows=len(training),
            training_start=pd.Timestamp(training[schema.date].min()),
            training_end=pd.Timestamp(training[schema.date].max()),
            purged_overlapping_labels=purged,
            ranking_groups=int(qid.nunique()) if qid is not None else None,
            ranking_rows_removed=ranking_rows_removed,
            candidate_features=len(candidate.selected_features),
            selected_features=len(decision.selected_features),
            feature_reference=candidate.source_feature_reference,
            candidate_reference=candidate.reference,
            target_reference=resolved_target,
            selection_reference=written.schema.reference,
            join_report=joined.report,
        )
        self.last_report = report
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
        for name in ("supervised.py", "supervised_coordinator.py", "artifacts.py"):
            digest.update(name.encode("utf-8"))
            digest.update((root / name).read_bytes())
        return digest.hexdigest()
