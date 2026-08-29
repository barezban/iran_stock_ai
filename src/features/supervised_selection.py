"""Legacy one-stage supervised-selection compatibility API.

New code should use :mod:`src.features.selection`, whose explicit
unsupervised candidate stage and supervised target-aware stage persist
separate artifacts.  This module remains available so existing notebooks do
not break during migration.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path

import pandas as pd

from config.constants import TARGET_RELEVANCE
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.exceptions import DataValidationError
from src.targets import (
    PartitionedTargetDatasetReader,
    TargetDatasetReference,
    TargetNameSchema,
)
from src.validation import (
    DatasetBuilderConfig,
    FeatureTargetJoinReport,
    FeatureTargetJoiner,
    WalkForwardFold,
)

from .cross_sectional_artifact import CrossSectionalArtifactReader
from .feature_selector import (
    FeatureSelectionPipeline,
    FeatureSelectorConfig,
    PredictionTask,
    SelectionFitContext,
    SelectionResult,
)
from .selection_artifact import (
    SelectedFeatureArtifactWriter,
    SelectedFeatureWriteResult,
)


_REQUIRED_SUPERVISED_SELECTORS = frozenset(
    {"mutual_information", "xgboost", "shap"}
)


@dataclass(frozen=True, slots=True)
class SupervisedFeatureSelectionConfig:
    """Canonical target dataset and selector policy for one coordinator."""

    target_dataset_name: str = "market_targets"
    selector: FeatureSelectorConfig = field(
        default_factory=lambda: FeatureSelectorConfig(
            selector_order=("mutual_information", "xgboost", "shap", "ensemble")
        )
    )
    code_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target_dataset_name, str) or not self.target_dataset_name.strip():
            raise ValueError("target_dataset_name must be a non-blank string.")
        if not isinstance(self.selector, FeatureSelectorConfig):
            raise TypeError("selector must be a FeatureSelectorConfig.")
        missing = _REQUIRED_SUPERVISED_SELECTORS.difference(self.selector.selector_order)
        if missing:
            raise ValueError(
                "Supervised selection requires mutual_information, xgboost, and shap; "
                f"missing={sorted(missing)}."
            )
        code_version = self.code_version
        if code_version is not None and (
            not isinstance(code_version, str) or not code_version.strip()
        ):
            raise ValueError("code_version must be a non-blank string or None.")
        object.__setattr__(self, "target_dataset_name", self.target_dataset_name.strip())
        object.__setattr__(
            self, "code_version", code_version.strip() if code_version is not None else None
        )


@dataclass(frozen=True, slots=True)
class SupervisedFeatureSelectionReport:
    """Auditable summary of one target/horizon/fold selector fit."""

    target_name: str
    prediction_task: PredictionTask
    horizon: int
    fold_id: int
    training_rows: int
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    purged_overlapping_labels: int
    input_features: int
    selected_features: int
    feature_reference: ArtifactReference
    target_reference: TargetDatasetReference
    selection_reference: ArtifactReference
    join_report: FeatureTargetJoinReport


@dataclass(frozen=True, slots=True)
class SupervisedFeatureSelectionResult:
    """Persisted schema, fitted decision, and execution report."""

    write_result: SelectedFeatureWriteResult
    selection: SelectionResult
    report: SupervisedFeatureSelectionReport


class SupervisedFeatureSelectionCoordinator:
    """Fit MI, XGBoost, and SHAP on one explicit walk-forward train split."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: SupervisedFeatureSelectionConfig | None = None,
        feature_reader: CrossSectionalArtifactReader | None = None,
        target_reader: PartitionedTargetDatasetReader | None = None,
        selection_writer: SelectedFeatureArtifactWriter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.config = config or SupervisedFeatureSelectionConfig()
        if not isinstance(self.config, SupervisedFeatureSelectionConfig):
            raise TypeError("config must be SupervisedFeatureSelectionConfig.")
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)
        self.target_reader = target_reader or PartitionedTargetDatasetReader(paths)
        self.selection_writer = selection_writer or SelectedFeatureArtifactWriter(paths)
        if not isinstance(self.feature_reader, CrossSectionalArtifactReader):
            raise TypeError("feature_reader must be CrossSectionalArtifactReader.")
        if not isinstance(self.target_reader, PartitionedTargetDatasetReader):
            raise TypeError("target_reader must be PartitionedTargetDatasetReader.")
        if not isinstance(self.selection_writer, SelectedFeatureArtifactWriter):
            raise TypeError("selection_writer must be SelectedFeatureArtifactWriter.")
        expected_root = paths.data_dir
        if any(
            reader.paths.data_dir != expected_root
            for reader in (self.feature_reader, self.target_reader, self.selection_writer)
        ):
            raise ValueError("Coordinator readers and writer must share the configured data root.")
        self.last_report: SupervisedFeatureSelectionReport | None = None

    def run(
        self,
        *,
        fold: WalkForwardFold,
        target_name: str,
        feature_reference: ArtifactReference | None = None,
        target_reference: TargetDatasetReference | None = None,
        selection_name: str | None = None,
    ) -> SupervisedFeatureSelectionResult:
        """Read, join, isolate, fit, and persist one training-fold schema."""
        if not isinstance(fold, WalkForwardFold):
            raise TypeError("fold must be a WalkForwardFold.")
        if not isinstance(target_name, str) or not target_name.strip():
            raise ValueError("target_name must be a non-blank string.")
        target_name = target_name.strip()
        if target_name == TARGET_RELEVANCE:
            raise DataValidationError(
                "Legacy one-stage selection cannot fit Stage-B ranking. Use "
                "src.features.selection.SupervisedFeatureSelectionCoordinator, "
                "which consumes the candidate schema, relevance grades, and daily qids."
            )

        resolved_feature = feature_reference or self.feature_reader.latest()
        features = self.feature_reader.read(resolved_feature)
        resolved_target = target_reference or self.target_reader.latest_reference(
            self.config.target_dataset_name
        )
        targets = self.target_reader.read_reference(resolved_target)
        if fold.horizon not in targets.horizons:
            raise DataValidationError(
                f"Fold horizon {fold.horizon} is absent from the target artifact."
            )
        schema = TargetNameSchema(targets.config)
        allowed_targets = set(schema.all_target_columns)
        if target_name not in allowed_targets:
            raise DataValidationError(
                f"Unsupported target {target_name!r}; expected one of {sorted(allowed_targets)}."
            )
        task = self._prediction_task(schema, fold.horizon, target_name)
        selector_config = replace(self.config.selector, prediction_task=task)

        joiner = FeatureTargetJoiner(
            DatasetBuilderConfig(horizons=(fold.horizon,))
        )
        joined = joiner.join_with_report(features, targets)
        join_report = joined.report
        feature_columns = joined.observations.feature_columns
        observations = joined.observations.dataframe
        available = observations.loc[observations[schema.label_available]].copy()
        training_mask = available[schema.date].isin(fold.train_dates)
        training = available.loc[training_mask].copy()
        if training.empty:
            raise DataValidationError("The requested fold contains no available training labels.")

        validation_start = pd.Timestamp(fold.validation_dates[0])
        overlap = training[schema.label_end_date] >= validation_start
        purged = int(overlap.sum())
        training = training.loc[~overlap].sort_values(
            [schema.date, schema.symbol], kind="stable", ignore_index=True
        )
        if training.empty:
            raise DataValidationError("Purging label overlap removed every training row.")
        if (
            not training[schema.label_available].all()
            or not training[schema.date].isin(fold.train_dates).all()
            or training[schema.date].isin(fold.validation_dates).any()
            or training[schema.date].isin(fold.test_dates).any()
            or (training[schema.label_end_date] >= validation_start).any()
        ):
            raise DataValidationError("Training isolation violated the walk-forward boundary.")

        del features, targets, joined, observations, available
        X = training.loc[:, feature_columns]
        y = training[target_name]
        if y.isna().any():
            raise DataValidationError("Available training rows contain missing target values.")
        if task == "classification" and y.nunique(dropna=False) < 2:
            raise DataValidationError("Classification selection requires both target classes.")

        context = SelectionFitContext(
            fold_id=f"h{fold.horizon}-fold{fold.fold_id}",
            partition="train",
            split_strategy="expanding_walk_forward",
            metadata={
                "horizon": fold.horizon,
                "target_name": target_name,
                "prediction_task": task,
                "fold_fingerprint": fold.data_fingerprint,
                "feature_artifact_id": resolved_feature.artifact_id,
                "target_dataset_id": resolved_target.dataset_id,
                "training_start": pd.Timestamp(training[schema.date].min()).isoformat(),
                "training_end": pd.Timestamp(training[schema.date].max()).isoformat(),
                "validation_start": validation_start.isoformat(),
                "purged_overlapping_labels": purged,
            },
        )
        pipeline = FeatureSelectionPipeline(config=selector_config).fit(
            X, y, fit_context=context
        )
        decision = pipeline.get_result()
        name = selection_name or f"{target_name}_h{fold.horizon}_fold{fold.fold_id}"
        written = self.selection_writer.write_pipeline(
            pipeline,
            source_references=(resolved_feature,),
            target_reference=resolved_target,
            selection_name=name,
            code_version=self.config.code_version or self._implementation_fingerprint(),
        )
        report = SupervisedFeatureSelectionReport(
            target_name=target_name,
            prediction_task=task,
            horizon=fold.horizon,
            fold_id=fold.fold_id,
            training_rows=len(training),
            training_start=pd.Timestamp(training[schema.date].min()),
            training_end=pd.Timestamp(training[schema.date].max()),
            purged_overlapping_labels=purged,
            input_features=X.shape[1],
            selected_features=len(decision.selected_features),
            feature_reference=resolved_feature,
            target_reference=resolved_target,
            selection_reference=written.schema.reference,
            join_report=join_report,
        )
        self.last_report = report
        return SupervisedFeatureSelectionResult(written, decision, report)

    @staticmethod
    def _prediction_task(
        schema: TargetNameSchema,
        horizon: int,
        target_name: str,
    ) -> PredictionTask:
        classification = set(schema.for_horizon(horizon).classification)
        return "classification" if target_name in classification else "regression"

    @staticmethod
    def _implementation_fingerprint() -> str:
        digest = sha256()
        root = Path(__file__).resolve().parent
        for name in (
            "supervised_selection.py",
            "feature_selector.py",
            "selection_artifact.py",
        ):
            digest.update(name.encode("utf-8"))
            digest.update((root / name).read_bytes())
        return digest.hexdigest()
