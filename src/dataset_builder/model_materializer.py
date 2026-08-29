"""Materialize one supervised-selection-specific model dataset."""

from __future__ import annotations

from dataclasses import dataclass

from config.constants import TARGET_RELEVANCE
from src.core.artifacts import ArtifactReference
from src.core.exceptions import DataValidationError
from src.targets import TARGET_RELEVANCE_GRADE, TargetNameSchema
from src.validation import DatasetBuilderConfig

from .leakage import LeakageSafeFold
from .materializer import FoldDatasetMaterializer
from .model_contracts import ModelDatasetKey, TargetFoldDataset
from .ranking_groups import RankingGroupBuilder


@dataclass(frozen=True, slots=True)
class TargetFoldMaterializationReport:
    """Audit summary for one target/horizon/fold dataset."""

    key: ModelDatasetKey
    model_target_name: str
    feature_count: int
    train_rows: int
    validation_rows: int
    test_rows: int
    source_fingerprint: str
    result_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelDatasetKey):
            raise TypeError("key must be ModelDatasetKey.")
        if not isinstance(self.model_target_name, str) or not self.model_target_name.strip():
            raise ValueError("model_target_name must be non-blank.")
        for name in ("feature_count", "train_rows", "validation_rows", "test_rows"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("source_fingerprint", "result_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")


@dataclass(frozen=True, slots=True)
class TargetFoldMaterializationResult:
    dataset: TargetFoldDataset
    report: TargetFoldMaterializationReport

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, TargetFoldDataset):
            raise TypeError("dataset must be TargetFoldDataset.")
        if not isinstance(self.report, TargetFoldMaterializationReport):
            raise TypeError("report must be TargetFoldMaterializationReport.")
        if self.dataset.key != self.report.key:
            raise ValueError("Dataset and materialization report keys differ.")
        if self.dataset.data_fingerprint != self.report.result_fingerprint:
            raise ValueError("Dataset and report fingerprints differ.")


class TargetFoldDatasetMaterializer:
    """Build exactly one model dataset from one leakage-safe selected fold."""

    def __init__(self, config: DatasetBuilderConfig) -> None:
        if not isinstance(config, DatasetBuilderConfig):
            raise TypeError("config must be DatasetBuilderConfig.")
        self.config = config
        self._base = FoldDatasetMaterializer(config)

    def materialize_with_report(
        self,
        safe_fold: LeakageSafeFold,
        *,
        target_name: str,
        selected_features: tuple[str, ...],
        selection_reference: ArtifactReference,
    ) -> TargetFoldMaterializationResult:
        if not isinstance(safe_fold, LeakageSafeFold):
            raise TypeError("safe_fold must be LeakageSafeFold.")
        schema = TargetNameSchema(safe_fold.schema.target_config)
        if target_name not in set(schema.all_target_columns):
            raise DataValidationError(f"Unsupported selection target {target_name!r}.")
        if tuple(safe_fold.schema.feature_columns) != tuple(selected_features):
            raise DataValidationError(
                "Leakage-safe feature schema must equal supervised selected features."
            )
        key = ModelDatasetKey(target_name, safe_fold.horizon, safe_fold.fold_id)
        is_ranking = target_name == TARGET_RELEVANCE
        ranking_groups = (
            RankingGroupBuilder(self.config).build(safe_fold) if is_ranking else None
        )
        if is_ranking:
            assert ranking_groups is not None
            frames = {
                split_name: getattr(safe_fold, split_name).loc[
                    getattr(ranking_groups, split_name).row_qid.index
                ]
                for split_name in ("train", "validation", "test")
            }
            model_target = TARGET_RELEVANCE_GRADE
            task = "ranking"
        else:
            frames = {
                split_name: getattr(safe_fold, split_name)
                for split_name in ("train", "validation", "test")
            }
            model_target = target_name
            task = "forecasting"
        matrices = self._base._feature_matrices(frames, selected_features)
        training_weights = self._base._training_weights(frames["train"]["Date"])
        dataset = self._base._build_dataset(
            safe_fold,
            frames,
            matrices,
            model_target,
            task=task,
            training_weights=training_weights,
            ranking_groups=ranking_groups,
        )
        value = TargetFoldDataset(
            key=key,
            fold=safe_fold.fold,
            dataset=dataset,
            selected_features=selected_features,
            selection_reference=selection_reference,
            ranking_groups=ranking_groups,
        )
        report = TargetFoldMaterializationReport(
            key=key,
            model_target_name=model_target,
            feature_count=len(selected_features),
            train_rows=len(dataset.train.X),
            validation_rows=len(dataset.validation.X),
            test_rows=len(dataset.test.X),
            source_fingerprint=safe_fold.data_fingerprint,
            result_fingerprint=value.data_fingerprint,
        )
        return TargetFoldMaterializationResult(value, report)
