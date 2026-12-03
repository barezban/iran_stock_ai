"""Materialize one supervised-selection-specific model dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from src.core.artifacts import ArtifactReference
from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit, DatasetTask
from src.core.exceptions import DataValidationError
from src.targets import TARGET_RELEVANCE_GRADE, TargetNameSchema
from src.validation import DatasetBuilderConfig

from .contracts import FoldRankingGroups
from .leakage import LeakageSafeFold
from .model_contracts import ModelDatasetKey, TargetFoldDataset
from .ranking_groups import RankingGroupBuilder


_DAYS_PER_YEAR = 365.2425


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

    def materialize_with_report(
        self,
        safe_fold: LeakageSafeFold,
        *,
        target_name: str,
        selected_features: tuple[str, ...],
        selection_reference: ArtifactReference,
    ) -> TargetFoldMaterializationResult:
        source = self._revalidated_safe_fold(safe_fold)
        schema = TargetNameSchema(source.schema.target_config)
        if target_name not in set(schema.all_target_columns):
            raise DataValidationError(f"Unsupported selection target {target_name!r}.")
        if tuple(source.schema.feature_columns) != tuple(selected_features):
            raise DataValidationError(
                "Leakage-safe feature schema must equal supervised selected features."
            )
        key = ModelDatasetKey(target_name, source.horizon, source.fold_id)
        is_ranking = (
            schema.route_for_target(source.horizon, target_name) == "ranking"
        )
        ranking_groups = (
            RankingGroupBuilder(self.config).build(source) if is_ranking else None
        )
        if is_ranking:
            assert ranking_groups is not None
            frames = {
                split_name: getattr(source, split_name).loc[
                    getattr(ranking_groups, split_name).row_qid.index
                ]
                for split_name in ("train", "validation", "test")
            }
            model_target = TARGET_RELEVANCE_GRADE
            task = "ranking"
        else:
            frames = {
                split_name: getattr(source, split_name)
                for split_name in ("train", "validation", "test")
            }
            model_target = target_name
            task = "forecasting"
        matrices = self._feature_matrices(frames, selected_features)
        training_weights = self._training_weights(frames["train"]["Date"])
        dataset = self._build_dataset(
            source,
            frames,
            matrices,
            model_target,
            task=task,
            training_weights=training_weights,
            ranking_groups=ranking_groups,
        )
        value = TargetFoldDataset(
            key=key,
            fold=source.fold,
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
            source_fingerprint=source.data_fingerprint,
            result_fingerprint=value.data_fingerprint,
        )
        return TargetFoldMaterializationResult(value, report)

    def _build_dataset(
        self,
        source: LeakageSafeFold,
        frames: Mapping[str, pd.DataFrame],
        feature_matrices: Mapping[str, pd.DataFrame],
        target_name: str,
        *,
        task: DatasetTask,
        training_weights: pd.Series | None,
        ranking_groups: FoldRankingGroups | None = None,
    ) -> Dataset:
        splits = {
            split_name: self._build_split(
                frame,
                feature_matrices[split_name],
                target_name,
                sample_weight=(
                    training_weights if split_name == "train" else None
                ),
                ranking_group=(
                    getattr(ranking_groups, split_name).row_qid
                    if ranking_groups is not None
                    else None
                ),
            )
            for split_name, frame in frames.items()
        }
        return Dataset(
            train=splits["train"],
            validation=splits["validation"],
            test=splits["test"],
            metadata=DatasetMetadata(
                fold_id=source.fold_id,
                forecast_horizon=source.horizon,
                training_cutoff=pd.Timestamp(splits["train"].dates.iloc[-1]),
                task=task,
                embargo_candles=source.fold.embargo_sessions,
                purge_candles=source.horizon,
            ),
        )

    @staticmethod
    def _build_split(
        frame: pd.DataFrame,
        feature_matrix: pd.DataFrame,
        target_name: str,
        *,
        sample_weight: pd.Series | None,
        ranking_group: pd.Series | None,
    ) -> DatasetSplit:
        index = frame.index
        if not feature_matrix.index.equals(index):
            raise DataValidationError(
                "Feature matrix must align exactly with its materialized rows."
            )
        return DatasetSplit(
            X=feature_matrix,
            y=frame[target_name].copy(deep=True),
            dates=frame["Date"].copy(deep=True),
            symbols=frame["Symbol"].copy(deep=True),
            sample_weight=(
                sample_weight.loc[index].copy(deep=True)
                if sample_weight is not None
                else None
            ),
            ranking_group=(
                ranking_group.loc[index].copy(deep=True)
                if ranking_group is not None
                else None
            ),
        )

    def _training_weights(self, dates: pd.Series) -> pd.Series | None:
        half_life = self.config.recency_half_life_years
        if half_life is None:
            return None
        cutoff = pd.Timestamp(dates.iloc[-1])
        age_years = (
            (cutoff - dates).dt.days.to_numpy(dtype=np.float64) / _DAYS_PER_YEAR
        )
        if (age_years < 0.0).any():
            raise DataValidationError("Training dates cannot exceed their cutoff.")
        values = np.exp2(-age_years / half_life)
        if not np.isfinite(values).all() or (values <= 0.0).any():
            raise DataValidationError("Recency weighting produced invalid values.")
        return pd.Series(values, index=dates.index, name="sample_weight")

    @staticmethod
    def _feature_matrices(
        frames: Mapping[str, pd.DataFrame],
        feature_columns: tuple[str, ...],
    ) -> dict[str, pd.DataFrame]:
        return {
            split_name: frame.loc[:, feature_columns]
            for split_name, frame in frames.items()
        }

    @staticmethod
    def _revalidated_safe_fold(safe_fold: LeakageSafeFold) -> LeakageSafeFold:
        if not isinstance(safe_fold, LeakageSafeFold):
            raise TypeError("safe_fold must be LeakageSafeFold.")
        validated = LeakageSafeFold(
            fold=safe_fold.fold,
            schema=safe_fold.schema,
            train=safe_fold.train,
            validation=safe_fold.validation,
            test=safe_fold.test,
            source_fingerprint=safe_fold.source_fingerprint,
        )
        if validated.data_fingerprint != safe_fold.data_fingerprint:
            raise DataValidationError(
                "Leakage-safe fold was mutated after validation."
            )
        return validated
