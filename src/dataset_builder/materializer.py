"""Materialize leakage-safe folds into Stage-A and Stage-B datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit, DatasetTask
from src.core.exceptions import DataValidationError
from src.targets import TARGET_RELEVANCE_GRADE, TargetNameSchema
from src.validation import DatasetBuilderConfig

from .contracts import FoldRankingGroups, HorizonFoldDataset, RankingGroupSet
from .leakage import LeakageSafeFold
from .ranking_groups import RankingGroupBuilder


_DAYS_PER_YEAR = 365.2425


@dataclass(frozen=True, slots=True)
class SplitMaterializationSummary:
    """Stage-A/Stage-B row coverage for one materialized split."""

    split_name: str
    forecasting_rows: int
    ranking_rows: int
    ranking_groups: int
    ranking_rows_dropped: int
    forecasting_weight_min: float | None
    forecasting_weight_max: float | None
    ranking_weight_min: float | None
    ranking_weight_max: float | None

    def __post_init__(self) -> None:
        if self.split_name not in ("train", "validation", "test"):
            raise ValueError("split_name must be train, validation, or test.")
        for name in (
            "forecasting_rows",
            "ranking_rows",
            "ranking_groups",
            "ranking_rows_dropped",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
        if min(self.forecasting_rows, self.ranking_rows, self.ranking_groups) <= 0:
            raise ValueError("Materialized split row/group counts must be positive.")
        if self.ranking_rows + self.ranking_rows_dropped != self.forecasting_rows:
            raise ValueError("Materialized split row accounting is inconsistent.")
        for prefix in ("forecasting", "ranking"):
            minimum = getattr(self, f"{prefix}_weight_min")
            maximum = getattr(self, f"{prefix}_weight_max")
            if (minimum is None) != (maximum is None):
                raise ValueError(
                    f"{prefix} weight bounds must both be present or absent."
                )
            if minimum is not None and maximum is not None:
                normalized_minimum = float(minimum)
                normalized_maximum = float(maximum)
                if (
                    not np.isfinite(normalized_minimum)
                    or not np.isfinite(normalized_maximum)
                    or normalized_minimum <= 0.0
                    or normalized_maximum > 1.0
                    or normalized_minimum > normalized_maximum
                ):
                    raise ValueError(
                        f"{prefix} weight bounds must satisfy 0 < min <= max <= 1."
                    )
                object.__setattr__(
                    self,
                    f"{prefix}_weight_min",
                    normalized_minimum,
                )
                object.__setattr__(
                    self,
                    f"{prefix}_weight_max",
                    normalized_maximum,
                )


@dataclass(frozen=True, slots=True)
class FoldDatasetMaterializationReport:
    """Audit report for one complete horizon/fold dataset bundle."""

    fold_id: int
    horizon: int
    feature_count: int
    stage_a_targets: tuple[str, ...]
    recency_half_life_years: float | None
    train: SplitMaterializationSummary
    validation: SplitMaterializationSummary
    test: SplitMaterializationSummary
    source_fingerprint: str
    ranking_group_fingerprint: str
    result_fingerprint: str

    def __post_init__(self) -> None:
        for name in ("fold_id", "horizon", "feature_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if self.horizon <= 0 or self.feature_count <= 0:
            raise ValueError("horizon and feature_count must be positive.")
        targets = tuple(self.stage_a_targets)
        if (
            len(targets) != 5
            or len(set(targets)) != len(targets)
            or any(not isinstance(value, str) or not value.strip() for value in targets)
        ):
            raise ValueError("stage_a_targets must contain five unique names.")
        object.__setattr__(self, "stage_a_targets", targets)
        if self.recency_half_life_years is not None:
            half_life = float(self.recency_half_life_years)
            if not np.isfinite(half_life) or half_life <= 0.0:
                raise ValueError("recency_half_life_years must be positive or None.")
            object.__setattr__(self, "recency_half_life_years", half_life)
        summaries = (self.train, self.validation, self.test)
        if any(not isinstance(value, SplitMaterializationSummary) for value in summaries):
            raise TypeError("Split reports must be SplitMaterializationSummary.")
        if tuple(value.split_name for value in summaries) != (
            "train",
            "validation",
            "test",
        ):
            raise ValueError("Materialization split reports are assigned incorrectly.")
        if self.recency_half_life_years is None:
            if any(
                value.forecasting_weight_min is not None
                or value.ranking_weight_min is not None
                for value in summaries
            ):
                raise ValueError("Disabled recency weighting cannot report weights.")
        else:
            if (
                self.train.forecasting_weight_min is None
                or self.train.ranking_weight_min is None
            ):
                raise ValueError("Enabled recency weighting requires training weights.")
            if any(
                value.forecasting_weight_min is not None
                or value.ranking_weight_min is not None
                for value in (self.validation, self.test)
            ):
                raise ValueError("Validation and test observations must be unweighted.")
        for name in (
            "source_fingerprint",
            "ranking_group_fingerprint",
            "result_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")

    @property
    def split_summaries(self) -> tuple[SplitMaterializationSummary, ...]:
        return self.train, self.validation, self.test


@dataclass(frozen=True, slots=True)
class FoldDatasetMaterializationResult:
    """Materialized dataset bundle and its validated audit report."""

    dataset: HorizonFoldDataset
    report: FoldDatasetMaterializationReport

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, HorizonFoldDataset):
            raise TypeError("dataset must be HorizonFoldDataset.")
        if not isinstance(self.report, FoldDatasetMaterializationReport):
            raise TypeError("report must be FoldDatasetMaterializationReport.")
        if (
            self.dataset.fold.fold_id != self.report.fold_id
            or self.dataset.fold.horizon != self.report.horizon
            or self.dataset.data_fingerprint != self.report.result_fingerprint
            or self.dataset.ranking_groups.data_fingerprint
            != self.report.ranking_group_fingerprint
        ):
            raise ValueError("Materialized dataset identity does not match its report.")


class FoldDatasetMaterializer:
    """Create aligned forecasting and ranking datasets for one safe fold."""

    def __init__(self, config: DatasetBuilderConfig | None = None) -> None:
        self.config = config or DatasetBuilderConfig()
        if not isinstance(self.config, DatasetBuilderConfig):
            raise TypeError("config must be DatasetBuilderConfig.")
        self.last_report: FoldDatasetMaterializationReport | None = None

    def materialize(
        self,
        safe_fold: LeakageSafeFold,
        ranking_groups: FoldRankingGroups | None = None,
    ) -> HorizonFoldDataset:
        """Return all Stage-A and Stage-B datasets for one safe fold."""
        return self.materialize_with_report(safe_fold, ranking_groups).dataset

    def transform(
        self,
        safe_fold: LeakageSafeFold,
        ranking_groups: FoldRankingGroups | None = None,
    ) -> HorizonFoldDataset:
        """Pipeline-compatible alias for :meth:`materialize`."""
        return self.materialize(safe_fold, ranking_groups)

    def materialize_with_report(
        self,
        safe_fold: LeakageSafeFold,
        ranking_groups: FoldRankingGroups | None = None,
    ) -> FoldDatasetMaterializationResult:
        """Materialize a fold and return row/weight diagnostics."""
        source = self._revalidated_safe_fold(safe_fold)
        if source.horizon not in self.config.horizons:
            raise DataValidationError(
                f"Fold horizon {source.horizon} is not configured."
            )
        expected_groups = RankingGroupBuilder(self.config).build(source)
        groups = expected_groups if ranking_groups is None else ranking_groups
        if not isinstance(groups, FoldRankingGroups):
            raise TypeError("ranking_groups must be FoldRankingGroups or None.")
        if groups.data_fingerprint != expected_groups.data_fingerprint:
            raise DataValidationError(
                "Ranking groups do not exactly match the leakage-safe fold and "
                "dataset-builder configuration."
            )

        target_columns = TargetNameSchema(
            source.schema.target_config
        ).for_horizon(source.horizon)
        stage_a_targets = (
            *target_columns.quantile_regression,
            *target_columns.classification,
        )
        forecasting_frames = {
            split_name: getattr(source, split_name)
            for split_name in ("train", "validation", "test")
        }
        forecasting_weights = self._training_weights(
            forecasting_frames["train"]["Date"]
        )
        forecasting_features = self._feature_matrices(
            forecasting_frames,
            source.schema.feature_columns,
        )
        stage_a = {
            target_name: self._build_dataset(
                source,
                forecasting_frames,
                forecasting_features,
                target_name,
                task="forecasting",
                training_weights=forecasting_weights,
            )
            for target_name in stage_a_targets
        }

        ranking_frames = {
            split_name: getattr(source, split_name).loc[
                getattr(groups, split_name).row_qid.index
            ]
            for split_name in ("train", "validation", "test")
        }
        ranking_weights = self._training_weights(ranking_frames["train"]["Date"])
        ranking_features = self._feature_matrices(
            ranking_frames,
            source.schema.feature_columns,
        )
        stage_b = self._build_dataset(
            source,
            ranking_frames,
            ranking_features,
            TARGET_RELEVANCE_GRADE,
            task="ranking",
            training_weights=ranking_weights,
            ranking_groups=groups,
        )
        dataset = HorizonFoldDataset(
            fold=source.fold,
            stage_a=stage_a,
            stage_b=stage_b,
            ranking_groups=groups,
        )
        summaries = {
            split_name: self._split_summary(
                split_name,
                forecasting_frames[split_name],
                ranking_frames[split_name],
                getattr(groups, split_name),
                forecasting_weights if split_name == "train" else None,
                ranking_weights if split_name == "train" else None,
            )
            for split_name in ("train", "validation", "test")
        }
        report = FoldDatasetMaterializationReport(
            fold_id=source.fold_id,
            horizon=source.horizon,
            feature_count=len(source.schema.feature_columns),
            stage_a_targets=stage_a_targets,
            recency_half_life_years=self.config.recency_half_life_years,
            train=summaries["train"],
            validation=summaries["validation"],
            test=summaries["test"],
            source_fingerprint=source.data_fingerprint,
            ranking_group_fingerprint=groups.data_fingerprint,
            result_fingerprint=dataset.data_fingerprint,
        )
        self.last_report = report
        return FoldDatasetMaterializationResult(dataset, report)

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
        train_end = pd.Timestamp(splits["train"].dates.iloc[-1])
        return Dataset(
            train=splits["train"],
            validation=splits["validation"],
            test=splits["test"],
            metadata=DatasetMetadata(
                fold_id=source.fold_id,
                forecast_horizon=source.horizon,
                training_cutoff=train_end,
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
        age_years = (cutoff - dates).dt.days.to_numpy(dtype=np.float64) / _DAYS_PER_YEAR
        if (age_years < 0.0).any():
            raise DataValidationError("Training dates cannot exceed their cutoff.")
        values = np.exp2(-age_years / half_life)
        if not np.isfinite(values).all() or (values <= 0.0).any():
            raise DataValidationError("Recency weighting produced invalid values.")
        return pd.Series(values, index=dates.index, name="sample_weight")

    @staticmethod
    def _split_summary(
        split_name: str,
        forecasting_frame: pd.DataFrame,
        ranking_frame: pd.DataFrame,
        ranking_groups: RankingGroupSet,
        forecasting_weights: pd.Series | None,
        ranking_weights: pd.Series | None,
    ) -> SplitMaterializationSummary:
        group_count = len(ranking_groups.groups)
        return SplitMaterializationSummary(
            split_name=split_name,
            forecasting_rows=len(forecasting_frame),
            ranking_rows=len(ranking_frame),
            ranking_groups=group_count,
            ranking_rows_dropped=len(forecasting_frame) - len(ranking_frame),
            forecasting_weight_min=(
                float(forecasting_weights.min())
                if forecasting_weights is not None
                else None
            ),
            forecasting_weight_max=(
                float(forecasting_weights.max())
                if forecasting_weights is not None
                else None
            ),
            ranking_weight_min=(
                float(ranking_weights.min())
                if ranking_weights is not None
                else None
            ),
            ranking_weight_max=(
                float(ranking_weights.max())
                if ranking_weights is not None
                else None
            ),
        )

    @staticmethod
    def _feature_matrices(
        frames: Mapping[str, pd.DataFrame],
        feature_columns: tuple[str, ...],
    ) -> dict[str, pd.DataFrame]:
        """Build one reusable feature matrix per split to limit memory use."""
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
