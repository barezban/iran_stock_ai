"""Runtime revalidation shared by all model-family trainers."""

from __future__ import annotations

from typing import Literal

from src.core.dataset import Dataset, DatasetSplit
from src.core.exceptions import ArtifactContractError
from src.dataset_builder import (
    FoldRankingGroups,
    RankingGroup,
    RankingGroupSet,
    TargetFoldDataset,
)

from .contracts import ModelTrainingSpec


def validated_model_dataset(
    value: TargetFoldDataset,
    specification: ModelTrainingSpec,
    *,
    expected_task: Literal["forecasting", "ranking"],
    ranking_groups_required: bool,
) -> TargetFoldDataset:
    """Recompute mutable payload identity and validate it against one model spec."""
    if not isinstance(value, TargetFoldDataset):
        raise ArtifactContractError("Dataset reader returned an invalid payload.")
    if not isinstance(specification, ModelTrainingSpec):
        raise TypeError("specification must be ModelTrainingSpec.")
    try:
        dataset = Dataset(
            train=_validated_split(value.dataset.train),
            validation=_validated_split(value.dataset.validation),
            test=_validated_split(value.dataset.test),
            metadata=value.dataset.metadata,
        )
        ranking_groups = _validated_ranking_groups(value.ranking_groups)
        revalidated = TargetFoldDataset(
            key=value.key,
            fold=value.fold,
            dataset=dataset,
            selected_features=value.selected_features,
            selection_reference=value.selection_reference,
            ranking_groups=ranking_groups,
        )
    except (TypeError, ValueError) as error:
        raise ArtifactContractError(
            "Persisted model dataset failed runtime revalidation."
        ) from error
    has_ranking_groups = revalidated.ranking_groups is not None
    if (
        revalidated.data_fingerprint != value.data_fingerprint
        or revalidated.key != specification.key.dataset_key
        or revalidated.data_fingerprint != specification.dataset_fingerprint
        or revalidated.selection_reference != specification.selection_reference
        or revalidated.selected_features != specification.feature_columns
        or revalidated.model_target_name != specification.model_target_name
        or revalidated.dataset.metadata.training_cutoff != specification.training_cutoff
        or revalidated.dataset.metadata.task != expected_task
        or has_ranking_groups != ranking_groups_required
    ):
        raise ArtifactContractError(
            "Model dataset differs from its training specification."
        )
    return revalidated


def _validated_split(value: DatasetSplit) -> DatasetSplit:
    return DatasetSplit(
        X=value.X,
        y=value.y,
        dates=value.dates,
        symbols=value.symbols,
        sample_weight=value.sample_weight,
        ranking_group=value.ranking_group,
    )


def _validated_ranking_groups(
    value: FoldRankingGroups | None,
) -> FoldRankingGroups | None:
    if value is None:
        return None
    if not isinstance(value, FoldRankingGroups):
        raise TypeError("ranking_groups must be FoldRankingGroups or None.")

    def rebuild(group_set: RankingGroupSet) -> RankingGroupSet:
        return RankingGroupSet(
            row_qid=group_set.row_qid,
            groups=tuple(
                RankingGroup(
                    qid=group.qid,
                    date=group.date,
                    horizon=group.horizon,
                    start=group.start,
                    size=group.size,
                )
                for group in group_set.groups
            ),
            minimum_group_size=group_set.minimum_group_size,
        )

    return FoldRankingGroups(
        train=rebuild(value.train),
        validation=rebuild(value.validation),
        test=rebuild(value.test),
    )
