"""Target-, horizon-, and fold-specific model dataset contracts."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config.constants import TARGET_RELEVANCE
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.dataset import Dataset
from src.targets import TARGET_RELEVANCE_GRADE
from src.validation import WalkForwardFold

from .contracts import FoldRankingGroups


@dataclass(frozen=True, slots=True, order=True)
class ModelDatasetKey:
    """Unique identity of one model-ready walk-forward dataset."""

    target_name: str
    horizon: int
    fold_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.target_name, str) or not self.target_name.strip():
            raise ValueError("target_name must be a non-blank string.")
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if not isinstance(self.fold_id, int) or isinstance(self.fold_id, bool):
            raise TypeError("fold_id must be an integer.")
        if self.horizon <= 0 or self.fold_id < 0:
            raise ValueError("horizon must be positive and fold_id non-negative.")
        object.__setattr__(self, "target_name", self.target_name.strip())


@dataclass(frozen=True, slots=True)
class TargetFoldDataset:
    """One model dataset projected by one supervised selection schema."""

    key: ModelDatasetKey
    fold: WalkForwardFold
    dataset: Dataset
    selected_features: tuple[str, ...]
    selection_reference: ArtifactReference
    ranking_groups: FoldRankingGroups | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelDatasetKey):
            raise TypeError("key must be ModelDatasetKey.")
        if not isinstance(self.fold, WalkForwardFold):
            raise TypeError("fold must be WalkForwardFold.")
        if not isinstance(self.dataset, Dataset):
            raise TypeError("dataset must be Dataset.")
        if not isinstance(self.selection_reference, ArtifactReference):
            raise TypeError("selection_reference must be ArtifactReference.")
        if (
            self.selection_reference.stage is not ArtifactStage.FEATURES
            or not self.selection_reference.name.startswith("supervised_selection:")
        ):
            raise ValueError("selection_reference must identify supervised selection.")
        features = tuple(self.selected_features)
        if not features or len(features) != len(set(features)):
            raise ValueError("selected_features must be non-empty and unique.")
        if (
            self.key.horizon != self.fold.horizon
            or self.key.fold_id != self.fold.fold_id
            or self.dataset.metadata.forecast_horizon != self.key.horizon
            or self.dataset.metadata.fold_id != self.key.fold_id
        ):
            raise ValueError("Dataset, fold, and model key identities must match.")
        if self.dataset.schema.feature_columns != features:
            raise ValueError("Dataset features must exactly equal the selected schema.")

        is_ranking = self.key.target_name == TARGET_RELEVANCE
        expected_target = TARGET_RELEVANCE_GRADE if is_ranking else self.key.target_name
        expected_task = "ranking" if is_ranking else "forecasting"
        if self.dataset.schema.target_columns != (expected_target,):
            raise ValueError("Dataset target does not match its supervised selection key.")
        if self.dataset.metadata.task != expected_task:
            raise ValueError("Dataset task does not match its target role.")
        if is_ranking:
            if not isinstance(self.ranking_groups, FoldRankingGroups):
                raise ValueError("Ranking target requires fold ranking groups.")
            if self.ranking_groups.horizon != self.key.horizon:
                raise ValueError("Ranking groups must match the model horizon.")
            for split_name in ("train", "validation", "test"):
                split = getattr(self.dataset, split_name)
                group = getattr(self.ranking_groups, split_name)
                if split.ranking_group is None or not np.array_equal(
                    split.ranking_group.to_numpy(), group.row_qid.to_numpy()
                ):
                    raise ValueError("Ranking qids must align with dataset rows.")
        elif self.ranking_groups is not None:
            raise ValueError("Forecasting datasets cannot carry ranking groups.")

        for split_name in ("train", "validation", "test"):
            observed = getattr(self.dataset, split_name).dates
            allowed = getattr(self.fold, f"{split_name}_dates")
            if not observed.isin(allowed).all():
                raise ValueError(f"{split_name} dates fall outside the selected fold.")
        object.__setattr__(self, "selected_features", features)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": {
                        "target_name": self.key.target_name,
                        "horizon": self.key.horizon,
                        "fold_id": self.key.fold_id,
                    },
                    "fold": self.fold.data_fingerprint,
                    "dataset": self.dataset.dataset_fingerprint,
                    "features": features,
                    "selection_artifact_id": self.selection_reference.artifact_id,
                    "ranking_groups": (
                        self.ranking_groups.data_fingerprint
                        if self.ranking_groups is not None
                        else None
                    ),
                }
            ),
        )

    @property
    def model_target_name(self) -> str:
        """Return the actual persisted y column used by the model."""
        return self.dataset.schema.target_columns[0]
