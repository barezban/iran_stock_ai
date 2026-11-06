"""Validated, lightweight input catalog for model-specific datasets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import re
from types import MappingProxyType
from typing import Literal, cast

import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.dataset_builder import (
    ModelDatasetArtifactReader,
    ModelDatasetKey,
    TargetFoldDataset,
)
from src.feature_selection import SupervisedSelectionArtifactReader
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
)

from .contracts import ModelFamily


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class ModelDatasetDescriptor:
    """DataFrame-free metadata required to route and train one dataset."""

    key: ModelDatasetKey
    reference: ArtifactReference
    selection_reference: ArtifactReference
    target_reference: TargetDatasetReference
    target_config: TargetConfig
    family: ModelFamily
    dataset_fingerprint: str
    feature_columns: tuple[str, ...]
    model_target_name: str
    training_cutoff: pd.Timestamp | str
    rows: tuple[int, int, int]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelDatasetKey):
            raise TypeError("key must be ModelDatasetKey.")
        if not isinstance(self.reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        if self.reference.stage is not ArtifactStage.DATASETS:
            raise ValueError("reference must identify a dataset artifact.")
        expected_name = (
            f"model_dataset:{self.key.target_name}:"
            f"h{self.key.horizon}:f{self.key.fold_id}"
        )
        if self.reference.name != expected_name:
            raise ValueError("reference does not match the descriptor key.")
        if not isinstance(self.selection_reference, ArtifactReference):
            raise TypeError("selection_reference must be ArtifactReference.")
        if (
            self.selection_reference.stage is not ArtifactStage.FEATURES
            or not self.selection_reference.name.startswith("supervised_selection:")
        ):
            raise ValueError(
                "selection_reference must identify supervised feature selection."
            )
        if not isinstance(self.target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        try:
            family = ModelFamily(self.family)
        except (TypeError, ValueError) as error:
            raise ValueError("family is unsupported.") from error
        schema = TargetNameSchema(self.target_config)
        if self.key.horizon not in self.target_config.horizons:
            raise ValueError("Dataset horizon is absent from target configuration.")
        columns = schema.for_horizon(self.key.horizon)
        if self.key.target_name in columns.quantile_regression:
            expected_family = ModelFamily.QUANTILE
        elif self.key.target_name in columns.classification:
            expected_family = ModelFamily.CLASSIFICATION
        elif self.key.target_name == columns.relevance_score:
            expected_family = ModelFamily.RANKING
        else:
            raise ValueError("Dataset target is not trainable by the model engine.")
        if family is not expected_family:
            raise ValueError("Dataset target and model family disagree.")
        if not isinstance(self.dataset_fingerprint, str) or not _SHA256.fullmatch(
            self.dataset_fingerprint
        ):
            raise ValueError("dataset_fingerprint must be a SHA-256 fingerprint.")
        feature_columns = tuple(self.feature_columns)
        if any(not isinstance(value, str) for value in feature_columns):
            raise ValueError("feature_columns must be non-empty and unique.")
        feature_columns = tuple(value.strip() for value in feature_columns)
        if (
            not feature_columns
            or len(feature_columns) != len(set(feature_columns))
            or any(not value for value in feature_columns)
        ):
            raise ValueError("feature_columns must be non-empty and unique.")
        expected_model_target = (
            TARGET_RELEVANCE_GRADE
            if family is ModelFamily.RANKING
            else self.key.target_name
        )
        if self.model_target_name != expected_model_target:
            raise ValueError("model_target_name does not match the model family.")
        try:
            cutoff = pd.Timestamp(self.training_cutoff)
        except (TypeError, ValueError) as error:
            raise ValueError("training_cutoff must be a valid date.") from error
        if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
            raise ValueError(
                "training_cutoff must be a normalized timezone-naive date."
            )
        rows = tuple(self.rows)
        if len(rows) != 3 or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in rows
        ):
            raise ValueError("rows must contain positive train/validation/test counts.")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "feature_columns", feature_columns)
        object.__setattr__(self, "training_cutoff", cutoff)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": {
                        "target": self.key.target_name,
                        "horizon": self.key.horizon,
                        "fold": self.key.fold_id,
                    },
                    "reference": self.reference.artifact_id,
                    "selection": self.selection_reference.artifact_id,
                    "target_dataset": self.target_reference.dataset_id,
                    "dataset": self.dataset_fingerprint,
                    "family": family.value,
                    "features": feature_columns,
                    "model_target": self.model_target_name,
                    "training_cutoff": self.training_cutoff,
                    "rows": rows,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelDatasetCatalog:
    """Immutable model-key catalog with no retained market DataFrames."""

    datasets: Mapping[ModelDatasetKey, ModelDatasetDescriptor]
    origin: Literal["memory", "artifacts"] = "memory"
    target_reference: TargetDatasetReference = field(init=False)
    target_config: TargetConfig = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if self.origin not in ("memory", "artifacts"):
            raise ValueError("origin must be 'memory' or 'artifacts'.")
        values = dict(self.datasets)
        if not values:
            raise ValueError("datasets cannot be empty.")
        ordered = dict(sorted(values.items()))
        if any(
            not isinstance(key, ModelDatasetKey)
            or not isinstance(value, ModelDatasetDescriptor)
            or value.key != key
            for key, value in ordered.items()
        ):
            raise TypeError("datasets must map each ModelDatasetKey to its descriptor.")
        target_references = {value.target_reference for value in ordered.values()}
        target_configs = {value.target_config for value in ordered.values()}
        if len(target_references) != 1 or len(target_configs) != 1:
            raise ArtifactContractError(
                "One model-input catalog cannot mix target dataset generations."
            )
        object.__setattr__(self, "datasets", MappingProxyType(ordered))
        object.__setattr__(self, "target_reference", next(iter(target_references)))
        object.__setattr__(self, "target_config", next(iter(target_configs)))
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(tuple(value.data_fingerprint for value in ordered.values())),
        )


class ModelDatasetInputLoader:
    """Inspect explicit dataset artifacts sequentially and release each payload."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        dataset_reader: ModelDatasetArtifactReader | None = None,
        selection_reader: SupervisedSelectionArtifactReader | None = None,
        target_config_loader: Callable[[TargetDatasetReference], TargetConfig]
        | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.dataset_reader = dataset_reader or ModelDatasetArtifactReader(paths)
        self.selection_reader = selection_reader or SupervisedSelectionArtifactReader(
            paths
        )
        self.target_config_loader = target_config_loader or self._load_target_config
        if not callable(self.target_config_loader):
            raise TypeError("target_config_loader must be callable.")
        for dependency in (self.dataset_reader, self.selection_reader):
            if dependency.paths.data_dir != paths.data_dir:
                raise ValueError("Model dataset readers must share the data root.")

    def inspect_all(
        self,
        references: Mapping[ModelDatasetKey, ArtifactReference] | None = None,
    ) -> ModelDatasetCatalog:
        """Validate explicit inputs or the latest completed dataset collection."""
        normalized = self._references(
            self.dataset_reader.completed_references() if references is None else references
        )
        descriptors: dict[ModelDatasetKey, ModelDatasetDescriptor] = {}
        target_configs: dict[TargetDatasetReference, TargetConfig] = {}
        for key, reference in normalized.items():
            value = self.dataset_reader.read(reference)
            if value.key != key:
                raise ArtifactContractError(
                    "Dataset payload key differs from its supplied model key."
                )
            selection = self.selection_reader.read(value.selection_reference)
            if (
                selection.reference != value.selection_reference
                or ModelDatasetKey(
                    selection.target_name,
                    selection.horizon,
                    selection.fold_id,
                )
                != key
            ):
                raise ArtifactContractError(
                    "Dataset selection lineage differs from its model key."
                )
            target_config = target_configs.get(selection.target_reference)
            if target_config is None:
                target_config = self.target_config_loader(selection.target_reference)
                if not isinstance(target_config, TargetConfig):
                    raise TypeError("target_config_loader must return TargetConfig.")
                target_configs[selection.target_reference] = target_config
            descriptor = self._descriptor(
                value,
                reference,
                selection.target_reference,
                target_config,
            )
            descriptors[key] = descriptor
            del value, selection, descriptor
        return ModelDatasetCatalog(descriptors, origin="artifacts")

    @staticmethod
    def _references(
        references: Mapping[ModelDatasetKey, ArtifactReference],
    ) -> dict[ModelDatasetKey, ArtifactReference]:
        if not isinstance(references, Mapping):
            raise TypeError("references must be a model-key mapping.")
        values = dict(references)
        if not values:
            raise ValueError("references cannot be empty.")
        if any(
            not isinstance(key, ModelDatasetKey)
            or not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.DATASETS
            for key, reference in values.items()
        ):
            raise TypeError(
                "references must map ModelDatasetKey to dataset ArtifactReference."
            )
        artifact_ids = tuple(value.artifact_id for value in values.values())
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ValueError("Dataset artifact references cannot be duplicated.")
        return dict(sorted(values.items()))

    @staticmethod
    def _descriptor(
        value: TargetFoldDataset,
        reference: ArtifactReference,
        target_reference: TargetDatasetReference,
        target_config: TargetConfig,
    ) -> ModelDatasetDescriptor:
        if not isinstance(value, TargetFoldDataset):
            raise ArtifactContractError(
                "ModelDatasetArtifactReader returned an invalid payload type."
            )
        schema = TargetNameSchema(target_config).for_horizon(value.key.horizon)
        if value.key.target_name in schema.quantile_regression:
            family = ModelFamily.QUANTILE
        elif value.key.target_name in schema.classification:
            family = ModelFamily.CLASSIFICATION
        elif value.key.target_name == schema.relevance_score:
            family = ModelFamily.RANKING
        else:
            raise ArtifactContractError(
                f"Unsupported persisted model target: {value.key.target_name!r}."
            )
        return ModelDatasetDescriptor(
            key=value.key,
            reference=reference,
            selection_reference=value.selection_reference,
            target_reference=target_reference,
            target_config=target_config,
            family=family,
            dataset_fingerprint=value.data_fingerprint,
            feature_columns=value.selected_features,
            model_target_name=value.model_target_name,
            training_cutoff=value.dataset.metadata.training_cutoff,
            rows=(
                len(value.dataset.train.X),
                len(value.dataset.validation.X),
                len(value.dataset.test.X),
            ),
        )

    def _load_target_config(
        self,
        reference: TargetDatasetReference,
    ) -> TargetConfig:
        manifest = reference.load(Path(self.paths.data_dir))
        return TargetConfig(**cast(dict[str, object], manifest.target_config))
