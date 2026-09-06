"""Immutable identities and lineage contracts for trained models."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, runtime_checkable

import pandas as pd

from config.constants import TARGET_RELEVANCE
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.dataset_builder import ModelDatasetKey
from src.targets import TARGET_RELEVANCE_GRADE


_SAFE_TARGET = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ModelStage(StrEnum):
    """Architectural stage that owns a fitted model."""

    STAGE_A = "stage_a"
    STAGE_B = "stage_b"


class ModelFamily(StrEnum):
    """Supported estimator families."""

    QUANTILE = "quantile"
    CLASSIFICATION = "classification"
    RANKING = "ranking"


class ModelBackend(StrEnum):
    """Supported implementation backends."""

    XGBOOST = "xgboost"


@runtime_checkable
class ModelIdentity(Protocol):
    """Structural identity accepted by reusable estimator adapters."""

    @property
    def stage(self) -> ModelStage: ...

    @property
    def family(self) -> ModelFamily: ...

    @property
    def target_name(self) -> str: ...

    @property
    def horizon(self) -> int: ...

    @property
    def backend(self) -> ModelBackend: ...

    @property
    def quantiles(self) -> tuple[float, ...]: ...

    @property
    def name(self) -> str: ...

    @property
    def data_fingerprint(self) -> str: ...


def _validated_quantiles(values: tuple[float, ...]) -> tuple[float, ...]:
    normalized = tuple(float(value) for value in values)
    if (
        len(normalized) < 2
        or tuple(sorted(set(normalized))) != normalized
        or any(not 0.0 < value < 1.0 for value in normalized)
    ):
        raise ValueError(
            "A quantile model identity requires unique, increasing quantiles in (0, 1)."
        )
    return normalized


@dataclass(frozen=True, slots=True, order=True)
class ModelKey:
    """Unique semantic identity of one fitted model artifact.

    One joint quantile key represents every configured quantile for a single
    continuous target, horizon, and fold.
    """

    stage: ModelStage
    family: ModelFamily
    target_name: str
    horizon: int
    fold_id: int
    backend: ModelBackend = ModelBackend.XGBOOST
    quantiles: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        try:
            stage = ModelStage(self.stage)
            family = ModelFamily(self.family)
            backend = ModelBackend(self.backend)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Model stage, family, or backend is unsupported."
            ) from error
        if not isinstance(self.target_name, str):
            raise TypeError("target_name must be a string.")
        target = self.target_name.strip()
        if not _SAFE_TARGET.fullmatch(target):
            raise ValueError(
                "target_name may contain only letters, digits, '.', '_' and '-'."
            )
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if not isinstance(self.fold_id, int) or isinstance(self.fold_id, bool):
            raise TypeError("fold_id must be an integer.")
        if self.horizon <= 0 or self.fold_id < 0:
            raise ValueError("horizon must be positive and fold_id non-negative.")
        expected_stage = (
            ModelStage.STAGE_B if family is ModelFamily.RANKING else ModelStage.STAGE_A
        )
        if stage is not expected_stage:
            raise ValueError(
                f"{family.value} models must belong to {expected_stage.value}."
            )
        if family is ModelFamily.RANKING and target != TARGET_RELEVANCE:
            raise ValueError("The Stage B ranker must use Target_Relevance.")
        quantiles = tuple(self.quantiles)
        if family is ModelFamily.QUANTILE:
            quantiles = _validated_quantiles(quantiles)
        elif quantiles:
            raise ValueError("Only quantile model identities may contain quantiles.")
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "target_name", target)
        object.__setattr__(self, "quantiles", quantiles)

    @property
    def dataset_key(self) -> ModelDatasetKey:
        """Return the exact upstream dataset identity required by this model."""
        return ModelDatasetKey(self.target_name, self.horizon, self.fold_id)

    @property
    def name(self) -> str:
        """Return a deterministic, human-readable model name."""
        quantile_suffix = (
            "-q" + "-".join(f"{value:g}" for value in self.quantiles)
            if self.quantiles
            else ""
        )
        return (
            f"{self.stage.value}-{self.family.value}-{self.target_name}-"
            f"h{self.horizon}-f{self.fold_id}-{self.backend.value}{quantile_suffix}"
        )

    @property
    def data_fingerprint(self) -> str:
        """Fingerprint the semantic model identity."""
        return fingerprint(
            {
                "stage": self.stage.value,
                "family": self.family.value,
                "target_name": self.target_name,
                "horizon": self.horizon,
                "fold_id": self.fold_id,
                "backend": self.backend.value,
                "quantiles": self.quantiles,
            }
        )


@dataclass(frozen=True, slots=True, order=True)
class ProductionModelKey:
    """Fold-independent semantic identity of one deployable model."""

    family: ModelFamily
    target_name: str
    horizon: int
    backend: ModelBackend = ModelBackend.XGBOOST
    quantiles: tuple[float, ...] = ()
    data_fingerprint: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        try:
            family = ModelFamily(self.family)
            backend = ModelBackend(self.backend)
        except (TypeError, ValueError) as error:
            raise ValueError("Model family or backend is unsupported.") from error
        if not isinstance(self.target_name, str):
            raise TypeError("target_name must be a string.")
        target = self.target_name.strip()
        if not _SAFE_TARGET.fullmatch(target):
            raise ValueError(
                "target_name may contain only letters, digits, '.', '_' and '-'."
            )
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        quantiles = tuple(self.quantiles)
        if family is ModelFamily.QUANTILE:
            quantiles = _validated_quantiles(quantiles)
        elif quantiles:
            raise ValueError("Only quantile production keys may contain quantiles.")
        if family is ModelFamily.RANKING and target != TARGET_RELEVANCE:
            raise ValueError("The production ranker must use Target_Relevance.")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "target_name", target)
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "scope": "production",
                    "stage": self.stage.value,
                    "family": family.value,
                    "target_name": target,
                    "horizon": self.horizon,
                    "backend": backend.value,
                    "quantiles": quantiles,
                }
            ),
        )

    @property
    def stage(self) -> ModelStage:
        """Return the architectural stage implied by the model family."""
        return (
            ModelStage.STAGE_B
            if self.family is ModelFamily.RANKING
            else ModelStage.STAGE_A
        )

    @property
    def name(self) -> str:
        """Return a deterministic deployment-safe model name."""
        quantile_suffix = (
            "-q" + "-".join(f"{value:g}" for value in self.quantiles)
            if self.quantiles
            else ""
        )
        return (
            f"production-{self.stage.value}-{self.family.value}-"
            f"{self.target_name}-h{self.horizon}-{self.backend.value}"
            f"{quantile_suffix}"
        )


@dataclass(frozen=True, slots=True)
class ModelTrainingSpec:
    """Complete immutable dataset and configuration lineage for one fit."""

    key: ModelKey
    dataset_reference: ArtifactReference
    selection_reference: ArtifactReference
    dataset_fingerprint: str
    configuration_fingerprint: str
    feature_columns: tuple[str, ...]
    model_target_name: str
    training_cutoff: pd.Timestamp | str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        if not isinstance(self.dataset_reference, ArtifactReference):
            raise TypeError("dataset_reference must be ArtifactReference.")
        if self.dataset_reference.stage is not ArtifactStage.DATASETS:
            raise ValueError("dataset_reference must identify a dataset artifact.")
        expected_dataset_name = (
            f"model_dataset:{self.key.target_name}:"
            f"h{self.key.horizon}:f{self.key.fold_id}"
        )
        if self.dataset_reference.name != expected_dataset_name:
            raise ValueError(
                "dataset_reference does not match the model target, horizon, and fold."
            )
        if not isinstance(self.selection_reference, ArtifactReference):
            raise TypeError("selection_reference must be ArtifactReference.")
        if (
            self.selection_reference.stage is not ArtifactStage.FEATURES
            or not self.selection_reference.name.startswith("supervised_selection:")
        ):
            raise ValueError(
                "selection_reference must identify a supervised selection artifact."
            )
        for name in ("dataset_fingerprint", "configuration_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
        features = tuple(self.feature_columns)
        if any(not isinstance(value, str) for value in features):
            raise ValueError("feature_columns must be non-empty, unique names.")
        features = tuple(value.strip() for value in features)
        if (
            not features
            or len(features) != len(set(features))
            or any(not value for value in features)
        ):
            raise ValueError("feature_columns must be non-empty, unique names.")
        if not isinstance(self.model_target_name, str):
            raise TypeError("model_target_name must be a string.")
        model_target = self.model_target_name.strip()
        expected_target = (
            TARGET_RELEVANCE_GRADE
            if self.key.family is ModelFamily.RANKING
            else self.key.target_name
        )
        if model_target != expected_target:
            raise ValueError(
                f"model_target_name must be {expected_target!r} for this model key."
            )
        try:
            cutoff = pd.Timestamp(self.training_cutoff)
        except (TypeError, ValueError) as error:
            raise ValueError("training_cutoff must be a valid date.") from error
        if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
            raise ValueError(
                "training_cutoff must be a normalized timezone-naive date."
            )
        object.__setattr__(self, "feature_columns", features)
        object.__setattr__(self, "model_target_name", model_target)
        object.__setattr__(self, "training_cutoff", cutoff)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "dataset_artifact_id": self.dataset_reference.artifact_id,
                    "selection_artifact_id": self.selection_reference.artifact_id,
                    "dataset_fingerprint": self.dataset_fingerprint,
                    "configuration_fingerprint": self.configuration_fingerprint,
                    "feature_columns": features,
                    "model_target_name": model_target,
                    "training_cutoff": cutoff,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelTrainingPlan:
    """Deterministically ordered collection of unique training specifications."""

    specifications: tuple[ModelTrainingSpec, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        values = tuple(self.specifications)
        if not values or any(
            not isinstance(value, ModelTrainingSpec) for value in values
        ):
            raise ValueError(
                "specifications must contain at least one ModelTrainingSpec."
            )
        ordered = tuple(sorted(values, key=lambda value: value.key))
        keys = tuple(value.key for value in ordered)
        if len(keys) != len(set(keys)):
            raise ValueError("A model training plan cannot contain duplicate keys.")
        object.__setattr__(self, "specifications", ordered)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(tuple(value.data_fingerprint for value in ordered)),
        )
