"""Immutable identities and lineage contracts for production-model refitting."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypeAlias

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, pandas_dtype

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.models.contracts import ModelFamily, ProductionModelKey
from src.targets import TARGET_RELEVANCE_GRADE, TargetDatasetReference


_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
ParameterScalar: TypeAlias = str | int | float | bool | None
ParameterValue: TypeAlias = ParameterScalar | tuple[ParameterScalar, ...]


def _safe_name(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not _SAFE_NAME.fullmatch(normalized):
        raise ValueError(f"{name} may contain only letters, digits, '.', '_' and '-'.")
    return normalized


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _positive_integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        normalized = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if (
        pd.isna(normalized)
        or normalized.tz is not None
        or normalized != normalized.normalize()
    ):
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return normalized


def _fold_ids(values: Iterable[object], expected_count: int) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("source_fold_ids must be an iterable of integers.")
    try:
        normalized: tuple[object, ...] = tuple(values)
    except TypeError as error:
        raise TypeError("source_fold_ids must be iterable.") from error
    integers = tuple(
        value
        for value in normalized
        if isinstance(value, int) and not isinstance(value, bool)
    )
    if (
        len(integers) != len(normalized)
        or len(integers) != expected_count
        or any(value < 0 for value in integers)
        or tuple(sorted(set(integers))) != integers
    ):
        raise ValueError(
            "source_fold_ids must align with sources and be unique and increasing."
        )
    return integers


def _references(
    values: Iterable[object],
    *,
    stage: ArtifactStage,
    name_prefix: str,
    field_name: str,
) -> tuple[ArtifactReference, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must contain artifact references.")
    try:
        normalized: tuple[object, ...] = tuple(values)
    except TypeError as error:
        raise TypeError(f"{field_name} must be iterable.") from error
    references = tuple(
        value for value in normalized if isinstance(value, ArtifactReference)
    )
    if (
        not references
        or len(references) != len(normalized)
        or any(
            value.stage is not stage or not value.name.startswith(name_prefix)
            for value in references
        )
        or len({value.artifact_id for value in references}) != len(references)
    ):
        raise ValueError(f"{field_name} contains invalid or duplicate references.")
    return references


def _parameter_value(value: object, name: str) -> ParameterValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Parameter {name!r} must be finite.")
        return value
    if isinstance(value, (tuple, list)):
        normalized = tuple(_parameter_value(item, name) for item in value)
        if any(isinstance(item, tuple) for item in normalized):
            raise TypeError("Nested estimator parameter sequences are unsupported.")
        return normalized  # type: ignore[return-value]
    raise TypeError(f"Parameter {name!r} is not a supported JSON value.")


def _parameters(values: Mapping[str, object]) -> Mapping[str, ParameterValue]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("parameters must be a non-empty mapping.")
    normalized: dict[str, ParameterValue] = {}
    for raw_name, value in sorted(values.items(), key=lambda item: str(item[0])):
        name = _safe_name(raw_name, "parameter name")
        normalized[name] = _parameter_value(value, name)
    n_estimators = normalized.get("n_estimators")
    if (
        not isinstance(n_estimators, int)
        or isinstance(n_estimators, bool)
        or n_estimators <= 0
    ):
        raise ValueError("Production parameters require positive n_estimators.")
    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True, order=True)
class ProductionRefitKey:
    """Identity of one as-of refit over explicit feature and target generations."""

    as_of_date: pd.Timestamp | str
    feature_artifact_id: str
    target_dataset_id: str
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        date = _normalized_date(self.as_of_date, "as_of_date")
        feature = _sha256(self.feature_artifact_id, "feature_artifact_id")
        target = _sha256(self.target_dataset_id, "target_dataset_id")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        object.__setattr__(self, "as_of_date", date)
        object.__setattr__(self, "feature_artifact_id", feature)
        object.__setattr__(self, "target_dataset_id", target)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "as_of_date": date,
                    "feature_artifact_id": feature,
                    "target_dataset_id": target,
                    "configuration_fingerprint": configuration,
                }
            ),
        )

    @property
    def name(self) -> str:
        """Return a concise deterministic refit-generation name."""
        date = pd.Timestamp(self.as_of_date).date().isoformat()
        return f"production-refit-{date}-{self.data_fingerprint[:12]}"


@dataclass(frozen=True, slots=True)
class SelectedParameterSet:
    """Frozen estimator parameters derived from completed fold evidence."""

    key: ProductionModelKey
    parameters: Mapping[str, object]
    source_model_references: tuple[ArtifactReference, ...]
    source_fold_ids: tuple[int, ...]
    selection_metric: str
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        parameters = _parameters(self.parameters)
        references = _references(
            self.source_model_references,
            stage=ArtifactStage.MODELS,
            name_prefix="trained_model:",
            field_name="source_model_references",
        )
        folds = _fold_ids(self.source_fold_ids, len(references))
        metric = _safe_name(self.selection_metric, "selection_metric")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "source_model_references", references)
        object.__setattr__(self, "source_fold_ids", folds)
        object.__setattr__(self, "selection_metric", metric)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "parameters": dict(parameters),
                    "source_models": tuple(value.artifact_id for value in references),
                    "source_folds": folds,
                    "selection_metric": metric,
                    "configuration": configuration,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class FrozenFeatureSchema:
    """One stable feature order and dtype contract across completed folds."""

    key: ProductionModelKey
    feature_columns: tuple[str, ...]
    feature_dtypes: tuple[str, ...]
    source_selection_references: tuple[ArtifactReference, ...]
    source_fold_ids: tuple[int, ...]
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        features = tuple(
            value.strip() if isinstance(value, str) else value
            for value in self.feature_columns
        )
        if (
            not features
            or any(
                not isinstance(value, str) or not value.strip() for value in features
            )
            or len(features) != len(set(features))
        ):
            raise ValueError("feature_columns must be non-empty, unique names.")
        features = tuple(value for value in features if isinstance(value, str))
        if not isinstance(self.feature_dtypes, tuple):
            raise TypeError("feature_dtypes must be a tuple of dtype names.")
        try:
            dtypes = tuple(str(pandas_dtype(value)) for value in self.feature_dtypes)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "feature_dtypes contains an invalid pandas dtype."
            ) from error
        if len(dtypes) != len(features):
            raise ValueError("feature_dtypes must align exactly with feature_columns.")
        if any(
            not is_numeric_dtype(pandas_dtype(value))
            and not is_bool_dtype(pandas_dtype(value))
            for value in dtypes
        ):
            raise ValueError("Production feature dtypes must be numeric or boolean.")
        references = _references(
            self.source_selection_references,
            stage=ArtifactStage.FEATURES,
            name_prefix="supervised_selection:",
            field_name="source_selection_references",
        )
        folds = _fold_ids(self.source_fold_ids, len(references))
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        object.__setattr__(self, "feature_columns", features)
        object.__setattr__(self, "feature_dtypes", dtypes)
        object.__setattr__(self, "source_selection_references", references)
        object.__setattr__(self, "source_fold_ids", folds)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "features": features,
                    "feature_dtypes": dtypes,
                    "source_selections": tuple(
                        value.artifact_id for value in references
                    ),
                    "source_folds": folds,
                    "configuration": configuration,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionTrainingSpec:
    """Complete immutable lineage for one future production-model fit."""

    refit_key: ProductionRefitKey
    key: ProductionModelKey
    parameter_set: SelectedParameterSet
    feature_schema: FrozenFeatureSchema
    feature_reference: ArtifactReference
    target_reference: TargetDatasetReference
    model_target_name: str
    training_cutoff: pd.Timestamp | str
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.refit_key, ProductionRefitKey):
            raise TypeError("refit_key must be ProductionRefitKey.")
        if not isinstance(self.key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        if (
            not isinstance(self.parameter_set, SelectedParameterSet)
            or self.parameter_set.key != self.key
        ):
            raise ValueError("parameter_set must match the production model key.")
        if (
            not isinstance(self.feature_schema, FrozenFeatureSchema)
            or self.feature_schema.key != self.key
        ):
            raise ValueError("feature_schema must match the production model key.")
        if (
            not isinstance(self.feature_reference, ArtifactReference)
            or self.feature_reference.stage is not ArtifactStage.FEATURES
            or self.feature_reference.artifact_id != self.refit_key.feature_artifact_id
        ):
            raise ValueError("feature_reference differs from the refit identity.")
        if (
            not isinstance(self.target_reference, TargetDatasetReference)
            or self.target_reference.dataset_id != self.refit_key.target_dataset_id
        ):
            raise ValueError("target_reference differs from the refit identity.")
        model_target = _safe_name(self.model_target_name, "model_target_name")
        expected_target = (
            TARGET_RELEVANCE_GRADE
            if self.key.family is ModelFamily.RANKING
            else self.key.target_name
        )
        if model_target != expected_target:
            raise ValueError(
                f"model_target_name must be {expected_target!r} for this model."
            )
        cutoff = _normalized_date(self.training_cutoff, "training_cutoff")
        if cutoff > pd.Timestamp(self.refit_key.as_of_date):
            raise ValueError("training_cutoff cannot be after the refit as-of date.")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        object.__setattr__(self, "model_target_name", model_target)
        object.__setattr__(self, "training_cutoff", cutoff)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "refit": self.refit_key.data_fingerprint,
                    "key": self.key.data_fingerprint,
                    "parameters": self.parameter_set.data_fingerprint,
                    "features": self.feature_schema.data_fingerprint,
                    "feature_artifact": self.feature_reference.artifact_id,
                    "target_dataset": self.target_reference.dataset_id,
                    "model_target_name": model_target,
                    "training_cutoff": cutoff,
                    "configuration": configuration,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionModelReference:
    """DataFrame-free reference to one immutable production model generation."""

    refit_key: ProductionRefitKey
    key: ProductionModelKey
    reference: ArtifactReference
    training_spec_fingerprint: str
    parameter_fingerprint: str
    feature_schema_fingerprint: str
    training_cutoff: pd.Timestamp | str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.refit_key, ProductionRefitKey):
            raise TypeError("refit_key must be ProductionRefitKey.")
        if not isinstance(self.key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        if (
            not isinstance(self.reference, ArtifactReference)
            or self.reference.stage is not ArtifactStage.MODELS
            or self.reference.name != f"production_model:{self.key.name}"
        ):
            raise ValueError("reference must identify the keyed production model.")
        spec = _sha256(
            self.training_spec_fingerprint,
            "training_spec_fingerprint",
        )
        parameters = _sha256(
            self.parameter_fingerprint,
            "parameter_fingerprint",
        )
        features = _sha256(
            self.feature_schema_fingerprint,
            "feature_schema_fingerprint",
        )
        cutoff = _normalized_date(self.training_cutoff, "training_cutoff")
        if cutoff > pd.Timestamp(self.refit_key.as_of_date):
            raise ValueError("training_cutoff cannot be after the refit as-of date.")
        object.__setattr__(self, "training_spec_fingerprint", spec)
        object.__setattr__(self, "parameter_fingerprint", parameters)
        object.__setattr__(self, "feature_schema_fingerprint", features)
        object.__setattr__(self, "training_cutoff", cutoff)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "refit": self.refit_key.data_fingerprint,
                    "key": self.key.data_fingerprint,
                    "artifact": self.reference.artifact_id,
                    "training_spec": spec,
                    "parameters": parameters,
                    "features": features,
                    "training_cutoff": cutoff,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionRefitPlan:
    """Coverage-complete deterministic collection of production training specs."""

    refit_key: ProductionRefitKey
    specifications: tuple[ProductionTrainingSpec, ...]
    required_keys: tuple[ProductionModelKey, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.refit_key, ProductionRefitKey):
            raise TypeError("refit_key must be ProductionRefitKey.")
        values = tuple(self.specifications)
        required = tuple(sorted(self.required_keys))
        if not values or any(
            not isinstance(value, ProductionTrainingSpec) for value in values
        ):
            raise ValueError(
                "specifications must contain ProductionTrainingSpec values."
            )
        values = tuple(sorted(values, key=lambda value: value.key))
        keys = tuple(value.key for value in values)
        if (
            not required
            or len(required) != len(set(required))
            or keys != required
            or any(value.refit_key != self.refit_key for value in values)
        ):
            raise ValueError(
                "Specifications must exactly cover the unique required keys and refit."
            )
        object.__setattr__(self, "specifications", values)
        object.__setattr__(self, "required_keys", required)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "refit": self.refit_key.data_fingerprint,
                    "specifications": tuple(value.data_fingerprint for value in values),
                    "required_keys": tuple(
                        value.data_fingerprint for value in required
                    ),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionRefitRun:
    """Lightweight complete result of fitting one production-model plan."""

    refit_key: ProductionRefitKey
    references: tuple[ProductionModelReference, ...]
    required_keys: tuple[ProductionModelKey, ...]
    plan_fingerprint: str
    configuration_fingerprint: str
    evaluation_reference: ArtifactReference
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.refit_key, ProductionRefitKey):
            raise TypeError("refit_key must be ProductionRefitKey.")
        references = tuple(sorted(self.references, key=lambda value: value.key))
        required = tuple(sorted(self.required_keys))
        keys = tuple(value.key for value in references)
        if (
            not references
            or any(
                not isinstance(value, ProductionModelReference)
                or value.refit_key != self.refit_key
                for value in references
            )
            or not required
            or len(required) != len(set(required))
            or keys != required
        ):
            raise ValueError(
                "Production references must exactly cover the required refit keys."
            )
        plan = _sha256(self.plan_fingerprint, "plan_fingerprint")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        if (
            not isinstance(self.evaluation_reference, ArtifactReference)
            or self.evaluation_reference.stage is not ArtifactStage.EVALUATION
        ):
            raise ValueError(
                "evaluation_reference must identify accepted evaluation evidence."
            )
        object.__setattr__(self, "references", references)
        object.__setattr__(self, "required_keys", required)
        object.__setattr__(self, "plan_fingerprint", plan)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "refit": self.refit_key.data_fingerprint,
                    "models": tuple(value.data_fingerprint for value in references),
                    "required_keys": tuple(
                        value.data_fingerprint for value in required
                    ),
                    "plan": plan,
                    "configuration": configuration,
                    "evaluation": self.evaluation_reference.artifact_id,
                }
            ),
        )


__all__ = [
    "FrozenFeatureSchema",
    "ParameterScalar",
    "ParameterValue",
    "ProductionModelKey",
    "ProductionModelReference",
    "ProductionRefitKey",
    "ProductionRefitPlan",
    "ProductionRefitRun",
    "ProductionTrainingSpec",
    "SelectedParameterSet",
]
