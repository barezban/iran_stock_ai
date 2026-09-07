"""Freeze stable production feature schemas from completed fold selections."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.feature_selection import (
    SupervisedSelectionArtifactReader,
    SupervisedSelectionSchema,
)
from src.targets import TargetDatasetReference

from src.models.contracts import ModelFamily
from src.models.coordinator import TrainedModelReference
from src.models.predictions import PredictionPartition
from .configuration import ProductionRefitConfig
from .contracts import FrozenFeatureSchema, ProductionModelKey

if TYPE_CHECKING:
    from src.evaluation import EvaluationRun, EvaluationRunReference


class _EvaluationReader(Protocol):
    def read(self, reference: EvaluationRunReference) -> object: ...


class _FoldSelectionReader(Protocol):
    def read(
        self,
        reference: TrainedModelReference,
        target_reference: TargetDatasetReference,
    ) -> SupervisedSelectionSchema: ...


class PersistedFoldSelectionReader:
    """Resolve a fold selection through its checksum-verified model dataset."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.selection_reader = SupervisedSelectionArtifactReader(paths)

    def read(
        self,
        reference: TrainedModelReference,
        target_reference: TargetDatasetReference,
    ) -> SupervisedSelectionSchema:
        """Read and cross-check one fold's exact supervised feature schema."""
        if not isinstance(reference, TrainedModelReference):
            raise TypeError("reference must be TrainedModelReference.")
        if not isinstance(target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        manifest = reference.dataset_reference.load(
            self.paths.data_dir,
            verify_partitions=True,
        )
        attributes = manifest.attributes
        try:
            raw_feature_columns = json.loads(str(attributes["feature_columns_json"]))
            if not isinstance(raw_feature_columns, list):
                raise TypeError("feature_columns_json must encode a list.")
            feature_columns = tuple(str(value) for value in raw_feature_columns)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Fold dataset contains no valid feature-column lineage."
            ) from error
        if (
            manifest.stage is not ArtifactStage.DATASETS
            or manifest.name != reference.dataset_reference.name
            or manifest.attributes.get("artifact_kind") != "target_fold_model_dataset"
            or len(manifest.source_artifacts) != 1
            or attributes.get("target_name") != reference.key.target_name
            or attributes.get("horizon") != reference.key.horizon
            or attributes.get("fold_id") != reference.key.fold_id
            or attributes.get("selection_artifact_id")
            != manifest.source_artifacts[0].artifact_id
        ):
            raise ArtifactContractError(
                f"Fold dataset lineage is invalid for {reference.key.name}."
            )
        schema = self.selection_reader.read(manifest.source_artifacts[0])
        expected_task = _prediction_task(reference.key.family)
        if (
            schema.reference != manifest.source_artifacts[0]
            or schema.reference.stage is not ArtifactStage.FEATURES
            or schema.target_name != reference.key.target_name
            or schema.horizon != reference.key.horizon
            or schema.fold_id != reference.key.fold_id
            or schema.prediction_task != expected_task
            or schema.target_reference != target_reference
            or schema.selected_features != feature_columns
        ):
            raise ArtifactContractError(
                f"Persisted supervised schema differs from {reference.key.name}."
            )
        return schema


@dataclass(frozen=True, slots=True)
class _FoldSchema:
    fold_id: int
    schema: SupervisedSelectionSchema


@dataclass(slots=True)
class _FeatureStability:
    selected_folds: set[int]
    ranks: list[tuple[float, float]]


class ProductionFeatureSchemaSelector:
    """Freeze one stable ordered feature schema per production model key.

    Selection frequency is the primary stability signal.  Mean or
    recency-weighted normalized fold rank orders equally stable features, and
    the feature name is the final deterministic tie-breaker.  No prediction or
    locked-test metric is used.
    """

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        evaluation_reader: _EvaluationReader | None = None,
        selection_reader: _FoldSelectionReader | None = None,
    ) -> None:
        self.config = config or ProductionRefitConfig()
        if not isinstance(self.config, ProductionRefitConfig):
            raise TypeError("config must be ProductionRefitConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        if evaluation_reader is None:
            # Local import prevents src.evaluation -> src.models -> refit cycles.
            from src.evaluation import EvaluationArtifactReader

            evaluation_reader = EvaluationArtifactReader(paths)
        self.evaluation_reader = evaluation_reader
        self.selection_reader = selection_reader or PersistedFoldSelectionReader(paths)

    def select_all(
        self,
        evaluation_reference: EvaluationRunReference,
    ) -> tuple[FrozenFeatureSchema, ...]:
        """Freeze complete production schema coverage from an accepted run."""
        run = self._accepted_run(evaluation_reference)
        groups = self._completed_groups(run)
        self._validate_complete_coverage(groups)
        return tuple(
            self._freeze_group(key, groups[key])
            for key in self.config.expected_model_keys()
        )

    def select(
        self,
        evaluation_reference: EvaluationRunReference,
        key: ProductionModelKey,
    ) -> FrozenFeatureSchema:
        """Return one schema from a coverage-complete accepted selection run."""
        if not isinstance(key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        results = self.select_all(evaluation_reference)
        try:
            return next(value for value in results if value.key == key)
        except StopIteration as error:  # pragma: no cover - coverage checked above
            raise ArtifactContractError(
                f"Accepted evaluation contains no schema for {key.name}."
            ) from error

    def freeze(
        self,
        key: ProductionModelKey,
        schemas: Sequence[SupervisedSelectionSchema],
    ) -> FrozenFeatureSchema:
        """Apply the deterministic stability policy to explicit fold schemas.

        This pure aggregation entry point is useful for auditing the policy.  A
        production workflow should use :meth:`select_all`, which additionally
        establishes accepted-evaluation and model-dataset lineage.
        """
        if not isinstance(key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        values = tuple(schemas)
        if not values or any(
            not isinstance(value, SupervisedSelectionSchema) for value in values
        ):
            raise ValueError("schemas must contain SupervisedSelectionSchema values.")
        folds = tuple(
            _FoldSchema(
                fold_id=schema.fold_id,
                schema=schema,
            )
            for schema in values
        )
        return self._freeze_group(key, folds)

    def _accepted_run(
        self,
        evaluation_reference: EvaluationRunReference,
    ) -> EvaluationRun:
        from src.evaluation import (
            AcceptancePhase,
            AcceptanceStatus,
            EvaluationRun,
            EvaluationRunReference,
        )

        if not isinstance(evaluation_reference, EvaluationRunReference):
            raise TypeError("evaluation_reference must be EvaluationRunReference.")
        bundle = self.evaluation_reader.read(evaluation_reference)
        run = getattr(bundle, "run", None)
        candidate = getattr(run, "candidate_acceptance", None)
        if not isinstance(run, EvaluationRun):
            raise ArtifactContractError(
                "Evaluation reader returned no validated EvaluationRun."
            )
        if (
            evaluation_reference.acceptance_status is not AcceptanceStatus.PASS
            or run.acceptance.phase is not AcceptancePhase.FINAL
            or run.acceptance.status is not AcceptanceStatus.PASS
            or candidate is None
            or candidate.status is not AcceptanceStatus.PASS
            or run.failures
            or PredictionPartition.VALIDATION not in run.inputs.partitions
            or PredictionPartition.TEST not in run.inputs.partitions
        ):
            raise ArtifactContractError(
                "Production schema freezing requires a failure-free final accepted "
                "validation/test evaluation."
            )
        training = run.inputs.training_run
        if training.model_configuration_fingerprint != configuration_fingerprint(
            self.config.model
        ) or training.target_configuration_fingerprint != configuration_fingerprint(
            self.config.target
        ):
            raise ArtifactContractError(
                "Accepted evaluation was produced by a different model or target "
                "configuration."
            )
        return run

    def _completed_groups(
        self,
        run: EvaluationRun,
    ) -> dict[ProductionModelKey, tuple[_FoldSchema, ...]]:
        groups: dict[ProductionModelKey, list[_FoldSchema]] = defaultdict(list)
        target_reference = run.inputs.target_reference
        for reference in run.inputs.trained_references:
            key = _production_key(reference)
            schema = self.selection_reader.read(reference, target_reference)
            groups[key].append(_FoldSchema(reference.key.fold_id, schema))
        return {
            key: tuple(sorted(values, key=lambda value: value.fold_id))
            for key, values in groups.items()
        }

    def _validate_complete_coverage(
        self,
        groups: Mapping[ProductionModelKey, Sequence[_FoldSchema]],
    ) -> None:
        expected_keys = set(self.config.expected_model_keys())
        observed_keys = set(groups)
        if observed_keys != expected_keys:
            missing = sorted(value.name for value in expected_keys - observed_keys)
            extra = sorted(value.name for value in observed_keys - expected_keys)
            raise ArtifactContractError(
                "Accepted evaluation has incomplete feature-schema coverage; "
                f"missing={missing}, extra={extra}."
            )
        minimum = self.config.parameter_selection.minimum_completed_folds
        for horizon in self.config.horizons:
            horizon_keys = tuple(
                key
                for key in self.config.expected_model_keys()
                if key.horizon == horizon
            )
            expected_folds: tuple[int, ...] | None = None
            for key in horizon_keys:
                folds = tuple(value.fold_id for value in groups[key])
                if (
                    len(folds) < minimum
                    or len(folds) != len(set(folds))
                    or folds != tuple(range(len(folds)))
                ):
                    raise ArtifactContractError(
                        f"{key.name} must contain at least {minimum} unique, "
                        "contiguous completed fold schemas starting at zero."
                    )
                if expected_folds is None:
                    expected_folds = folds
                elif folds != expected_folds:
                    raise ArtifactContractError(
                        f"Horizon {horizon} does not have identical completed fold "
                        "schemas for every family and target."
                    )

    def _freeze_group(
        self,
        key: ProductionModelKey,
        folds: Sequence[_FoldSchema],
    ) -> FrozenFeatureSchema:
        values = tuple(sorted(folds, key=lambda value: value.fold_id))
        minimum_folds = self.config.parameter_selection.minimum_completed_folds
        fold_ids = tuple(value.fold_id for value in values)
        if (
            len(values) < minimum_folds
            or len(fold_ids) != len(set(fold_ids))
            or fold_ids != tuple(range(len(values)))
        ):
            raise ArtifactContractError(
                f"{key.name} has incomplete or duplicate fold schemas."
            )
        task = _prediction_task(key.family)
        if any(
            value.schema.target_name != key.target_name
            or value.schema.horizon != key.horizon
            or value.schema.fold_id != value.fold_id
            or value.schema.prediction_task != task
            or not value.schema.selected_features
            or len(value.schema.selected_features)
            != len(set(value.schema.selected_features))
            or any(
                not isinstance(name, str) or not name.strip()
                for name in value.schema.selected_features
            )
            for value in values
        ):
            raise ArtifactContractError(
                f"Fold schemas do not match production identity {key.name}."
            )
        ordered = self._ordered_features(values)
        policy = self.config.feature_schema
        eligible = [
            name
            for name, frequency, _ in ordered
            if frequency + 1e-12 >= policy.minimum_fold_frequency
        ]
        if len(ordered) < policy.minimum_features:
            raise ArtifactContractError(
                f"{key.name} exposes only {len(ordered)} distinct selected features; "
                f"at least {policy.minimum_features} are required."
            )
        if len(eligible) < policy.minimum_features:
            selected = [name for name, _, _ in ordered[: policy.minimum_features]]
        else:
            selected = eligible
        selected = selected[: policy.maximum_features]
        if len(selected) < policy.minimum_features:  # pragma: no cover - config guards
            raise ArtifactContractError("Frozen feature schema is below its minimum.")
        dtypes = tuple(self._stable_dtype(name, values) for name in selected)
        return FrozenFeatureSchema(
            key=key,
            feature_columns=tuple(selected),
            feature_dtypes=dtypes,
            source_selection_references=tuple(
                value.schema.reference for value in values
            ),
            source_fold_ids=fold_ids,
            configuration_fingerprint=configuration_fingerprint(policy),
        )

    @staticmethod
    def _stable_dtype(name: str, folds: Sequence[_FoldSchema]) -> str:
        """Return one canonical dtype, rejecting drift across selected folds."""
        observed: set[str] = set()
        for fold in folds:
            if name not in fold.schema.selected_features:
                continue
            raw = fold.schema.training_provenance.metadata.get("feature_dtypes")
            if not isinstance(raw, Mapping) or name not in raw:
                raise ArtifactContractError(
                    f"Fold {fold.fold_id} has no dtype lineage for feature {name!r}."
                )
            try:
                dtype = pd.api.types.pandas_dtype(raw[name])
            except (TypeError, ValueError) as error:
                raise ArtifactContractError(
                    f"Fold {fold.fold_id} has invalid dtype lineage for feature {name!r}."
                ) from error
            if not pd.api.types.is_numeric_dtype(
                dtype
            ) and not pd.api.types.is_bool_dtype(dtype):
                raise ArtifactContractError(
                    f"Production feature {name!r} must be numeric or boolean."
                )
            observed.add(str(dtype))
        if len(observed) != 1:
            raise ArtifactContractError(
                f"Feature {name!r} has inconsistent fold dtypes: {sorted(observed)}."
            )
        return observed.pop()

    def _ordered_features(
        self,
        folds: Sequence[_FoldSchema],
    ) -> list[tuple[str, float, float]]:
        policy = self.config.feature_schema
        latest = max(value.fold_id for value in folds)
        statistics_by_feature: dict[str, _FeatureStability] = {}
        for fold in folds:
            columns = fold.schema.selected_features
            weight = (
                1.0
                if policy.rank_aggregation == "mean"
                else math.exp(-policy.fold_recency_decay * (latest - fold.fold_id))
            )
            for position, name in enumerate(columns):
                rank = (position + 1) / len(columns)
                value = statistics_by_feature.setdefault(
                    name,
                    _FeatureStability(set(), []),
                )
                value.selected_folds.add(fold.fold_id)
                value.ranks.append((rank, weight))
        rows: list[tuple[str, float, float]] = []
        total_folds = len(folds)
        for name, value in statistics_by_feature.items():
            frequency = len(value.selected_folds) / total_folds
            if policy.rank_aggregation == "mean":
                rank = statistics.fmean(item for item, _ in value.ranks)
            else:
                denominator = math.fsum(weight for _, weight in value.ranks)
                rank = (
                    math.fsum(item * weight for item, weight in value.ranks)
                    / denominator
                )
            rows.append((name, frequency, rank))
        return sorted(rows, key=lambda value: (-value[1], value[2], value[0]))


def _prediction_task(family: ModelFamily) -> str:
    if family is ModelFamily.QUANTILE:
        return "regression"
    if family is ModelFamily.CLASSIFICATION:
        return "classification"
    return "ranking"


def _production_key(reference: TrainedModelReference) -> ProductionModelKey:
    key = reference.key
    return ProductionModelKey(
        family=key.family,
        target_name=key.target_name,
        horizon=key.horizon,
        backend=key.backend,
        quantiles=key.quantiles,
    )


__all__ = [
    "PersistedFoldSelectionReader",
    "ProductionFeatureSchemaSelector",
]
