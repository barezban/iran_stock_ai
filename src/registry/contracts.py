"""Immutable contracts for production candidates and future registry events."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

import pandas as pd

from src.backtest import BacktestRunReference
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.targets import (
    LEGACY_TARGET_SCHEMA_VERSION,
    TARGET_SCHEMA_V2_VERSION,
    TARGET_SCHEMA_V3_VERSION,
    TargetDatasetReference,
)
from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)

from src.models.contracts import ModelFamily
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelKey,
    ProductionModelReference,
    ProductionRefitKey,
    SelectedParameterSet,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RETURN_CLASSIFIER = re.compile(r"^Target_ReturnAtLeast[0-9]+(?:p[0-9]+)?Pct$")
_LEGACY_DRAWDOWN_CLASSIFIER = re.compile(
    r"^Target_DrawdownAtMost[0-9]+(?:p[0-9]+)?Pct$"
)
_MAE_CLASSIFIER = re.compile(
    r"^Target_MaxAdverseExcursionAtMost[0-9]+(?:p[0-9]+)?Pct$"
)


def _coverage_schema_version(
    keys: tuple[ProductionModelKey, ...],
) -> str:
    """Validate one horizon's canonical targets and return its schema version."""
    quantiles = {
        value.target_name for value in keys if value.family is ModelFamily.QUANTILE
    }
    classifiers = {
        value.target_name
        for value in keys
        if value.family is ModelFamily.CLASSIFICATION
    }
    rankers = {
        value.target_name for value in keys if value.family is ModelFamily.RANKING
    }
    family_counts = Counter(value.family for value in keys)
    legacy_quantiles = {TARGET_MAX_RETURN, TARGET_TIME_TO_PEAK}
    return_targets = tuple(
        value for value in classifiers if _RETURN_CLASSIFIER.fullmatch(value)
    )
    legacy_safety = tuple(
        value
        for value in classifiers
        if _LEGACY_DRAWDOWN_CLASSIFIER.fullmatch(value)
    )
    mae_safety = tuple(
        value for value in classifiers if _MAE_CLASSIFIER.fullmatch(value)
    )
    if (
        quantiles == legacy_quantiles | {TARGET_MAX_DRAWDOWN}
        and len(return_targets) == 1
        and len(legacy_safety) == 1
        and len(classifiers) == 2
        and rankers == {TARGET_RELEVANCE}
        and family_counts
        == {
            ModelFamily.QUANTILE: 3,
            ModelFamily.CLASSIFICATION: 2,
            ModelFamily.RANKING: 1,
        }
    ):
        return LEGACY_TARGET_SCHEMA_VERSION
    if (
        quantiles
        == legacy_quantiles
        | {TARGET_PRE_PEAK_DRAWDOWN, TARGET_MAX_ADVERSE_EXCURSION}
        and len(return_targets) == 1
        and len(mae_safety) == 1
        and len(classifiers) == 2
        and rankers == {TARGET_RELEVANCE}
        and family_counts
        == {
            ModelFamily.QUANTILE: 4,
            ModelFamily.CLASSIFICATION: 2,
            ModelFamily.RANKING: 1,
        }
    ):
        return TARGET_SCHEMA_V2_VERSION
    if (
        quantiles == {TARGET_MAX_RETURN, TARGET_MAX_ADVERSE_EXCURSION}
        and len(return_targets) == 1
        and len(mae_safety) == 1
        and len(classifiers) == 2
        and rankers == {TARGET_RELEVANCE}
        and family_counts
        == {
            ModelFamily.QUANTILE: 2,
            ModelFamily.CLASSIFICATION: 2,
            ModelFamily.RANKING: 1,
        }
    ):
        return TARGET_SCHEMA_V3_VERSION
    raise ValueError(
        "Every bundle horizon must contain one complete canonical target-schema "
        "coverage set."
    )


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    return value.strip()


def _utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{name} must be a timezone-aware datetime.")
    return value.astimezone(UTC)


class RegistryDecisionStatus(StrEnum):
    """Outcome of production-candidate acceptance gates."""

    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True, order=True)
class ModelBundleKey:
    """Semantic identity and exact required coverage of one candidate bundle."""

    refit_key: ProductionRefitKey
    required_model_keys: tuple[ProductionModelKey, ...]
    data_fingerprint: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.refit_key, ProductionRefitKey):
            raise TypeError("refit_key must be ProductionRefitKey.")
        raw = tuple(self.required_model_keys)
        if (
            not raw
            or any(not isinstance(value, ProductionModelKey) for value in raw)
            or len(raw) != len(set(raw))
        ):
            raise ValueError("required_model_keys must contain unique model keys.")
        keys = tuple(sorted(raw))
        horizons = tuple(sorted({value.horizon for value in keys}))
        versions: set[str] = set()
        for horizon in horizons:
            horizon_keys = tuple(value for value in keys if value.horizon == horizon)
            versions.add(_coverage_schema_version(horizon_keys))
        if len(versions) != 1:
            raise ValueError("Bundle horizons cannot mix target-schema versions.")
        object.__setattr__(self, "required_model_keys", keys)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "refit": self.refit_key.data_fingerprint,
                    "required_models": tuple(
                        value.data_fingerprint for value in keys
                    ),
                }
            ),
        )

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted({value.horizon for value in self.required_model_keys}))

    @property
    def target_schema_version(self) -> str:
        """Return the canonical target schema implied by exact model coverage."""
        first_horizon = self.horizons[0]
        return _coverage_schema_version(
            tuple(
                value
                for value in self.required_model_keys
                if value.horizon == first_horizon
            )
        )

    @property
    def name(self) -> str:
        return f"candidate-{self.refit_key.name}-{self.data_fingerprint[:12]}"

    @property
    def artifact_name(self) -> str:
        return f"production_bundle:{self.name}"


@dataclass(frozen=True, slots=True)
class BundleCoverageReport:
    """Deterministic exact-coverage audit for a candidate's production models."""

    required_keys: tuple[ProductionModelKey, ...]
    observed_keys: tuple[ProductionModelKey, ...]
    missing_keys: tuple[ProductionModelKey, ...] = field(init=False)
    unexpected_keys: tuple[ProductionModelKey, ...] = field(init=False)
    duplicate_keys: tuple[ProductionModelKey, ...] = field(init=False)
    complete: bool = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        required = tuple(sorted(self.required_keys))
        observed = tuple(self.observed_keys)
        if (
            not required
            or any(not isinstance(value, ProductionModelKey) for value in required)
            or any(not isinstance(value, ProductionModelKey) for value in observed)
            or len(required) != len(set(required))
        ):
            raise ValueError("Coverage keys are invalid.")
        counts = Counter(observed)
        observed_unique = tuple(sorted(counts))
        required_set = set(required)
        observed_set = set(observed_unique)
        missing = tuple(sorted(required_set - observed_set))
        unexpected = tuple(sorted(observed_set - required_set))
        duplicates = tuple(sorted(key for key, count in counts.items() if count > 1))
        complete = not missing and not unexpected and not duplicates
        object.__setattr__(self, "required_keys", required)
        object.__setattr__(self, "observed_keys", tuple(sorted(observed)))
        object.__setattr__(self, "missing_keys", missing)
        object.__setattr__(self, "unexpected_keys", unexpected)
        object.__setattr__(self, "duplicate_keys", duplicates)
        object.__setattr__(self, "complete", complete)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "required": tuple(value.data_fingerprint for value in required),
                    "observed": tuple(
                        value.data_fingerprint for value in sorted(observed)
                    ),
                    "missing": tuple(value.data_fingerprint for value in missing),
                    "unexpected": tuple(
                        value.data_fingerprint for value in unexpected
                    ),
                    "duplicates": tuple(
                        value.data_fingerprint for value in duplicates
                    ),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionModelBundle:
    """A complete immutable production candidate with full training lineage."""

    key: ModelBundleKey
    model_references: tuple[ProductionModelReference, ...]
    parameter_sets: tuple[SelectedParameterSet, ...]
    feature_schemas: tuple[FrozenFeatureSchema, ...]
    feature_reference: ArtifactReference
    target_reference: TargetDatasetReference
    evaluation_reference: EvaluationRunReference
    backtest_references: tuple[BacktestRunReference, ...]
    code_version: str
    configuration_fingerprint: str
    coverage: BundleCoverageReport = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelBundleKey):
            raise TypeError("key must be ModelBundleKey.")
        models = tuple(self.model_references)
        parameters = tuple(self.parameter_sets)
        schemas = tuple(self.feature_schemas)
        coverage = BundleCoverageReport(
            self.key.required_model_keys,
            tuple(value.key for value in models),
        )
        if not coverage.complete:
            raise ArtifactContractError("Candidate model coverage is incomplete.")
        for name, values, expected_type in (
            ("model_references", models, ProductionModelReference),
            ("parameter_sets", parameters, SelectedParameterSet),
            ("feature_schemas", schemas, FrozenFeatureSchema),
        ):
            if any(not isinstance(value, expected_type) for value in values):
                raise TypeError(f"{name} contains an invalid value.")
        parameter_keys = tuple(sorted(value.key for value in parameters))
        schema_keys = tuple(sorted(value.key for value in schemas))
        if (
            len(parameters) != len(set(parameter_keys))
            or len(schemas) != len(set(schema_keys))
            or parameter_keys != self.key.required_model_keys
            or schema_keys != self.key.required_model_keys
        ):
            raise ArtifactContractError(
                "Frozen parameters and schemas must exactly cover the bundle."
            )
        parameter_by_key = {value.key: value for value in parameters}
        schema_by_key = {value.key: value for value in schemas}
        if any(
            value.refit_key != self.key.refit_key
            or value.parameter_fingerprint
            != parameter_by_key[value.key].data_fingerprint
            or value.feature_schema_fingerprint
            != schema_by_key[value.key].data_fingerprint
            for value in models
        ):
            raise ArtifactContractError(
                "Production model references differ from frozen bundle evidence."
            )
        feature = self.feature_reference
        target = self.target_reference
        if (
            not isinstance(feature, ArtifactReference)
            or feature.stage is not ArtifactStage.FEATURES
            or feature.name != CROSS_SECTIONAL_ARTIFACT_NAME
            or feature.artifact_id != self.key.refit_key.feature_artifact_id
        ):
            raise ArtifactContractError(
                "feature_reference differs from the bundle refit identity."
            )
        if (
            not isinstance(target, TargetDatasetReference)
            or target.dataset_id != self.key.refit_key.target_dataset_id
            or target.schema_version != self.key.target_schema_version
        ):
            raise ArtifactContractError(
                "target_reference differs from the bundle refit identity or "
                "target-schema coverage."
            )
        evaluation = self.evaluation_reference
        if (
            not isinstance(evaluation, EvaluationRunReference)
            or evaluation.acceptance_status is not AcceptanceStatus.PASS
        ):
            raise ArtifactContractError(
                "A candidate bundle requires an accepted evaluation reference."
            )
        backtests = tuple(self.backtest_references)
        if (
            not backtests
            or any(not isinstance(value, BacktestRunReference) for value in backtests)
            or len({value.reference.artifact_id for value in backtests})
            != len(backtests)
            or set(value.key.horizon for value in backtests) != set(self.key.horizons)
        ):
            raise ArtifactContractError(
                "Backtest references must be unique and cover every bundle horizon."
            )
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        if configuration != self.key.refit_key.configuration_fingerprint:
            raise ArtifactContractError(
                "Bundle configuration differs from its refit identity."
            )
        code_version = _text(self.code_version, "code_version")
        models = tuple(sorted(models, key=lambda value: value.key))
        parameters = tuple(sorted(parameters, key=lambda value: value.key))
        schemas = tuple(sorted(schemas, key=lambda value: value.key))
        backtests = tuple(
            sorted(backtests, key=lambda value: value.key.data_fingerprint)
        )
        object.__setattr__(self, "model_references", models)
        object.__setattr__(self, "parameter_sets", parameters)
        object.__setattr__(self, "feature_schemas", schemas)
        object.__setattr__(self, "backtest_references", backtests)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(self, "code_version", code_version)
        object.__setattr__(self, "coverage", coverage)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "models": tuple(value.data_fingerprint for value in models),
                    "parameters": tuple(
                        value.data_fingerprint for value in parameters
                    ),
                    "schemas": tuple(value.data_fingerprint for value in schemas),
                    "feature": feature.artifact_id,
                    "target": target.to_dict(),
                    "evaluation": evaluation.reference.artifact_id,
                    "evaluation_fingerprint": evaluation.evaluation_fingerprint,
                    "backtests": tuple(
                        value.reference.artifact_id for value in backtests
                    ),
                    "backtest_fingerprints": tuple(
                        value.backtest_fingerprint for value in backtests
                    ),
                    "mature_cutoffs": tuple(
                        (value.key.data_fingerprint, value.training_cutoff)
                        for value in models
                    ),
                    "code_version": code_version,
                    "configuration": configuration,
                }
            ),
        )

    @property
    def mature_cutoffs(self) -> tuple[tuple[ProductionModelKey, pd.Timestamp], ...]:
        return tuple(
            (value.key, pd.Timestamp(value.training_cutoff))
            for value in self.model_references
        )

    @property
    def source_artifacts(self) -> tuple[ArtifactReference, ...]:
        values = [
            *(value.reference for value in self.model_references),
            *(source for value in self.parameter_sets for source in value.source_model_references),
            *(source for value in self.feature_schemas for source in value.source_selection_references),
            self.feature_reference,
            self.evaluation_reference.reference,
            *(value.reference for value in self.backtest_references),
        ]
        unique: dict[str, ArtifactReference] = {}
        for value in values:
            existing = unique.setdefault(value.artifact_id, value)
            if existing != value:
                raise ArtifactContractError(
                    "Bundle lineage contains conflicting artifact references."
                )
        return tuple(sorted(unique.values(), key=lambda value: value.artifact_id))


@dataclass(frozen=True, slots=True)
class ProductionModelBundleReference:
    """Lightweight explicit pointer to one immutable candidate generation."""

    key: ModelBundleKey
    reference: ArtifactReference
    bundle_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelBundleKey):
            raise TypeError("key must be ModelBundleKey.")
        if (
            not isinstance(self.reference, ArtifactReference)
            or self.reference.stage is not ArtifactStage.MODELS
            or self.reference.name != self.key.artifact_name
        ):
            raise ArtifactContractError(
                "reference must identify the keyed production bundle."
            )
        bundle = _sha256(self.bundle_fingerprint, "bundle_fingerprint")
        object.__setattr__(self, "bundle_fingerprint", bundle)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "artifact": self.reference.artifact_id,
                    "bundle": bundle,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BundleValidationReport:
    """Persistable candidate integrity result used by later promotion gates."""

    bundle_reference: ProductionModelBundleReference
    coverage: BundleCoverageReport
    checksums_verified: bool
    lineage_verified: bool
    models_reloadable: bool
    feature_schemas_verified: bool
    evaluation_accepted: bool
    backtests_verified: bool
    failures: tuple[str, ...] = ()
    valid: bool = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.bundle_reference, ProductionModelBundleReference):
            raise TypeError("bundle_reference must be ProductionModelBundleReference.")
        if not isinstance(self.coverage, BundleCoverageReport):
            raise TypeError("coverage must be BundleCoverageReport.")
        flags = (
            self.checksums_verified,
            self.lineage_verified,
            self.models_reloadable,
            self.feature_schemas_verified,
            self.evaluation_accepted,
            self.backtests_verified,
        )
        if any(not isinstance(value, bool) for value in flags):
            raise TypeError("Bundle validation flags must be boolean.")
        failures = tuple(_text(value, "validation failure") for value in self.failures)
        valid = self.coverage.complete and all(flags) and not failures
        object.__setattr__(self, "failures", failures)
        object.__setattr__(self, "valid", valid)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "bundle": self.bundle_reference.data_fingerprint,
                    "coverage": self.coverage.data_fingerprint,
                    "flags": flags,
                    "failures": failures,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Explicit future control-plane decision for one validated candidate."""

    bundle_reference: ProductionModelBundleReference
    validation_fingerprint: str
    status: RegistryDecisionStatus
    gates: tuple[str, ...]
    failures: tuple[str, ...]
    decided_at_utc: datetime
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.bundle_reference, ProductionModelBundleReference):
            raise TypeError("bundle_reference must be ProductionModelBundleReference.")
        validation = _sha256(self.validation_fingerprint, "validation_fingerprint")
        try:
            status = RegistryDecisionStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("Promotion decision status is unsupported.") from error
        gates = tuple(_text(value, "promotion gate") for value in self.gates)
        failures = tuple(_text(value, "promotion failure") for value in self.failures)
        if not gates or (status is RegistryDecisionStatus.APPROVED) == bool(failures):
            raise ValueError("Promotion status and failures are inconsistent.")
        timestamp = _utc(self.decided_at_utc, "decided_at_utc")
        object.__setattr__(self, "validation_fingerprint", validation)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "gates", gates)
        object.__setattr__(self, "failures", failures)
        object.__setattr__(self, "decided_at_utc", timestamp)
        object.__setattr__(self, "data_fingerprint", fingerprint(self._identity()))

    def _identity(self) -> dict[str, object]:
        return {
            "bundle": self.bundle_reference.data_fingerprint,
            "validation": self.validation_fingerprint,
            "status": self.status.value,
            "gates": self.gates,
            "failures": self.failures,
            "decided_at": self.decided_at_utc,
        }


@dataclass(frozen=True, slots=True)
class ChampionReference:
    """Versioned pointer content for a promoted complete production bundle."""

    bundle_reference: ProductionModelBundleReference
    event_reference: ArtifactReference
    generation: int
    activated_at_utc: datetime
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.bundle_reference, ProductionModelBundleReference):
            raise TypeError("bundle_reference must be ProductionModelBundleReference.")
        if (
            not isinstance(self.event_reference, ArtifactReference)
            or self.event_reference.stage is not ArtifactStage.MODELS
            or not self.event_reference.name.startswith("registry_event:")
        ):
            raise ArtifactContractError("event_reference must identify a registry event.")
        if (
            not isinstance(self.generation, int)
            or isinstance(self.generation, bool)
            or self.generation <= 0
        ):
            raise ValueError("generation must be a positive integer.")
        timestamp = _utc(self.activated_at_utc, "activated_at_utc")
        object.__setattr__(self, "activated_at_utc", timestamp)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "bundle": self.bundle_reference.data_fingerprint,
                    "event": self.event_reference.artifact_id,
                    "generation": self.generation,
                    "activated_at": timestamp,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PromotionEvent:
    """Immutable audit record for a future champion promotion."""

    decision: PromotionDecision
    previous_champion: ChampionReference | None
    operator: str
    reason: str
    occurred_at_utc: datetime
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.decision, PromotionDecision):
            raise TypeError("decision must be PromotionDecision.")
        if self.decision.status is not RegistryDecisionStatus.APPROVED:
            raise ValueError("Only an approved decision may produce a promotion event.")
        if self.previous_champion is not None and not isinstance(
            self.previous_champion, ChampionReference
        ):
            raise TypeError("previous_champion must be ChampionReference or None.")
        operator = _text(self.operator, "operator")
        reason = _text(self.reason, "reason")
        timestamp = _utc(self.occurred_at_utc, "occurred_at_utc")
        if self.decision.decided_at_utc > timestamp or (
            self.previous_champion is not None
            and self.previous_champion.activated_at_utc > timestamp
        ):
            raise ValueError("Promotion event chronology is invalid.")
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "occurred_at_utc", timestamp)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "decision": self.decision.data_fingerprint,
                    "previous": (
                        self.previous_champion.data_fingerprint
                        if self.previous_champion is not None
                        else None
                    ),
                    "operator": operator,
                    "reason": reason,
                    "occurred_at": timestamp,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class RollbackEvent:
    """Immutable audit record for restoring an earlier promoted bundle."""

    current_champion: ChampionReference
    restored_bundle: ProductionModelBundleReference
    operator: str
    reason: str
    occurred_at_utc: datetime
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.current_champion, ChampionReference):
            raise TypeError("current_champion must be ChampionReference.")
        if not isinstance(self.restored_bundle, ProductionModelBundleReference):
            raise TypeError("restored_bundle must be ProductionModelBundleReference.")
        if self.restored_bundle == self.current_champion.bundle_reference:
            raise ValueError("Rollback destination cannot already be champion.")
        operator = _text(self.operator, "operator")
        reason = _text(self.reason, "reason")
        timestamp = _utc(self.occurred_at_utc, "occurred_at_utc")
        if self.current_champion.activated_at_utc > timestamp:
            raise ValueError("Rollback cannot occur before the current activation.")
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "occurred_at_utc", timestamp)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "current": self.current_champion.data_fingerprint,
                    "restored": self.restored_bundle.data_fingerprint,
                    "operator": operator,
                    "reason": reason,
                    "occurred_at": timestamp,
                }
            ),
        )


__all__ = [
    "BundleCoverageReport",
    "BundleValidationReport",
    "ChampionReference",
    "ModelBundleKey",
    "ProductionModelBundle",
    "ProductionModelBundleReference",
    "PromotionDecision",
    "PromotionEvent",
    "RegistryDecisionStatus",
    "RollbackEvent",
]
