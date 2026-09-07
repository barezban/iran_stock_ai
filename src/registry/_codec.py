"""Deterministic JSON codec for immutable production candidate bundles."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, TypeAlias, cast

import pandas as pd

from src.backtest import BacktestKey, BacktestRunReference
from src.core.artifacts import ArtifactReference
from src.core.exceptions import ArtifactContractError
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.targets import TargetDatasetReference

from src.models.contracts import ModelBackend, ModelFamily
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelKey,
    ProductionModelReference,
    ProductionRefitKey,
    SelectedParameterSet,
)
from .contracts import (
    ChampionReference,
    ModelBundleKey,
    ProductionModelBundle,
    ProductionModelBundleReference,
    PromotionDecision,
    PromotionEvent,
    RegistryDecisionStatus,
    RollbackEvent,
)


RegistryEvent: TypeAlias = PromotionEvent | RollbackEvent


def _json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(name): _json_value(item) for name, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ArtifactContractError(f"{name} must be a JSON object.")
    return cast(Mapping[str, object], value)


def _sequence(value: object, name: str) -> tuple[object, ...]:
    if not isinstance(value, list):
        raise ArtifactContractError(f"{name} must be a JSON array.")
    return tuple(value)


def _artifact(value: object) -> ArtifactReference:
    return ArtifactReference(**cast(dict[str, Any], dict(_mapping(value, "artifact"))))


def _key_to_dict(value: ProductionModelKey) -> dict[str, object]:
    return {
        "family": value.family.value,
        "target_name": value.target_name,
        "horizon": value.horizon,
        "backend": value.backend.value,
        "quantiles": list(value.quantiles),
        "data_fingerprint": value.data_fingerprint,
    }


def _key_from_dict(value: object) -> ProductionModelKey:
    raw = _mapping(value, "production model key")
    try:
        result = ProductionModelKey(
            family=ModelFamily(str(raw["family"])),
            target_name=str(raw["target_name"]),
            horizon=int(cast(int, raw["horizon"])),
            backend=ModelBackend(str(raw["backend"])),
            quantiles=tuple(
                float(cast(Any, item))
                for item in _sequence(raw["quantiles"], "model quantiles")
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Production model key is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Production model key fingerprint is inconsistent.")
    return result


def _refit_to_dict(value: ProductionRefitKey) -> dict[str, object]:
    return {
        "as_of_date": pd.Timestamp(value.as_of_date).isoformat(),
        "feature_artifact_id": value.feature_artifact_id,
        "target_dataset_id": value.target_dataset_id,
        "configuration_fingerprint": value.configuration_fingerprint,
        "data_fingerprint": value.data_fingerprint,
    }


def _refit_from_dict(value: object) -> ProductionRefitKey:
    raw = _mapping(value, "production refit key")
    try:
        result = ProductionRefitKey(
            as_of_date=str(raw["as_of_date"]),
            feature_artifact_id=str(raw["feature_artifact_id"]),
            target_dataset_id=str(raw["target_dataset_id"]),
            configuration_fingerprint=str(raw["configuration_fingerprint"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Production refit key is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Production refit fingerprint is inconsistent.")
    return result


def _parameter_to_dict(value: SelectedParameterSet) -> dict[str, object]:
    return {
        "key": _key_to_dict(value.key),
        "parameters": _json_value(value.parameters),
        "source_model_references": [
            item.to_dict() for item in value.source_model_references
        ],
        "source_fold_ids": list(value.source_fold_ids),
        "selection_metric": value.selection_metric,
        "configuration_fingerprint": value.configuration_fingerprint,
        "data_fingerprint": value.data_fingerprint,
    }


def _parameter_from_dict(value: object) -> SelectedParameterSet:
    raw = _mapping(value, "selected parameter set")
    try:
        parameters = _mapping(raw["parameters"], "selected parameters")
        result = SelectedParameterSet(
            key=_key_from_dict(raw["key"]),
            parameters=dict(parameters),
            source_model_references=tuple(
                _artifact(item)
                for item in _sequence(
                    raw["source_model_references"], "source model references"
                )
            ),
            source_fold_ids=tuple(
                int(cast(int, item))
                for item in _sequence(raw["source_fold_ids"], "source fold ids")
            ),
            selection_metric=str(raw["selection_metric"]),
            configuration_fingerprint=str(raw["configuration_fingerprint"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Selected parameter set is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Selected parameter fingerprint is inconsistent.")
    return result


def _schema_to_dict(value: FrozenFeatureSchema) -> dict[str, object]:
    return {
        "key": _key_to_dict(value.key),
        "feature_columns": list(value.feature_columns),
        "feature_dtypes": list(value.feature_dtypes),
        "source_selection_references": [
            item.to_dict() for item in value.source_selection_references
        ],
        "source_fold_ids": list(value.source_fold_ids),
        "configuration_fingerprint": value.configuration_fingerprint,
        "data_fingerprint": value.data_fingerprint,
    }


def _schema_from_dict(value: object) -> FrozenFeatureSchema:
    raw = _mapping(value, "frozen feature schema")
    try:
        result = FrozenFeatureSchema(
            key=_key_from_dict(raw["key"]),
            feature_columns=tuple(
                str(item)
                for item in _sequence(raw["feature_columns"], "feature columns")
            ),
            feature_dtypes=tuple(
                str(item) for item in _sequence(raw["feature_dtypes"], "feature dtypes")
            ),
            source_selection_references=tuple(
                _artifact(item)
                for item in _sequence(
                    raw["source_selection_references"],
                    "source selection references",
                )
            ),
            source_fold_ids=tuple(
                int(cast(int, item))
                for item in _sequence(raw["source_fold_ids"], "source fold ids")
            ),
            configuration_fingerprint=str(raw["configuration_fingerprint"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Frozen feature schema is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError(
            "Frozen feature-schema fingerprint is inconsistent."
        )
    return result


def _model_reference_to_dict(value: ProductionModelReference) -> dict[str, object]:
    return {
        "refit_key": _refit_to_dict(value.refit_key),
        "key": _key_to_dict(value.key),
        "reference": value.reference.to_dict(),
        "training_spec_fingerprint": value.training_spec_fingerprint,
        "parameter_fingerprint": value.parameter_fingerprint,
        "feature_schema_fingerprint": value.feature_schema_fingerprint,
        "training_cutoff": pd.Timestamp(value.training_cutoff).isoformat(),
        "data_fingerprint": value.data_fingerprint,
    }


def _model_reference_from_dict(value: object) -> ProductionModelReference:
    raw = _mapping(value, "production model reference")
    try:
        result = ProductionModelReference(
            refit_key=_refit_from_dict(raw["refit_key"]),
            key=_key_from_dict(raw["key"]),
            reference=_artifact(raw["reference"]),
            training_spec_fingerprint=str(raw["training_spec_fingerprint"]),
            parameter_fingerprint=str(raw["parameter_fingerprint"]),
            feature_schema_fingerprint=str(raw["feature_schema_fingerprint"]),
            training_cutoff=str(raw["training_cutoff"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Production model reference is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError(
            "Production model reference fingerprint is inconsistent."
        )
    return result


def encode_bundle(value: ProductionModelBundle) -> dict[str, object]:
    """Return a complete deterministic JSON-compatible candidate snapshot."""
    return {
        "format_version": "1",
        "key": {
            "refit_key": _refit_to_dict(value.key.refit_key),
            "required_model_keys": [
                _key_to_dict(item) for item in value.key.required_model_keys
            ],
            "data_fingerprint": value.key.data_fingerprint,
        },
        "model_references": [
            _model_reference_to_dict(item) for item in value.model_references
        ],
        "parameter_sets": [_parameter_to_dict(item) for item in value.parameter_sets],
        "feature_schemas": [_schema_to_dict(item) for item in value.feature_schemas],
        "feature_reference": value.feature_reference.to_dict(),
        "target_reference": value.target_reference.to_dict(),
        "evaluation_reference": {
            "reference": value.evaluation_reference.reference.to_dict(),
            "evaluation_fingerprint": value.evaluation_reference.evaluation_fingerprint,
            "acceptance_status": value.evaluation_reference.acceptance_status.value,
        },
        "backtest_references": [
            {
                "key": item.key.to_dict(),
                "reference": item.reference.to_dict(),
                "backtest_fingerprint": item.backtest_fingerprint,
            }
            for item in value.backtest_references
        ],
        "code_version": value.code_version,
        "configuration_fingerprint": value.configuration_fingerprint,
        "coverage_fingerprint": value.coverage.data_fingerprint,
        "data_fingerprint": value.data_fingerprint,
    }


def decode_bundle(value: object) -> ProductionModelBundle:
    """Reconstruct a candidate and reject any altered nested identity."""
    raw = _mapping(value, "production model bundle")
    try:
        if raw["format_version"] != "1":
            raise ValueError("unsupported format")
        raw_key = _mapping(raw["key"], "model bundle key")
        key = ModelBundleKey(
            refit_key=_refit_from_dict(raw_key["refit_key"]),
            required_model_keys=tuple(
                _key_from_dict(item)
                for item in _sequence(
                    raw_key["required_model_keys"], "required model keys"
                )
            ),
        )
        if raw_key.get("data_fingerprint") != key.data_fingerprint:
            raise ArtifactContractError("Model bundle key fingerprint is inconsistent.")
        evaluation = _mapping(raw["evaluation_reference"], "evaluation reference")
        backtests = tuple(
            _mapping(item, "backtest reference")
            for item in _sequence(raw["backtest_references"], "backtest references")
        )
        result = ProductionModelBundle(
            key=key,
            model_references=tuple(
                _model_reference_from_dict(item)
                for item in _sequence(raw["model_references"], "model references")
            ),
            parameter_sets=tuple(
                _parameter_from_dict(item)
                for item in _sequence(raw["parameter_sets"], "parameter sets")
            ),
            feature_schemas=tuple(
                _schema_from_dict(item)
                for item in _sequence(raw["feature_schemas"], "feature schemas")
            ),
            feature_reference=_artifact(raw["feature_reference"]),
            target_reference=TargetDatasetReference(
                **cast(
                    dict[str, Any],
                    dict(_mapping(raw["target_reference"], "target reference")),
                )
            ),
            evaluation_reference=EvaluationRunReference(
                reference=_artifact(evaluation["reference"]),
                evaluation_fingerprint=str(evaluation["evaluation_fingerprint"]),
                acceptance_status=AcceptanceStatus(
                    str(evaluation["acceptance_status"])
                ),
            ),
            backtest_references=tuple(
                BacktestRunReference(
                    key=BacktestKey.from_dict(_mapping(item["key"], "backtest key")),
                    reference=_artifact(item["reference"]),
                    backtest_fingerprint=str(item["backtest_fingerprint"]),
                )
                for item in backtests
            ),
            code_version=str(raw["code_version"]),
            configuration_fingerprint=str(raw["configuration_fingerprint"]),
        )
    except ArtifactContractError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Production model bundle is invalid.") from error
    if (
        raw.get("coverage_fingerprint") != result.coverage.data_fingerprint
        or raw.get("data_fingerprint") != result.data_fingerprint
    ):
        raise ArtifactContractError(
            "Production model bundle fingerprint is inconsistent."
        )
    return result


def _bundle_key_to_dict(value: ModelBundleKey) -> dict[str, object]:
    return {
        "refit_key": _refit_to_dict(value.refit_key),
        "required_model_keys": [
            _key_to_dict(item) for item in value.required_model_keys
        ],
        "data_fingerprint": value.data_fingerprint,
    }


def _bundle_key_from_dict(value: object) -> ModelBundleKey:
    raw = _mapping(value, "model bundle key")
    try:
        result = ModelBundleKey(
            refit_key=_refit_from_dict(raw["refit_key"]),
            required_model_keys=tuple(
                _key_from_dict(item)
                for item in _sequence(raw["required_model_keys"], "required model keys")
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Model bundle key is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Model bundle key fingerprint is inconsistent.")
    return result


def encode_bundle_reference(
    value: ProductionModelBundleReference,
) -> dict[str, object]:
    """Encode one explicit immutable bundle pointer."""
    return {
        "key": _bundle_key_to_dict(value.key),
        "reference": value.reference.to_dict(),
        "bundle_fingerprint": value.bundle_fingerprint,
        "data_fingerprint": value.data_fingerprint,
    }


def decode_bundle_reference(value: object) -> ProductionModelBundleReference:
    """Decode and revalidate one explicit immutable bundle pointer."""
    raw = _mapping(value, "production model bundle reference")
    try:
        result = ProductionModelBundleReference(
            key=_bundle_key_from_dict(raw["key"]),
            reference=_artifact(raw["reference"]),
            bundle_fingerprint=str(raw["bundle_fingerprint"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError(
            "Production bundle reference is invalid."
        ) from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Production bundle reference fingerprint differs.")
    return result


def encode_champion_reference(value: ChampionReference) -> dict[str, object]:
    """Encode a versioned champion pointer without resolving it implicitly."""
    return {
        "bundle_reference": encode_bundle_reference(value.bundle_reference),
        "event_reference": value.event_reference.to_dict(),
        "generation": value.generation,
        "activated_at_utc": value.activated_at_utc.isoformat(),
        "data_fingerprint": value.data_fingerprint,
    }


def decode_champion_reference(value: object) -> ChampionReference:
    """Decode and fingerprint-check champion pointer content."""
    raw = _mapping(value, "champion reference")
    try:
        result = ChampionReference(
            bundle_reference=decode_bundle_reference(raw["bundle_reference"]),
            event_reference=_artifact(raw["event_reference"]),
            generation=int(cast(int, raw["generation"])),
            activated_at_utc=datetime.fromisoformat(str(raw["activated_at_utc"])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Champion reference is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Champion reference fingerprint is inconsistent.")
    return result


def _decision_to_dict(value: PromotionDecision) -> dict[str, object]:
    return {
        "bundle_reference": encode_bundle_reference(value.bundle_reference),
        "validation_fingerprint": value.validation_fingerprint,
        "status": value.status.value,
        "gates": list(value.gates),
        "failures": list(value.failures),
        "decided_at_utc": value.decided_at_utc.isoformat(),
        "data_fingerprint": value.data_fingerprint,
    }


def _decision_from_dict(value: object) -> PromotionDecision:
    raw = _mapping(value, "promotion decision")
    try:
        result = PromotionDecision(
            bundle_reference=decode_bundle_reference(raw["bundle_reference"]),
            validation_fingerprint=str(raw["validation_fingerprint"]),
            status=RegistryDecisionStatus(str(raw["status"])),
            gates=tuple(
                str(item) for item in _sequence(raw["gates"], "promotion gates")
            ),
            failures=tuple(
                str(item) for item in _sequence(raw["failures"], "promotion failures")
            ),
            decided_at_utc=datetime.fromisoformat(str(raw["decided_at_utc"])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Promotion decision is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Promotion decision fingerprint is inconsistent.")
    return result


def encode_registry_event(value: RegistryEvent) -> dict[str, object]:
    """Encode a promotion or rollback audit event deterministically."""
    if isinstance(value, PromotionEvent):
        payload: dict[str, object] = {
            "event_type": "promotion",
            "decision": _decision_to_dict(value.decision),
            "previous_champion": (
                encode_champion_reference(value.previous_champion)
                if value.previous_champion is not None
                else None
            ),
            "operator": value.operator,
            "reason": value.reason,
            "occurred_at_utc": value.occurred_at_utc.isoformat(),
            "data_fingerprint": value.data_fingerprint,
        }
    elif isinstance(value, RollbackEvent):
        payload = {
            "event_type": "rollback",
            "current_champion": encode_champion_reference(value.current_champion),
            "restored_bundle": encode_bundle_reference(value.restored_bundle),
            "operator": value.operator,
            "reason": value.reason,
            "occurred_at_utc": value.occurred_at_utc.isoformat(),
            "data_fingerprint": value.data_fingerprint,
        }
    else:
        raise TypeError("value must be PromotionEvent or RollbackEvent.")
    return {"format_version": "1", **payload}


def decode_registry_event(value: object) -> RegistryEvent:
    """Decode and fingerprint-check one immutable registry event."""
    raw = _mapping(value, "registry event")
    try:
        if raw["format_version"] != "1":
            raise ValueError("unsupported format")
        event_type = str(raw["event_type"])
        if event_type == "promotion":
            previous = raw["previous_champion"]
            result: RegistryEvent = PromotionEvent(
                decision=_decision_from_dict(raw["decision"]),
                previous_champion=(
                    None if previous is None else decode_champion_reference(previous)
                ),
                operator=str(raw["operator"]),
                reason=str(raw["reason"]),
                occurred_at_utc=datetime.fromisoformat(str(raw["occurred_at_utc"])),
            )
        elif event_type == "rollback":
            result = RollbackEvent(
                current_champion=decode_champion_reference(raw["current_champion"]),
                restored_bundle=decode_bundle_reference(raw["restored_bundle"]),
                operator=str(raw["operator"]),
                reason=str(raw["reason"]),
                occurred_at_utc=datetime.fromisoformat(str(raw["occurred_at_utc"])),
            )
        else:
            raise ValueError("unsupported event type")
    except ArtifactContractError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Registry event is invalid.") from error
    if raw.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Registry event fingerprint is inconsistent.")
    return result


__all__ = [
    "RegistryEvent",
    "decode_bundle",
    "decode_bundle_reference",
    "decode_champion_reference",
    "decode_registry_event",
    "encode_bundle",
    "encode_bundle_reference",
    "encode_champion_reference",
    "encode_registry_event",
]
