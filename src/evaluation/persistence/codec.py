"""Deterministic JSON codec for immutable evaluation-run contracts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from src.core.artifacts import ArtifactReference
from src.core.exceptions import ArtifactContractError
from src.models import (
    ModelKey,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.targets import TargetDatasetReference

from ..contracts import (
    AcceptanceDecision,
    AcceptanceRuleResult,
    EvaluationFailure,
    EvaluationInputBundle,
    EvaluationKey,
    EvaluationMetricKey,
    EvaluationMetricSet,
    EvaluationRun,
    MetricValue,
    ModelEvaluationResult,
    PooledEvaluationKey,
    PooledEvaluationResult,
)


JsonObject = dict[str, Any]


def encode_input_bundle(value: EvaluationInputBundle) -> JsonObject:
    """Encode one validated evaluation input bundle as deterministic JSON data."""
    if not isinstance(value, EvaluationInputBundle):
        raise TypeError("value must be EvaluationInputBundle.")
    return _inputs_to_dict(value)


def decode_input_bundle(value: object) -> EvaluationInputBundle:
    """Decode and revalidate one evaluation input bundle."""
    try:
        return _inputs_from_dict(_mapping(value, "evaluation inputs"))
    except ArtifactContractError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Evaluation-input JSON is invalid.") from error


def encode_run_parts(run: EvaluationRun) -> dict[str, object]:
    """Split one run into deterministic, independently checksummed payloads."""
    if not isinstance(run, EvaluationRun):
        raise TypeError("run must be EvaluationRun.")
    metadata = {
        "inputs": encode_input_bundle(run.inputs),
        "failures": [_failure_to_dict(value) for value in run.failures],
        "context_reference": (
            run.context_reference.to_dict()
            if run.context_reference is not None
            else None
        ),
        "baseline_fingerprints": list(run.baseline_fingerprints),
        "diagnostic_fingerprints": list(run.diagnostic_fingerprints),
        "top_k_fingerprints": list(run.top_k_fingerprints),
        "acceptance_evidence_fingerprint": run.acceptance_evidence_fingerprint,
        "data_fingerprint": run.data_fingerprint,
    }
    fold_metrics = [
        {
            "metrics": _metric_set_to_dict(value.metrics),
            "model_reference": value.model_reference.to_dict(),
            "prediction_reference": value.prediction_reference.to_dict(),
            "dataset_reference": value.dataset_reference.to_dict(),
            "target_reference": value.target_reference.to_dict(),
            "data_fingerprint": value.data_fingerprint,
        }
        for value in run.model_results
    ]
    pooled_metrics = [
        {
            "metrics": _metric_set_to_dict(value.metrics),
            "source_keys": [
                _key_to_dict(source.key) for source in value.source_results
            ],
            "data_fingerprint": value.data_fingerprint,
        }
        for value in run.pooled_results
    ]
    return {
        "metadata": metadata,
        "fold_metrics": fold_metrics,
        "pooled_metrics": pooled_metrics,
        "acceptance": {
            "candidate": (
                _acceptance_to_dict(run.candidate_acceptance)
                if run.candidate_acceptance is not None
                else None
            ),
            "effective": _acceptance_to_dict(run.acceptance),
        },
    }


def decode_run_parts(
    metadata: object,
    fold_metrics: object,
    pooled_metrics: object,
    acceptance: object,
) -> EvaluationRun:
    """Reconstruct and revalidate an evaluation run from persisted payloads."""
    try:
        metadata_map = _mapping(metadata, "run metadata")
        fold_values = _sequence(fold_metrics, "fold metrics")
        pooled_values = _sequence(pooled_metrics, "pooled metrics")
        inputs = decode_input_bundle(metadata_map["inputs"])
        failures = tuple(
            _failure_from_dict(_mapping(value, "failure"))
            for value in _sequence(metadata_map.get("failures", []), "failures")
        )
        model_results = tuple(
            _model_result_from_dict(_mapping(value, "model result"))
            for value in fold_values
        )
        by_key = {value.key: value for value in model_results}
        pooled_results = tuple(
            _pooled_result_from_dict(_mapping(value, "pooled result"), by_key)
            for value in pooled_values
        )
        acceptance_map = _mapping(acceptance, "acceptance decisions")
        effective_acceptance = _acceptance_from_dict(
            _mapping(acceptance_map["effective"], "effective acceptance")
        )
        candidate_acceptance = (
            None
            if acceptance_map.get("candidate") is None
            else _acceptance_from_dict(
                _mapping(acceptance_map["candidate"], "candidate acceptance")
            )
        )
        run = EvaluationRun(
            inputs=inputs,
            model_results=model_results,
            pooled_results=pooled_results,
            acceptance=effective_acceptance,
            failures=failures,
            candidate_acceptance=candidate_acceptance,
            context_reference=(
                None
                if metadata_map.get("context_reference") is None
                else _artifact_reference(metadata_map["context_reference"])
            ),
            baseline_fingerprints=tuple(
                str(value)
                for value in _sequence(
                    metadata_map.get("baseline_fingerprints", []),
                    "baseline fingerprints",
                )
            ),
            diagnostic_fingerprints=tuple(
                str(value)
                for value in _sequence(
                    metadata_map.get("diagnostic_fingerprints", []),
                    "diagnostic fingerprints",
                )
            ),
            top_k_fingerprints=tuple(
                str(value)
                for value in _sequence(
                    metadata_map.get("top_k_fingerprints", []),
                    "Top-K fingerprints",
                )
            ),
            acceptance_evidence_fingerprint=(
                None
                if metadata_map.get("acceptance_evidence_fingerprint") is None
                else str(metadata_map["acceptance_evidence_fingerprint"])
            ),
        )
        if metadata_map.get("data_fingerprint") != run.data_fingerprint:
            raise ArtifactContractError(
                "Persisted evaluation fingerprint does not match its payloads."
            )
        return run
    except ArtifactContractError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Evaluation payload JSON is invalid.") from error


def _inputs_to_dict(value: EvaluationInputBundle) -> JsonObject:
    training = value.training_run
    return {
        "training_run": {
            "references": [_trained_to_dict(item) for item in training.references],
            "plan_fingerprint": training.plan_fingerprint,
            "model_configuration_fingerprint": (
                training.model_configuration_fingerprint
            ),
            "target_configuration_fingerprint": (
                training.target_configuration_fingerprint
            ),
            "data_fingerprint": training.data_fingerprint,
        },
        "target_reference": value.target_reference.to_dict(),
        "configuration_fingerprint": value.configuration_fingerprint,
        "partitions": [item.value for item in value.partitions],
        "data_fingerprint": value.data_fingerprint,
    }


def _inputs_from_dict(value: Mapping[str, object]) -> EvaluationInputBundle:
    raw_training = _mapping(value["training_run"], "training run")
    training = UnifiedModelTrainingRun(
        references=tuple(
            _trained_from_dict(_mapping(item, "trained model reference"))
            for item in _sequence(raw_training["references"], "training references")
        ),
        plan_fingerprint=str(raw_training["plan_fingerprint"]),
        model_configuration_fingerprint=str(
            raw_training["model_configuration_fingerprint"]
        ),
        target_configuration_fingerprint=str(
            raw_training["target_configuration_fingerprint"]
        ),
    )
    if raw_training.get("data_fingerprint") != training.data_fingerprint:
        raise ArtifactContractError("Training-run fingerprint is inconsistent.")
    result = EvaluationInputBundle(
        training_run=training,
        target_reference=TargetDatasetReference(
            **cast(dict[str, str], dict(_mapping(value["target_reference"], "target")))
        ),
        configuration_fingerprint=str(value["configuration_fingerprint"]),
        partitions=tuple(_sequence(value["partitions"], "partitions")),
    )
    if value.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Evaluation-input fingerprint is inconsistent.")
    return result


def _trained_to_dict(value: TrainedModelReference) -> JsonObject:
    return {
        "key": _model_key_to_dict(value.key),
        "model_reference": value.model_reference.to_dict(),
        "prediction_reference": value.prediction_reference.to_dict(),
        "dataset_reference": value.dataset_reference.to_dict(),
        "report_fingerprint": value.report_fingerprint,
        "estimator_parameters_fingerprint": value.estimator_parameters_fingerprint,
        "search_result_fingerprint": value.search_result_fingerprint,
        "training_evidence_fingerprint": value.training_evidence_fingerprint,
        "data_fingerprint": value.data_fingerprint,
    }


def _trained_from_dict(value: Mapping[str, object]) -> TrainedModelReference:
    result = TrainedModelReference(
        key=_model_key_from_dict(_mapping(value["key"], "model key")),
        model_reference=_artifact_reference(value["model_reference"]),
        prediction_reference=_artifact_reference(value["prediction_reference"]),
        dataset_reference=_artifact_reference(value["dataset_reference"]),
        report_fingerprint=str(value["report_fingerprint"]),
        estimator_parameters_fingerprint=str(value["estimator_parameters_fingerprint"]),
        search_result_fingerprint=(
            None
            if value.get("search_result_fingerprint") is None
            else str(value["search_result_fingerprint"])
        ),
        training_evidence_fingerprint=(
            None
            if value.get("training_evidence_fingerprint") is None
            else str(value["training_evidence_fingerprint"])
        ),
    )
    if value.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError(
            "Trained-model reference fingerprint is inconsistent."
        )
    return result


def _model_key_to_dict(value: ModelKey) -> JsonObject:
    return {
        "stage": value.stage.value,
        "family": value.family.value,
        "target_name": value.target_name,
        "horizon": value.horizon,
        "fold_id": value.fold_id,
        "backend": value.backend.value,
        "quantiles": list(value.quantiles),
    }


def _model_key_from_dict(value: Mapping[str, object]) -> ModelKey:
    return ModelKey(
        stage=str(value["stage"]),
        family=str(value["family"]),
        target_name=str(value["target_name"]),
        horizon=int(cast(int, value["horizon"])),
        fold_id=int(cast(int, value["fold_id"])),
        backend=str(value["backend"]),
        quantiles=tuple(
            float(item) for item in _sequence(value["quantiles"], "quantiles")
        ),
    )


def _key_to_dict(value: EvaluationMetricKey) -> JsonObject:
    if isinstance(value, EvaluationKey):
        return {
            "scope": "fold",
            "model_key": _model_key_to_dict(value.model_key),
            "partition": value.partition.value,
        }
    return {
        "scope": "pooled",
        "family": value.family.value,
        "target_name": value.target_name,
        "horizon": value.horizon,
        "partition": value.partition.value,
        "fold_ids": list(value.fold_ids),
        "quantiles": list(value.quantiles),
    }


def _key_from_dict(value: Mapping[str, object]) -> EvaluationMetricKey:
    scope = value.get("scope")
    if scope == "fold":
        return EvaluationKey(
            _model_key_from_dict(_mapping(value["model_key"], "model key")),
            str(value["partition"]),
        )
    if scope == "pooled":
        return PooledEvaluationKey(
            family=str(value["family"]),
            target_name=str(value["target_name"]),
            horizon=int(cast(int, value["horizon"])),
            partition=str(value["partition"]),
            fold_ids=tuple(
                int(cast(int, item))
                for item in _sequence(value["fold_ids"], "fold IDs")
            ),
            quantiles=tuple(
                float(item) for item in _sequence(value["quantiles"], "quantiles")
            ),
        )
    raise ArtifactContractError("Evaluation key has an unsupported scope.")


def _metric_set_to_dict(value: EvaluationMetricSet) -> JsonObject:
    return {
        "key": _key_to_dict(value.key),
        "metrics": {
            name: {
                "name": metric.name,
                "value": metric.value,
                "direction": metric.direction.value,
                "observations": metric.observations,
                "groups": metric.groups,
                "undefined_reason": metric.undefined_reason,
            }
            for name, metric in value.metrics.items()
        },
        "rows": value.rows,
        "dates": value.dates,
        "start_date": value.start_date.date().isoformat(),
        "end_date": value.end_date.date().isoformat(),
        "observation_fingerprint": value.observation_fingerprint,
        "data_fingerprint": value.data_fingerprint,
    }


def _metric_set_from_dict(value: Mapping[str, object]) -> EvaluationMetricSet:
    raw_metrics = _mapping(value["metrics"], "metrics")
    metrics = {
        str(name): MetricValue(**cast(dict[str, Any], dict(_mapping(item, "metric"))))
        for name, item in raw_metrics.items()
    }
    result = EvaluationMetricSet(
        key=_key_from_dict(_mapping(value["key"], "evaluation key")),
        metrics=metrics,
        rows=int(cast(int, value["rows"])),
        dates=int(cast(int, value["dates"])),
        start_date=str(value["start_date"]),
        end_date=str(value["end_date"]),
        observation_fingerprint=str(value["observation_fingerprint"]),
    )
    if value.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Metric-set fingerprint is inconsistent.")
    return result


def _model_result_from_dict(value: Mapping[str, object]) -> ModelEvaluationResult:
    metrics = _metric_set_from_dict(_mapping(value["metrics"], "metrics"))
    if not isinstance(metrics.key, EvaluationKey):
        raise ArtifactContractError("A model result must contain fold-scoped metrics.")
    result = ModelEvaluationResult(
        key=metrics.key,
        metrics=metrics,
        model_reference=_artifact_reference(value["model_reference"]),
        prediction_reference=_artifact_reference(value["prediction_reference"]),
        dataset_reference=_artifact_reference(value["dataset_reference"]),
        target_reference=TargetDatasetReference(
            **cast(
                dict[str, str],
                dict(_mapping(value["target_reference"], "target reference")),
            )
        ),
    )
    if value.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Model-evaluation fingerprint is inconsistent.")
    return result


def _pooled_result_from_dict(
    value: Mapping[str, object],
    model_results: Mapping[EvaluationKey, ModelEvaluationResult],
) -> PooledEvaluationResult:
    metrics = _metric_set_from_dict(_mapping(value["metrics"], "metrics"))
    if not isinstance(metrics.key, PooledEvaluationKey):
        raise ArtifactContractError("Pooled metrics contain a fold key.")
    source_keys = tuple(
        _key_from_dict(_mapping(item, "source key"))
        for item in _sequence(value["source_keys"], "source keys")
    )
    if any(not isinstance(item, EvaluationKey) for item in source_keys):
        raise ArtifactContractError("Pooled source keys must be fold identities.")
    try:
        sources = tuple(
            model_results[cast(EvaluationKey, item)] for item in source_keys
        )
    except KeyError as error:
        raise ArtifactContractError("A pooled source metric is unavailable.") from error
    result = PooledEvaluationResult(metrics.key, metrics, sources)
    if value.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Pooled-evaluation fingerprint is inconsistent.")
    return result


def _failure_to_dict(value: EvaluationFailure) -> JsonObject:
    return {
        "key": _key_to_dict(value.key),
        "error_type": value.error_type,
        "message": value.message,
    }


def _failure_from_dict(value: Mapping[str, object]) -> EvaluationFailure:
    key = _key_from_dict(_mapping(value["key"], "failure key"))
    if not isinstance(key, EvaluationKey):
        raise ArtifactContractError("An evaluation failure must use a fold key.")
    return EvaluationFailure(key, str(value["error_type"]), str(value["message"]))


def _acceptance_to_dict(value: AcceptanceDecision) -> JsonObject:
    return {
        "phase": value.phase.value,
        "rules": [
            {
                "rule_name": rule.rule_name,
                "metric_name": rule.metric_name,
                "status": rule.status.value,
                "operator": rule.operator.value,
                "observed": rule.observed,
                "threshold": rule.threshold,
                "message": rule.message,
            }
            for rule in value.rules
        ],
        "status": value.status.value,
        "data_fingerprint": value.data_fingerprint,
    }


def _acceptance_from_dict(value: Mapping[str, object]) -> AcceptanceDecision:
    result = AcceptanceDecision(
        phase=str(value["phase"]),
        rules=tuple(
            AcceptanceRuleResult(**cast(dict[str, Any], dict(_mapping(item, "rule"))))
            for item in _sequence(value["rules"], "acceptance rules")
        ),
    )
    if (
        value.get("status") != result.status.value
        or value.get("data_fingerprint") != result.data_fingerprint
    ):
        raise ArtifactContractError("Acceptance decision fingerprint is inconsistent.")
    return result


def _artifact_reference(value: object) -> ArtifactReference:
    return ArtifactReference(
        **cast(dict[str, Any], dict(_mapping(value, "artifact reference")))
    )


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ArtifactContractError(f"{name} must be a JSON object.")
    if any(not isinstance(key, str) for key in value):
        raise ArtifactContractError(f"{name} keys must be strings.")
    return cast(Mapping[str, object], value)


def _sequence(value: object, name: str) -> tuple[object, ...]:
    if not isinstance(value, (list, tuple)):
        raise ArtifactContractError(f"{name} must be a JSON array.")
    return tuple(value)


__all__ = [
    "decode_input_bundle",
    "decode_run_parts",
    "encode_input_bundle",
    "encode_run_parts",
]
