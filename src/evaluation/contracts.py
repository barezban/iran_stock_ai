"""Immutable identities and lightweight results for model evaluation."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

import pandas as pd

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models import (
    ModelFamily,
    ModelKey,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.models.predictions import PredictionPartition
from src.targets import TargetDatasetReference


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


class EvaluationScope(StrEnum):
    """Aggregation level represented by an evaluation identity."""

    FOLD = "fold"
    POOLED = "pooled"


class MetricDirection(StrEnum):
    """Optimization interpretation used by later acceptance rules."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"
    DIAGNOSTIC = "diagnostic"


class AcceptancePhase(StrEnum):
    """Leakage role of one model-acceptance decision."""

    CANDIDATE = "candidate"
    FINAL = "final"


class AcceptanceStatus(StrEnum):
    """Tri-state outcome for rules and complete decisions."""

    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class ComparisonOperator(StrEnum):
    """Supported scalar threshold comparisons."""

    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "lte"
    GREATER_THAN = "gt"
    GREATER_THAN_OR_EQUAL = "gte"


def _comparison_passes(
    observed: float,
    threshold: float,
    operator: ComparisonOperator,
) -> bool:
    if operator is ComparisonOperator.LESS_THAN:
        return observed < threshold
    if operator is ComparisonOperator.LESS_THAN_OR_EQUAL:
        return observed <= threshold
    if operator is ComparisonOperator.GREATER_THAN:
        return observed > threshold
    return observed >= threshold


def _sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _safe_name(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not _SAFE_NAME.fullmatch(normalized):
        raise ValueError(f"{name} may contain only letters, digits, '.', '_' and '-'.")
    return normalized


def _positive_integer(value: int, name: str, *, allow_zero: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {relation}.")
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


@dataclass(frozen=True, slots=True, order=True)
class EvaluationKey:
    """Identity of one model fold evaluated on one held-out partition."""

    model_key: ModelKey
    partition: PredictionPartition
    data_fingerprint: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.model_key, ModelKey):
            raise TypeError("model_key must be ModelKey.")
        try:
            partition = PredictionPartition(self.partition)
        except (TypeError, ValueError) as error:
            raise ValueError("partition is unsupported.") from error
        object.__setattr__(self, "partition", partition)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "scope": EvaluationScope.FOLD.value,
                    "model_key": self.model_key.data_fingerprint,
                    "partition": partition.value,
                }
            ),
        )

    @property
    def scope(self) -> EvaluationScope:
        return EvaluationScope.FOLD

    @property
    def name(self) -> str:
        return f"evaluation:{self.model_key.name}:{self.partition.value}"


@dataclass(frozen=True, slots=True)
class PooledEvaluationKey:
    """Cross-fold identity for one family, target, horizon, and partition."""

    family: ModelFamily
    target_name: str
    horizon: int
    partition: PredictionPartition
    fold_ids: tuple[int, ...]
    quantiles: tuple[float, ...] = ()
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        try:
            family = ModelFamily(self.family)
            partition = PredictionPartition(self.partition)
        except (TypeError, ValueError) as error:
            raise ValueError("family or partition is unsupported.") from error
        target = _safe_name(self.target_name, "target_name")
        horizon = _positive_integer(self.horizon, "horizon")
        folds = tuple(self.fold_ids)
        if (
            not folds
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in folds
            )
            or tuple(sorted(set(folds))) != folds
        ):
            raise ValueError(
                "fold_ids must be unique increasing non-negative integers."
            )
        try:
            quantiles = tuple(float(value) for value in self.quantiles)
        except (TypeError, ValueError) as error:
            raise TypeError("quantiles must contain numeric levels.") from error
        if family is ModelFamily.QUANTILE:
            if (
                len(quantiles) < 2
                or tuple(sorted(set(quantiles))) != quantiles
                or any(
                    not math.isfinite(value) or not 0.0 < value < 1.0
                    for value in quantiles
                )
            ):
                raise ValueError(
                    "Pooled quantile identities require unique increasing quantiles."
                )
        elif quantiles:
            raise ValueError("Only pooled quantile identities may contain quantiles.")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "partition", partition)
        object.__setattr__(self, "target_name", target)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "fold_ids", folds)
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "scope": EvaluationScope.POOLED.value,
                    "family": family.value,
                    "target": target,
                    "horizon": horizon,
                    "partition": partition.value,
                    "fold_ids": folds,
                    "quantiles": quantiles,
                }
            ),
        )

    @property
    def scope(self) -> EvaluationScope:
        return EvaluationScope.POOLED

    @property
    def name(self) -> str:
        quantile_suffix = (
            ":q" + "-".join(f"{value:g}" for value in self.quantiles)
            if self.quantiles
            else ""
        )
        return (
            f"pooled-evaluation:{self.family.value}:{self.target_name}:"
            f"h{self.horizon}:{self.partition.value}{quantile_suffix}"
        )


EvaluationMetricKey = EvaluationKey | PooledEvaluationKey


@dataclass(frozen=True, slots=True)
class EvaluationInputBundle:
    """Explicit model/prediction/dataset and target lineage for one run."""

    training_run: UnifiedModelTrainingRun
    target_reference: TargetDatasetReference
    configuration_fingerprint: str
    partitions: tuple[PredictionPartition, ...] = (
        PredictionPartition.VALIDATION,
        PredictionPartition.TEST,
    )
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.training_run, UnifiedModelTrainingRun):
            raise TypeError("training_run must be UnifiedModelTrainingRun.")
        if not isinstance(self.target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        try:
            partitions = tuple(PredictionPartition(value) for value in self.partitions)
        except (TypeError, ValueError) as error:
            raise ValueError("partitions contain an unsupported value.") from error
        canonical = tuple(value for value in PredictionPartition if value in partitions)
        if (
            not partitions
            or len(partitions) != len(set(partitions))
            or partitions != canonical
        ):
            raise ValueError("partitions must be unique and in canonical order.")
        object.__setattr__(self, "partitions", partitions)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "training_run": self.training_run.data_fingerprint,
                    "target_dataset": self.target_reference.dataset_id,
                    "target_data": self.target_reference.data_fingerprint,
                    "evaluation_config": configuration,
                    "partitions": tuple(value.value for value in partitions),
                }
            ),
        )

    @property
    def trained_references(self) -> tuple[TrainedModelReference, ...]:
        return self.training_run.references


@dataclass(frozen=True, slots=True)
class MetricValue:
    """One finite metric or an explicitly explained undefined metric."""

    name: str
    value: float | None
    direction: MetricDirection
    observations: int
    groups: int | None = None
    undefined_reason: str | None = None

    def __post_init__(self) -> None:
        name = _safe_name(self.name, "metric name")
        try:
            direction = MetricDirection(self.direction)
        except (TypeError, ValueError) as error:
            raise ValueError("metric direction is unsupported.") from error
        observations = _positive_integer(
            self.observations,
            "observations",
            allow_zero=True,
        )
        groups = self.groups
        if groups is not None:
            groups = _positive_integer(groups, "groups", allow_zero=True)
            if groups > observations:
                raise ValueError("groups cannot exceed observations.")
        reason = self.undefined_reason
        if self.value is None:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Undefined metrics require undefined_reason.")
            reason = reason.strip()
        else:
            value = float(self.value)
            if not math.isfinite(value):
                raise ValueError("Metric values must be finite when defined.")
            if reason is not None:
                raise ValueError("Defined metrics cannot have undefined_reason.")
            object.__setattr__(self, "value", value)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "undefined_reason", reason)


@dataclass(frozen=True, slots=True)
class EvaluationMetricSet:
    """Immutable metrics and observation coverage for one evaluation key."""

    key: EvaluationMetricKey
    metrics: Mapping[str, MetricValue]
    rows: int
    dates: int
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    observation_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, (EvaluationKey, PooledEvaluationKey)):
            raise TypeError("key must be an evaluation identity.")
        values = dict(self.metrics)
        if not values or any(
            not isinstance(name, str)
            or not isinstance(value, MetricValue)
            or name != value.name
            for name, value in values.items()
        ):
            raise ValueError("metrics must map each metric name to MetricValue.")
        rows = _positive_integer(self.rows, "rows")
        dates = _positive_integer(self.dates, "dates")
        if dates > rows:
            raise ValueError("dates cannot exceed rows.")
        if any(value.observations > rows for value in values.values()):
            raise ValueError("Metric observations cannot exceed evaluation rows.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot be after end_date.")
        observation = _sha256(
            self.observation_fingerprint,
            "observation_fingerprint",
        )
        ordered = dict(sorted(values.items()))
        object.__setattr__(self, "metrics", MappingProxyType(ordered))
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "rows": rows,
                    "dates": dates,
                    "start": start,
                    "end": end,
                    "observations": observation,
                    "metrics": tuple(
                        (
                            name,
                            value.value,
                            value.direction.value,
                            value.observations,
                            value.groups,
                            value.undefined_reason,
                        )
                        for name, value in ordered.items()
                    ),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelEvaluationResult:
    """Metrics with exact persisted lineage for one model partition."""

    key: EvaluationKey
    metrics: EvaluationMetricSet
    model_reference: ArtifactReference
    prediction_reference: ArtifactReference
    dataset_reference: ArtifactReference
    target_reference: TargetDatasetReference
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, EvaluationKey):
            raise TypeError("key must be EvaluationKey.")
        if (
            not isinstance(self.metrics, EvaluationMetricSet)
            or self.metrics.key != self.key
        ):
            raise ValueError("metrics must use the same evaluation key.")
        model_key = self.key.model_key
        expected = (
            (
                self.model_reference,
                ArtifactStage.MODELS,
                f"trained_model:{model_key.name}",
            ),
            (
                self.prediction_reference,
                ArtifactStage.PREDICTIONS,
                f"model_predictions:{model_key.name}",
            ),
            (
                self.dataset_reference,
                ArtifactStage.DATASETS,
                (
                    f"model_dataset:{model_key.target_name}:"
                    f"h{model_key.horizon}:f{model_key.fold_id}"
                ),
            ),
        )
        if any(
            not isinstance(reference, ArtifactReference)
            or reference.stage is not stage
            or reference.name != name
            for reference, stage, name in expected
        ):
            raise ArtifactContractError(
                "Evaluation source references differ from the model identity."
            )
        if not isinstance(self.target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "metrics": self.metrics.data_fingerprint,
                    "model": self.model_reference.artifact_id,
                    "predictions": self.prediction_reference.artifact_id,
                    "dataset": self.dataset_reference.artifact_id,
                    "targets": self.target_reference.dataset_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PooledEvaluationResult:
    """Cross-fold metrics connected to every contributing fold result."""

    key: PooledEvaluationKey
    metrics: EvaluationMetricSet
    source_results: tuple[ModelEvaluationResult, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, PooledEvaluationKey):
            raise TypeError("key must be PooledEvaluationKey.")
        if (
            not isinstance(self.metrics, EvaluationMetricSet)
            or self.metrics.key != self.key
        ):
            raise ValueError("metrics must use the pooled evaluation key.")
        sources = tuple(self.source_results)
        if not sources or any(
            not isinstance(value, ModelEvaluationResult) for value in sources
        ):
            raise ValueError("source_results must contain fold evaluation results.")
        sources = tuple(sorted(sources, key=lambda value: value.key.model_key.fold_id))
        identities = tuple(
            (
                value.key.model_key.family,
                value.key.model_key.target_name,
                value.key.model_key.horizon,
                value.key.partition,
                value.key.model_key.quantiles,
            )
            for value in sources
        )
        expected_identity = (
            self.key.family,
            self.key.target_name,
            self.key.horizon,
            self.key.partition,
            self.key.quantiles,
        )
        folds = tuple(value.key.model_key.fold_id for value in sources)
        if (
            any(value != expected_identity for value in identities)
            or folds != self.key.fold_ids
        ):
            raise ValueError("Pooled sources differ from the pooled identity.")
        object.__setattr__(self, "source_results", sources)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "metrics": self.metrics.data_fingerprint,
                    "sources": tuple(value.data_fingerprint for value in sources),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationFailure:
    """Auditable failure collected under the non-default collect policy."""

    key: EvaluationKey
    error_type: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, EvaluationKey):
            raise TypeError("key must be EvaluationKey.")
        for name in ("error_type", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} cannot be blank.")
            object.__setattr__(self, name, value.strip())


@dataclass(frozen=True, slots=True)
class AcceptanceRuleResult:
    """Outcome of one predeclared scalar acceptance rule."""

    rule_name: str
    metric_name: str
    status: AcceptanceStatus
    operator: ComparisonOperator
    observed: float | None
    threshold: float | None
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_name", _safe_name(self.rule_name, "rule_name"))
        object.__setattr__(
            self,
            "metric_name",
            _safe_name(self.metric_name, "metric_name"),
        )
        try:
            status = AcceptanceStatus(self.status)
            operator = ComparisonOperator(self.operator)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Acceptance status or comparison operator is unsupported."
            ) from error
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("message cannot be blank.")
        values = (self.observed, self.threshold)
        if status is AcceptanceStatus.INCONCLUSIVE:
            if any(
                value is not None and not math.isfinite(float(value))
                for value in values
            ):
                raise ValueError(
                    "Inconclusive rule values must be finite when supplied."
                )
        elif any(value is None or not math.isfinite(float(value)) for value in values):
            raise ValueError(
                "Pass/fail rules require finite observed and threshold values."
            )
        else:
            if self.observed is None or self.threshold is None:
                raise ValueError(
                    "Pass/fail rules require finite observed and threshold values."
                )
            observed = float(self.observed)
            threshold = float(self.threshold)
            expected = (
                AcceptanceStatus.PASS
                if _comparison_passes(observed, threshold, operator)
                else AcceptanceStatus.FAIL
            )
            if status is not expected:
                raise ValueError(
                    "Acceptance status disagrees with its observed threshold comparison."
                )
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(
            self,
            "observed",
            None if self.observed is None else float(self.observed),
        )
        object.__setattr__(
            self,
            "threshold",
            None if self.threshold is None else float(self.threshold),
        )
        object.__setattr__(self, "message", self.message.strip())


@dataclass(frozen=True, slots=True)
class AcceptanceDecision:
    """Deterministic aggregate of candidate or final acceptance rules."""

    phase: AcceptancePhase
    rules: tuple[AcceptanceRuleResult, ...]
    status: AcceptanceStatus = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        try:
            phase = AcceptancePhase(self.phase)
        except (TypeError, ValueError) as error:
            raise ValueError("acceptance phase is unsupported.") from error
        rules = tuple(self.rules)
        if (
            not rules
            or any(not isinstance(value, AcceptanceRuleResult) for value in rules)
            or len({value.rule_name for value in rules}) != len(rules)
        ):
            raise ValueError("rules must be non-empty with unique rule names.")
        rules = tuple(sorted(rules, key=lambda value: value.rule_name))
        statuses = {value.status for value in rules}
        if AcceptanceStatus.FAIL in statuses:
            status = AcceptanceStatus.FAIL
        elif AcceptanceStatus.INCONCLUSIVE in statuses:
            status = AcceptanceStatus.INCONCLUSIVE
        else:
            status = AcceptanceStatus.PASS
        object.__setattr__(self, "phase", phase)
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "status", status)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "phase": phase.value,
                    "rules": tuple(
                        (
                            value.rule_name,
                            value.metric_name,
                            value.status.value,
                            value.operator.value,
                            value.observed,
                            value.threshold,
                            value.message,
                        )
                        for value in rules
                    ),
                    "status": status.value,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    """Complete DataFrame-free result for one evaluation execution."""

    inputs: EvaluationInputBundle
    model_results: tuple[ModelEvaluationResult, ...]
    pooled_results: tuple[PooledEvaluationResult, ...]
    acceptance: AcceptanceDecision
    failures: tuple[EvaluationFailure, ...] = ()
    candidate_acceptance: AcceptanceDecision | None = None
    context_reference: ArtifactReference | None = None
    baseline_fingerprints: tuple[str, ...] = ()
    diagnostic_fingerprints: tuple[str, ...] = ()
    top_k_fingerprints: tuple[str, ...] = ()
    acceptance_evidence_fingerprint: str | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, EvaluationInputBundle):
            raise TypeError("inputs must be EvaluationInputBundle.")
        if not isinstance(self.acceptance, AcceptanceDecision):
            raise TypeError("acceptance must be AcceptanceDecision.")
        candidate = self.candidate_acceptance
        if candidate is not None and (
            not isinstance(candidate, AcceptanceDecision)
            or candidate.phase is not AcceptancePhase.CANDIDATE
        ):
            raise TypeError(
                "candidate_acceptance must be a candidate decision or None."
            )
        if self.acceptance.phase is AcceptancePhase.CANDIDATE:
            if candidate is not None and candidate != self.acceptance:
                raise ValueError(
                    "Candidate effective acceptance differs from candidate_acceptance."
                )
            candidate = self.acceptance
        elif candidate is not None and candidate.status is not AcceptanceStatus.PASS:
            raise ValueError("Final acceptance requires a passing candidate decision.")
        context = self.context_reference
        if context is not None and (
            not isinstance(context, ArtifactReference)
            or context.stage is not ArtifactStage.FEATURES
        ):
            raise ValueError(
                "context_reference must identify a feature artifact or be None."
            )
        audit_fingerprints: dict[str, tuple[str, ...]] = {}
        for name in (
            "baseline_fingerprints",
            "diagnostic_fingerprints",
            "top_k_fingerprints",
        ):
            values = tuple(getattr(self, name))
            if len(values) != len(set(values)):
                raise ValueError(f"{name} cannot contain duplicates.")
            audit_fingerprints[name] = tuple(
                sorted(_sha256(value, name) for value in values)
            )
        acceptance_evidence = self.acceptance_evidence_fingerprint
        if acceptance_evidence is not None:
            acceptance_evidence = _sha256(
                acceptance_evidence,
                "acceptance_evidence_fingerprint",
            )
        results = tuple(self.model_results)
        pooled = tuple(self.pooled_results)
        failures = tuple(self.failures)
        if any(not isinstance(value, ModelEvaluationResult) for value in results):
            raise TypeError("model_results contain invalid values.")
        if any(not isinstance(value, PooledEvaluationResult) for value in pooled):
            raise TypeError("pooled_results contain invalid values.")
        if any(not isinstance(value, EvaluationFailure) for value in failures):
            raise TypeError("failures contain invalid values.")
        results = tuple(
            sorted(
                results,
                key=lambda value: (
                    value.key.model_key,
                    value.key.partition.value,
                ),
            )
        )
        failures = tuple(
            sorted(
                failures,
                key=lambda value: (
                    value.key.model_key,
                    value.key.partition.value,
                ),
            )
        )
        result_keys = {value.key for value in results}
        failure_keys = {value.key for value in failures}
        if (
            len(result_keys) != len(results)
            or len(failure_keys) != len(failures)
            or result_keys.intersection(failure_keys)
        ):
            raise ValueError("Evaluation result and failure keys must be unique.")
        trained = {value.key: value for value in self.inputs.trained_references}
        expected_keys = {
            EvaluationKey(model_key, partition)
            for model_key in trained
            for partition in self.inputs.partitions
        }
        if result_keys | failure_keys != expected_keys:
            raise ValueError(
                "Evaluation coverage must match every configured model and partition."
            )
        for result in results:
            source = trained[result.key.model_key]
            if (
                result.model_reference != source.model_reference
                or result.prediction_reference != source.prediction_reference
                or result.dataset_reference != source.dataset_reference
                or result.target_reference != self.inputs.target_reference
            ):
                raise ArtifactContractError(
                    "Evaluation results are disconnected from the input bundle."
                )
        pooled = tuple(sorted(pooled, key=lambda value: value.key.name))
        if len({value.key for value in pooled}) != len(pooled):
            raise ValueError("pooled_results cannot contain duplicate keys.")
        object.__setattr__(self, "model_results", results)
        object.__setattr__(self, "pooled_results", pooled)
        object.__setattr__(self, "failures", failures)
        object.__setattr__(self, "candidate_acceptance", candidate)
        for name, values in audit_fingerprints.items():
            object.__setattr__(self, name, values)
        object.__setattr__(
            self,
            "acceptance_evidence_fingerprint",
            acceptance_evidence,
        )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "inputs": self.inputs.data_fingerprint,
                    "models": tuple(value.data_fingerprint for value in results),
                    "pooled": tuple(value.data_fingerprint for value in pooled),
                    "failures": tuple(
                        (
                            value.key.data_fingerprint,
                            value.error_type,
                            value.message,
                        )
                        for value in failures
                    ),
                    "acceptance": self.acceptance.data_fingerprint,
                    "candidate_acceptance": (
                        candidate.data_fingerprint if candidate is not None else None
                    ),
                    "context": context.artifact_id if context is not None else None,
                    "baselines": audit_fingerprints["baseline_fingerprints"],
                    "diagnostics": audit_fingerprints["diagnostic_fingerprints"],
                    "top_k": audit_fingerprints["top_k_fingerprints"],
                    "acceptance_evidence": acceptance_evidence,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationRunReference:
    """Lightweight reference returned after a future atomic evaluation write."""

    reference: ArtifactReference
    evaluation_fingerprint: str
    acceptance_status: AcceptanceStatus

    def __post_init__(self) -> None:
        if (
            not isinstance(self.reference, ArtifactReference)
            or self.reference.stage is not ArtifactStage.EVALUATION
        ):
            raise ValueError("reference must identify an evaluation artifact.")
        evaluation = _sha256(
            self.evaluation_fingerprint,
            "evaluation_fingerprint",
        )
        try:
            status = AcceptanceStatus(self.acceptance_status)
        except (TypeError, ValueError) as error:
            raise ValueError("acceptance_status is unsupported.") from error
        object.__setattr__(self, "evaluation_fingerprint", evaluation)
        object.__setattr__(self, "acceptance_status", status)


__all__ = [
    "AcceptanceDecision",
    "AcceptancePhase",
    "AcceptanceRuleResult",
    "AcceptanceStatus",
    "ComparisonOperator",
    "EvaluationFailure",
    "EvaluationInputBundle",
    "EvaluationKey",
    "EvaluationMetricKey",
    "EvaluationMetricSet",
    "EvaluationRun",
    "EvaluationRunReference",
    "EvaluationScope",
    "MetricDirection",
    "MetricValue",
    "ModelEvaluationResult",
    "PooledEvaluationKey",
    "PooledEvaluationResult",
]
