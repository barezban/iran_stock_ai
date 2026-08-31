"""Leakage-safe candidate and final model-acceptance rule evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.models import ModelFamily
from src.models.predictions import PredictionPartition

from .baselines import BaselineEvaluationResult
from .combined import CombinedForecastEvaluationResult
from .configuration import AcceptanceRuleConfig, EvaluationConfig
from .contracts import (
    AcceptanceDecision,
    AcceptancePhase,
    AcceptanceRuleResult,
    AcceptanceStatus,
    ComparisonOperator,
    EvaluationKey,
    EvaluationMetricKey,
    EvaluationMetricSet,
    MetricDirection,
    PooledEvaluationKey,
)


@dataclass(frozen=True, slots=True)
class AcceptanceEvaluationResult:
    """Validation candidate decision and conditionally evaluated final decision."""

    candidate: AcceptanceDecision
    final: AcceptanceDecision | None
    metric_fingerprints: tuple[str, ...]
    baseline_fingerprints: tuple[str, ...]
    configuration_fingerprint: str
    status: AcceptanceStatus = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.candidate, AcceptanceDecision)
            or self.candidate.phase is not AcceptancePhase.CANDIDATE
        ):
            raise TypeError("candidate must be a candidate AcceptanceDecision.")
        if self.final is not None and (
            not isinstance(self.final, AcceptanceDecision)
            or self.final.phase is not AcceptancePhase.FINAL
        ):
            raise TypeError("final must be a final AcceptanceDecision or None.")
        if self.candidate.status is AcceptanceStatus.PASS:
            if self.final is None:
                raise ValueError("A passing candidate requires a final decision.")
            status = self.final.status
        else:
            if self.final is not None:
                raise ValueError("Final rules cannot run before candidate acceptance.")
            status = self.candidate.status
        metrics = _fingerprints(
            self.metric_fingerprints,
            "metric_fingerprints",
            allow_empty=True,
        )
        baselines = _fingerprints(
            self.baseline_fingerprints,
            "baseline_fingerprints",
            allow_empty=True,
        )
        if not _is_sha256(self.configuration_fingerprint):
            raise ValueError("configuration_fingerprint must be SHA-256.")
        object.__setattr__(self, "metric_fingerprints", metrics)
        object.__setattr__(self, "baseline_fingerprints", baselines)
        object.__setattr__(self, "status", status)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "candidate": self.candidate.data_fingerprint,
                    "final": (
                        self.final.data_fingerprint if self.final is not None else None
                    ),
                    "metrics": metrics,
                    "baselines": baselines,
                    "configuration": self.configuration_fingerprint,
                    "status": status.value,
                }
            ),
        )


class ModelAcceptanceEvaluator:
    """Apply validation-only candidate rules before opening final test rules."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")

    def evaluate(
        self,
        metrics: Iterable[EvaluationMetricSet],
        baselines: Iterable[BaselineEvaluationResult] = (),
    ) -> AcceptanceEvaluationResult:
        """Evaluate candidate rules, and evaluate final rules only after a pass."""
        metric_index = self._metric_index(metrics)
        baseline_index = self._baseline_index(baselines)
        candidate = self._decision(
            AcceptancePhase.CANDIDATE,
            self.config.acceptance.candidate_rules,
            metric_index,
            baseline_index,
        )
        final = (
            self._decision(
                AcceptancePhase.FINAL,
                self.config.acceptance.final_rules,
                metric_index,
                baseline_index,
            )
            if candidate.status is AcceptanceStatus.PASS
            else None
        )
        included_partitions = (
            {PredictionPartition.VALIDATION, PredictionPartition.TEST}
            if final is not None
            else {PredictionPartition.VALIDATION}
        )
        return AcceptanceEvaluationResult(
            candidate=candidate,
            final=final,
            metric_fingerprints=tuple(
                value.data_fingerprint
                for key, value in metric_index.items()
                if key.partition in included_partitions
            ),
            baseline_fingerprints=tuple(
                value.data_fingerprint
                for key, value in baseline_index.items()
                if key.partition in included_partitions
            ),
            configuration_fingerprint=configuration_fingerprint(self.config.acceptance),
        )

    def evaluate_combined(
        self,
        evaluation: CombinedForecastEvaluationResult,
        baselines: Iterable[BaselineEvaluationResult] = (),
    ) -> AcceptanceEvaluationResult:
        """Evaluate a complete combined forecast result without retaining frames."""
        if not isinstance(evaluation, CombinedForecastEvaluationResult):
            raise TypeError("evaluation must be CombinedForecastEvaluationResult.")
        metrics = (
            *(value.metrics for value in evaluation.model_results),
            *(value.metrics for value in evaluation.pooled_results),
        )
        return self.evaluate(metrics, baselines)

    def evaluate_candidate(
        self,
        metrics: Iterable[EvaluationMetricSet],
        baselines: Iterable[BaselineEvaluationResult] = (),
    ) -> AcceptanceDecision:
        """Evaluate validation rules without inspecting test metric values."""
        metric_index = self._metric_index(metrics)
        baseline_index = self._baseline_index(baselines)
        return self._decision(
            AcceptancePhase.CANDIDATE,
            self.config.acceptance.candidate_rules,
            metric_index,
            baseline_index,
        )

    def evaluate_final(
        self,
        candidate: AcceptanceDecision,
        metrics: Iterable[EvaluationMetricSet],
        baselines: Iterable[BaselineEvaluationResult] = (),
    ) -> AcceptanceDecision:
        """Evaluate test rules only for the exact configured passing candidate gate."""
        if not isinstance(candidate, AcceptanceDecision):
            raise TypeError("candidate must be AcceptanceDecision.")
        metric_index = self._metric_index(metrics)
        baseline_index = self._baseline_index(baselines)
        expected_candidate = self._decision(
            AcceptancePhase.CANDIDATE,
            self.config.acceptance.candidate_rules,
            metric_index,
            baseline_index,
        )
        if (
            candidate != expected_candidate
            or candidate.status is not AcceptanceStatus.PASS
        ):
            raise ArtifactContractError(
                "Final acceptance requires the configured passing candidate decision."
            )
        return self._decision(
            AcceptancePhase.FINAL,
            self.config.acceptance.final_rules,
            metric_index,
            baseline_index,
        )

    def _decision(
        self,
        phase: AcceptancePhase,
        rules: tuple[AcceptanceRuleConfig, ...],
        metrics: Mapping[EvaluationMetricKey, EvaluationMetricSet],
        baselines: Mapping[EvaluationKey, BaselineEvaluationResult],
    ) -> AcceptanceDecision:
        partition = (
            PredictionPartition.VALIDATION
            if phase is AcceptancePhase.CANDIDATE
            else PredictionPartition.TEST
        )
        results = tuple(
            self._rule_result(rule, partition, metrics, baselines) for rule in rules
        )
        return AcceptanceDecision(phase, results)

    def _rule_result(
        self,
        rule: AcceptanceRuleConfig,
        partition: PredictionPartition,
        metrics: Mapping[EvaluationMetricKey, EvaluationMetricSet],
        baselines: Mapping[EvaluationKey, BaselineEvaluationResult],
    ) -> AcceptanceRuleResult:
        selected = tuple(
            value
            for key, value in metrics.items()
            if _matches_rule(key, partition, rule)
        )
        operator = ComparisonOperator(rule.operator)
        if not selected:
            return _inconclusive(
                rule,
                operator,
                "No metric set matches the rule identity and partition.",
            )
        values: list[float] = []
        for metric_set in selected:
            metric = metric_set.metrics.get(rule.metric_name)
            if metric is None:
                return _inconclusive(
                    rule,
                    operator,
                    "A selected metric set does not contain the configured metric.",
                )
            if metric.value is None:
                return _inconclusive(
                    rule,
                    operator,
                    metric.undefined_reason or "A selected metric is undefined.",
                )
            if rule.kind == "absolute":
                values.append(metric.value)
                continue
            if not isinstance(metric_set.key, EvaluationKey):
                return _inconclusive(
                    rule,
                    operator,
                    "Baseline comparison requires fold-scoped model metrics.",
                )
            baseline = baselines.get(metric_set.key)
            if baseline is None:
                return _inconclusive(
                    rule,
                    operator,
                    "The exact fold baseline result is unavailable.",
                )
            baseline_metric = baseline.metrics.metrics.get(rule.metric_name)
            if baseline_metric is None or baseline_metric.value is None:
                return _inconclusive(
                    rule,
                    operator,
                    "The exact fold baseline metric is absent or undefined.",
                )
            if (
                metric.direction is not baseline_metric.direction
                or metric.direction is MetricDirection.DIAGNOSTIC
            ):
                return _inconclusive(
                    rule,
                    operator,
                    "Model and baseline metric optimization directions are incompatible.",
                )
            improvement = (
                baseline_metric.value - metric.value
                if metric.direction is MetricDirection.MINIMIZE
                else metric.value - baseline_metric.value
            )
            values.append(float(improvement))
        observed = _aggregate(values, rule.aggregation, operator)
        status = (
            AcceptanceStatus.PASS
            if _comparison_passes(observed, rule.threshold, operator)
            else AcceptanceStatus.FAIL
        )
        noun = "improvement" if rule.kind == "baseline_improvement" else "value"
        return AcceptanceRuleResult(
            rule_name=rule.rule_name,
            metric_name=rule.metric_name,
            status=status,
            operator=operator,
            observed=observed,
            threshold=rule.threshold,
            message=(
                f"{rule.aggregation} {noun} across {len(values)} matched "
                f"{rule.scope} metric set(s)."
            ),
        )

    @staticmethod
    def _metric_index(
        values: Iterable[EvaluationMetricSet],
    ) -> Mapping[EvaluationMetricKey, EvaluationMetricSet]:
        try:
            items = tuple(values)
        except TypeError as error:
            raise TypeError("metrics must be iterable.") from error
        if any(not isinstance(value, EvaluationMetricSet) for value in items):
            raise TypeError("metrics must contain EvaluationMetricSet values.")
        index = {value.key: value for value in items}
        if len(index) != len(items):
            raise ValueError("metrics cannot contain duplicate evaluation keys.")
        return MappingProxyType(
            dict(sorted(index.items(), key=lambda item: item[0].name))
        )

    @staticmethod
    def _baseline_index(
        values: Iterable[BaselineEvaluationResult],
    ) -> Mapping[EvaluationKey, BaselineEvaluationResult]:
        try:
            items = tuple(values)
        except TypeError as error:
            raise TypeError("baselines must be iterable.") from error
        if any(not isinstance(value, BaselineEvaluationResult) for value in items):
            raise TypeError("baselines must contain BaselineEvaluationResult values.")
        index = {value.predictions.key: value for value in items}
        if len(index) != len(items):
            raise ValueError("baselines cannot contain duplicate evaluation keys.")
        return MappingProxyType(
            dict(sorted(index.items(), key=lambda item: item[0].name))
        )


def _matches_rule(
    key: EvaluationMetricKey,
    partition: PredictionPartition,
    rule: AcceptanceRuleConfig,
) -> bool:
    if key.partition is not partition:
        return False
    is_fold = isinstance(key, EvaluationKey)
    if (rule.scope == "fold") != is_fold:
        return False
    family, target, horizon = _identity(key)
    return (
        (rule.family is None or family is rule.family)
        and (not rule.target_names or target in rule.target_names)
        and (not rule.horizons or horizon in rule.horizons)
    )


def _identity(key: EvaluationMetricKey) -> tuple[ModelFamily, str, int]:
    if isinstance(key, EvaluationKey):
        model = key.model_key
        return model.family, model.target_name, model.horizon
    if isinstance(key, PooledEvaluationKey):
        return key.family, key.target_name, key.horizon
    raise TypeError("Unsupported evaluation metric identity.")


def _aggregate(
    values: list[float],
    aggregation: str,
    operator: ComparisonOperator,
) -> float:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Acceptance aggregation requires finite values.")
    if aggregation == "mean":
        return float(np.mean(values))
    if operator in (
        ComparisonOperator.GREATER_THAN,
        ComparisonOperator.GREATER_THAN_OR_EQUAL,
    ):
        return float(min(values))
    return float(max(values))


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


def _inconclusive(
    rule: AcceptanceRuleConfig,
    operator: ComparisonOperator,
    message: str,
) -> AcceptanceRuleResult:
    return AcceptanceRuleResult(
        rule_name=rule.rule_name,
        metric_name=rule.metric_name,
        status=AcceptanceStatus.INCONCLUSIVE,
        operator=operator,
        observed=None,
        threshold=rule.threshold,
        message=message,
    )


def _fingerprints(
    values: tuple[str, ...],
    name: str,
    *,
    allow_empty: bool,
) -> tuple[str, ...]:
    normalized = tuple(values)
    if (
        (not normalized and not allow_empty)
        or len(normalized) != len(set(normalized))
        or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in normalized
        )
    ):
        raise ValueError(f"{name} must contain unique SHA-256 values.")
    return tuple(sorted(normalized))


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


__all__ = [
    "AcceptanceEvaluationResult",
    "ModelAcceptanceEvaluator",
]
