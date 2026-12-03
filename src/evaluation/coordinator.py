"""Unified read-only orchestration for complete model evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias

from config.constants import TARGET_MAX_RETURN
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.models import ModelFamily

from .acceptance import AcceptanceEvaluationResult, ModelAcceptanceEvaluator
from .progress import phase, tracked, reported_run
from src.utils.progress import NullProgressReporter, ProgressReporter
from .alignment import AlignedPredictionLabels
from .baselines import BaselineEvaluationResult, LeakageSafeBaselineEvaluator
from .combined import (
    CombinedForecastEvaluationContext,
    CombinedForecastEvaluator,
)
from .configuration import EvaluationConfig
from .contracts import (
    AcceptanceDecision,
    EvaluationInputBundle,
    EvaluationKey,
    EvaluationMetricKey,
    EvaluationMetricSet,
    EvaluationRun,
    EvaluationRunReference,
    MetricDirection,
    MetricValue,
    ModelEvaluationResult,
    PooledEvaluationKey,
    PooledEvaluationResult,
)
from .diagnostics import (
    DiagnosticContextFrame,
    DiagnosticContextLoader,
    DiagnosticDimension,
    EvaluationDiagnosticsEvaluator,
    EvaluationDiagnosticsResult,
)
from .oof import OutOfFoldPredictionLabels
from .persistence import EvaluationArtifactWriter
from .top_k_signal import (
    REALIZED_RETURN_COLUMN,
    SIGNAL_IDENTITY_COLUMNS,
    SignalOutcomeFrame,
    TopKSignalEvaluationResult,
    TopKSignalEvaluator,
)


EvaluationObservations: TypeAlias = AlignedPredictionLabels | OutOfFoldPredictionLabels


class _CombinedEvaluator(Protocol):
    def evaluate_context(
        self,
        inputs: EvaluationInputBundle,
    ) -> CombinedForecastEvaluationContext: ...


class _BaselineEvaluator(Protocol):
    def evaluate(
        self,
        observations: AlignedPredictionLabels,
        dataset_reference: ArtifactReference,
    ) -> BaselineEvaluationResult: ...


class _ContextLoader(Protocol):
    def load(
        self,
        reference: ArtifactReference,
        *,
        regime_column: str | None,
        sector_column: str | None = None,
    ) -> DiagnosticContextFrame: ...


class _DiagnosticsEvaluator(Protocol):
    def evaluate(
        self,
        observations: EvaluationObservations,
        context: DiagnosticContextFrame,
    ) -> EvaluationDiagnosticsResult: ...


class _TopKEvaluator(Protocol):
    def evaluate(
        self,
        score_observations: EvaluationObservations,
        outcomes: SignalOutcomeFrame | EvaluationObservations | None = None,
        *,
        score_column: str | None = None,
    ) -> TopKSignalEvaluationResult: ...


class _AcceptanceEvaluator(Protocol):
    def evaluate(
        self,
        metrics: Iterable[EvaluationMetricSet],
        baselines: Iterable[BaselineEvaluationResult] = (),
    ) -> AcceptanceEvaluationResult: ...


class _ArtifactWriter(Protocol):
    def write(
        self,
        run: EvaluationRun,
        *,
        code_version: str,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class ModelEvaluationExecutionSummary:
    """DataFrame-free audit retained by the coordinator after publication."""

    reference: EvaluationRunReference
    baseline_count: int
    diagnostic_count: int
    top_k_result_count: int
    candidate: AcceptanceDecision
    final: AcceptanceDecision | None

    def __post_init__(self) -> None:
        if not isinstance(self.reference, EvaluationRunReference):
            raise TypeError("reference must be EvaluationRunReference.")
        for name in ("baseline_count", "diagnostic_count", "top_k_result_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if not isinstance(self.candidate, AcceptanceDecision):
            raise TypeError("candidate must be AcceptanceDecision.")
        if self.final is not None and not isinstance(self.final, AcceptanceDecision):
            raise TypeError("final must be AcceptanceDecision or None.")


class ModelEvaluationCoordinator:
    """Execute, accept, persist, and release one complete evaluation run."""

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        combined_evaluator: _CombinedEvaluator | None = None,
        baseline_evaluator: _BaselineEvaluator | None = None,
        context_loader: _ContextLoader | None = None,
        diagnostics_evaluator: _DiagnosticsEvaluator | None = None,
        top_k_evaluator: _TopKEvaluator | None = None,
        acceptance_evaluator: _AcceptanceEvaluator | None = None,
        artifact_writer: _ArtifactWriter | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.combined_evaluator = combined_evaluator or CombinedForecastEvaluator(
            self.config,
            paths,
        )
        self.baseline_evaluator = baseline_evaluator or LeakageSafeBaselineEvaluator(
            self.config,
            paths,
        )
        self.context_loader = context_loader or DiagnosticContextLoader(paths)
        self.diagnostics_evaluator = (
            diagnostics_evaluator or EvaluationDiagnosticsEvaluator(self.config)
        )
        self.top_k_evaluator = top_k_evaluator or TopKSignalEvaluator(self.config)
        self.acceptance_evaluator = acceptance_evaluator or ModelAcceptanceEvaluator(
            self.config
        )
        self.artifact_writer = artifact_writer or EvaluationArtifactWriter(paths)
        requirements = {
            "combined_evaluator": "evaluate_context",
            "baseline_evaluator": "evaluate",
            "context_loader": "load",
            "diagnostics_evaluator": "evaluate",
            "top_k_evaluator": "evaluate",
            "acceptance_evaluator": "evaluate",
            "artifact_writer": "write",
        }
        for name, method in requirements.items():
            if not callable(getattr(getattr(self, name), method, None)):
                raise TypeError(f"{name} must provide {method}().")
        self.last_summary: ModelEvaluationExecutionSummary | None = None

    @reported_run
    def run(
        self,
        inputs: EvaluationInputBundle,
        *,
        diagnostic_context_reference: ArtifactReference,
        code_version: str,
    ) -> EvaluationRunReference:
        """Execute all evaluation phases and return only the published reference."""
        phase("validating evaluation inputs")
        self._validate_inputs(inputs, diagnostic_context_reference, code_version)
        phase("aligning predictions and evaluating forecasts")
        context = self.combined_evaluator.evaluate_context(inputs)
        if not isinstance(context, CombinedForecastEvaluationContext):
            raise ArtifactContractError(
                "Combined evaluator returned an invalid evaluation context."
            )
        baseline_results = self._evaluate_baselines(context)
        phase("loading diagnostic context")
        diagnostic_context = self.context_loader.load(
            diagnostic_context_reference,
            regime_column=(self.config.diagnostics.regime_column
                           if self.config.diagnostics.include_regime_slices else None),
            sector_column=(
                self.config.diagnostics.sector_column
                if self.config.diagnostics.include_sector_slices
                else None
            ),
        )
        if not isinstance(diagnostic_context, DiagnosticContextFrame):
            raise ArtifactContractError(
                "Diagnostic context loader returned an invalid result."
            )
        observations = (
            *context.fold_observations,
            *context.pooled_observations,
        )
        diagnostics = tuple(
            self._diagnostic_result(value, diagnostic_context)
            for value in tracked(observations, "diagnostics")
        )
        top_k_results = self._evaluate_top_k(observations)
        phase("assembling metric summaries")
        model_results, pooled_results = self._enriched_results(
            context,
            baseline_results,
            diagnostics,
            top_k_results,
        )
        metrics = (
            *(value.metrics for value in model_results),
            *(value.metrics for value in pooled_results),
        )
        phase("applying acceptance gates")
        acceptance = self.acceptance_evaluator.evaluate(metrics, baseline_results)
        if not isinstance(acceptance, AcceptanceEvaluationResult):
            raise ArtifactContractError(
                "Acceptance evaluator returned an invalid result."
            )
        effective_acceptance = acceptance.final or acceptance.candidate
        run = EvaluationRun(
            inputs=inputs,
            model_results=model_results,
            pooled_results=pooled_results,
            acceptance=effective_acceptance,
            failures=context.result.failures,
            candidate_acceptance=acceptance.candidate,
            context_reference=diagnostic_context_reference,
            baseline_fingerprints=tuple(
                value.data_fingerprint for value in baseline_results
            ),
            diagnostic_fingerprints=tuple(
                value.data_fingerprint for value in diagnostics
            ),
            top_k_fingerprints=tuple(value.data_fingerprint for value in top_k_results),
            acceptance_evidence_fingerprint=acceptance.data_fingerprint,
        )
        phase("publishing evaluation artifacts")
        write_result = self.artifact_writer.write(
            run,
            code_version=code_version.strip(),
        )
        reference = getattr(write_result, "reference", None)
        if not isinstance(reference, EvaluationRunReference):
            raise ArtifactContractError(
                "Evaluation artifact writer returned no valid lightweight reference."
            )
        if (
            reference.evaluation_fingerprint != run.data_fingerprint
            or reference.acceptance_status is not effective_acceptance.status
        ):
            raise ArtifactContractError(
                "Persisted evaluation reference differs from the completed run."
            )
        self.last_summary = ModelEvaluationExecutionSummary(
            reference=reference,
            baseline_count=len(baseline_results),
            diagnostic_count=len(diagnostics),
            top_k_result_count=len(top_k_results),
            candidate=acceptance.candidate,
            final=acceptance.final,
        )
        del diagnostics, top_k_results, baseline_results, context, diagnostic_context
        return reference

    def _validate_inputs(
        self,
        inputs: EvaluationInputBundle,
        diagnostic_context_reference: ArtifactReference,
        code_version: str,
    ) -> None:
        if not isinstance(inputs, EvaluationInputBundle):
            raise TypeError("inputs must be EvaluationInputBundle.")
        if inputs.configuration_fingerprint != configuration_fingerprint(self.config):
            raise ArtifactContractError(
                "Evaluation input configuration differs from the coordinator policy."
            )
        if (
            not isinstance(diagnostic_context_reference, ArtifactReference)
            or diagnostic_context_reference.stage is not ArtifactStage.FEATURES
        ):
            raise ArtifactContractError(
                "diagnostic_context_reference must identify a feature artifact."
            )
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version cannot be blank.")

    def _evaluate_baselines(
        self,
        context: CombinedForecastEvaluationContext,
    ) -> tuple[BaselineEvaluationResult, ...]:
        datasets = {
            value.key: value.dataset_reference
            for value in context.result.inputs.trained_references
        }
        results = tuple(
            self.baseline_evaluator.evaluate(value, datasets[value.key.model_key])
            for value in tracked(context.fold_observations, "baseline comparisons")
        )
        result_keys = tuple(
            value.predictions.key
            for value in results
            if isinstance(value, BaselineEvaluationResult)
        )
        if (
            len(result_keys) != len(results)
            or len(result_keys) != len(set(result_keys))
            or set(result_keys)
            != {value.key for value in context.fold_observations}
        ):
            raise ArtifactContractError(
                "Baseline results must cover every successful fold observation "
                "exactly once."
            )
        return tuple(sorted(results, key=lambda value: value.predictions.key))

    def _diagnostic_result(
        self,
        observations: EvaluationObservations,
        context: DiagnosticContextFrame,
    ) -> EvaluationDiagnosticsResult:
        result = self.diagnostics_evaluator.evaluate(observations, context)
        if (
            not isinstance(result, EvaluationDiagnosticsResult)
            or result.key != observations.key
        ):
            raise ArtifactContractError(
                "Diagnostics result differs from its observation identity."
            )
        return result

    def _evaluate_top_k(
        self,
        observations: Sequence[EvaluationObservations],
    ) -> tuple[TopKSignalEvaluationResult, ...]:
        ranking = tuple(
            value for value in observations if _family(value.key) is ModelFamily.RANKING
        )
        maximum_return = tuple(
            value
            for value in observations
            if _family(value.key) is ModelFamily.QUANTILE
            and _target(value.key) == TARGET_MAX_RETURN
        )
        results: list[TopKSignalEvaluationResult] = []
        for scores in tracked(ranking, "Top-K signal evaluation"):
            matches = tuple(
                value
                for value in maximum_return
                if _same_evaluation_slice(scores.key, value.key)
            )
            if len(matches) != 1:
                raise ArtifactContractError(
                    "Every ranking observation requires one matching maximum-return outcome."
                )
            outcome = _maximum_return_outcome(scores, matches[0])
            result = self.top_k_evaluator.evaluate(scores, outcome)
            if (
                not isinstance(result, TopKSignalEvaluationResult)
                or result.metrics.key != scores.key
            ):
                raise ArtifactContractError(
                    "Top-K result differs from its ranking observation identity."
                )
            results.append(result)
        return tuple(sorted(results, key=lambda value: value.metrics.key.name))

    def _enriched_results(
        self,
        context: CombinedForecastEvaluationContext,
        baselines: Sequence[BaselineEvaluationResult],
        diagnostics: Sequence[EvaluationDiagnosticsResult],
        top_k: Sequence[TopKSignalEvaluationResult],
    ) -> tuple[tuple[ModelEvaluationResult, ...], tuple[PooledEvaluationResult, ...]]:
        additions: dict[EvaluationMetricKey, dict[str, MetricValue]] = {}
        for baseline in baselines:
            target = additions.setdefault(baseline.predictions.key, {})
            model = context.result.metrics_by_key[baseline.predictions.key]
            _add_baseline_metrics(target, model, baseline.metrics)
        for diagnostic in diagnostics:
            _add_diagnostic_metrics(
                additions.setdefault(diagnostic.key, {}),
                diagnostic,
            )
        for result in top_k:
            target = additions.setdefault(result.metrics.key, {})
            _add_prefixed_metrics(target, "signal", result.metrics.metrics.values())

        models = tuple(
            ModelEvaluationResult(
                key=value.key,
                metrics=_merge_metric_set(
                    value.metrics,
                    additions.get(value.key, {}),
                ),
                model_reference=value.model_reference,
                prediction_reference=value.prediction_reference,
                dataset_reference=value.dataset_reference,
                target_reference=value.target_reference,
            )
            for value in context.result.model_results
        )
        by_key = {value.key: value for value in models}
        pooled = tuple(
            PooledEvaluationResult(
                key=value.key,
                metrics=_merge_metric_set(
                    value.metrics,
                    additions.get(value.key, {}),
                ),
                source_results=tuple(
                    by_key[source.key] for source in value.source_results
                ),
            )
            for value in context.result.pooled_results
        )
        return models, pooled


def _family(key: EvaluationMetricKey) -> ModelFamily:
    return key.model_key.family if isinstance(key, EvaluationKey) else key.family


def _target(key: EvaluationMetricKey) -> str:
    return (
        key.model_key.target_name if isinstance(key, EvaluationKey) else key.target_name
    )


def _same_evaluation_slice(
    left: EvaluationMetricKey,
    right: EvaluationMetricKey,
) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, EvaluationKey) and isinstance(right, EvaluationKey):
        return (
            left.partition is right.partition
            and left.model_key.horizon == right.model_key.horizon
            and left.model_key.fold_id == right.model_key.fold_id
        )
    if isinstance(left, PooledEvaluationKey) and isinstance(right, PooledEvaluationKey):
        return (
            left.partition is right.partition
            and left.horizon == right.horizon
            and left.fold_ids == right.fold_ids
        )
    return False


def _maximum_return_outcome(
    scores: EvaluationObservations,
    maximum_return: EvaluationObservations,
) -> SignalOutcomeFrame:
    score_identity = scores.values.loc[:, SIGNAL_IDENTITY_COLUMNS]
    return_identity = maximum_return.values.loc[:, SIGNAL_IDENTITY_COLUMNS]
    if not score_identity.equals(return_identity):
        raise ArtifactContractError(
            "Ranking scores and maximum-return outcomes do not align exactly."
        )
    values = score_identity.copy(deep=True)
    values[REALIZED_RETURN_COLUMN] = maximum_return.values[
        maximum_return.label_column
    ].to_numpy(dtype="float64")
    return SignalOutcomeFrame(
        key=scores.key,
        values=values,
        semantics="maximum_return_proxy",
        source_fingerprint=fingerprint(
            {
                "ranking": scores.data_fingerprint,
                "maximum_return": maximum_return.data_fingerprint,
            }
        ),
    )


def _add_baseline_metrics(
    target: dict[str, MetricValue],
    model: EvaluationMetricSet,
    baseline: EvaluationMetricSet,
) -> None:
    for name, baseline_metric in baseline.metrics.items():
        model_metric = model.metrics.get(name)
        if model_metric is None:
            continue
        _insert_metric(target, _renamed_metric(baseline_metric, f"baseline__{name}"))
        improvement_name = f"improvement__{name}"
        if (
            model_metric.value is None
            or baseline_metric.value is None
            or model_metric.direction is not baseline_metric.direction
            or model_metric.direction is MetricDirection.DIAGNOSTIC
        ):
            improvement = MetricValue(
                improvement_name,
                None,
                MetricDirection.MAXIMIZE,
                min(model_metric.observations, baseline_metric.observations),
                undefined_reason="Model/baseline improvement is undefined.",
            )
        else:
            value = (
                baseline_metric.value - model_metric.value
                if model_metric.direction is MetricDirection.MINIMIZE
                else model_metric.value - baseline_metric.value
            )
            improvement = MetricValue(
                improvement_name,
                value,
                MetricDirection.MAXIMIZE,
                min(model_metric.observations, baseline_metric.observations),
            )
        _insert_metric(target, improvement)


def _add_diagnostic_metrics(
    target: dict[str, MetricValue],
    result: EvaluationDiagnosticsResult,
) -> None:
    for omission in result.excluded:
        if omission.label == "disabled_by_configuration":
            _insert_metric(target, MetricValue(
                f"diagnostic__{omission.dimension.value}__availability",
                None, MetricDirection.DIAGNOSTIC, 0,
                undefined_reason=omission.reason,
            ))
    _add_prefixed_metrics(
        target,
        "diagnostic__cross_sectional",
        result.cross_sectional.metrics.values(),
    )
    groups = {
        DiagnosticDimension.TEMPORAL: result.temporal,
        DiagnosticDimension.REGIME: result.regimes,
        DiagnosticDimension.SECTOR: result.sectors,
    }
    for dimension, slices in groups.items():
        if not slices:
            continue
        names = sorted(set.intersection(*(set(value.metrics) for value in slices)))
        for name in names:
            metrics = tuple(value.metrics[name] for value in slices)
            _insert_metric(
                target,
                _worst_metric(
                    metrics,
                    f"diagnostic__{dimension.value}__worst__{name}",
                ),
            )


def _worst_metric(values: Sequence[MetricValue], name: str) -> MetricValue:
    direction = values[0].direction
    observations = min(value.observations for value in values)
    if any(value.direction is not direction or value.value is None for value in values):
        return MetricValue(
            name,
            None,
            direction,
            observations,
            undefined_reason="At least one diagnostic slice is undefined.",
        )
    numeric = tuple(value.value for value in values if value.value is not None)
    observed = (
        max(numeric)
        if direction is MetricDirection.MINIMIZE
        else min(numeric)
        if direction is MetricDirection.MAXIMIZE
        else max(numeric, key=abs)
    )
    return MetricValue(name, observed, direction, observations)


def _add_prefixed_metrics(
    target: dict[str, MetricValue],
    prefix: str,
    values: Iterable[MetricValue],
) -> None:
    for value in values:
        _insert_metric(target, _renamed_metric(value, f"{prefix}__{value.name}"))


def _renamed_metric(value: MetricValue, name: str) -> MetricValue:
    return MetricValue(
        name=name,
        value=value.value,
        direction=value.direction,
        observations=value.observations,
        groups=value.groups,
        undefined_reason=value.undefined_reason,
    )


def _insert_metric(target: dict[str, MetricValue], value: MetricValue) -> None:
    if value.name in target:
        raise ArtifactContractError(f"Duplicate enriched metric {value.name!r}.")
    target[value.name] = value


def _merge_metric_set(
    source: EvaluationMetricSet,
    additions: Mapping[str, MetricValue],
) -> EvaluationMetricSet:
    if not additions:
        return source
    overlap = set(source.metrics).intersection(additions)
    if overlap:
        raise ArtifactContractError(
            f"Enriched metrics collide with family metrics: {sorted(overlap)}."
        )
    metrics = {**source.metrics, **additions}
    return EvaluationMetricSet(
        key=source.key,
        metrics=metrics,
        rows=source.rows,
        dates=source.dates,
        start_date=source.start_date,
        end_date=source.end_date,
        observation_fingerprint=fingerprint(
            {
                "source": source.observation_fingerprint,
                "additions": tuple(
                    (
                        name,
                        value.value,
                        value.direction.value,
                        value.observations,
                        value.groups,
                        value.undefined_reason,
                    )
                    for name, value in sorted(additions.items())
                ),
            }
        ),
    )


__all__ = [
    "ModelEvaluationCoordinator",
    "ModelEvaluationExecutionSummary",
]
