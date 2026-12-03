"""Combined Stage-A/Stage-B fold and pooled forecast evaluation."""

from __future__ import annotations
from .progress import phase, tracked

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Protocol

from config.constants import TARGET_RELEVANCE
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.models import ModelFamily, ModelKey, TrainedModelReference
from src.targets import TargetConfig, TargetDatasetReference, TargetNameSchema

from .alignment import (
    AlignedPredictionLabels,
    PredictionLabelAligner,
    PredictionLabelAlignmentResult,
)
from .configuration import EvaluationConfig
from .contracts import (
    EvaluationFailure,
    EvaluationInputBundle,
    EvaluationKey,
    EvaluationMetricSet,
    MetricValue,
    MetricDirection,
    ModelEvaluationResult,
    PooledEvaluationKey,
    PooledEvaluationResult,
)
from .metrics.classification import ClassifierMetricEvaluator
from .metrics.quantile import QuantileMetricEvaluator
from .metrics.ranking import RankingMetricEvaluator
from .oof import OOFAssembler, OOFAssemblyResult, OutOfFoldPredictionLabels


class _AlignmentEngine(Protocol):
    def align(
        self,
        key: EvaluationKey,
        prediction_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
    ) -> PredictionLabelAlignmentResult: ...


class _FamilyEvaluator(Protocol):
    def evaluate(
        self,
        observations: AlignedPredictionLabels | OutOfFoldPredictionLabels,
    ) -> EvaluationMetricSet: ...


class _OOFEngine(Protocol):
    def assemble_all(
        self,
        alignments: Sequence[AlignedPredictionLabels],
    ) -> Mapping[PooledEvaluationKey, OOFAssemblyResult]: ...


@dataclass(frozen=True, slots=True)
class CombinedForecastEvaluationResult:
    """DataFrame-free family metrics with exact model and target lineage."""

    inputs: EvaluationInputBundle
    model_results: tuple[ModelEvaluationResult, ...]
    pooled_results: tuple[PooledEvaluationResult, ...]
    failures: tuple[EvaluationFailure, ...] = ()
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, EvaluationInputBundle):
            raise TypeError("inputs must be EvaluationInputBundle.")
        model_results = tuple(self.model_results)
        pooled_results = tuple(self.pooled_results)
        failures = tuple(self.failures)
        if any(not isinstance(value, ModelEvaluationResult) for value in model_results):
            raise TypeError("model_results contain invalid values.")
        if any(
            not isinstance(value, PooledEvaluationResult) for value in pooled_results
        ):
            raise TypeError("pooled_results contain invalid values.")
        if any(not isinstance(value, EvaluationFailure) for value in failures):
            raise TypeError("failures contain invalid values.")
        model_results = tuple(
            sorted(
                model_results,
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
        result_keys = {value.key for value in model_results}
        failure_keys = {value.key for value in failures}
        if (
            len(result_keys) != len(model_results)
            or len(failure_keys) != len(failures)
            or result_keys.intersection(failure_keys)
        ):
            raise ValueError("Combined result and failure keys must be unique.")
        trained = {value.key: value for value in self.inputs.trained_references}
        expected = {
            EvaluationKey(model_key, partition)
            for model_key in trained
            for partition in self.inputs.partitions
        }
        if result_keys | failure_keys != expected:
            raise ValueError(
                "Combined evaluation must cover every model and partition."
            )
        for result in model_results:
            source = trained[result.key.model_key]
            if (
                result.model_reference != source.model_reference
                or result.prediction_reference != source.prediction_reference
                or result.dataset_reference != source.dataset_reference
                or result.target_reference != self.inputs.target_reference
            ):
                raise ArtifactContractError(
                    "Combined model results differ from their input lineage."
                )
        pooled_results = tuple(sorted(pooled_results, key=lambda value: value.key.name))
        if len({value.key for value in pooled_results}) != len(pooled_results):
            raise ValueError("pooled_results cannot contain duplicate identities.")
        available_results = {value.key: value for value in model_results}
        if any(
            source.key not in available_results
            or available_results[source.key] != source
            for pooled in pooled_results
            for source in pooled.source_results
        ):
            raise ArtifactContractError(
                "Pooled results must reference successful combined fold results."
            )
        object.__setattr__(self, "model_results", model_results)
        object.__setattr__(self, "pooled_results", pooled_results)
        object.__setattr__(self, "failures", failures)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "inputs": self.inputs.data_fingerprint,
                    "models": tuple(value.data_fingerprint for value in model_results),
                    "pooled": tuple(value.data_fingerprint for value in pooled_results),
                    "failures": tuple(
                        (
                            value.key.data_fingerprint,
                            value.error_type,
                            value.message,
                        )
                        for value in failures
                    ),
                }
            ),
        )

    @property
    def metrics_by_key(self) -> Mapping[EvaluationKey, EvaluationMetricSet]:
        """Return immutable fold metric lookup without retaining aligned frames."""
        return MappingProxyType(
            {value.key: value.metrics for value in self.model_results}
        )

    @property
    def pooled_metrics_by_key(
        self,
    ) -> Mapping[PooledEvaluationKey, EvaluationMetricSet]:
        """Return immutable pooled metric lookup."""
        return MappingProxyType(
            {value.key: value.metrics for value in self.pooled_results}
        )


@dataclass(frozen=True, slots=True)
class CombinedForecastEvaluationContext:
    """Ephemeral observations retained only while coordinating evaluation."""

    result: CombinedForecastEvaluationResult
    fold_observations: tuple[AlignedPredictionLabels, ...]
    pooled_observations: tuple[OutOfFoldPredictionLabels, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.result, CombinedForecastEvaluationResult):
            raise TypeError("result must be CombinedForecastEvaluationResult.")
        folds = tuple(self.fold_observations)
        pooled = tuple(self.pooled_observations)
        if any(not isinstance(value, AlignedPredictionLabels) for value in folds):
            raise TypeError("fold_observations contain invalid values.")
        if any(not isinstance(value, OutOfFoldPredictionLabels) for value in pooled):
            raise TypeError("pooled_observations contain invalid values.")
        successful_keys = {value.key for value in self.result.model_results}
        pooled_keys = {value.key for value in self.result.pooled_results}
        if (
            {value.key for value in folds} != successful_keys
            or {value.key for value in pooled} != pooled_keys
            or len(folds) != len(successful_keys)
            or len(pooled) != len(pooled_keys)
        ):
            raise ArtifactContractError(
                "Ephemeral observations differ from combined evaluation coverage."
            )
        object.__setattr__(
            self,
            "fold_observations",
            tuple(sorted(folds, key=lambda value: value.key)),
        )
        object.__setattr__(
            self,
            "pooled_observations",
            tuple(sorted(pooled, key=lambda value: value.key.name)),
        )


class CombinedForecastEvaluator:
    """Evaluate complete Stage A and Stage B prediction coverage in one run."""

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        aligner: _AlignmentEngine | None = None,
        oof_assembler: _OOFEngine | None = None,
        quantile_evaluator: _FamilyEvaluator | None = None,
        classifier_evaluator: _FamilyEvaluator | None = None,
        ranking_evaluator: _FamilyEvaluator | None = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.aligner = aligner or PredictionLabelAligner(paths)
        self.oof_assembler = oof_assembler or OOFAssembler(self.config.oof)
        self.evaluators: Mapping[ModelFamily, _FamilyEvaluator] = MappingProxyType(
            {
                ModelFamily.QUANTILE: (
                    quantile_evaluator or QuantileMetricEvaluator(self.config)
                ),
                ModelFamily.CLASSIFICATION: (
                    classifier_evaluator or ClassifierMetricEvaluator(self.config)
                ),
                ModelFamily.RANKING: (
                    ranking_evaluator or RankingMetricEvaluator(self.config)
                ),
            }
        )
        if not callable(getattr(self.aligner, "align", None)):
            raise TypeError("aligner must provide align().")
        if not callable(getattr(self.oof_assembler, "assemble_all", None)):
            raise TypeError("oof_assembler must provide assemble_all().")
        if any(
            not callable(getattr(value, "evaluate", None))
            for value in self.evaluators.values()
        ):
            raise TypeError("Every family evaluator must provide evaluate().")

    def evaluate(
        self,
        inputs: EvaluationInputBundle,
    ) -> CombinedForecastEvaluationResult:
        """Align, evaluate, pool, and audit every configured model partition."""
        return self.evaluate_context(inputs).result

    def evaluate_context(
        self,
        inputs: EvaluationInputBundle,
    ) -> CombinedForecastEvaluationContext:
        """Evaluate while retaining observations for immediate downstream diagnostics."""
        if not isinstance(inputs, EvaluationInputBundle):
            raise TypeError("inputs must be EvaluationInputBundle.")
        expected_configuration = configuration_fingerprint(self.config)
        if inputs.configuration_fingerprint != expected_configuration:
            raise ArtifactContractError(
                "Evaluation input configuration differs from the evaluator policy."
            )
        alignments: list[AlignedPredictionLabels] = []
        model_results: list[ModelEvaluationResult] = []
        failures: list[EvaluationFailure] = []
        for source in tracked(inputs.trained_references, "model alignment and fold metrics"):
            for partition in inputs.partitions:
                key = EvaluationKey(source.key, partition)
                phase("current model partition", message=key.name)
                try:
                    result = self.aligner.align(
                        key,
                        source.prediction_reference,
                        inputs.target_reference,
                    )
                    if not isinstance(result, PredictionLabelAlignmentResult):
                        raise ArtifactContractError(
                            "Alignment engine returned an invalid result."
                        )
                    alignment = result.aligned
                    if (
                        alignment.key != key
                        or alignment.prediction_reference != source.prediction_reference
                        or alignment.target_reference != inputs.target_reference
                    ):
                        raise ArtifactContractError(
                            "Aligned observations differ from requested lineage."
                        )
                    metrics = self.evaluators[source.key.family].evaluate(alignment)
                    if not isinstance(metrics, EvaluationMetricSet):
                        raise ArtifactContractError(
                            "Family evaluator returned an invalid metric set."
                        )
                    model_results.append(
                        self._model_result(inputs, source, key, metrics)
                    )
                    alignments.append(alignment)
                except Exception as error:
                    if self.config.error_policy == "raise":
                        raise
                    failures.append(
                        EvaluationFailure(
                            key=key,
                            error_type=type(error).__name__,
                            message=str(error) or repr(error),
                        )
                    )
        self._validate_successful_coverage(alignments, inputs)
        phase("assembling collision-checked OOF observations")
        assemblies = (
            self.oof_assembler.assemble_all(alignments)
            if self.config.evaluate_pooled and alignments
            else {}
        )
        pooled_results = self._evaluate_pooled(
            assemblies,
            alignments,
            model_results,
        )
        result = CombinedForecastEvaluationResult(
            inputs=inputs,
            model_results=tuple(model_results),
            pooled_results=pooled_results,
            failures=tuple(failures),
        )
        return CombinedForecastEvaluationContext(
            result=result,
            fold_observations=tuple(alignments),
            pooled_observations=tuple(
                value.oof
                for _, value in sorted(
                    assemblies.items(),
                    key=lambda item: item[0].name,
                )
            ),
        )

    @staticmethod
    def _model_result(
        inputs: EvaluationInputBundle,
        source: TrainedModelReference,
        key: EvaluationKey,
        metrics: EvaluationMetricSet,
    ) -> ModelEvaluationResult:
        if metrics.key != key:
            raise ArtifactContractError(
                "Family metrics differ from their evaluation identity."
            )
        return ModelEvaluationResult(
            key=key,
            metrics=metrics,
            model_reference=source.model_reference,
            prediction_reference=source.prediction_reference,
            dataset_reference=source.dataset_reference,
            target_reference=inputs.target_reference,
        )

    def _evaluate_pooled(
        self,
        assembled: Mapping[PooledEvaluationKey, OOFAssemblyResult],
        alignments: Sequence[AlignedPredictionLabels],
        model_results: Sequence[ModelEvaluationResult],
    ) -> tuple[PooledEvaluationResult, ...]:
        by_key = {value.key: value for value in model_results}
        pooled: list[PooledEvaluationResult] = []
        for _, assembly in tracked(sorted(
            assembled.items(),
            key=lambda item: item[0].name,
        ), "pooled family metrics"):
            oof = assembly.oof
            metrics = self.evaluators[oof.key.family].evaluate(oof)
            if not isinstance(metrics, EvaluationMetricSet) or metrics.key != oof.key:
                raise ArtifactContractError(
                    "Pooled family evaluator returned inconsistent metrics."
                )
            metrics = replace(metrics, metrics={
                **metrics.metrics,
                "oof_dropped_overlap_rows": MetricValue(
                    "oof_dropped_overlap_rows", float(oof.report.dropped_overlap_rows),
                    MetricDirection.DIAGNOSTIC, 0,
                ),
            })
            source_results = tuple(
                by_key[alignment.key]
                for alignment in alignments
                if self._belongs_to_pool(alignment, oof.key)
            )
            pooled.append(
                PooledEvaluationResult(
                    key=oof.key,
                    metrics=metrics,
                    source_results=source_results,
                )
            )
        return tuple(pooled)

    @staticmethod
    def _belongs_to_pool(
        alignment: AlignedPredictionLabels,
        key: PooledEvaluationKey,
    ) -> bool:
        model_key = alignment.key.model_key
        return (
            model_key.family is key.family
            and model_key.target_name == key.target_name
            and model_key.horizon == key.horizon
            and alignment.key.partition is key.partition
            and model_key.fold_id in key.fold_ids
            and model_key.quantiles == key.quantiles
        )

    def _validate_successful_coverage(
        self,
        alignments: Sequence[AlignedPredictionLabels],
        inputs: EvaluationInputBundle,
    ) -> None:
        if not alignments:
            return
        first = alignments[0]
        if any(
            value.target_reference != first.target_reference for value in alignments[1:]
        ):
            raise ArtifactContractError(
                "Combined evaluation mixes target artifact generations."
            )
        if any(value.target_config != first.target_config for value in alignments[1:]):
            raise ArtifactContractError(
                "Combined evaluation mixes target configurations."
            )
        if (
            configuration_fingerprint(first.target_config)
            != inputs.training_run.target_configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Evaluation target configuration differs from training lineage."
            )
        if self.config.error_policy == "collect":
            return
        schema = TargetNameSchema(first.target_config)
        observed_horizons = tuple(
            sorted({value.key.model_key.horizon for value in alignments})
        )
        if observed_horizons != first.target_config.horizons:
            raise ArtifactContractError(
                "Combined evaluation requires every configured target horizon."
            )
        expected_quantiles = self.config.quantile.quantiles
        grouped: dict[tuple[int, int, object], list[ModelKey]] = {}
        for alignment in alignments:
            key = alignment.key
            grouped.setdefault(
                (key.model_key.horizon, key.model_key.fold_id, key.partition),
                [],
            ).append(key.model_key)
        for (horizon, _, _), model_keys in grouped.items():
            columns = schema.for_horizon(horizon)
            routes = {(value.family, value.target_name): value for value in model_keys}
            expected_routes = set(expected_evaluation_routes(first.target_config, horizon))
            if len(routes) != len(model_keys) or set(routes) != expected_routes:
                missing = sorted(
                    f"{family.value}:{target}"
                    for family, target in expected_routes.difference(routes)
                )
                extra = sorted(
                    f"{family.value}:{target}"
                    for family, target in set(routes).difference(expected_routes)
                )
                raise ArtifactContractError(
                    "Combined evaluation requires complete target-schema coverage "
                    "for every horizon, fold, and partition; "
                    f"schema_version={schema.version!r}, missing={missing}, "
                    f"extra={extra}."
                )
            if any(
                routes[(ModelFamily.QUANTILE, target)].quantiles != expected_quantiles
                for target in columns.quantile_regression
            ):
                raise ArtifactContractError(
                    "Combined quantile identities differ from EvaluationConfig."
                )


def expected_evaluation_routes(
    target_config: TargetConfig,
    horizon: int,
) -> tuple[tuple[ModelFamily, str], ...]:
    """Return the complete Stage-A/Stage-B route contract for one horizon.

    The target schema is the authority for evaluation coverage.  In particular,
    schema v3 returns exactly two quantile targets (maximum return and maximum
    adverse excursion), two binary targets, and one relevance ranking target;
    removed pre-peak-drawdown and time-to-peak routes cannot be supplied by
    accident or silently treated as required coverage.
    """
    if not isinstance(target_config, TargetConfig):
        raise TypeError("target_config must be TargetConfig.")
    schema = TargetNameSchema(target_config)
    columns = schema.for_horizon(horizon)
    return tuple(
        [
            *(
                (ModelFamily.QUANTILE, value)
                for value in columns.quantile_regression
            ),
            *(
                (ModelFamily.CLASSIFICATION, value)
                for value in columns.classification
            ),
            (ModelFamily.RANKING, TARGET_RELEVANCE),
        ]
    )


__all__ = [
    "CombinedForecastEvaluationContext",
    "CombinedForecastEvaluationResult",
    "CombinedForecastEvaluator",
    "expected_evaluation_routes",
]
