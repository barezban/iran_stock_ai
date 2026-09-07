"""Deterministic production parameters from accepted walk-forward evidence.

The selector treats the locked test partition only as an eligibility gate.  A
parameter candidate is scored from the inner temporal search embedded in each
completed fold model, or (for models trained without search) from that fold's
validation metric.  Test metrics are deliberately absent from every selection
method in this module.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeAlias

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint

from src.models.configuration import (
    ClassifierModelConfig,
    JointQuantileModelConfig,
    RankingModelConfig,
)
from src.models.contracts import ModelFamily
from src.models.coordinator import TrainedModelReference
from src.models.persistence import (
    FoldTrainingEvidence,
    ModelArtifactReader,
    ParameterSelectionSource,
)
from src.models.predictions import PredictionPartition
from src.models.search import SearchDirection
from .configuration import ProductionRefitConfig
from .contracts import ProductionModelKey, SelectedParameterSet

if TYPE_CHECKING:
    from src.evaluation import (
        EvaluationRun,
        EvaluationRunReference,
        ModelEvaluationResult,
    )


_FamilyConfig: TypeAlias = (
    JointQuantileModelConfig | ClassifierModelConfig | RankingModelConfig
)


class _EvaluationReader(Protocol):
    def read(self, reference: EvaluationRunReference) -> object: ...


class _EvidenceReader(Protocol):
    def read_training_evidence(
        self,
        reference: ArtifactReference,
    ) -> FoldTrainingEvidence: ...


@dataclass(frozen=True, slots=True)
class _CompletedFold:
    """One validated fold model and its validation-only selection metric."""

    reference: TrainedModelReference
    evidence: FoldTrainingEvidence
    validation_metric: float

    @property
    def fold_id(self) -> int:
        return self.reference.key.fold_id


@dataclass(slots=True)
class _CandidateScores:
    """Mutable local accumulator; never crosses the public API boundary."""

    parameters: dict[str, object]
    scores: list[float]
    deviations: list[float]
    fold_ids: set[int]


class ProductionParameterSelector:
    """Freeze one parameter set for every production family/target/horizon.

    The public result is a tuple of immutable :class:`SelectedParameterSet`
    values.  Each result carries all contributing fold model references and a
    deterministic data fingerprint, so downstream refit artifacts can bind to
    the exact evidence used here.
    """

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        evaluation_reader: _EvaluationReader | None = None,
        evidence_reader: _EvidenceReader | None = None,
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
        self.evidence_reader = evidence_reader or ModelArtifactReader(paths)

    def select_all(
        self,
        evaluation_reference: EvaluationRunReference,
    ) -> tuple[SelectedParameterSet, ...]:
        """Select complete production parameters from one accepted evaluation."""
        groups = self._validated_groups(evaluation_reference)
        return tuple(
            self._select_group(key, groups[key])
            for key in self.config.expected_model_keys()
        )

    def validate_completed_fold_coverage(
        self,
        evaluation_reference: EvaluationRunReference,
    ) -> None:
        """Fail unless accepted fold evidence exactly covers every production key."""
        self._validated_groups(evaluation_reference)

    def select(
        self,
        evaluation_reference: EvaluationRunReference,
        key: ProductionModelKey,
    ) -> SelectedParameterSet:
        """Return one key from a coverage-complete deterministic selection run."""
        if not isinstance(key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        results = self.select_all(evaluation_reference)
        try:
            return next(value for value in results if value.key == key)
        except StopIteration as error:  # pragma: no cover - coverage checked above
            raise ArtifactContractError(
                f"Accepted evaluation contains no evidence for {key.name}."
            ) from error

    def _validated_groups(
        self,
        evaluation_reference: EvaluationRunReference,
    ) -> dict[ProductionModelKey, tuple[_CompletedFold, ...]]:
        run = self._accepted_run(evaluation_reference)
        groups = self._completed_groups(run)
        self._validate_complete_coverage(groups)
        return groups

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
        if not isinstance(run, EvaluationRun):
            raise ArtifactContractError(
                "Evaluation reader returned no validated EvaluationRun."
            )
        candidate = run.candidate_acceptance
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
                "Production parameter selection requires a failure-free final "
                "accepted validation/test evaluation."
            )
        training = run.inputs.training_run
        if (
            training.model_configuration_fingerprint
            != configuration_fingerprint(self.config.model)
            or training.target_configuration_fingerprint
            != configuration_fingerprint(self.config.target)
        ):
            raise ArtifactContractError(
                "Accepted evaluation was produced by a different model or target "
                "configuration."
            )
        return run

    def _completed_groups(
        self,
        run: EvaluationRun,
    ) -> dict[ProductionModelKey, tuple[_CompletedFold, ...]]:
        validation = {
            value.key.model_key: value
            for value in run.model_results
            if value.key.partition is PredictionPartition.VALIDATION
        }
        groups: dict[ProductionModelKey, list[_CompletedFold]] = defaultdict(list)
        for reference in run.inputs.trained_references:
            key = self._production_key(reference)
            result = validation.get(reference.key)
            if result is None:
                raise ArtifactContractError(
                    f"Completed fold {reference.key.name} has no validation result."
                )
            evidence = self.evidence_reader.read_training_evidence(
                reference.model_reference
            )
            self._validate_evidence(reference, evidence, key)
            groups[key].append(
                _CompletedFold(
                    reference=reference,
                    evidence=evidence,
                    validation_metric=self._validation_metric(result, key.family),
                )
            )
        return {
            key: tuple(sorted(values, key=lambda value: value.fold_id))
            for key, values in groups.items()
        }

    def _validate_complete_coverage(
        self,
        groups: Mapping[ProductionModelKey, Sequence[_CompletedFold]],
    ) -> None:
        expected_keys = set(self.config.expected_model_keys())
        observed_keys = set(groups)
        if observed_keys != expected_keys:
            missing = sorted(value.name for value in expected_keys - observed_keys)
            extra = sorted(value.name for value in observed_keys - expected_keys)
            raise ArtifactContractError(
                "Accepted evaluation has incomplete production-model coverage; "
                f"missing={missing}, extra={extra}."
            )
        minimum = self.config.parameter_selection.minimum_completed_folds
        for horizon in self.config.horizons:
            horizon_keys = tuple(
                key for key in self.config.expected_model_keys() if key.horizon == horizon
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
                        "contiguous completed folds starting at zero."
                    )
                if expected_folds is None:
                    expected_folds = folds
                elif folds != expected_folds:
                    raise ArtifactContractError(
                        f"Horizon {horizon} does not have identical completed folds "
                        "for every family and target."
                    )

    def _select_group(
        self,
        key: ProductionModelKey,
        folds: Sequence[_CompletedFold],
    ) -> SelectedParameterSet:
        sources = {value.evidence.selection_source for value in folds}
        if len(sources) != 1:
            raise ArtifactContractError(
                f"{key.name} mixes temporal-search and default fold evidence."
            )
        source = next(iter(sources))
        if source is ParameterSelectionSource.TEMPORAL_SEARCH:
            parameters, selection_metric = self._select_inner_search(key, folds)
        else:
            parameters, selection_metric = self._select_validation(key, folds)
        parameters.pop("early_stopping_rounds", None)
        parameters["n_estimators"] = self._fixed_n_estimators(folds)
        return SelectedParameterSet(
            key=key,
            parameters=parameters,
            source_model_references=tuple(
                value.reference.model_reference for value in folds
            ),
            source_fold_ids=tuple(value.fold_id for value in folds),
            selection_metric=selection_metric,
            configuration_fingerprint=configuration_fingerprint(
                self.config.parameter_selection
            ),
        )

    def _select_inner_search(
        self,
        key: ProductionModelKey,
        folds: Sequence[_CompletedFold],
    ) -> tuple[dict[str, object], str]:
        expected_direction, expected_objective = self._inner_objective(key.family)
        expected_search_config = configuration_fingerprint(
            self.config.model.hyperparameter_search
        )
        candidates: dict[str, _CandidateScores] = {}
        for fold in folds:
            search = fold.evidence.temporal_search
            if search is None:  # guarded by FoldTrainingEvidence, retained defensively
                raise ArtifactContractError("Temporal-search evidence is missing.")
            if (
                search.direction is not expected_direction
                or search.objective_name != expected_objective
                or search.search_configuration_fingerprint
                != expected_search_config
            ):
                raise ArtifactContractError(
                    f"{key.name} contains incompatible inner-search objectives."
                )
            seen: set[str] = set()
            for trial in search.trials:
                identity = trial.candidate_fingerprint
                if identity in seen:
                    raise ArtifactContractError(
                        "An inner search contains duplicate parameter candidates."
                    )
                seen.add(identity)
                candidate = candidates.get(identity)
                if candidate is None:
                    candidate = _CandidateScores(
                        parameters=dict(trial.parameters),
                        scores=[],
                        deviations=[],
                        fold_ids=set(),
                    )
                    candidates[identity] = candidate
                elif candidate.parameters != dict(trial.parameters):
                    raise ArtifactContractError(
                        "Inner-search candidate fingerprint collision detected."
                    )
                candidate.scores.append(trial.mean_score)
                candidate.deviations.append(trial.score_std)
                candidate.fold_ids.add(fold.fold_id)
        if not candidates:  # pragma: no cover - search result contract prevents this
            raise ArtifactContractError("No successful inner-search candidate exists.")
        winner_id, winner = min(
            candidates.items(),
            key=lambda item: self._candidate_order(
                item[0],
                item[1],
                expected_direction,
            ),
        )
        del winner_id
        parameters = self._family_parameters(key.family)
        parameters.update(winner.parameters)
        return parameters, f"inner_{expected_objective}"

    @staticmethod
    def _candidate_order(
        identity: str,
        candidate: _CandidateScores,
        direction: SearchDirection,
    ) -> tuple[float, float, float, str]:
        mean = statistics.fmean(candidate.scores)
        deviation = statistics.fmean(candidate.deviations)
        objective = mean if direction is SearchDirection.MINIMIZE else -mean
        return (-float(len(candidate.fold_ids)), objective, deviation, identity)

    def _select_validation(
        self,
        key: ProductionModelKey,
        folds: Sequence[_CompletedFold],
    ) -> tuple[dict[str, object], str]:
        direction = self._validation_direction(key.family)
        candidates: dict[str, _CandidateScores] = {}
        for fold in folds:
            parameters = dict(fold.evidence.selected_parameters)
            parameters.pop("n_estimators", None)
            parameters.pop("early_stopping_rounds", None)
            identity = fingerprint(parameters)
            candidate = candidates.get(identity)
            if candidate is None:
                candidate = _CandidateScores(parameters, [], [], set())
                candidates[identity] = candidate
            candidate.scores.append(fold.validation_metric)
            candidate.deviations.append(0.0)
            candidate.fold_ids.add(fold.fold_id)
        winner = min(
            candidates.items(),
            key=lambda item: self._candidate_order(item[0], item[1], direction),
        )[1]
        metric = self.config.parameter_selection.validation_metrics[key.family.value]
        return dict(winner.parameters), metric

    def _fixed_n_estimators(self, folds: Sequence[_CompletedFold]) -> int:
        values: list[tuple[int, int]] = []
        for fold in folds:
            best = fold.evidence.fit_report.best_iteration
            if best is None:
                raise ArtifactContractError(
                    "Every completed fold must expose best_iteration before "
                    "production refitting."
                )
            # XGBoost best_iteration is zero-based; n_estimators is a count.
            values.append((fold.fold_id, best + 1))
        policy = self.config.parameter_selection
        if (
            policy.best_iteration_aggregation == "median"
            or policy.fold_recency_decay == 0.0
        ):
            aggregate = float(statistics.median(value for _, value in values))
        else:
            aggregate = self._recency_weighted_median(
                values,
                decay=policy.fold_recency_decay,
            )
        return max(1, int(math.floor(aggregate + 0.5)))

    @staticmethod
    def _recency_weighted_median(
        values: Sequence[tuple[int, int]],
        *,
        decay: float,
    ) -> float:
        latest = max(fold_id for fold_id, _ in values)
        weighted = sorted(
            (
                value,
                math.exp(-decay * (latest - fold_id)),
                fold_id,
            )
            for fold_id, value in values
        )
        threshold = math.fsum(weight for _, weight, _ in weighted) / 2.0
        cumulative = 0.0
        for index, (value, weight, _) in enumerate(weighted):
            cumulative += weight
            if cumulative > threshold:
                return float(value)
            if math.isclose(cumulative, threshold) and index + 1 < len(weighted):
                return (value + weighted[index + 1][0]) / 2.0
        return float(weighted[-1][0])  # pragma: no cover - numerical fallback

    def _validation_metric(
        self,
        result: ModelEvaluationResult,
        family: ModelFamily,
    ) -> float:
        metric_name = self.config.parameter_selection.validation_metrics[family.value]
        try:
            metric = result.metrics.metrics[metric_name]
        except KeyError as error:
            raise ArtifactContractError(
                f"Validation evaluation has no configured {family.value} metric "
                f"{metric_name!r}."
            ) from error
        expected = self._validation_direction(family)
        if (
            metric.value is None
            or not math.isfinite(metric.value)
            or metric.direction.value != expected.value
        ):
            raise ArtifactContractError(
                f"Validation metric {metric_name!r} is undefined or has the wrong "
                f"direction for {family.value}."
            )
        return float(metric.value)

    def _validate_evidence(
        self,
        reference: TrainedModelReference,
        evidence: FoldTrainingEvidence,
        key: ProductionModelKey,
    ) -> None:
        family_config = self._family_config(key.family)
        if (
            evidence.key != reference.key
            or evidence.data_fingerprint
            != reference.training_evidence_fingerprint
            or evidence.selected_parameters_fingerprint
            != reference.estimator_parameters_fingerprint
            or evidence.search_result_fingerprint
            != reference.search_result_fingerprint
            or evidence.configuration_fingerprint
            != configuration_fingerprint(family_config)
        ):
            raise ArtifactContractError(
                f"Completed fold evidence differs from {reference.key.name}."
            )

    def _production_key(
        self,
        reference: TrainedModelReference,
    ) -> ProductionModelKey:
        key = reference.key
        return ProductionModelKey(
            family=key.family,
            target_name=key.target_name,
            horizon=key.horizon,
            backend=key.backend,
            quantiles=key.quantiles,
        )

    def _family_config(self, family: ModelFamily) -> _FamilyConfig:
        if family is ModelFamily.QUANTILE:
            return self.config.model.quantile
        if family is ModelFamily.CLASSIFICATION:
            return self.config.model.classifier
        if family is ModelFamily.RANKING:
            return self.config.model.ranking
        raise ValueError(f"Unsupported model family: {family!r}.")

    def _family_parameters(self, family: ModelFamily) -> dict[str, object]:
        return self._family_config(family).estimator_parameters()

    @staticmethod
    def _inner_objective(
        family: ModelFamily,
    ) -> tuple[SearchDirection, str]:
        if family is ModelFamily.QUANTILE:
            return SearchDirection.MINIMIZE, "mean_pinball_loss"
        if family is ModelFamily.CLASSIFICATION:
            return SearchDirection.MINIMIZE, "raw_log_loss"
        return SearchDirection.MAXIMIZE, "ndcg_at_k"

    @staticmethod
    def _validation_direction(family: ModelFamily) -> SearchDirection:
        return (
            SearchDirection.MAXIMIZE
            if family is ModelFamily.RANKING
            else SearchDirection.MINIMIZE
        )


__all__ = ["ProductionParameterSelector"]
