"""Unified orchestration for fold-independent production model refitting.

The coordinator consumes explicit, checksum-verifiable historical evidence and
canonical feature/target generations.  It returns only lightweight artifact
references.  Promotion is opt-in so candidate construction and activation stay
separate control-plane operations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.targets import TARGET_RELEVANCE_GRADE, TargetDatasetReference
from src.utils.progress import (
    NullProgressReporter,
    ProgressEvent,
    ProgressReporter,
    ProgressStatus,
)

from src.models.contracts import ModelFamily
from src.refit.calibration_split import (
    TemporalCalibrationSplit,
    TemporalClassifierCalibrationSplitter,
)
from src.refit.configuration import ProductionRefitConfig
from src.refit.contracts import (
    FrozenFeatureSchema,
    ProductionModelKey,
    ProductionRefitKey,
    ProductionRefitPlan,
    ProductionRefitRun,
    ProductionTrainingSpec,
    SelectedParameterSet,
)
from src.refit.feature_schema_selection import ProductionFeatureSchemaSelector
from src.refit.observations import (
    ProductionObservationBuildResult,
    ProductionObservationSet,
    ProductionRefitObservationBuilder,
)
from src.refit.parameter_selection import ProductionParameterSelector
from src.refit.persistence import ProductionModelArtifactReader
from src.refit.training import ProductionEstimatorRefitter
from src.refit.training_contracts import ProductionModelFitResult

if TYPE_CHECKING:
    from src.backtest import BacktestRunReference
    from src.evaluation import EvaluationRunReference

    from src.registry import (
        ChampionReference,
        ProductionCandidateAcceptanceResult,
        ProductionModelBundleReference,
    )


PRODUCTION_REFIT_PHASE_ORDER = (
    "evidence_validation",
    "fold_model_coverage",
    "parameter_selection",
    "feature_schema_freeze",
    "mature_observations",
    "classifier_calibration_partitions",
    "quantile_refit",
    "classifier_refit",
    "ranking_refit",
    "production_model_persistence",
    "candidate_bundle_persistence",
    "promotion_gates",
)
PRODUCTION_REFIT_OPTIONAL_PHASE = "champion_promotion"


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    return value.strip()


def _as_of_date(value: pd.Timestamp | str) -> pd.Timestamp:
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError("as_of_date must be a normalized timezone-naive date.")
    return result


def _progress_error_message(error: Exception) -> str:
    """Return a bounded single-line diagnostic accepted by ProgressEvent."""
    detail = " ".join(str(error).split())
    return f"{type(error).__name__}: {detail}"[:500]


@dataclass(frozen=True, slots=True)
class ProductionPromotionRequest:
    """Explicit opt-in instructions for activating a completed candidate."""

    expected_champion: ChampionReference | None
    operator: str
    reason: str

    def __post_init__(self) -> None:
        from src.registry import ChampionReference

        if self.expected_champion is not None and not isinstance(
            self.expected_champion, ChampionReference
        ):
            raise TypeError("expected_champion must be ChampionReference or None.")
        object.__setattr__(self, "operator", _text(self.operator, "operator"))
        object.__setattr__(self, "reason", _text(self.reason, "reason"))


@dataclass(frozen=True, slots=True)
class ProductionRefitRequest:
    """Explicit immutable inputs for one production candidate generation."""

    as_of_date: pd.Timestamp | str
    feature_reference: ArtifactReference
    target_reference: TargetDatasetReference
    evaluation_reference: EvaluationRunReference
    backtest_references: tuple[BacktestRunReference, ...]
    promotion: ProductionPromotionRequest | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        from src.backtest import BacktestRunReference
        from src.evaluation import AcceptanceStatus, EvaluationRunReference

        date = _as_of_date(self.as_of_date)
        feature = self.feature_reference
        target = self.target_reference
        evaluation = self.evaluation_reference
        backtests = tuple(self.backtest_references)
        if (
            not isinstance(feature, ArtifactReference)
            or feature.stage is not ArtifactStage.FEATURES
            or feature.name != CROSS_SECTIONAL_ARTIFACT_NAME
        ):
            raise ValueError(
                "feature_reference must identify the canonical cross-sectional artifact."
            )
        if not isinstance(target, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        if (
            not isinstance(evaluation, EvaluationRunReference)
            or evaluation.acceptance_status is not AcceptanceStatus.PASS
        ):
            raise ArtifactContractError(
                "evaluation_reference must identify a passed evaluation."
            )
        if (
            not backtests
            or any(not isinstance(value, BacktestRunReference) for value in backtests)
            or len({value.reference.artifact_id for value in backtests})
            != len(backtests)
        ):
            raise ArtifactContractError(
                "backtest_references must contain unique canonical references."
            )
        if self.promotion is not None and not isinstance(
            self.promotion, ProductionPromotionRequest
        ):
            raise TypeError("promotion must be ProductionPromotionRequest or None.")
        backtests = tuple(
            sorted(backtests, key=lambda value: value.key.data_fingerprint)
        )
        object.__setattr__(self, "as_of_date", date)
        object.__setattr__(self, "backtest_references", backtests)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "as_of_date": date,
                    "feature": feature.artifact_id,
                    "target": target.dataset_id,
                    "evaluation": evaluation.reference.artifact_id,
                    "evaluation_fingerprint": evaluation.evaluation_fingerprint,
                    "backtests": tuple(
                        (value.reference.artifact_id, value.backtest_fingerprint)
                        for value in backtests
                    ),
                    "promotion": (
                        {
                            "expected": (
                                self.promotion.expected_champion.data_fingerprint
                                if self.promotion.expected_champion is not None
                                else None
                            ),
                            "operator": self.promotion.operator,
                            "reason": self.promotion.reason,
                        }
                        if self.promotion is not None
                        else None
                    ),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionRefitCandidate:
    """DataFrame-free result of a complete candidate refit workflow."""

    run: ProductionRefitRun
    bundle_reference: ProductionModelBundleReference
    acceptance: ProductionCandidateAcceptanceResult
    completed_phases: tuple[str, ...]
    champion: ChampionReference | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        from src.registry import (
            ChampionReference,
            ProductionCandidateAcceptanceResult,
            ProductionModelBundleReference,
            RegistryDecisionStatus,
        )

        if not isinstance(self.run, ProductionRefitRun):
            raise TypeError("run must be ProductionRefitRun.")
        if not isinstance(self.bundle_reference, ProductionModelBundleReference):
            raise TypeError("bundle_reference must be ProductionModelBundleReference.")
        if not isinstance(self.acceptance, ProductionCandidateAcceptanceResult):
            raise TypeError("acceptance must be ProductionCandidateAcceptanceResult.")
        if self.acceptance.bundle_reference != self.bundle_reference:
            raise ArtifactContractError(
                "Candidate acceptance differs from the returned bundle."
            )
        if self.champion is not None and (
            not isinstance(self.champion, ChampionReference)
            or self.champion.bundle_reference != self.bundle_reference
        ):
            raise ArtifactContractError(
                "champion must activate the returned candidate bundle."
            )
        if self.champion is not None and (
            self.acceptance.decision.status is not RegistryDecisionStatus.APPROVED
        ):
            raise ArtifactContractError(
                "A promoted candidate requires an approved acceptance decision."
            )
        phases = tuple(self.completed_phases)
        expected = PRODUCTION_REFIT_PHASE_ORDER + (
            (PRODUCTION_REFIT_OPTIONAL_PHASE,) if self.champion is not None else ()
        )
        if phases != expected:
            raise ArtifactContractError(
                "completed_phases do not match the production refit workflow."
            )
        object.__setattr__(self, "completed_phases", phases)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "run": self.run.data_fingerprint,
                    "bundle": self.bundle_reference.data_fingerprint,
                    "acceptance": self.acceptance.data_fingerprint,
                    "champion": (
                        self.champion.data_fingerprint
                        if self.champion is not None
                        else None
                    ),
                    "phases": phases,
                }
            ),
        )


class ProductionModelRefitError(RuntimeError):
    """Failure annotated with the current phase and completed phase history."""

    def __init__(
        self,
        phase: str,
        completed_phases: tuple[str, ...],
        cause: Exception,
    ) -> None:
        super().__init__(f"Production refit failed during {phase}: {cause}")
        self.phase = phase
        self.completed_phases = completed_phases
        self.cause = cause


class _EvaluationReader(Protocol):
    def read(self, reference): ...


class _BacktestReader(Protocol):
    def read(self, reference): ...


class _BundleWriter(Protocol):
    def write(self, bundle): ...


class _AcceptanceGate(Protocol):
    def evaluate(self, reference, *, operator: str): ...


class _Promoter(Protocol):
    def promote(
        self,
        candidate,
        *,
        expected_champion,
        operator: str,
        reason: str,
        code_version: str,
    ): ...


class ProductionModelRefitCoordinator:
    """Build, validate, and optionally activate one production model bundle."""

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        evaluation_reader: _EvaluationReader | None = None,
        backtest_reader: _BacktestReader | None = None,
        parameter_selector: ProductionParameterSelector | None = None,
        feature_schema_selector: ProductionFeatureSchemaSelector | None = None,
        observation_builder: ProductionRefitObservationBuilder | None = None,
        calibration_splitter: TemporalClassifierCalibrationSplitter | None = None,
        estimator_refitter: ProductionEstimatorRefitter | None = None,
        model_reader: ProductionModelArtifactReader | None = None,
        bundle_writer: _BundleWriter | None = None,
        acceptance_gate: _AcceptanceGate | None = None,
        promoter: _Promoter | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.config = config or ProductionRefitConfig()
        if not isinstance(self.config, ProductionRefitConfig):
            raise TypeError("config must be ProductionRefitConfig.")
        self.paths = paths

        from src.backtest import BacktestArtifactReader
        from src.evaluation import EvaluationArtifactReader

        from src.registry import (
            ChampionPromoter,
            ProductionCandidateAcceptanceGate,
            ProductionModelBundleWriter,
        )

        self.evaluation_reader = evaluation_reader or EvaluationArtifactReader(paths)
        self.backtest_reader = backtest_reader or BacktestArtifactReader(paths)
        self.parameter_selector = parameter_selector or ProductionParameterSelector(
            self.config,
            paths,
            evaluation_reader=self.evaluation_reader,
        )
        self.feature_schema_selector = (
            feature_schema_selector
            or ProductionFeatureSchemaSelector(
                self.config,
                paths,
                evaluation_reader=self.evaluation_reader,
            )
        )
        self.observation_builder = (
            observation_builder
            or ProductionRefitObservationBuilder(
                self.config,
                paths,
            )
        )
        self.calibration_splitter = (
            calibration_splitter or TemporalClassifierCalibrationSplitter(self.config)
        )
        self.estimator_refitter = estimator_refitter or ProductionEstimatorRefitter(
            self.config,
            paths,
        )
        self.model_reader = model_reader or ProductionModelArtifactReader(paths)
        self.bundle_writer = bundle_writer or ProductionModelBundleWriter(paths)
        self.acceptance_gate = acceptance_gate or ProductionCandidateAcceptanceGate(
            paths=paths
        )
        self.promoter = promoter or ChampionPromoter(paths)
        self.progress = progress or NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.")
        self.last_result: ProductionRefitCandidate | None = None

    def run(
        self,
        request: ProductionRefitRequest,
        *,
        code_version: str,
    ) -> ProductionRefitCandidate:
        """Execute the ordered workflow and return references, never training frames."""
        if not isinstance(request, ProductionRefitRequest):
            raise TypeError("request must be ProductionRefitRequest.")
        code = _text(code_version, "code_version")
        completed: list[str] = []
        phases = PRODUCTION_REFIT_PHASE_ORDER + (
            (PRODUCTION_REFIT_OPTIONAL_PHASE,) if request.promotion is not None else ()
        )
        run_id = uuid4().hex
        started = monotonic()
        self.progress.report(
            ProgressEvent(
                run_id=run_id,
                stage="production_refit",
                task_id="workflow",
                status=ProgressStatus.STARTED,
                completed=0,
                total=len(phases),
                unit="phases",
                operation=phases[0],
            )
        )

        def complete_phase(phase: str) -> None:
            completed.append(phase)
            done = len(completed)
            status = (
                ProgressStatus.COMPLETED
                if done == len(phases)
                else ProgressStatus.RUNNING
            )
            operation = phase if status is ProgressStatus.COMPLETED else phases[done]
            self.progress.report(
                ProgressEvent(
                    run_id=run_id,
                    stage="production_refit",
                    task_id="workflow",
                    status=status,
                    completed=done,
                    total=len(phases),
                    unit="phases",
                    operation=operation,
                    message=f"completed={phase}",
                    elapsed_seconds=monotonic() - started,
                )
            )

        observation_by_key: dict[ProductionModelKey, ProductionObservationSet] = {}
        calibration_by_key: dict[ProductionModelKey, TemporalCalibrationSplit] = {}
        self.last_result = None
        try:
            self._validate_evidence(request)
            complete_phase("evidence_validation")

            self.parameter_selector.validate_completed_fold_coverage(
                request.evaluation_reference
            )
            complete_phase("fold_model_coverage")

            parameter_sets = self.parameter_selector.select_all(
                request.evaluation_reference
            )
            self._validate_keyed_coverage(parameter_sets, "parameter sets")
            complete_phase("parameter_selection")

            feature_schemas = self.feature_schema_selector.select_all(
                request.evaluation_reference
            )
            self._validate_keyed_coverage(feature_schemas, "feature schemas")
            complete_phase("feature_schema_freeze")

            refit_key = ProductionRefitKey(
                as_of_date=request.as_of_date,
                feature_artifact_id=request.feature_reference.artifact_id,
                target_dataset_id=request.target_reference.dataset_id,
                configuration_fingerprint=configuration_fingerprint(self.config),
            )
            observation_result = self.observation_builder.build_all(
                refit_key=refit_key,
                feature_schemas=feature_schemas,
                feature_reference=request.feature_reference,
                target_reference=request.target_reference,
            )
            if not isinstance(observation_result, ProductionObservationBuildResult):
                raise ArtifactContractError(
                    "Observation builder returned an invalid result contract."
                )
            self._validate_keyed_coverage(
                observation_result.observations,
                "mature observations",
            )
            observation_by_key = {
                value.key: value for value in observation_result.observations
            }
            complete_phase("mature_observations")

            specifications = self._training_specifications(
                refit_key,
                parameter_sets,
                feature_schemas,
                observation_by_key,
                request,
            )
            plan = ProductionRefitPlan(
                refit_key=refit_key,
                specifications=specifications,
                required_keys=self.config.expected_model_keys(),
            )
            del observation_result

            for specification in plan.specifications:
                if specification.key.family is ModelFamily.CLASSIFICATION:
                    observations = observation_by_key[specification.key]
                    split = self.calibration_splitter.split(
                        observations.classifier_frame(),
                        specification.key,
                    )
                    if getattr(split, "key", None) != specification.key:
                        raise ArtifactContractError(
                            "Classifier calibration split differs from its model key."
                        )
                    calibration_by_key[specification.key] = split
            expected_classifiers = {
                value
                for value in plan.required_keys
                if value.family is ModelFamily.CLASSIFICATION
            }
            if set(calibration_by_key) != expected_classifiers:
                raise ArtifactContractError(
                    "Classifier calibration partitions are incomplete."
                )
            complete_phase("classifier_calibration_partitions")

            fitted: dict[ProductionModelKey, ProductionModelFitResult] = {}
            self._fit_family(
                ModelFamily.QUANTILE,
                plan,
                observation_by_key,
                calibration_by_key,
                fitted,
                code,
                run_id,
                started,
            )
            complete_phase("quantile_refit")
            self._fit_family(
                ModelFamily.CLASSIFICATION,
                plan,
                observation_by_key,
                calibration_by_key,
                fitted,
                code,
                run_id,
                started,
            )
            complete_phase("classifier_refit")
            self._fit_family(
                ModelFamily.RANKING,
                plan,
                observation_by_key,
                calibration_by_key,
                fitted,
                code,
                run_id,
                started,
            )
            complete_phase("ranking_refit")

            self._validate_fitted_coverage(fitted)
            for result in fitted.values():
                loaded = self.model_reader.read(result.reference)
                if loaded.reference != result.reference:
                    raise ArtifactContractError(
                        "Reloaded production model differs from its fit result."
                    )
            complete_phase("production_model_persistence")

            run = ProductionRefitRun(
                refit_key=refit_key,
                references=tuple(value.reference for value in fitted.values()),
                required_keys=plan.required_keys,
                plan_fingerprint=plan.data_fingerprint,
                configuration_fingerprint=configuration_fingerprint(self.config),
                evaluation_reference=request.evaluation_reference.reference,
            )
            bundle_reference = self._write_bundle(
                request,
                run,
                parameter_sets,
                feature_schemas,
                code,
            )
            complete_phase("candidate_bundle_persistence")

            operator = (
                request.promotion.operator
                if request.promotion is not None
                else "production-refit-coordinator"
            )
            acceptance = self.acceptance_gate.evaluate(
                bundle_reference,
                operator=operator,
            )
            from src.registry import (
                ProductionCandidateAcceptanceResult,
                RegistryDecisionStatus,
            )

            if not isinstance(acceptance, ProductionCandidateAcceptanceResult):
                raise ArtifactContractError(
                    "Acceptance gate returned an invalid result contract."
                )
            if (
                acceptance.bundle_reference != bundle_reference
                or acceptance.decision.bundle_reference != bundle_reference
            ):
                raise ArtifactContractError(
                    "Acceptance gate result differs from the persisted candidate bundle."
                )
            complete_phase("promotion_gates")

            champion = None
            if request.promotion is not None:
                if acceptance.decision.status is not RegistryDecisionStatus.APPROVED:
                    raise ArtifactContractError(
                        "Candidate cannot be promoted because promotion gates rejected it."
                    )
                champion = self.promoter.promote(
                    bundle_reference,
                    expected_champion=request.promotion.expected_champion,
                    operator=request.promotion.operator,
                    reason=request.promotion.reason,
                    code_version=code,
                )
                from src.registry import ChampionReference

                if (
                    not isinstance(champion, ChampionReference)
                    or champion.bundle_reference != bundle_reference
                ):
                    raise ArtifactContractError(
                        "Promoter returned a champion for another candidate bundle."
                    )
                complete_phase(PRODUCTION_REFIT_OPTIONAL_PHASE)

            result = ProductionRefitCandidate(
                run=run,
                bundle_reference=bundle_reference,
                acceptance=acceptance,
                champion=champion,
                completed_phases=tuple(completed),
            )
            self.last_result = result
            return result
        except ProductionModelRefitError:
            raise
        except Exception as error:
            phase = self._current_phase(tuple(completed), request.promotion is not None)
            self.progress.report(
                ProgressEvent(
                    run_id=run_id,
                    stage="production_refit",
                    task_id="workflow",
                    status=ProgressStatus.FAILED,
                    completed=len(completed),
                    total=len(phases),
                    unit="phases",
                    operation=phase,
                    message=_progress_error_message(error),
                    elapsed_seconds=monotonic() - started,
                )
            )
            raise ProductionModelRefitError(phase, tuple(completed), error) from error
        finally:
            calibration_by_key.clear()
            observation_by_key.clear()

    def _validate_evidence(self, request: ProductionRefitRequest) -> None:
        from src.evaluation import AcceptancePhase, AcceptanceStatus, EvaluationRun

        if request.target_reference.schema_version != self.config.target.schema_version:
            raise ArtifactContractError(
                "Production refit target schema differs from its canonical target "
                "reference."
            )
        loaded_evaluation = self.evaluation_reader.read(request.evaluation_reference)
        run = getattr(loaded_evaluation, "run", None)
        if (
            not isinstance(run, EvaluationRun)
            or getattr(loaded_evaluation, "reference", None)
            != request.evaluation_reference
            or request.evaluation_reference.acceptance_status
            is not AcceptanceStatus.PASS
            or run.acceptance.phase is not AcceptancePhase.FINAL
            or run.acceptance.status is not AcceptanceStatus.PASS
            or run.candidate_acceptance is None
            or run.candidate_acceptance.status is not AcceptanceStatus.PASS
            or run.failures
            or run.inputs.target_reference != request.target_reference
            or run.context_reference != request.feature_reference
        ):
            raise ArtifactContractError(
                "Evaluation evidence is not an accepted, lineage-matching final run."
            )

        observed_horizons: set[int] = set()
        for reference in request.backtest_references:
            loaded = self.backtest_reader.read(reference)
            backtest_run = getattr(loaded, "run", None)
            payloads = getattr(loaded, "payloads", None)
            metrics = getattr(payloads, "metrics", None)
            recorded_acceptance = (
                metrics.get("acceptance") if isinstance(metrics, Mapping) else None
            )
            if (
                backtest_run is None
                or getattr(loaded, "reference", None) != reference
                or backtest_run.inputs.evaluation_reference
                != request.evaluation_reference
                or backtest_run.inputs.diagnostic_context_reference
                != request.feature_reference
                or backtest_run.key != reference.key
                or backtest_run.data_fingerprint != reference.backtest_fingerprint
                or not isinstance(recorded_acceptance, Mapping)
                or recorded_acceptance.get("status") != "pass"
            ):
                raise ArtifactContractError(
                    "Backtest evidence is invalid, not accepted, or disconnected "
                    "from evaluation."
                )
            observed_horizons.add(reference.key.horizon)
        if observed_horizons != set(self.config.horizons):
            raise ArtifactContractError(
                "Backtest evidence must cover every configured horizon."
            )

    def _training_specifications(
        self,
        refit_key: ProductionRefitKey,
        parameter_sets: tuple[SelectedParameterSet, ...],
        feature_schemas: tuple[FrozenFeatureSchema, ...],
        observations: dict[ProductionModelKey, ProductionObservationSet],
        request: ProductionRefitRequest,
    ) -> tuple[ProductionTrainingSpec, ...]:
        parameters = {value.key: value for value in parameter_sets}
        schemas = {value.key: value for value in feature_schemas}
        configuration = configuration_fingerprint(self.config)
        return tuple(
            ProductionTrainingSpec(
                refit_key=refit_key,
                key=key,
                parameter_set=parameters[key],
                feature_schema=schemas[key],
                feature_reference=request.feature_reference,
                target_reference=request.target_reference,
                model_target_name=(
                    TARGET_RELEVANCE_GRADE
                    if key.family is ModelFamily.RANKING
                    else key.target_name
                ),
                training_cutoff=observations[key].training_cutoff,
                configuration_fingerprint=configuration,
            )
            for key in self.config.expected_model_keys()
        )

    def _fit_family(
        self,
        family: ModelFamily,
        plan: ProductionRefitPlan,
        observations: dict[ProductionModelKey, ProductionObservationSet],
        calibration_splits: dict[ProductionModelKey, TemporalCalibrationSplit],
        fitted: dict[ProductionModelKey, ProductionModelFitResult],
        code_version: str,
        progress_run_id: str,
        workflow_started: float,
    ) -> None:
        specifications = tuple(
            value for value in plan.specifications if value.key.family is family
        )
        task_id = f"models:{family.value}"
        self.progress.report(
            ProgressEvent(
                run_id=progress_run_id,
                stage="production_refit",
                task_id=task_id,
                status=ProgressStatus.STARTED,
                completed=0,
                total=len(specifications),
                unit="models",
                operation="refit",
            )
        )
        model_started = monotonic()
        try:
            for index, specification in enumerate(specifications, start=1):
                value = observations.pop(specification.key)
                split = calibration_splits.pop(specification.key, None)
                result = self.estimator_refitter.refit(
                    specification,
                    value,
                    code_version=code_version,
                    calibration_split=split,
                )
                if not isinstance(result, ProductionModelFitResult):
                    raise ArtifactContractError(
                        "Estimator refitter returned an invalid fit result."
                    )
                if result.reference.key != specification.key:
                    raise ArtifactContractError(
                        "Estimator fit result differs from its training specification."
                    )
                if (
                    result.reference.refit_key != specification.refit_key
                    or result.reference.training_spec_fingerprint
                    != specification.data_fingerprint
                    or result.reference.parameter_fingerprint
                    != specification.parameter_set.data_fingerprint
                    or result.reference.feature_schema_fingerprint
                    != specification.feature_schema.data_fingerprint
                    or result.reference.training_cutoff != specification.training_cutoff
                ):
                    raise ArtifactContractError(
                        "Estimator fit result lineage differs from its training specification."
                    )
                if specification.key in fitted:
                    raise ArtifactContractError(
                        f"Duplicate production fit result for {specification.key.name}."
                    )
                fitted[specification.key] = result
                self.progress.report(
                    ProgressEvent(
                        run_id=progress_run_id,
                        stage="production_refit",
                        task_id=task_id,
                        status=(
                            ProgressStatus.COMPLETED
                            if index == len(specifications)
                            else ProgressStatus.RUNNING
                        ),
                        completed=index,
                        total=len(specifications),
                        unit="models",
                        operation=specification.key.name,
                        target=specification.key.target_name,
                        horizon=specification.key.horizon,
                        elapsed_seconds=monotonic() - model_started,
                    )
                )
        except Exception as error:
            self.progress.report(
                ProgressEvent(
                    run_id=progress_run_id,
                    stage="production_refit",
                    task_id=task_id,
                    status=ProgressStatus.FAILED,
                    completed=sum(
                        key.family is family for key in fitted
                    ),
                    total=len(specifications),
                    unit="models",
                    operation="refit",
                    message=_progress_error_message(error),
                    elapsed_seconds=monotonic() - workflow_started,
                )
            )
            raise

    def _write_bundle(
        self,
        request: ProductionRefitRequest,
        run: ProductionRefitRun,
        parameter_sets: tuple[SelectedParameterSet, ...],
        feature_schemas: tuple[FrozenFeatureSchema, ...],
        code_version: str,
    ) -> ProductionModelBundleReference:
        from src.registry import (
            ModelBundleKey,
            ProductionModelBundle,
            ProductionModelBundleReference,
        )

        bundle = ProductionModelBundle(
            key=ModelBundleKey(run.refit_key, run.required_keys),
            model_references=run.references,
            parameter_sets=parameter_sets,
            feature_schemas=feature_schemas,
            feature_reference=request.feature_reference,
            target_reference=request.target_reference,
            evaluation_reference=request.evaluation_reference,
            backtest_references=request.backtest_references,
            code_version=code_version,
            configuration_fingerprint=configuration_fingerprint(self.config),
        )
        write_result = self.bundle_writer.write(bundle)
        reference = getattr(write_result, "reference", None)
        if not isinstance(reference, ProductionModelBundleReference):
            raise ArtifactContractError(
                "Bundle writer returned no valid candidate reference."
            )
        if (
            reference.key != bundle.key
            or reference.bundle_fingerprint != bundle.data_fingerprint
        ):
            raise ArtifactContractError(
                "Persisted candidate reference differs from the assembled bundle."
            )
        return reference

    def _validate_keyed_coverage(self, values, name: str) -> None:
        expected = tuple(sorted(self.config.expected_model_keys()))
        observed = tuple(sorted(value.key for value in values))
        if observed != expected or len(observed) != len(set(observed)):
            raise ArtifactContractError(
                f"Production {name} do not exactly cover required model keys."
            )

    def _validate_fitted_coverage(
        self,
        fitted: dict[ProductionModelKey, ProductionModelFitResult],
    ) -> None:
        expected = tuple(sorted(self.config.expected_model_keys()))
        observed = tuple(sorted(fitted))
        if observed != expected or any(
            result.reference.key != key for key, result in fitted.items()
        ):
            raise ArtifactContractError(
                "Production fit results do not exactly cover required model keys."
            )

    @staticmethod
    def _current_phase(completed: tuple[str, ...], promotion_requested: bool) -> str:
        phases = PRODUCTION_REFIT_PHASE_ORDER + (
            (PRODUCTION_REFIT_OPTIONAL_PHASE,) if promotion_requested else ()
        )
        return phases[len(completed)] if len(completed) < len(phases) else phases[-1]


__all__ = [
    "PRODUCTION_REFIT_OPTIONAL_PHASE",
    "PRODUCTION_REFIT_PHASE_ORDER",
    "ProductionModelRefitCoordinator",
    "ProductionModelRefitError",
    "ProductionPromotionRequest",
    "ProductionRefitCandidate",
    "ProductionRefitRequest",
]
