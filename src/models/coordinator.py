"""Unified, coverage-complete orchestration for Stage A and Stage B training."""

from __future__ import annotations
from contextvars import copy_context
from src.utils.progress import NullProgressReporter, ProgressReporter
from .progress import phase, plan_total, reported_run, reported_model

import logging
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.core.provenance import configuration_fingerprint
from src.dataset_builder import ModelDatasetArtifactReader, TargetFoldDataset
from src.targets import TargetConfig, TargetNameSchema

from .classification import BinaryClassifierTrainer
from .configuration import ModelTrainingConfig, RankingModelConfig
from .contracts import ModelFamily, ModelKey, ModelTrainingPlan, ModelTrainingSpec
from .predictions import PredictionArtifactEngine
from .quantile import JointQuantileModelTrainer
from .ranking import NDCGRankingModelTrainer
from .search import TemporalHyperparameterSearch, TemporalSearchResult


LOGGER = logging.getLogger(__name__)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FAMILY_ORDER = {
    ModelFamily.QUANTILE: 0,
    ModelFamily.CLASSIFICATION: 1,
    ModelFamily.RANKING: 2,
}


class _TrainingResult(Protocol):
    """Structural result contract shared by the three family trainers."""

    artifact: object
    report: object
    prediction_reference: ArtifactReference | None


class _ModelTrainer(Protocol):
    def train(
        self,
        specification: ModelTrainingSpec,
        *,
        code_version: str,
        dataset: TargetFoldDataset | None = None,
        estimator_parameters: dict[str, object] | None = None,
        search_result: TemporalSearchResult | None = None,
    ) -> _TrainingResult: ...


@dataclass(frozen=True, slots=True)
class TrainedModelReference:
    """DataFrame-free references and audit identities for one completed fit."""

    key: ModelKey
    model_reference: ArtifactReference
    prediction_reference: ArtifactReference
    dataset_reference: ArtifactReference
    report_fingerprint: str
    estimator_parameters_fingerprint: str
    search_result_fingerprint: str | None = None
    training_evidence_fingerprint: str | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        references = (
            (self.model_reference, ArtifactStage.MODELS),
            (self.prediction_reference, ArtifactStage.PREDICTIONS),
            (self.dataset_reference, ArtifactStage.DATASETS),
        )
        if any(
            not isinstance(reference, ArtifactReference)
            or reference.stage is not expected_stage
            for reference, expected_stage in references
        ):
            raise ValueError("Model, prediction, and dataset references are invalid.")
        expected_names = (
            f"trained_model:{self.key.name}",
            f"model_predictions:{self.key.name}",
            (
                f"model_dataset:{self.key.target_name}:"
                f"h{self.key.horizon}:f{self.key.fold_id}"
            ),
        )
        observed_names = (
            self.model_reference.name,
            self.prediction_reference.name,
            self.dataset_reference.name,
        )
        if observed_names != expected_names:
            raise ArtifactContractError(
                "Training output references do not match the model key."
            )
        for name in (
            "report_fingerprint",
            "estimator_parameters_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")
        if self.search_result_fingerprint is not None and (
            not isinstance(self.search_result_fingerprint, str)
            or not _SHA256.fullmatch(self.search_result_fingerprint)
        ):
            raise ValueError(
                "search_result_fingerprint must be a SHA-256 fingerprint or None."
            )
        if self.training_evidence_fingerprint is not None and (
            not isinstance(self.training_evidence_fingerprint, str)
            or not _SHA256.fullmatch(self.training_evidence_fingerprint)
        ):
            raise ValueError(
                "training_evidence_fingerprint must be SHA-256 or None."
            )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "model": self.model_reference.artifact_id,
                    "predictions": self.prediction_reference.artifact_id,
                    "dataset": self.dataset_reference.artifact_id,
                    "report": self.report_fingerprint,
                    "parameters": self.estimator_parameters_fingerprint,
                    "search": self.search_result_fingerprint,
                    "training_evidence": self.training_evidence_fingerprint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class UnifiedModelTrainingRun:
    """Complete lightweight result for every required target/horizon/fold model."""

    references: tuple[TrainedModelReference, ...]
    plan_fingerprint: str
    model_configuration_fingerprint: str
    target_configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        values = tuple(self.references)
        if not values or any(
            not isinstance(value, TrainedModelReference) for value in values
        ):
            raise ValueError(
                "references must contain completed TrainedModelReference values."
            )
        values = tuple(sorted(values, key=lambda value: _execution_key(value.key)))
        keys = tuple(value.key for value in values)
        if len(keys) != len(set(keys)):
            raise ValueError("A unified training run cannot contain duplicate keys.")
        for name in (
            "plan_fingerprint",
            "model_configuration_fingerprint",
            "target_configuration_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")
        object.__setattr__(self, "references", values)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "plan": self.plan_fingerprint,
                    "model_config": self.model_configuration_fingerprint,
                    "target_config": self.target_configuration_fingerprint,
                    "models": tuple(value.data_fingerprint for value in values),
                }
            ),
        )

    @property
    def stage_a(self) -> tuple[TrainedModelReference, ...]:
        """Return lightweight references for quantile and classifier models."""
        return tuple(
            value
            for value in self.references
            if value.key.family is not ModelFamily.RANKING
        )

    @property
    def stage_b(self) -> tuple[TrainedModelReference, ...]:
        """Return lightweight references for ranking models."""
        return tuple(
            value
            for value in self.references
            if value.key.family is ModelFamily.RANKING
        )


def _execution_key(key: ModelKey) -> tuple[int, int, int, str]:
    """Order all Stage A jobs before Stage B while remaining deterministic."""
    return (
        _FAMILY_ORDER[key.family],
        key.horizon,
        key.fold_id,
        key.target_name,
    )


class UnifiedModelTrainingCoordinator:
    """Train and publish every model in one complete Stage A/Stage B plan.

    Each job loads its model dataset exactly once. A family trainer persists its
    native model and validation/test prediction table before releasing that
    payload. ``max_workers`` bounds opt-in concurrency inside each stage; the
    default remains sequential and Stage B never starts before Stage A completes.
    """

    def __init__(
        self,
        config: ModelTrainingConfig | None = None,
        target_config: TargetConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        dataset_reader: ModelDatasetArtifactReader | None = None,
        prediction_engine: PredictionArtifactEngine | None = None,
        quantile_trainer: _ModelTrainer | None = None,
        classifier_trainer: _ModelTrainer | None = None,
        ranking_trainer: _ModelTrainer | None = None,
        searcher: TemporalHyperparameterSearch | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        self.target_config = target_config or TargetConfig()
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        self.config = config or ModelTrainingConfig(
            ranking=RankingModelConfig(
                maximum_relevance_grade=(self.target_config.relevance_grade_count - 1)
            )
        )
        if not isinstance(self.config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")
        expected_maximum = self.target_config.relevance_grade_count - 1
        if self.config.ranking.maximum_relevance_grade != expected_maximum:
            raise ValueError(
                "Ranking maximum_relevance_grade must equal the target "
                f"relevance-grade maximum ({expected_maximum})."
            )
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        if not self.config.persist_test_predictions:
            raise ValueError(
                "Unified training requires persist_test_predictions=True to "
                "publish complete validation/test out-of-fold artifacts."
            )
        self.paths = paths
        self.dataset_reader = dataset_reader or ModelDatasetArtifactReader(paths)
        engine = prediction_engine or PredictionArtifactEngine(paths)
        self.quantile_trainer = quantile_trainer or JointQuantileModelTrainer(
            self.config.quantile,
            paths,
            dataset_reader=self.dataset_reader,
            prediction_engine=engine,
        )
        self.classifier_trainer = classifier_trainer or BinaryClassifierTrainer(
            self.config.classifier,
            paths,
            dataset_reader=self.dataset_reader,
            prediction_engine=engine,
        )
        self.ranking_trainer = ranking_trainer or NDCGRankingModelTrainer(
            self.config.ranking,
            paths,
            dataset_reader=self.dataset_reader,
            prediction_engine=engine,
        )
        self.searcher = searcher or TemporalHyperparameterSearch(self.config)
        for name in (
            "dataset_reader",
            "quantile_trainer",
            "classifier_trainer",
            "ranking_trainer",
        ):
            method = "read" if name == "dataset_reader" else "train"
            if not callable(getattr(getattr(self, name), method, None)):
                raise TypeError(f"{name} must provide {method}().")
        if self.config.hyperparameter_search.enabled and not all(
            callable(getattr(self.searcher, method, None))
            for method in ("search", "selected_estimator_parameters")
        ):
            raise TypeError("searcher must provide temporal search methods.")

    @reported_run
    def run(
        self,
        plan: ModelTrainingPlan,
        *,
        code_version: str,
    ) -> UnifiedModelTrainingRun:
        """Execute a complete plan or raise without returning a partial run."""
        if not isinstance(plan, ModelTrainingPlan):
            raise TypeError("plan must be ModelTrainingPlan.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version cannot be blank.")
        self._validate_complete_plan(plan)
        plan_total(len(plan.specifications))
        ordered = tuple(
            sorted(plan.specifications, key=lambda value: _execution_key(value.key))
        )
        outputs: list[TrainedModelReference] = []
        stage_a = tuple(
            value for value in ordered if value.key.family is not ModelFamily.RANKING
        )
        stage_b = tuple(
            value for value in ordered if value.key.family is ModelFamily.RANKING
        )
        positions = {value.key: index for index, value in enumerate(ordered, start=1)}
        for stage_specifications in (stage_a, stage_b):
            phase("Stage A forecasting" if stage_specifications is stage_a else "Stage B ranking")
            outputs.extend(
                self._execute_stage(
                    stage_specifications,
                    positions=positions,
                    total=len(ordered),
                    code_version=code_version.strip(),
                )
            )
        run = UnifiedModelTrainingRun(
            references=tuple(outputs),
            plan_fingerprint=plan.data_fingerprint,
            model_configuration_fingerprint=configuration_fingerprint(self.config),
            target_configuration_fingerprint=configuration_fingerprint(
                self.target_config
            ),
        )
        expected_keys = tuple(value.key for value in ordered)
        observed_keys = tuple(value.key for value in run.references)
        if observed_keys != expected_keys:
            raise ModelTrainingError(
                "Unified model training did not publish complete plan coverage."
            )
        return run

    def _execute_stage(
        self,
        specifications: tuple[ModelTrainingSpec, ...],
        *,
        positions: dict[ModelKey, int],
        total: int,
        code_version: str,
    ) -> tuple[TrainedModelReference, ...]:
        """Execute one architectural stage with deterministic result ordering."""
        workers = self._worker_count(len(specifications))
        if workers == 1:
            return tuple(
                self._execute_specification(
                    specification,
                    position=positions[specification.key],
                    total=total,
                    code_version=code_version,
                )
                for specification in specifications
            )
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="model-training",
        ) as executor:
            futures = tuple(
                executor.submit(
                    copy_context().run,
                    self._execute_specification,
                    specification,
                    position=positions[specification.key],
                    total=total,
                    code_version=code_version,
                )
                for specification in specifications
            )
            # Resolve in plan order, irrespective of completion order.
            return tuple(future.result() for future in futures)

    @reported_model
    def _execute_specification(
        self,
        specification: ModelTrainingSpec,
        *,
        position: int,
        total: int,
        code_version: str,
    ) -> TrainedModelReference:
        LOGGER.info(
            "Training model %s/%s: %s",
            position,
            total,
            specification.key.name,
        )
        dataset: TargetFoldDataset | None = None
        result: _TrainingResult | None = None
        search_result: TemporalSearchResult | None = None
        try:
            phase("reading and validating model dataset")
            dataset = self.dataset_reader.read(specification.dataset_reference)
            if self.config.hyperparameter_search.enabled:
                phase("inner temporal hyperparameter search")
                search_result = self.searcher.search(specification, dataset)
                parameters = self.searcher.selected_estimator_parameters(
                    specification,
                    search_result,
                )
            else:
                parameters = self._family_parameters(specification.key.family)
            phase("training family model")
            result = self._trainer(specification.key.family).train(
                specification,
                code_version=code_version,
                dataset=dataset,
                estimator_parameters=parameters,
                search_result=search_result,
            )
            phase("verifying model/prediction lineage")
            return self._lightweight_reference(
                specification,
                result,
                parameters,
                search_result,
            )
        except Exception as error:
            raise ModelTrainingError(
                f"Unified model training failed for {specification.key.name}: {error}"
            ) from error
        finally:
            # Avoid retaining an outer-fold payload beyond its own fit.
            del dataset, result, search_result

    def _worker_count(self, jobs: int) -> int:
        if jobs <= 0:
            return 1
        configured = self.config.max_workers
        available = os.cpu_count() or 1
        requested = available if configured == -1 else configured
        return min(jobs, requested)

    def _validate_complete_plan(self, plan: ModelTrainingPlan) -> None:
        schema = TargetNameSchema(self.target_config)
        expected_targets = set(schema.all_target_columns)
        grouped: dict[tuple[int, int], set[str]] = defaultdict(set)
        folds_by_horizon: dict[int, set[int]] = defaultdict(set)
        for specification in plan.specifications:
            key = specification.key
            target_columns = schema.for_horizon(key.horizon)
            if key.target_name in target_columns.quantile_regression:
                expected_family = ModelFamily.QUANTILE
            elif key.target_name in target_columns.classification:
                expected_family = ModelFamily.CLASSIFICATION
            elif key.target_name == target_columns.relevance_score:
                expected_family = ModelFamily.RANKING
            else:
                raise ModelTrainingError(
                    f"Unsupported configured model target: {key.target_name!r}."
                )
            if key.family is not expected_family:
                raise ModelTrainingError(
                    f"Target {key.target_name!r} requires the "
                    f"{expected_family.value} family."
                )
            grouped[(key.horizon, key.fold_id)].add(key.target_name)
            folds_by_horizon[key.horizon].add(key.fold_id)
            family_config = self._family_config(key.family)
            if specification.configuration_fingerprint != configuration_fingerprint(
                family_config
            ):
                raise ArtifactContractError(
                    f"Configuration lineage differs for {key.name}."
                )
            if key.family is ModelFamily.QUANTILE and (
                key.quantiles != self.config.quantile.quantiles
            ):
                raise ArtifactContractError(
                    f"Quantile identity differs from configuration for {key.name}."
                )
        if tuple(sorted(folds_by_horizon)) != self.target_config.horizons:
            raise ModelTrainingError(
                "Training plan must cover every configured target horizon."
            )
        for horizon, fold_ids in sorted(folds_by_horizon.items()):
            if fold_ids != set(range(max(fold_ids) + 1)):
                raise ModelTrainingError(
                    f"Horizon {horizon} folds must be contiguous from zero."
                )
            for fold_id in sorted(fold_ids):
                observed = grouped[(horizon, fold_id)]
                if observed != expected_targets:
                    missing = sorted(expected_targets.difference(observed))
                    extra = sorted(observed.difference(expected_targets))
                    raise ModelTrainingError(
                        "Incomplete training-plan coverage for "
                        f"horizon={horizon}, fold={fold_id}; "
                        f"missing={missing}, extra={extra}."
                    )

    def _family_config(self, family: ModelFamily) -> object:
        if family is ModelFamily.QUANTILE:
            return self.config.quantile
        if family is ModelFamily.CLASSIFICATION:
            return self.config.classifier
        if family is ModelFamily.RANKING:
            return self.config.ranking
        raise ValueError(f"Unsupported model family: {family!r}.")

    def _family_parameters(self, family: ModelFamily) -> dict[str, object]:
        config = self._family_config(family)
        parameters = getattr(config, "estimator_parameters", None)
        if not callable(parameters):  # pragma: no cover - concrete configs guard this
            raise TypeError("Model-family configuration has no estimator parameters.")
        return parameters()

    def _trainer(self, family: ModelFamily) -> _ModelTrainer:
        if family is ModelFamily.QUANTILE:
            return self.quantile_trainer
        if family is ModelFamily.CLASSIFICATION:
            return self.classifier_trainer
        if family is ModelFamily.RANKING:
            return self.ranking_trainer
        raise ValueError(f"Unsupported model family: {family!r}.")

    @staticmethod
    def _lightweight_reference(
        specification: ModelTrainingSpec,
        result: _TrainingResult,
        parameters: dict[str, object],
        search_result: TemporalSearchResult | None,
    ) -> TrainedModelReference:
        artifact = getattr(result, "artifact", None)
        model_reference = getattr(artifact, "reference", None)
        evidence = getattr(artifact, "training_evidence", None)
        evidence_fingerprint = getattr(evidence, "data_fingerprint", None)
        evidence_parameter_fingerprint = getattr(
            evidence,
            "selected_parameters_fingerprint",
            None,
        )
        evidence_search_fingerprint = getattr(
            evidence,
            "search_result_fingerprint",
            None,
        )
        report = getattr(result, "report", None)
        report_key = getattr(report, "key", None)
        report_fingerprint = getattr(report, "data_fingerprint", None)
        prediction_reference = getattr(result, "prediction_reference", None)
        if (
            report_key != specification.key
            or not isinstance(model_reference, ArtifactReference)
            or not isinstance(prediction_reference, ArtifactReference)
            or not isinstance(report_fingerprint, str)
            or not isinstance(evidence_fingerprint, str)
            or evidence_parameter_fingerprint != fingerprint(parameters)
            or evidence_search_fingerprint
            != (
                search_result.data_fingerprint
                if search_result is not None
                else None
            )
        ):
            raise ArtifactContractError(
                "A family trainer returned incomplete model/prediction lineage."
            )
        return TrainedModelReference(
            key=specification.key,
            model_reference=model_reference,
            prediction_reference=prediction_reference,
            dataset_reference=specification.dataset_reference,
            report_fingerprint=report_fingerprint,
            estimator_parameters_fingerprint=fingerprint(parameters),
            search_result_fingerprint=(
                search_result.data_fingerprint if search_result is not None else None
            ),
            training_evidence_fingerprint=evidence_fingerprint,
        )


__all__ = [
    "TrainedModelReference",
    "UnifiedModelTrainingCoordinator",
    "UnifiedModelTrainingRun",
]
