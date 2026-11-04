"""Leakage-safe Stage B rank:ndcg training pipeline."""

from __future__ import annotations
from ..progress import phase

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.core.provenance import configuration_fingerprint
from src.dataset_builder import ModelDatasetArtifactReader, TargetFoldDataset

if TYPE_CHECKING:
    from ..predictions import PredictionArtifactEngine
    from ..search import TemporalSearchResult

from ..configuration import ModelTrainingConfig, RankingModelConfig
from ..contracts import ModelFamily, ModelStage, ModelTrainingPlan, ModelTrainingSpec
from ..dataset_validation import validated_model_dataset
from ..persistence import ModelArtifactWriter
from .contracts import (
    RankingModelTrainingResult,
    RankingTrainingFailure,
    RankingTrainingReport,
    RankingTrainingRun,
)
from .estimator import XGBoostNDCGRankerAdapter
from .metrics import RankingMetricEvaluator, validated_relevance_grades


class NDCGRankingModelTrainer:
    """Fit one daily-query ranker, evaluate held-out queries, and publish."""

    def __init__(
        self,
        config: RankingModelConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        dataset_reader: ModelDatasetArtifactReader | None = None,
        artifact_writer: ModelArtifactWriter | None = None,
        prediction_engine: PredictionArtifactEngine | None = None,
    ) -> None:
        self.config = config or RankingModelConfig()
        if not isinstance(self.config, RankingModelConfig):
            raise TypeError("config must be RankingModelConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.dataset_reader = dataset_reader or ModelDatasetArtifactReader(paths)
        self.artifact_writer = artifact_writer or ModelArtifactWriter(paths)
        if prediction_engine is not None and not callable(
            getattr(prediction_engine, "publish_ranking", None)
        ):
            raise TypeError("prediction_engine must provide publish_ranking().")
        self.prediction_engine = prediction_engine
        self.evaluator = RankingMetricEvaluator(
            self.config.top_k,
            maximum_relevance_grade=self.config.maximum_relevance_grade,
            exponential_gain=self.config.exponential_gain,
        )

    def train(
        self,
        specification: ModelTrainingSpec,
        *,
        code_version: str,
        dataset: TargetFoldDataset | None = None,
        estimator_parameters: Mapping[str, object] | None = None,
        search_result: TemporalSearchResult | None = None,
    ) -> RankingModelTrainingResult:
        self._validate_specification(specification)
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version cannot be blank.")
        value = validated_model_dataset(
            (
                dataset
                if dataset is not None
                else self.dataset_reader.read(specification.dataset_reference)
            ),
            specification,
            expected_task="ranking",
            ranking_groups_required=True,
        )
        groups = value.ranking_groups
        assert groups is not None
        dataset = value.dataset
        train_target = self._target(dataset.train.y, "training")
        validation_target = self._target(dataset.validation.y, "validation")
        test_target = self._target(dataset.test.y, "test")
        adapter = XGBoostNDCGRankerAdapter(
            specification.key,
            (
                estimator_parameters
                if estimator_parameters is not None
                else self.config.estimator_parameters()
            ),
        )
        phase("fitting ranking estimator")
        adapter.fit_with_groups(
            dataset.train.X,
            train_target,
            qid=groups.train.row_qid,
            X_validation=dataset.validation.X,
            y_validation=validation_target,
            validation_qid=groups.validation.row_qid,
            sample_weight=dataset.train.sample_weight,
        )
        phase("predicting validation/test ranking scores and evaluating metrics")
        validation_score = adapter.predict_score(dataset.validation.X)
        test_score = adapter.predict_score(dataset.test.X)
        validation_metrics = self.evaluator.evaluate(
            validation_target,
            validation_score,
            groups.validation,
        )
        test_metrics = self.evaluator.evaluate(
            test_target,
            test_score,
            groups.test,
        )
        phase("publishing ranking model artifact")
        artifact = self.artifact_writer.write(
            adapter,
            specification,
            code_version=code_version.strip(),
            search_result=search_result,
        )
        assert adapter.last_fit_report is not None
        report = RankingTrainingReport(
            key=specification.key,
            fit=adapter.last_fit_report,
            validation=validation_metrics,
            test=test_metrics,
            training_groups=len(groups.train.groups),
            artifact_reference=artifact.reference,
        )
        prediction_reference = None
        if self.prediction_engine is not None:
            phase("publishing validation/test prediction artifact")
            prediction_reference = self.prediction_engine.publish_ranking(
                specification,
                value,
                artifact.reference,
                validation_score=validation_score,
                test_score=test_score,
                code_version=code_version.strip(),
            ).reference
        return RankingModelTrainingResult(
            artifact=artifact,
            report=report,
            prediction_reference=prediction_reference,
        )

    def _validate_specification(self, specification: ModelTrainingSpec) -> None:
        if not isinstance(specification, ModelTrainingSpec):
            raise TypeError("specification must be ModelTrainingSpec.")
        if (
            specification.key.stage is not ModelStage.STAGE_B
            or specification.key.family is not ModelFamily.RANKING
        ):
            raise ValueError(
                "Ranking trainer requires a Stage B ranking specification."
            )
        if specification.configuration_fingerprint != configuration_fingerprint(
            self.config
        ):
            raise ArtifactContractError(
                "Specification configuration fingerprint differs from the trainer."
            )

    def _target(self, value: object, partition: str) -> pd.Series:
        if not isinstance(value, pd.Series):
            raise ModelTrainingError(f"{partition} ranking target must be a Series.")
        numeric = validated_relevance_grades(
            value,
            maximum_relevance_grade=self.config.maximum_relevance_grade,
            partition=partition,
        )
        return pd.Series(
            numeric.astype(np.float32),
            index=value.index,
            name=value.name,
        )


class NDCGRankingTrainingPipeline:
    """Train every Stage B ranking specification in deterministic plan order."""

    def __init__(
        self,
        config: ModelTrainingConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        trainer: NDCGRankingModelTrainer | None = None,
    ) -> None:
        self.config = config or ModelTrainingConfig()
        if not isinstance(self.config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")
        self.trainer = trainer or NDCGRankingModelTrainer(
            self.config.ranking,
            paths,
        )

    def run(
        self,
        plan: ModelTrainingPlan,
        *,
        code_version: str,
    ) -> RankingTrainingRun:
        if not isinstance(plan, ModelTrainingPlan):
            raise TypeError("plan must be ModelTrainingPlan.")
        specifications: Sequence[ModelTrainingSpec] = tuple(
            value
            for value in plan.specifications
            if value.key.family is ModelFamily.RANKING
        )
        if not specifications:
            raise ValueError("Training plan contains no ranking specifications.")
        results: list[RankingModelTrainingResult] = []
        failures: list[RankingTrainingFailure] = []
        for specification in specifications:
            try:
                results.append(
                    self.trainer.train(specification, code_version=code_version)
                )
            except Exception as error:
                if self.config.error_policy == "raise":
                    raise
                failures.append(
                    RankingTrainingFailure(
                        key=specification.key,
                        error_type=type(error).__name__,
                        message=str(error) or "Exception contained no message.",
                    )
                )
        return RankingTrainingRun(tuple(results), tuple(failures))
