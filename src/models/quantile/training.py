"""Leakage-safe training pipeline for Stage A joint quantile models."""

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

from ..configuration import JointQuantileModelConfig, ModelTrainingConfig
from ..contracts import ModelFamily, ModelStage, ModelTrainingPlan, ModelTrainingSpec
from ..dataset_validation import validated_model_dataset
from ..persistence import ModelArtifactWriter
from .contracts import (
    JointQuantilePrediction,
    JointQuantileTrainingRun,
    QuantileModelTrainingResult,
    QuantilePartitionMetrics,
    QuantileTrainingFailure,
    QuantileTrainingReport,
    quantile_label,
)
from .estimator import JointQuantileXGBoostAdapter


class JointQuantileModelTrainer:
    """Train, evaluate, and publish one target/horizon/fold quantile model."""

    def __init__(
        self,
        config: JointQuantileModelConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        dataset_reader: ModelDatasetArtifactReader | None = None,
        artifact_writer: ModelArtifactWriter | None = None,
        prediction_engine: PredictionArtifactEngine | None = None,
    ) -> None:
        self.config = config or JointQuantileModelConfig()
        if not isinstance(self.config, JointQuantileModelConfig):
            raise TypeError("config must be JointQuantileModelConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.dataset_reader = dataset_reader or ModelDatasetArtifactReader(paths)
        self.artifact_writer = artifact_writer or ModelArtifactWriter(paths)
        if prediction_engine is not None and not callable(
            getattr(prediction_engine, "publish_quantiles", None)
        ):
            raise TypeError("prediction_engine must provide publish_quantiles().")
        self.prediction_engine = prediction_engine

    def train(
        self,
        specification: ModelTrainingSpec,
        *,
        code_version: str,
        dataset: TargetFoldDataset | None = None,
        estimator_parameters: Mapping[str, object] | None = None,
        search_result: TemporalSearchResult | None = None,
    ) -> QuantileModelTrainingResult:
        """Fit on train, early-stop on validation, evaluate test once, and publish."""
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
            expected_task="forecasting",
            ranking_groups_required=False,
        )
        fold_dataset = value.dataset
        adapter = JointQuantileXGBoostAdapter(
            specification.key,
            (
                estimator_parameters
                if estimator_parameters is not None
                else self.config.estimator_parameters()
            ),
            crossing_policy=self.config.crossing_policy,
        )
        phase("fitting quantile estimator")
        adapter.fit_with_validation(
            fold_dataset.train.X,
            self._target(fold_dataset.train.y, "training"),
            X_validation=fold_dataset.validation.X,
            y_validation=self._target(fold_dataset.validation.y, "validation"),
            sample_weight=fold_dataset.train.sample_weight,
        )
        phase("predicting validation/test quantiles and evaluating metrics")
        validation_prediction = adapter.predict_quantiles(fold_dataset.validation.X)
        test_prediction = adapter.predict_quantiles(fold_dataset.test.X)
        validation_metrics = self._metrics(
            self._target(fold_dataset.validation.y, "validation"),
            validation_prediction,
        )
        test_metrics = self._metrics(
            self._target(fold_dataset.test.y, "test"),
            test_prediction,
        )
        phase("publishing quantile model artifact")
        artifact = self.artifact_writer.write(
            adapter,
            specification,
            code_version=code_version.strip(),
            search_result=search_result,
        )
        assert adapter.last_fit_report is not None
        report = QuantileTrainingReport(
            key=specification.key,
            fit=adapter.last_fit_report,
            validation=validation_metrics,
            test=test_metrics,
            artifact_reference=artifact.reference,
        )
        prediction_reference = None
        if self.prediction_engine is not None:
            phase("publishing validation/test prediction artifact")
            prediction_reference = self.prediction_engine.publish_quantiles(
                specification,
                value,
                artifact.reference,
                validation=validation_prediction,
                test=test_prediction,
                code_version=code_version.strip(),
            ).reference
        return QuantileModelTrainingResult(
            artifact=artifact,
            report=report,
            prediction_reference=prediction_reference,
        )

    def _validate_specification(self, specification: ModelTrainingSpec) -> None:
        if not isinstance(specification, ModelTrainingSpec):
            raise TypeError("specification must be ModelTrainingSpec.")
        if (
            specification.key.stage is not ModelStage.STAGE_A
            or specification.key.family is not ModelFamily.QUANTILE
        ):
            raise ValueError(
                "Quantile trainer requires a Stage A quantile specification."
            )
        if specification.key.quantiles != self.config.quantiles:
            raise ValueError(
                "Specification quantiles differ from trainer configuration."
            )
        expected = configuration_fingerprint(self.config)
        if specification.configuration_fingerprint != expected:
            raise ArtifactContractError(
                "Specification configuration fingerprint differs from the trainer."
            )

    @staticmethod
    def _target(value: object, partition: str) -> pd.Series:
        if not isinstance(value, pd.Series):
            raise ModelTrainingError(f"{partition} quantile target must be a Series.")
        return value

    @staticmethod
    def _metrics(
        target: pd.Series,
        prediction: JointQuantilePrediction,
    ) -> QuantilePartitionMetrics:
        actual = target.to_numpy(dtype=np.float64)
        predicted = prediction.values.to_numpy(dtype=np.float64)
        losses: dict[str, float] = {}
        for index, quantile in enumerate(prediction.quantiles):
            error = actual - predicted[:, index]
            loss = np.maximum(quantile * error, (quantile - 1.0) * error)
            losses[quantile_label(quantile)] = float(loss.mean())
        # The explicit ``report`` policy may retain crossed endpoint estimates.
        # Use their row-wise envelope for interval diagnostics while preserving
        # the crossing rate and violation as separate, visible quality signals.
        lower = np.minimum(predicted[:, 0], predicted[:, -1])
        upper = np.maximum(predicted[:, 0], predicted[:, -1])
        return QuantilePartitionMetrics(
            rows=len(target),
            pinball_loss=losses,
            mean_pinball_loss=float(np.mean(tuple(losses.values()))),
            interval_coverage=float(((actual >= lower) & (actual <= upper)).mean()),
            mean_interval_width=float(np.mean(upper - lower)),
            raw_crossing_rate=prediction.raw_crossing_rate,
            maximum_raw_violation=prediction.maximum_raw_violation,
        )


class JointQuantileTrainingPipeline:
    """Run every quantile specification sequentially with deterministic release."""

    def __init__(
        self,
        config: ModelTrainingConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        trainer: JointQuantileModelTrainer | None = None,
    ) -> None:
        self.config = config or ModelTrainingConfig()
        if not isinstance(self.config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")
        self.trainer = trainer or JointQuantileModelTrainer(
            self.config.quantile,
            paths,
        )

    def run(
        self,
        plan: ModelTrainingPlan,
        *,
        code_version: str,
    ) -> JointQuantileTrainingRun:
        """Train only quantile specs; never retain their loaded fold datasets."""
        if not isinstance(plan, ModelTrainingPlan):
            raise TypeError("plan must be ModelTrainingPlan.")
        specifications: Sequence[ModelTrainingSpec] = tuple(
            value
            for value in plan.specifications
            if value.key.family is ModelFamily.QUANTILE
        )
        if not specifications:
            raise ValueError("Training plan contains no quantile specifications.")
        results: list[QuantileModelTrainingResult] = []
        failures: list[QuantileTrainingFailure] = []
        for specification in specifications:
            try:
                results.append(
                    self.trainer.train(specification, code_version=code_version)
                )
            except Exception as error:
                if self.config.error_policy == "raise":
                    raise
                failures.append(
                    QuantileTrainingFailure(
                        key=specification.key,
                        error_type=type(error).__name__,
                        message=str(error) or "Exception contained no message.",
                    )
                )
        return JointQuantileTrainingRun(tuple(results), tuple(failures))
