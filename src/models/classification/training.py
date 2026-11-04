"""Leakage-safe Stage A binary-classifier and calibration training."""

from __future__ import annotations
from ..progress import phase

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config.paths import DEFAULT_PATHS, Paths
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.core.provenance import configuration_fingerprint
from src.dataset_builder import ModelDatasetArtifactReader, TargetFoldDataset

if TYPE_CHECKING:
    from ..predictions import PredictionArtifactEngine
    from ..search import TemporalSearchResult

from ..configuration import ClassifierModelConfig, ModelTrainingConfig
from ..contracts import ModelFamily, ModelStage, ModelTrainingPlan, ModelTrainingSpec
from ..dataset_validation import validated_model_dataset
from ..persistence import ModelArtifactAttachment, ModelArtifactWriter
from .calibration import (
    ISOTONIC_CALIBRATOR_ATTACHMENT,
    CalibratedBinaryClassifier,
    IsotonicCalibrationModel,
)
from .contracts import (
    BinaryPartitionMetrics,
    ClassifierModelTrainingResult,
    ClassifierTrainingFailure,
    ClassifierTrainingReport,
    ClassifierTrainingRun,
    IsotonicCalibrationReport,
)
from .estimator import BinaryXGBoostClassifierAdapter


class BinaryClassifierTrainer:
    """Fit one classifier, calibrate on validation, evaluate test, and publish."""

    def __init__(
        self,
        config: ClassifierModelConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        dataset_reader: ModelDatasetArtifactReader | None = None,
        artifact_writer: ModelArtifactWriter | None = None,
        prediction_engine: PredictionArtifactEngine | None = None,
    ) -> None:
        self.config = config or ClassifierModelConfig()
        if not isinstance(self.config, ClassifierModelConfig):
            raise TypeError("config must be ClassifierModelConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.dataset_reader = dataset_reader or ModelDatasetArtifactReader(paths)
        self.artifact_writer = artifact_writer or ModelArtifactWriter(paths)
        if prediction_engine is not None and not callable(
            getattr(prediction_engine, "publish_classifier", None)
        ):
            raise TypeError("prediction_engine must provide publish_classifier().")
        self.prediction_engine = prediction_engine

    def train(
        self,
        specification: ModelTrainingSpec,
        *,
        code_version: str,
        dataset: TargetFoldDataset | None = None,
        estimator_parameters: Mapping[str, object] | None = None,
        search_result: TemporalSearchResult | None = None,
    ) -> ClassifierModelTrainingResult:
        """Use validation for early stopping/calibration and test only for metrics."""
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
        dataset = value.dataset
        train_target = self._binary_target(dataset.train.y, "training")
        validation_target = self._binary_target(
            dataset.validation.y,
            "validation",
        )
        test_target = self._binary_target(dataset.test.y, "test")
        training_weight = self._training_weight(
            train_target,
            dataset.train.sample_weight,
        )
        adapter = BinaryXGBoostClassifierAdapter(
            specification.key,
            (
                estimator_parameters
                if estimator_parameters is not None
                else self.config.estimator_parameters()
            ),
        )
        phase("fitting classification estimator")
        adapter.fit_with_validation(
            dataset.train.X,
            train_target,
            X_validation=dataset.validation.X,
            y_validation=validation_target,
            sample_weight=training_weight,
        )
        phase("predicting raw validation/test probabilities")
        raw_validation = adapter.predict_probability(dataset.validation.X)
        raw_test = adapter.predict_probability(dataset.test.X)
        assert adapter.last_fit_report is not None
        validation_fingerprint = adapter.last_fit_report.validation_fingerprint
        assert validation_fingerprint is not None
        phase("fitting temporal isotonic calibrator")
        calibrator = IsotonicCalibrationModel.fit(
            raw_validation,
            validation_target,
            model_key=specification.key,
            source_validation_fingerprint=validation_fingerprint,
            config=self.config.calibration,
        )
        model = CalibratedBinaryClassifier(adapter=adapter, calibrator=calibrator)
        phase("predicting calibrated probabilities and evaluating metrics")
        calibrated_validation = calibrator.predict(raw_validation)
        calibrated_test = calibrator.predict(raw_test)
        raw_validation_metrics = self._metrics(validation_target, raw_validation)
        calibrated_validation_metrics = self._metrics(
            validation_target,
            calibrated_validation,
        )
        raw_test_metrics = self._metrics(test_target, raw_test)
        calibrated_test_metrics = self._metrics(test_target, calibrated_test)
        calibration_report = IsotonicCalibrationReport(
            samples=calibrator.samples,
            positives=calibrator.positives,
            negatives=calibrator.negatives,
            threshold_count=len(calibrator.x_thresholds),
            data_fingerprint=calibrator.data_fingerprint,
            configuration_fingerprint=calibrator.configuration_fingerprint,
        )
        if not np.array_equal(
            model.predict_probability(dataset.test.X),
            calibrated_test,
        ):
            raise ModelTrainingError("Calibrated inference is not reproducible.")
        phase("publishing classification model artifact")
        artifact = self.artifact_writer.write(
            adapter,
            specification,
            code_version=code_version.strip(),
            attachments=(
                ModelArtifactAttachment(
                    ISOTONIC_CALIBRATOR_ATTACHMENT,
                    calibrator.to_bytes(),
                    "application/json",
                ),
            ),
            search_result=search_result,
        )
        report = ClassifierTrainingReport(
            key=specification.key,
            fit=adapter.last_fit_report,
            calibration=calibration_report,
            raw_validation=raw_validation_metrics,
            calibrated_validation=calibrated_validation_metrics,
            raw_test=raw_test_metrics,
            calibrated_test=calibrated_test_metrics,
            artifact_reference=artifact.reference,
        )
        prediction_reference = None
        if self.prediction_engine is not None:
            phase("publishing validation/test prediction artifact")
            prediction_reference = self.prediction_engine.publish_classifier(
                specification,
                value,
                artifact.reference,
                raw_validation=raw_validation,
                calibrated_validation=calibrated_validation,
                raw_test=raw_test,
                calibrated_test=calibrated_test,
                code_version=code_version.strip(),
            ).reference
        return ClassifierModelTrainingResult(
            artifact=artifact,
            report=report,
            prediction_reference=prediction_reference,
        )

    def _validate_specification(self, specification: ModelTrainingSpec) -> None:
        if not isinstance(specification, ModelTrainingSpec):
            raise TypeError("specification must be ModelTrainingSpec.")
        if (
            specification.key.stage is not ModelStage.STAGE_A
            or specification.key.family is not ModelFamily.CLASSIFICATION
        ):
            raise ValueError(
                "Classifier trainer requires a Stage A classification specification."
            )
        if specification.key.quantiles:
            raise ValueError("Classifier specifications cannot contain quantiles.")
        if specification.configuration_fingerprint != configuration_fingerprint(
            self.config
        ):
            raise ArtifactContractError(
                "Specification configuration fingerprint differs from the trainer."
            )

    @staticmethod
    def _binary_target(value: object, partition: str) -> pd.Series:
        if not isinstance(value, pd.Series):
            raise ModelTrainingError(f"{partition} classifier target must be a Series.")
        try:
            numeric = value.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError) as error:
            raise ModelTrainingError(
                f"{partition} classifier target must be numeric binary data."
            ) from error
        if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
            raise ModelTrainingError(
                f"{partition} classifier target must contain only zero and one."
            )
        return pd.Series(
            numeric.astype(np.int8),
            index=value.index,
            name=value.name,
        )

    def _training_weight(
        self,
        target: pd.Series,
        recency_weight: pd.Series | None,
    ) -> pd.Series | None:
        classes = target.value_counts().reindex([0, 1], fill_value=0)
        if (classes == 0).any():
            raise ModelTrainingError(
                "Training classifier target requires both classes."
            )
        if self.config.class_weight_policy == "none":
            return recency_weight
        values = (
            recency_weight.to_numpy(dtype=np.float64, copy=True)
            if recency_weight is not None
            else np.ones(len(target), dtype=np.float64)
        )
        factors = np.where(
            target.to_numpy(dtype=np.int8) == 1,
            len(target) / (2.0 * int(classes.loc[1])),
            len(target) / (2.0 * int(classes.loc[0])),
        )
        effective = values * factors
        if (
            not np.isfinite(effective).all()
            or (effective < 0.0).any()
            or not (effective > 0.0).any()
        ):
            raise ModelTrainingError(
                "Balanced class weighting produced invalid values."
            )
        return pd.Series(effective, index=target.index, name="sample_weight")

    @staticmethod
    def _metrics(target: pd.Series, probability: object) -> BinaryPartitionMetrics:
        actual = target.to_numpy(dtype=np.int8)
        predicted = np.asarray(probability, dtype=np.float64)
        if (
            predicted.shape != (len(actual),)
            or not np.isfinite(predicted).all()
            or ((predicted < 0.0) | (predicted > 1.0)).any()
        ):
            raise ModelTrainingError("Classifier metric probabilities are invalid.")
        epsilon = np.finfo(np.float64).eps
        clipped = np.clip(predicted, epsilon, 1.0 - epsilon)
        log_loss = -np.mean(
            actual * np.log(clipped) + (1 - actual) * np.log1p(-clipped)
        )
        positives = int(actual.sum())
        negatives = len(actual) - positives
        auc = (
            float(roc_auc_score(actual, predicted)) if positives and negatives else None
        )
        return BinaryPartitionMetrics(
            rows=len(actual),
            positives=positives,
            negatives=negatives,
            log_loss=float(log_loss),
            brier_score=float(np.mean(np.square(predicted - actual))),
            roc_auc=auc,
            expected_calibration_error=BinaryClassifierTrainer._ece(
                actual,
                predicted,
            ),
            mean_probability=float(predicted.mean()),
        )

    @staticmethod
    def _ece(actual: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
        boundaries = np.linspace(0.0, 1.0, bins + 1)
        assignments = np.minimum(
            np.searchsorted(boundaries, probability, side="right") - 1, bins - 1
        )
        total = 0.0
        for index in range(bins):
            mask = assignments == index
            if mask.any():
                total += float(mask.mean()) * abs(
                    float(actual[mask].mean()) - float(probability[mask].mean())
                )
        return total


class BinaryClassifierTrainingPipeline:
    """Train all classification specifications in deterministic plan order."""

    def __init__(
        self,
        config: ModelTrainingConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        trainer: BinaryClassifierTrainer | None = None,
    ) -> None:
        self.config = config or ModelTrainingConfig()
        if not isinstance(self.config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")
        self.trainer = trainer or BinaryClassifierTrainer(
            self.config.classifier,
            paths,
        )

    def run(
        self,
        plan: ModelTrainingPlan,
        *,
        code_version: str,
    ) -> ClassifierTrainingRun:
        if not isinstance(plan, ModelTrainingPlan):
            raise TypeError("plan must be ModelTrainingPlan.")
        specifications: Sequence[ModelTrainingSpec] = tuple(
            value
            for value in plan.specifications
            if value.key.family is ModelFamily.CLASSIFICATION
        )
        if not specifications:
            raise ValueError("Training plan contains no classifier specifications.")
        results: list[ClassifierModelTrainingResult] = []
        failures: list[ClassifierTrainingFailure] = []
        for specification in specifications:
            try:
                results.append(
                    self.trainer.train(specification, code_version=code_version)
                )
            except Exception as error:
                if self.config.error_policy == "raise":
                    raise
                failures.append(
                    ClassifierTrainingFailure(
                        key=specification.key,
                        error_type=type(error).__name__,
                        message=str(error) or "Exception contained no message.",
                    )
                )
        return ClassifierTrainingRun(tuple(results), tuple(failures))
