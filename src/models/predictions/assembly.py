"""Leakage-aware assembly of aligned model outputs into prediction tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.artifacts import ArtifactReference
from src.core.exceptions import ArtifactContractError
from src.core.dataset import DatasetSplit
from src.dataset_builder import TargetFoldDataset

from ..contracts import ModelFamily, ModelTrainingSpec
from ..quantile import JointQuantilePrediction, quantile_label
from .contracts import (
    DATE_COLUMN,
    FAMILY_COLUMN,
    FOLD_COLUMN,
    HORIZON_COLUMN,
    IDENTITY_COLUMNS,
    PARTITION_COLUMN,
    SYMBOL_COLUMN,
    TARGET_COLUMN,
    ModelPredictionSet,
    PredictionPartition,
)


class ModelPredictionAssembler:
    """Attach fold identities to validation and test model outputs."""

    def assemble_quantiles(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        *,
        validation: JointQuantilePrediction,
        test: JointQuantilePrediction,
    ) -> ModelPredictionSet:
        self._validate_context(
            specification,
            dataset,
            model_reference,
            ModelFamily.QUANTILE,
        )
        frames = tuple(
            self._quantile_partition(
                specification,
                getattr(dataset.dataset, partition.value),
                partition,
                prediction,
            )
            for partition, prediction in (
                (PredictionPartition.VALIDATION, validation),
                (PredictionPartition.TEST, test),
            )
        )
        return self._result(specification, model_reference, frames)

    def assemble_classifier(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        *,
        raw_validation: object,
        calibrated_validation: object,
        raw_test: object,
        calibrated_test: object,
    ) -> ModelPredictionSet:
        self._validate_context(
            specification,
            dataset,
            model_reference,
            ModelFamily.CLASSIFICATION,
        )
        frames = (
            self._classifier_partition(
                specification,
                dataset.dataset.validation,
                PredictionPartition.VALIDATION,
                raw_validation,
                calibrated_validation,
            ),
            self._classifier_partition(
                specification,
                dataset.dataset.test,
                PredictionPartition.TEST,
                raw_test,
                calibrated_test,
            ),
        )
        return self._result(specification, model_reference, frames)

    def assemble_ranking(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        *,
        validation_score: object,
        test_score: object,
    ) -> ModelPredictionSet:
        self._validate_context(
            specification,
            dataset,
            model_reference,
            ModelFamily.RANKING,
        )
        frames = (
            self._ranking_partition(
                specification,
                dataset.dataset.validation,
                PredictionPartition.VALIDATION,
                validation_score,
            ),
            self._ranking_partition(
                specification,
                dataset.dataset.test,
                PredictionPartition.TEST,
                test_score,
            ),
        )
        return self._result(specification, model_reference, frames)

    @staticmethod
    def _validate_context(
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        family: ModelFamily,
    ) -> None:
        if not isinstance(specification, ModelTrainingSpec):
            raise TypeError("specification must be ModelTrainingSpec.")
        if not isinstance(dataset, TargetFoldDataset):
            raise TypeError("dataset must be TargetFoldDataset.")
        if not isinstance(model_reference, ArtifactReference):
            raise TypeError("model_reference must be ArtifactReference.")
        if specification.key.family is not family:
            raise ValueError(f"A {family.value} specification is required.")
        if (
            dataset.key != specification.key.dataset_key
            or dataset.data_fingerprint != specification.dataset_fingerprint
            or dataset.selection_reference != specification.selection_reference
            or dataset.selected_features != specification.feature_columns
            or model_reference.name != f"trained_model:{specification.key.name}"
        ):
            raise ArtifactContractError(
                "Prediction inputs differ from model and dataset lineage."
            )

    def _quantile_partition(
        self,
        specification: ModelTrainingSpec,
        split: DatasetSplit,
        partition: PredictionPartition,
        prediction: JointQuantilePrediction,
    ) -> pd.DataFrame:
        if not isinstance(prediction, JointQuantilePrediction):
            raise TypeError("prediction must be JointQuantilePrediction.")
        if (
            prediction.quantiles != specification.key.quantiles
            or not prediction.values.index.equals(split.X.index)
            or not prediction.raw_values.index.equals(split.X.index)
        ):
            raise ArtifactContractError(
                f"{partition.value} quantiles do not align with the fold dataset."
            )
        frame = self._identities(specification, split, partition)
        labels = tuple(quantile_label(value) for value in prediction.quantiles)
        for label in labels:
            frame[f"Raw_{label}"] = prediction.raw_values[label].to_numpy(copy=True)
        for label in labels:
            frame[label] = prediction.values[label].to_numpy(copy=True)
        raw = prediction.raw_values.to_numpy(dtype=np.float64)
        effective = prediction.values.to_numpy(dtype=np.float64)
        frame["QuantileProjected"] = np.not_equal(raw, effective).any(axis=1)
        return frame

    def _classifier_partition(
        self,
        specification: ModelTrainingSpec,
        split: DatasetSplit,
        partition: PredictionPartition,
        raw_probability: object,
        calibrated_probability: object,
    ) -> pd.DataFrame:
        raw = self._vector(raw_probability, len(split.X), "raw_probability")
        calibrated = self._vector(
            calibrated_probability,
            len(split.X),
            "calibrated_probability",
        )
        if ((raw < 0.0) | (raw > 1.0)).any() or (
            (calibrated < 0.0) | (calibrated > 1.0)
        ).any():
            raise ValueError("Classifier probabilities must lie in [0, 1].")
        frame = self._identities(specification, split, partition)
        frame["RawProbability"] = raw
        frame["CalibratedProbability"] = calibrated
        return frame

    def _ranking_partition(
        self,
        specification: ModelTrainingSpec,
        split: DatasetSplit,
        partition: PredictionPartition,
        score: object,
    ) -> pd.DataFrame:
        values = self._vector(score, len(split.X), "ranking_score")
        frame = self._identities(specification, split, partition)
        frame["RankingScore"] = values
        frame["Rank"] = (
            frame.groupby(DATE_COLUMN, sort=False)["RankingScore"]
            .rank(method="first", ascending=False)
            .astype("int32")
        )
        return frame

    @staticmethod
    def _vector(value: object, rows: int, name: str) -> np.ndarray:
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise TypeError(f"{name} must be numeric.") from error
        if array.shape != (rows,) or not np.isfinite(array).all():
            raise ValueError(f"{name} must be one finite value per dataset row.")
        return array.copy()

    @staticmethod
    def _identities(
        specification: ModelTrainingSpec,
        split: DatasetSplit,
        partition: PredictionPartition,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                DATE_COLUMN: split.dates.to_numpy(copy=True),
                SYMBOL_COLUMN: split.symbols.to_numpy(copy=True),
                HORIZON_COLUMN: specification.key.horizon,
                FOLD_COLUMN: specification.key.fold_id,
                PARTITION_COLUMN: partition.value,
                TARGET_COLUMN: specification.key.target_name,
                FAMILY_COLUMN: specification.key.family.value,
            },
            index=split.X.index.copy(),
            columns=IDENTITY_COLUMNS,
        ).reset_index(drop=True)

    @staticmethod
    def _result(
        specification: ModelTrainingSpec,
        model_reference: ArtifactReference,
        frames: tuple[pd.DataFrame, ...],
    ) -> ModelPredictionSet:
        return ModelPredictionSet(
            key=specification.key,
            values=pd.concat(frames, ignore_index=True),
            model_reference=model_reference,
            dataset_reference=specification.dataset_reference,
            dataset_fingerprint=specification.dataset_fingerprint,
        )
