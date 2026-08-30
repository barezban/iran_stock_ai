"""Public Stage A calibrated binary-classifier API."""

from .artifact import (
    CalibratedClassifierArtifactBundle,
    CalibratedClassifierArtifactReader,
)
from .calibration import (
    ISOTONIC_CALIBRATION_FORMAT_VERSION,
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
from .training import BinaryClassifierTrainer, BinaryClassifierTrainingPipeline

__all__ = [
    "BinaryClassifierTrainer",
    "BinaryClassifierTrainingPipeline",
    "BinaryPartitionMetrics",
    "BinaryXGBoostClassifierAdapter",
    "CalibratedBinaryClassifier",
    "CalibratedClassifierArtifactBundle",
    "CalibratedClassifierArtifactReader",
    "ClassifierModelTrainingResult",
    "ClassifierTrainingFailure",
    "ClassifierTrainingReport",
    "ClassifierTrainingRun",
    "ISOTONIC_CALIBRATION_FORMAT_VERSION",
    "ISOTONIC_CALIBRATOR_ATTACHMENT",
    "IsotonicCalibrationModel",
    "IsotonicCalibrationReport",
]
