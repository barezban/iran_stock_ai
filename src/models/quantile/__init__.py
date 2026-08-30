"""Public Stage A joint-quantile model API."""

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
from .training import JointQuantileModelTrainer, JointQuantileTrainingPipeline

__all__ = [
    "JointQuantileModelTrainer",
    "JointQuantilePrediction",
    "JointQuantileTrainingPipeline",
    "JointQuantileTrainingRun",
    "JointQuantileXGBoostAdapter",
    "QuantileModelTrainingResult",
    "QuantilePartitionMetrics",
    "QuantileTrainingFailure",
    "QuantileTrainingReport",
    "quantile_label",
]
