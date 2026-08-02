"""Training and evaluation result contracts for all modeling stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from .exceptions import ModelTrainingError


def _optional_finite(name: str, value: float | None) -> None:
    if value is not None and not np.isfinite(value):
        raise ValueError(f"{name} must be finite when provided.")


def _unit_interval(name: str, value: float | None) -> None:
    _optional_finite(name, value)
    if value is not None and not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between zero and one.")


def _freeze_float_mapping(
    values: Mapping[str | float, float],
) -> Mapping[str | float, float]:
    normalized: dict[str | float, float] = {}
    for name, value in values.items():
        numeric_value = float(value)
        if not np.isfinite(numeric_value):
            raise ValueError(f"Metric {name!r} must be finite.")
        normalized[name] = numeric_value
    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Traceable outcome from fitting one model artifact."""

    model_name: str
    model_version: str
    dataset_fingerprint: str
    training_cutoff: pd.Timestamp | str
    scores: Mapping[str, float]
    best_iteration: int | None = None
    artifact_path: str | None = None
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def __post_init__(self) -> None:
        if not self.model_name.strip() or not self.model_version.strip():
            raise ModelTrainingError("model_name and model_version cannot be blank.")
        if not self.dataset_fingerprint.strip():
            raise ModelTrainingError("dataset_fingerprint cannot be blank.")
        try:
            cutoff = pd.Timestamp(self.training_cutoff)
        except (TypeError, ValueError) as error:
            raise ModelTrainingError("training_cutoff must be valid.") from error
        if pd.isna(cutoff):
            raise ModelTrainingError("training_cutoff must be valid.")
        object.__setattr__(self, "training_cutoff", cutoff)
        if self.best_iteration is not None and self.best_iteration < 0:
            raise ModelTrainingError("best_iteration cannot be negative.")
        if not self.scores:
            raise ModelTrainingError("scores cannot be empty.")
        try:
            scores = _freeze_float_mapping(self.scores)
        except ValueError as error:
            raise ModelTrainingError(str(error)) from error
        object.__setattr__(self, "scores", scores)


@dataclass(frozen=True, slots=True)
class QuantileMetrics:
    """Pointwise and selection metrics for one quantile target."""

    pinball_loss: Mapping[float, float]
    coverage: float | None = None
    mean_interval_width: float | None = None
    ndcg_at_k: float | None = None
    precision_at_k: float | None = None
    spearman: float | None = None
    top_k_return: float | None = None
    k: int = 10

    def __post_init__(self) -> None:
        losses = _freeze_float_mapping(self.pinball_loss)
        if not losses:
            raise ValueError("pinball_loss cannot be empty.")
        if any(not isinstance(level, float) or not 0.0 < level < 1.0 for level in losses):
            raise ValueError("Pinball-loss keys must be quantiles between zero and one.")
        if any(value < 0 for value in losses.values()):
            raise ValueError("Pinball losses cannot be negative.")
        object.__setattr__(self, "pinball_loss", losses)
        if self.k <= 0:
            raise ValueError("k must be positive.")
        _unit_interval("coverage", self.coverage)
        _unit_interval("ndcg_at_k", self.ndcg_at_k)
        _unit_interval("precision_at_k", self.precision_at_k)
        if self.mean_interval_width is not None and self.mean_interval_width < 0:
            raise ValueError("mean_interval_width cannot be negative.")
        _optional_finite("mean_interval_width", self.mean_interval_width)
        _optional_finite("spearman", self.spearman)
        if self.spearman is not None and not -1.0 <= self.spearman <= 1.0:
            raise ValueError("spearman must be between -1 and one.")
        _optional_finite("top_k_return", self.top_k_return)


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Discrimination and calibration metrics for one classifier."""

    brier_score: float
    log_loss: float
    expected_calibration_error: float
    roc_auc: float | None = None
    positive_rate: float | None = None
    calibrated: bool = True

    def __post_init__(self) -> None:
        _unit_interval("brier_score", self.brier_score)
        _unit_interval(
            "expected_calibration_error",
            self.expected_calibration_error,
        )
        if not np.isfinite(self.log_loss) or self.log_loss < 0:
            raise ValueError("log_loss must be finite and non-negative.")
        _unit_interval("roc_auc", self.roc_auc)
        _unit_interval("positive_rate", self.positive_rate)


@dataclass(frozen=True, slots=True)
class RankingMetrics:
    """Stage-B ranking and Top-K portfolio performance metrics."""

    ndcg_at_k: float
    map_at_k: float
    precision_at_k: float
    spearman: float
    top_k_return: float
    top_k_sharpe: float
    top_k_drawdown: float
    information_ratio: float
    k: int = 10

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValueError("k must be positive.")
        _unit_interval("ndcg_at_k", self.ndcg_at_k)
        _unit_interval("map_at_k", self.map_at_k)
        _unit_interval("precision_at_k", self.precision_at_k)
        if not -1.0 <= self.spearman <= 1.0:
            raise ValueError("spearman must be between -1 and one.")
        for name, value in (
            ("top_k_return", self.top_k_return),
            ("top_k_sharpe", self.top_k_sharpe),
            ("top_k_drawdown", self.top_k_drawdown),
            ("information_ratio", self.information_ratio),
        ):
            _optional_finite(name, value)
        if self.top_k_drawdown < 0:
            raise ValueError("top_k_drawdown must be a non-negative magnitude.")


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Complete evaluation output for Stage A and Stage B models."""

    dataset_fingerprint: str
    evaluation_start: pd.Timestamp | str
    evaluation_end: pd.Timestamp | str
    quantile: Mapping[str, QuantileMetrics] = field(default_factory=dict)
    classification: Mapping[str, ClassificationMetrics] = field(default_factory=dict)
    ranking: RankingMetrics | None = None
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def __post_init__(self) -> None:
        if not self.dataset_fingerprint.strip():
            raise ValueError("dataset_fingerprint cannot be blank.")
        start = pd.Timestamp(self.evaluation_start)
        end = pd.Timestamp(self.evaluation_end)
        if pd.isna(start) or pd.isna(end) or start > end:
            raise ValueError("Evaluation dates must be valid and increasing.")
        if not self.quantile and not self.classification and self.ranking is None:
            raise ValueError("At least one evaluation metric group is required.")
        if any(not isinstance(value, QuantileMetrics) for value in self.quantile.values()):
            raise TypeError("quantile values must be QuantileMetrics.")
        if any(
            not isinstance(value, ClassificationMetrics)
            for value in self.classification.values()
        ):
            raise TypeError("classification values must be ClassificationMetrics.")
        if self.ranking is not None and not isinstance(self.ranking, RankingMetrics):
            raise TypeError("ranking must be RankingMetrics when provided.")
        object.__setattr__(self, "evaluation_start", start)
        object.__setattr__(self, "evaluation_end", end)
        object.__setattr__(self, "quantile", MappingProxyType(dict(self.quantile)))
        object.__setattr__(
            self,
            "classification",
            MappingProxyType(dict(self.classification)),
        )
