"""Validated configuration for Stage A and Stage B model families."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from config.constants import QUANTILES, RANDOM_STATE, TOP_K
from config.settings import Settings
from src.validation import InnerExpandingWindowConfig


ErrorPolicy = Literal["raise", "skip"]
ComputeDevice = Literal["cpu", "cuda"]
ClassWeightPolicy = Literal["none", "balanced"]
QuantileCrossingPolicy = Literal["report", "report_and_project"]
LambdaRankPairMethod = Literal["topk", "mean"]
HyperparameterSearchBackend = Literal["deterministic_grid", "optuna"]
XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE = 31

_SEARCHABLE_XGBOOST_PARAMETERS = frozenset(
    {
        "n_estimators",
        "learning_rate",
        "max_depth",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
        "gamma",
        "max_bin",
    }
)


def _default_parameter_grid() -> dict[str, tuple[object, ...]]:
    return {
        "learning_rate": (0.02, 0.05),
        "max_depth": (4, 6),
        "min_child_weight": (1.0, 5.0),
        "subsample": (0.8, 1.0),
        "colsample_bytree": (0.8, 1.0),
    }


def _integer(
    name: str,
    value: Any,
    *,
    minimum: int,
    allow_minus_one: bool = False,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if allow_minus_one and value == -1:
        return value
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _finite(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None:
        invalid = normalized < minimum if minimum_inclusive else normalized <= minimum
        if invalid:
            relation = "at least" if minimum_inclusive else "greater than"
            raise ValueError(f"{name} must be {relation} {minimum}.")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return normalized


def _quantiles(values: Any) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("quantiles must be an iterable of numeric levels.")
    try:
        normalized = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise TypeError("quantiles must contain numeric levels.") from error
    if len(normalized) < 2:
        raise ValueError("A joint quantile model requires at least two quantiles.")
    if any(not math.isfinite(value) or not 0.0 < value < 1.0 for value in normalized):
        raise ValueError("quantiles must be finite and strictly between zero and one.")
    if tuple(sorted(set(normalized))) != normalized:
        raise ValueError("quantiles must be unique and strictly increasing.")
    return normalized


@dataclass(frozen=True, slots=True)
class XGBoostConfig:
    """Parameters shared by all supported XGBoost estimators.

    Objectives and evaluation metrics are deliberately owned by specialized
    model-family configurations and cannot be overridden through this common
    contract.
    """

    n_estimators: int = 1_000
    learning_rate: float = 0.03
    max_depth: int = 6
    min_child_weight: float = 1.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    gamma: float = 0.0
    max_bin: int = 256
    early_stopping_rounds: int = 50
    random_state: int = RANDOM_STATE
    n_jobs: int = -1
    device: ComputeDevice = "cpu"
    tree_method: Literal["hist"] = "hist"
    verbosity: int = 0

    def __post_init__(self) -> None:
        for name, minimum in (
            ("n_estimators", 1),
            ("max_depth", 1),
            ("max_bin", 2),
            ("early_stopping_rounds", 1),
        ):
            object.__setattr__(
                self,
                name,
                _integer(name, getattr(self, name), minimum=minimum),
            )
        object.__setattr__(
            self,
            "random_state",
            _integer("random_state", self.random_state, minimum=0),
        )
        object.__setattr__(
            self,
            "n_jobs",
            _integer("n_jobs", self.n_jobs, minimum=1, allow_minus_one=True),
        )
        object.__setattr__(
            self,
            "verbosity",
            _integer("verbosity", self.verbosity, minimum=0),
        )
        if self.verbosity > 3:
            raise ValueError("verbosity must be between zero and three.")
        object.__setattr__(
            self,
            "learning_rate",
            _finite(
                "learning_rate",
                self.learning_rate,
                minimum=0.0,
                maximum=1.0,
                minimum_inclusive=False,
            ),
        )
        object.__setattr__(
            self,
            "min_child_weight",
            _finite("min_child_weight", self.min_child_weight, minimum=0.0),
        )
        for name in ("subsample", "colsample_bytree"):
            object.__setattr__(
                self,
                name,
                _finite(
                    name,
                    getattr(self, name),
                    minimum=0.0,
                    maximum=1.0,
                    minimum_inclusive=False,
                ),
            )
        for name in ("reg_alpha", "reg_lambda", "gamma"):
            object.__setattr__(
                self,
                name,
                _finite(name, getattr(self, name), minimum=0.0),
            )
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'.")
        if self.tree_method != "hist":
            raise ValueError("tree_method must be 'hist'.")

    def estimator_parameters(self) -> dict[str, object]:
        """Return backend parameters that do not contain a task objective."""
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "gamma": self.gamma,
            "max_bin": self.max_bin,
            "early_stopping_rounds": self.early_stopping_rounds,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "device": self.device,
            "tree_method": self.tree_method,
            "verbosity": self.verbosity,
        }


@dataclass(frozen=True, slots=True)
class JointQuantileModelConfig:
    """One multi-output XGBoost model for all configured quantile levels."""

    booster: XGBoostConfig = field(default_factory=XGBoostConfig)
    quantiles: tuple[float, ...] = QUANTILES
    crossing_policy: QuantileCrossingPolicy = "report_and_project"

    def __post_init__(self) -> None:
        if not isinstance(self.booster, XGBoostConfig):
            raise TypeError("booster must be XGBoostConfig.")
        object.__setattr__(self, "quantiles", _quantiles(self.quantiles))
        if self.crossing_policy not in ("report", "report_and_project"):
            raise ValueError(
                "crossing_policy must be 'report' or 'report_and_project'."
            )

    @property
    def objective(self) -> str:
        return "reg:quantileerror"

    def estimator_parameters(self) -> dict[str, object]:
        return {
            **self.booster.estimator_parameters(),
            "objective": self.objective,
            "quantile_alpha": self.quantiles,
        }


@dataclass(frozen=True, slots=True)
class IsotonicCalibrationConfig:
    """Validation-only isotonic calibration sufficiency requirements."""

    minimum_samples: int = 1_000
    minimum_positives: int = 50
    minimum_negatives: int = 50
    out_of_bounds: Literal["clip"] = "clip"

    def __post_init__(self) -> None:
        for name in ("minimum_samples", "minimum_positives", "minimum_negatives"):
            object.__setattr__(
                self,
                name,
                _integer(name, getattr(self, name), minimum=1),
            )
        if self.minimum_positives + self.minimum_negatives > self.minimum_samples:
            raise ValueError(
                "minimum_samples must cover minimum positive and negative counts."
            )
        if self.out_of_bounds != "clip":
            raise ValueError("out_of_bounds must be 'clip'.")

    @property
    def method(self) -> str:
        return "isotonic"


@dataclass(frozen=True, slots=True)
class ClassifierModelConfig:
    """Configuration for one calibrated binary XGBoost classifier."""

    booster: XGBoostConfig = field(default_factory=XGBoostConfig)
    calibration: IsotonicCalibrationConfig = field(
        default_factory=IsotonicCalibrationConfig
    )
    class_weight_policy: ClassWeightPolicy = "balanced"

    def __post_init__(self) -> None:
        if not isinstance(self.booster, XGBoostConfig):
            raise TypeError("booster must be XGBoostConfig.")
        if not isinstance(self.calibration, IsotonicCalibrationConfig):
            raise TypeError("calibration must be IsotonicCalibrationConfig.")
        if self.class_weight_policy not in ("none", "balanced"):
            raise ValueError("class_weight_policy must be 'none' or 'balanced'.")

    @property
    def objective(self) -> str:
        return "binary:logistic"

    @property
    def evaluation_metric(self) -> str:
        return "logloss"

    def estimator_parameters(self) -> dict[str, object]:
        return {
            **self.booster.estimator_parameters(),
            "objective": self.objective,
            "eval_metric": self.evaluation_metric,
        }


@dataclass(frozen=True, slots=True)
class RankingModelConfig:
    """Configuration for one date-grouped Stage B XGBoost ranker."""

    booster: XGBoostConfig = field(default_factory=XGBoostConfig)
    top_k: int = TOP_K
    pair_method: LambdaRankPairMethod = "topk"
    pairs_per_sample: int = TOP_K
    maximum_relevance_grade: int = XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE

    def __post_init__(self) -> None:
        if not isinstance(self.booster, XGBoostConfig):
            raise TypeError("booster must be XGBoostConfig.")
        object.__setattr__(self, "top_k", _integer("top_k", self.top_k, minimum=1))
        object.__setattr__(
            self,
            "pairs_per_sample",
            _integer("pairs_per_sample", self.pairs_per_sample, minimum=1),
        )
        object.__setattr__(
            self,
            "maximum_relevance_grade",
            _integer(
                "maximum_relevance_grade",
                self.maximum_relevance_grade,
                minimum=1,
            ),
        )
        if self.pair_method not in ("topk", "mean"):
            raise ValueError("pair_method must be 'topk' or 'mean'.")

    @property
    def objective(self) -> str:
        return "rank:ndcg"

    @property
    def evaluation_metric(self) -> str:
        return f"ndcg@{self.top_k}"

    @property
    def exponential_gain(self) -> bool:
        """Whether the configured grades support XGBoost exponential gain."""
        return self.maximum_relevance_grade <= XGBOOST_MAXIMUM_EXPONENTIAL_GAIN_GRADE

    def estimator_parameters(self) -> dict[str, object]:
        return {
            **self.booster.estimator_parameters(),
            "objective": self.objective,
            "eval_metric": self.evaluation_metric,
            "lambdarank_pair_method": self.pair_method,
            "lambdarank_num_pair_per_sample": self.pairs_per_sample,
            "ndcg_exp_gain": self.exponential_gain,
        }


@dataclass(frozen=True, slots=True)
class HyperparameterSearchConfig:
    """Deterministic inner temporal-search policy with optional Optuna backend."""

    enabled: bool = False
    backend: HyperparameterSearchBackend = "deterministic_grid"
    inner_window: InnerExpandingWindowConfig = field(
        default_factory=InnerExpandingWindowConfig
    )
    parameter_grid: Mapping[str, tuple[object, ...]] = field(
        default_factory=_default_parameter_grid
    )
    max_trials: int = 24
    random_state: int = RANDOM_STATE

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be boolean.")
        if self.backend not in ("deterministic_grid", "optuna"):
            raise ValueError("backend must be 'deterministic_grid' or 'optuna'.")
        if not isinstance(self.inner_window, InnerExpandingWindowConfig):
            raise TypeError("inner_window must be InnerExpandingWindowConfig.")
        object.__setattr__(
            self,
            "max_trials",
            _integer("max_trials", self.max_trials, minimum=1),
        )
        object.__setattr__(
            self,
            "random_state",
            _integer("random_state", self.random_state, minimum=0),
        )
        if not isinstance(self.parameter_grid, Mapping):
            raise TypeError("parameter_grid must be a mapping.")
        normalized: dict[str, tuple[object, ...]] = {}
        for raw_name, raw_values in sorted(
            self.parameter_grid.items(),
            key=lambda item: str(item[0]),
        ):
            if not isinstance(raw_name, str) or raw_name not in (
                _SEARCHABLE_XGBOOST_PARAMETERS
            ):
                raise ValueError(f"Unsupported XGBoost search parameter: {raw_name!r}.")
            if isinstance(raw_values, (str, bytes)):
                raise TypeError(f"Search values for {raw_name} must be iterable.")
            try:
                values = tuple(raw_values)
            except TypeError as error:
                raise TypeError(
                    f"Search values for {raw_name} must be iterable."
                ) from error
            if any(
                not isinstance(value, (str, int, float, bool))
                or (isinstance(value, float) and not math.isfinite(value))
                for value in values
            ):
                raise TypeError(
                    f"Search values for {raw_name} must be finite JSON scalars."
                )
            if not values or len(values) != len(set(values)):
                raise ValueError(
                    f"Search values for {raw_name} must be non-empty and unique."
                )
            normalized[raw_name] = values
        object.__setattr__(self, "parameter_grid", MappingProxyType(normalized))


@dataclass(frozen=True, slots=True)
class ModelTrainingConfig:
    """Top-level policy shared by the future model-training coordinator."""

    quantile: JointQuantileModelConfig = field(default_factory=JointQuantileModelConfig)
    classifier: ClassifierModelConfig = field(default_factory=ClassifierModelConfig)
    ranking: RankingModelConfig = field(default_factory=RankingModelConfig)
    hyperparameter_search: HyperparameterSearchConfig = field(
        default_factory=HyperparameterSearchConfig
    )
    max_workers: int = 1
    error_policy: ErrorPolicy = "raise"
    persist_test_predictions: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.quantile, JointQuantileModelConfig):
            raise TypeError("quantile must be JointQuantileModelConfig.")
        if not isinstance(self.classifier, ClassifierModelConfig):
            raise TypeError("classifier must be ClassifierModelConfig.")
        if not isinstance(self.ranking, RankingModelConfig):
            raise TypeError("ranking must be RankingModelConfig.")
        if not isinstance(self.hyperparameter_search, HyperparameterSearchConfig):
            raise TypeError("hyperparameter_search must be HyperparameterSearchConfig.")
        object.__setattr__(
            self,
            "max_workers",
            _integer("max_workers", self.max_workers, minimum=1, allow_minus_one=True),
        )
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be 'raise' or 'skip'.")
        if not isinstance(self.persist_test_predictions, bool):
            raise TypeError("persist_test_predictions must be boolean.")

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        relevance_grade_count: int = 32,
        **overrides: Any,
    ) -> ModelTrainingConfig:
        """Build reproducible model defaults from validated project settings."""
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        grade_count = _integer(
            "relevance_grade_count",
            relevance_grade_count,
            minimum=2,
        )
        protected = {"quantile", "classifier", "ranking"}
        overlap = sorted(protected.intersection(overrides))
        if overlap:
            raise TypeError(
                f"Settings-derived model configurations cannot be overridden: {overlap}."
            )
        common = XGBoostConfig(
            random_state=settings.random_state,
            n_jobs=settings.n_jobs,
        )
        return cls(
            quantile=JointQuantileModelConfig(
                booster=common,
                quantiles=settings.quantiles,
            ),
            classifier=ClassifierModelConfig(booster=common),
            ranking=RankingModelConfig(
                booster=common,
                top_k=settings.top_k,
                maximum_relevance_grade=grade_count - 1,
            ),
            **overrides,
        )
