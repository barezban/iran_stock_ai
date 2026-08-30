"""DataFrame-free contracts for temporal hyperparameter search."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from src.core.cache import fingerprint
from src.validation import InnerTemporalPlan

from ..contracts import ModelKey


class SearchDirection(StrEnum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


def _parameters(value: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("parameters must be a mapping.")
    normalized = dict(sorted(value.items()))
    if any(not isinstance(name, str) or not name for name in normalized):
        raise ValueError("parameter names must be non-blank strings.")
    if any(
        not isinstance(item, (str, int, float, bool))
        or (isinstance(item, float) and not math.isfinite(item))
        for item in normalized.values()
    ):
        raise TypeError("parameter values must be finite JSON scalars.")
    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class HyperparameterTrial:
    """One candidate evaluated across every inner temporal fold."""

    trial_id: int
    parameters: Mapping[str, object]
    fold_scores: tuple[float, ...]
    mean_score: float
    score_std: float
    candidate_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.trial_id, int) or isinstance(self.trial_id, bool):
            raise TypeError("trial_id must be an integer.")
        if self.trial_id < 0:
            raise ValueError("trial_id cannot be negative.")
        parameters = _parameters(self.parameters)
        scores = tuple(float(value) for value in self.fold_scores)
        if not scores or any(not math.isfinite(value) for value in scores):
            raise ValueError("fold_scores must contain finite values.")
        mean = float(self.mean_score)
        deviation = float(self.score_std)
        if not math.isfinite(mean) or not math.isfinite(deviation) or deviation < 0.0:
            raise ValueError("Trial mean and standard deviation are invalid.")
        if not math.isclose(mean, sum(scores) / len(scores), abs_tol=1e-12):
            raise ValueError("mean_score differs from fold_scores.")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "fold_scores", scores)
        object.__setattr__(self, "mean_score", mean)
        object.__setattr__(self, "score_std", deviation)
        object.__setattr__(
            self,
            "candidate_fingerprint",
            fingerprint(dict(parameters)),
        )


@dataclass(frozen=True, slots=True)
class HyperparameterTrialFailure:
    """One failed candidate retained for a complete audit."""

    trial_id: int
    parameters: Mapping[str, object]
    error_type: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.trial_id, int) or isinstance(self.trial_id, bool):
            raise TypeError("trial_id must be an integer.")
        if self.trial_id < 0:
            raise ValueError("trial_id cannot be negative.")
        object.__setattr__(self, "parameters", _parameters(self.parameters))
        for name in ("error_type", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} cannot be blank.")


@dataclass(frozen=True, slots=True)
class TemporalSearchResult:
    """Best deterministic candidate and the complete inner-fold audit."""

    key: ModelKey
    backend: str
    objective_name: str
    direction: SearchDirection
    inner_plan: InnerTemporalPlan
    dataset_fingerprint: str
    search_configuration_fingerprint: str
    trials: tuple[HyperparameterTrial, ...]
    failures: tuple[HyperparameterTrialFailure, ...]
    best_trial_id: int
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        if self.backend not in ("deterministic_grid", "optuna"):
            raise ValueError("backend is unsupported.")
        if not isinstance(self.objective_name, str) or not self.objective_name.strip():
            raise ValueError("objective_name cannot be blank.")
        try:
            direction = SearchDirection(self.direction)
        except (TypeError, ValueError) as error:
            raise ValueError("direction is unsupported.") from error
        if not isinstance(self.inner_plan, InnerTemporalPlan):
            raise TypeError("inner_plan must be InnerTemporalPlan.")
        for name in ("dataset_fingerprint", "search_configuration_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")
        trials = tuple(sorted(self.trials, key=lambda value: value.trial_id))
        failures = tuple(sorted(self.failures, key=lambda value: value.trial_id))
        if not trials or any(
            not isinstance(value, HyperparameterTrial) for value in trials
        ):
            raise ValueError("At least one successful trial is required.")
        if any(not isinstance(value, HyperparameterTrialFailure) for value in failures):
            raise TypeError("failures must contain HyperparameterTrialFailure values.")
        identifiers = tuple(value.trial_id for value in trials) + tuple(
            value.trial_id for value in failures
        )
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Trial identifiers must be unique.")
        if self.best_trial_id not in {value.trial_id for value in trials}:
            raise ValueError("best_trial_id must identify a successful trial.")
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "trials", trials)
        object.__setattr__(self, "failures", failures)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "backend": self.backend,
                    "objective": self.objective_name,
                    "direction": direction.value,
                    "inner_plan": self.inner_plan.data_fingerprint,
                    "dataset": self.dataset_fingerprint,
                    "search_config": self.search_configuration_fingerprint,
                    "trials": tuple(
                        {
                            "id": value.trial_id,
                            "parameters": dict(value.parameters),
                            "scores": value.fold_scores,
                        }
                        for value in trials
                    ),
                    "failures": tuple(
                        {
                            "id": value.trial_id,
                            "parameters": dict(value.parameters),
                            "error": value.error_type,
                        }
                        for value in failures
                    ),
                    "best": self.best_trial_id,
                }
            ),
        )

    @property
    def best_trial(self) -> HyperparameterTrial:
        return next(
            value for value in self.trials if value.trial_id == self.best_trial_id
        )

    @property
    def best_parameters(self) -> Mapping[str, object]:
        """Return overrides to apply to the family configuration's booster."""
        return self.best_trial.parameters

    @property
    def best_parameter_overrides(self) -> Mapping[str, object]:
        """Explicit alias documenting that baseline parameters are not repeated."""
        return self.best_trial.parameters
