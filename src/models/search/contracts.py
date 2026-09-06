"""DataFrame-free contracts for temporal hyperparameter search."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import cast

import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.validation import InnerTemporalFold, InnerTemporalPlan

from ..contracts import ModelBackend, ModelFamily, ModelKey, ModelStage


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

    def to_dict(self) -> dict[str, object]:
        """Return a canonical JSON-compatible trial payload."""
        return {
            "trial_id": self.trial_id,
            "parameters": dict(self.parameters),
            "fold_scores": list(self.fold_scores),
            "mean_score": self.mean_score,
            "score_std": self.score_std,
            "candidate_fingerprint": self.candidate_fingerprint,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> HyperparameterTrial:
        """Reconstruct and verify one serialized successful trial."""
        if not isinstance(value, Mapping):
            raise TypeError("Serialized trial must be a mapping.")
        try:
            result = cls(
                trial_id=int(cast(int, value["trial_id"])),
                parameters=cast(Mapping[str, object], value["parameters"]),
                fold_scores=tuple(
                    float(cast(float, item))
                    for item in cast(list[object], value["fold_scores"])
                ),
                mean_score=float(cast(float, value["mean_score"])),
                score_std=float(cast(float, value["score_std"])),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Serialized hyperparameter trial is invalid."
            ) from error
        if value.get("candidate_fingerprint") != result.candidate_fingerprint:
            raise ArtifactContractError(
                "Serialized trial candidate fingerprint is invalid."
            )
        return result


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

    def to_dict(self) -> dict[str, object]:
        """Return a canonical JSON-compatible failed-trial payload."""
        return {
            "trial_id": self.trial_id,
            "parameters": dict(self.parameters),
            "error_type": self.error_type,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> HyperparameterTrialFailure:
        """Reconstruct one serialized failed trial."""
        if not isinstance(value, Mapping):
            raise TypeError("Serialized trial failure must be a mapping.")
        try:
            return cls(
                trial_id=int(cast(int, value["trial_id"])),
                parameters=cast(Mapping[str, object], value["parameters"]),
                error_type=str(value["error_type"]),
                message=str(value["message"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Serialized hyperparameter trial failure is invalid."
            ) from error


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

    def to_dict(self) -> dict[str, object]:
        """Return the complete, canonical inner-search audit payload."""
        return {
            "key": _model_key_to_dict(self.key),
            "backend": self.backend,
            "objective_name": self.objective_name,
            "direction": self.direction.value,
            "inner_plan": _inner_plan_to_dict(self.inner_plan),
            "dataset_fingerprint": self.dataset_fingerprint,
            "search_configuration_fingerprint": (
                self.search_configuration_fingerprint
            ),
            "trials": [value.to_dict() for value in self.trials],
            "failures": [value.to_dict() for value in self.failures],
            "best_trial_id": self.best_trial_id,
            "data_fingerprint": self.data_fingerprint,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TemporalSearchResult:
        """Reconstruct and fully verify a persisted inner-search audit."""
        if not isinstance(value, Mapping):
            raise TypeError("Serialized temporal search must be a mapping.")
        try:
            raw_trials = cast(list[object], value["trials"])
            raw_failures = cast(list[object], value["failures"])
            result = cls(
                key=_model_key_from_dict(
                    cast(Mapping[str, object], value["key"])
                ),
                backend=str(value["backend"]),
                objective_name=str(value["objective_name"]),
                direction=SearchDirection(str(value["direction"])),
                inner_plan=_inner_plan_from_dict(
                    cast(Mapping[str, object], value["inner_plan"])
                ),
                dataset_fingerprint=str(value["dataset_fingerprint"]),
                search_configuration_fingerprint=str(
                    value["search_configuration_fingerprint"]
                ),
                trials=tuple(
                    HyperparameterTrial.from_dict(
                        cast(Mapping[str, object], item)
                    )
                    for item in raw_trials
                ),
                failures=tuple(
                    HyperparameterTrialFailure.from_dict(
                        cast(Mapping[str, object], item)
                    )
                    for item in raw_failures
                ),
                best_trial_id=int(cast(int, value["best_trial_id"])),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Serialized temporal hyperparameter search is invalid."
            ) from error
        if value.get("data_fingerprint") != result.data_fingerprint:
            raise ArtifactContractError(
                "Temporal-search data fingerprint is inconsistent."
            )
        return result


def _model_key_to_dict(value: ModelKey) -> dict[str, object]:
    return {
        "stage": value.stage.value,
        "family": value.family.value,
        "target_name": value.target_name,
        "horizon": value.horizon,
        "fold_id": value.fold_id,
        "backend": value.backend.value,
        "quantiles": list(value.quantiles),
    }


def _model_key_from_dict(value: Mapping[str, object]) -> ModelKey:
    try:
        return ModelKey(
            stage=ModelStage(str(value["stage"])),
            family=ModelFamily(str(value["family"])),
            target_name=str(value["target_name"]),
            horizon=int(cast(int, value["horizon"])),
            fold_id=int(cast(int, value["fold_id"])),
            backend=ModelBackend(str(value["backend"])),
            quantiles=tuple(
                float(cast(float, item))
                for item in cast(list[object], value["quantiles"])
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Serialized model key is invalid.") from error


def _inner_plan_to_dict(value: InnerTemporalPlan) -> dict[str, object]:
    return {
        "horizon": value.horizon,
        "outer_training_fingerprint": value.outer_training_fingerprint,
        "folds": [
            {
                "fold_id": fold.fold_id,
                "horizon": fold.horizon,
                "train_dates": [item.isoformat() for item in fold.train_dates],
                "validation_dates": [
                    item.isoformat() for item in fold.validation_dates
                ],
                "purge_sessions": fold.purge_sessions,
                "data_fingerprint": fold.data_fingerprint,
            }
            for fold in value.folds
        ],
        "data_fingerprint": value.data_fingerprint,
    }


def _inner_plan_from_dict(value: Mapping[str, object]) -> InnerTemporalPlan:
    try:
        folds = tuple(
            _inner_fold_from_dict(cast(Mapping[str, object], item))
            for item in cast(list[object], value["folds"])
        )
        result = InnerTemporalPlan(
            horizon=int(cast(int, value["horizon"])),
            outer_training_fingerprint=str(value["outer_training_fingerprint"]),
            folds=folds,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError(
            "Serialized inner temporal plan is invalid."
        ) from error
    if value.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Inner-plan fingerprint is inconsistent.")
    return result


def _inner_fold_from_dict(value: Mapping[str, object]) -> InnerTemporalFold:
    try:
        result = InnerTemporalFold(
            fold_id=int(cast(int, value["fold_id"])),
            horizon=int(cast(int, value["horizon"])),
            train_dates=pd.DatetimeIndex(
                cast(list[object], value["train_dates"])
            ),
            validation_dates=pd.DatetimeIndex(
                cast(list[object], value["validation_dates"])
            ),
            purge_sessions=int(cast(int, value["purge_sessions"])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError(
            "Serialized inner temporal fold is invalid."
        ) from error
    if value.get("data_fingerprint") != result.data_fingerprint:
        raise ArtifactContractError("Inner-fold fingerprint is inconsistent.")
    return result
