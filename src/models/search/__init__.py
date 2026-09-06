"""Public temporal hyperparameter-search API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .backends import DeterministicGridBackend, require_optuna
from .contracts import (
    HyperparameterTrial,
    HyperparameterTrialFailure,
    SearchDirection,
    TemporalSearchResult,
)

if TYPE_CHECKING:
    from .engine import TemporalHyperparameterSearch


def __getattr__(name: str) -> Any:
    """Load the search engine lazily to keep persistence contracts acyclic."""
    if name == "TemporalHyperparameterSearch":
        from .engine import TemporalHyperparameterSearch

        return TemporalHyperparameterSearch
    raise AttributeError(name)

__all__ = [
    "DeterministicGridBackend",
    "HyperparameterTrial",
    "HyperparameterTrialFailure",
    "SearchDirection",
    "TemporalHyperparameterSearch",
    "TemporalSearchResult",
    "require_optuna",
]
