"""Candidate generation backends for temporal hyperparameter search."""

from __future__ import annotations

from itertools import product

import numpy as np

from ..configuration import HyperparameterSearchConfig


class DeterministicGridBackend:
    """Return a seeded, bounded grid with the configured baseline first."""

    def candidates(
        self,
        config: HyperparameterSearchConfig,
        *,
        baseline: dict[str, object],
    ) -> tuple[dict[str, object], ...]:
        if not isinstance(config, HyperparameterSearchConfig):
            raise TypeError("config must be HyperparameterSearchConfig.")
        names = tuple(config.parameter_grid)
        combinations = [
            dict(zip(names, values, strict=True))
            for values in product(*(config.parameter_grid[name] for name in names))
        ]
        combinations = [
            value
            for value in combinations
            if any(baseline.get(name) != item for name, item in value.items())
        ]
        if combinations:
            permutation = np.random.default_rng(config.random_state).permutation(
                len(combinations)
            )
            combinations = [combinations[int(index)] for index in permutation]
        return tuple([{}, *combinations[: max(config.max_trials - 1, 0)]])


def require_optuna() -> object:
    """Import Optuna only when its explicitly selected backend is executed."""
    try:
        import optuna
    except ImportError as error:
        raise ImportError(
            "The optional Optuna search backend is not installed. Install "
            "'optuna' or use backend='deterministic_grid'."
        ) from error
    return optuna
