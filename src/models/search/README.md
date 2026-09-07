# Hyperparameter search package

`src.models.search` performs deterministic, leakage-safe hyperparameter search
inside each training fold.

## Structure

- `contracts.py` defines directions, trials, failures, and temporal results.
- `backends.py` provides deterministic grid search and optional Optuna loading.
- `engine.py` evaluates candidates across inner expanding-window folds.

## Flow

```text
training partition + inner temporal plan + parameter space
  -> candidate trials -> validation metric aggregation
  -> deterministic winner + complete search evidence
```

Inputs are training-only data, an explicit objective/direction, estimator
factory, and search configuration. Outputs are `TemporalSearchResult` contracts;
test metrics must never influence candidate selection.

Use `TemporalHyperparameterSearch` as the main API. Backends must preserve trial
ordering, failures, selected parameters, and fingerprints so production refit
can reconstruct the accepted choices.
