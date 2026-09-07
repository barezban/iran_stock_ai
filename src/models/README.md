# Fold-model training package

`src.models` trains and persists the evaluated fold-specific Stage A and Stage B
models. These models are immutable research/evaluation evidence; production
refitting and promotion live in `src.refit` and `src.registry`.

## Structure

- `configuration.py`, `contracts.py`, and `routing.py` define model policies,
  identities, plans, and target-to-family routing.
- `dataset_input.py` and `dataset_validation.py` load explicit model datasets.
- `quantile/`, `classification/`, and `ranking/` implement family pipelines.
- `search/` performs training-only temporal hyperparameter search.
- `predictions/` produces validation/test prediction artifacts.
- `persistence/` stores model binaries and fold evidence.
- `coordinator.py` orchestrates complete configured coverage.

## Flow

```text
explicit fold datasets -> validate/route -> temporal search -> family training
                       -> model artifact + held-out prediction artifacts
                       -> UnifiedModelTrainingRun
```

Required coverage is three joint quantile models, two calibrated classifiers,
and one ranker per horizon/fold. Inputs retain dataset and feature-selection
lineage; outputs are lightweight model/prediction references and reports.

## Public API

Use `UnifiedModelTrainingCoordinator` with a `ModelTrainingConfig` and explicit
dataset catalog. The family packages expose lower-level trainers for focused
use. Do not import refit or registry services through `src.models`.
