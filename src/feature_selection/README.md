# Feature selection package

`src.feature_selection` owns leakage-safe unsupervised and supervised feature
selection. Keeping it outside `src.features` preserves the package dependency
direction: feature generation does not know about targets or walk-forward folds.

## Structure

- `unsupervised.py` removes duplicate, constant, low-variance, and otherwise
  unsuitable columns without labels.
- `supervised.py` composes label-aware selectors within training boundaries.
- `feature_selector.py` provides common selectors, fit context, and selection
  results.
- `unsupervised_coordinator.py` and `supervised_coordinator.py` execute each
  phase with reports.
- `coordinator.py` composes the two-stage selection graph.
- `artifacts.py` persists immutable selection schemas.

## Flow

```text
feature schema -> unsupervised filtering
               -> fold-local supervised selection
               -> selected schema artifact per model dataset
```

Inputs are explicit feature artifacts, training-only observations, walk-forward
fold identities, target semantics, and configuration. Outputs are ordered
selected feature names, decision/audit reports, and artifact references; model
matrices are built later by `src.dataset_builder`.

## Public API

Use `TwoStageFeatureSelectionCoordinator` for the complete flow, or the
specialized coordinators/pipelines independently. Persisted schemas should be
read through the exported artifact readers.

Supervised selectors must never fit on validation/test observations. Selection
is deterministic for the same inputs and retains source lineage and ordering.
