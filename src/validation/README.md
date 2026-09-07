# Temporal validation package

`src.validation` contains neutral contracts for joining supervised observations
and planning leakage-safe expanding-window splits. It is shared by dataset
construction and refitting and has no model-family dependency.

## Structure

- `supervised_observations.py` performs the authoritative feature/target join.
- `walk_forward_contracts.py` defines dataset-builder policy and fold plans.
- `expanding_window.py` builds outer train/validation/test folds.
- `inner_expanding_window.py` builds training-only folds for hyperparameter
  search.

## Flow

```text
explicit feature + target references -> identity-safe join
                                     -> chronological fold plans
                                     -> split reports/contracts
```

Inputs are canonical feature and target tables/references, join mappings,
horizons, and temporal configuration. Outputs are validated observation-table
contracts and immutable fold plans; no estimator is fitted here.

## Public API

Use `FeatureTargetJoiner`, `ExpandingWindowSplitter`, and
`InnerExpandingWindowSplitter`. Consume the reports to audit row/date coverage
and use `WalkForwardPlan` as the downstream split contract.

Date order, label maturity, disjoint partitions, purge/embargo rules, and exact
identity columns must be validated before results leave this package.
