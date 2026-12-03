# Production refit package

`src.refit` contains registry-independent logic for fitting fold-independent
production models from accepted historical evidence and all mature canonical
observations.

## Structure

- `configuration.py` and `contracts.py` define refit policy, identities,
  parameters, frozen schemas, plans, and model references.
- `parameter_selection.py` deterministically selects evaluated fold parameters.
- `feature_schema_selection.py` freezes stable schemas from fold selections.
- `observations.py` builds mature, recency-weighted canonical observations.
- `calibration_split.py` creates chronological classifier calibration partitions.
- `training.py` refits quantile, classifier/calibrator, and ranking families.
- `persistence.py` stores production estimators; `training_contracts.py` records
  fit evidence.

## Flow

```text
accepted fold evidence -> parameters + frozen schemas
canonical features/targets -> mature observations + calibration splits
                            -> versioned production model coverage
                            -> immutable ProductionModelReference values
```

Coverage is derived from `TargetNameSchema`: schema v1 refits `3 + 2 + 1`
models per horizon, schema v2 refits `4 + 2 + 1`, and schema v3 refits
`2 + 2 + 1` (maximum return, maximum adverse excursion, two classifiers, and
the relevance ranker). In v3, no pre-peak-drawdown or time-to-peak estimator is
created. A partial or mixed-schema refit fails before candidate-bundle
publication.

Inputs are explicit evaluation-derived fold evidence, canonical feature/target
references, an as-of date, and `ProductionRefitConfig`. Outputs are production
model references and lightweight plans/reports; no champion state changes here.

Use the selectors/builders/refitters directly for focused work. The complete
registry-aware workflow is `ProductionModelRefitCoordinator` in
`src.execution.refit`. A production identity never uses a synthetic fold ID.
