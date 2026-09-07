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
                            -> 6 production models per horizon
                            -> immutable ProductionModelReference values
```

Inputs are explicit evaluation-derived fold evidence, canonical feature/target
references, an as-of date, and `ProductionRefitConfig`. Outputs are production
model references and lightweight plans/reports; no champion state changes here.

Use the selectors/builders/refitters directly for focused work. The complete
registry-aware workflow is `ProductionModelRefitCoordinator` in
`src.execution.refit`. A production identity never uses a synthetic fold ID.
