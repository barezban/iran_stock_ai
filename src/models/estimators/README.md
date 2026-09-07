# Estimator adapters

`src.models.estimators` contains backend-facing adapters shared by model-family
pipelines. It isolates estimator construction and fit mechanics from artifact,
dataset, and orchestration policy.

## Structure and flow

- `base.py` defines the common fit-report contract.
- `xgboost.py` adapts XGBoost fitting, prediction, parameters, sample weights,
  and best-iteration evidence.

```text
validated arrays + canonical parameters + optional weights/groups
  -> estimator adapter -> fitted native estimator + EstimatorFitReport
```

Inputs must already satisfy family-specific schema and split validation. Outputs
are fitted backend objects and deterministic metadata; persistence belongs to
`src.models.persistence`.

Import adapters from `src.models.estimators`. New backends should implement the
same observable contract, expose reconstructable parameters, and avoid importing
coordinators or the production registry.
