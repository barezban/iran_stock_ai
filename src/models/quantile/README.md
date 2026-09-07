# Quantile model package

`src.models.quantile` implements Stage A joint quantile regression for maximum
return, maximum drawdown, and time-to-peak targets.

## Structure and flow

- `contracts.py` defines quantile predictions, metrics, reports, and run results.
- `estimator.py` adapts the joint quantile XGBoost estimator.
- `training.py` validates partitions, fits, scores, and emits held-out outputs.

```text
target/fold dataset -> train joint Q10/Q50/Q90 estimator
                    -> validation/test predictions and pinball diagnostics
                    -> model-training result
```

Inputs are one explicit `ModelTrainingSpec`, fold dataset, ordered feature
schema, parameters, and sample weights. Outputs retain raw quantiles, corrected
quantiles where applicable, metrics, fit evidence, and lightweight references.

Use `JointQuantileTrainingPipeline` for the full family workflow or
`JointQuantileModelTrainer` for one fit. Quantile order and finite outputs must
be validated, while raw predictions remain available for evaluation/audit.
