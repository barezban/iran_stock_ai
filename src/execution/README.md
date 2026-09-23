# Execution coordinators

`src.execution` contains application-level composition roots. It wires domain
packages into operational graphs while leaving transformation, training,
selection, and persistence policy inside those packages.

## Coordinators

- `production.py`: offline raw data through fold training, evaluation, and
  optional backtesting. `run_fold_training` stops before evaluation.
- `daily_preparation.py`: isolated daily ingestion, preprocessing, per-symbol
  features, and cross-sectional features.
- `refit.py`: accepted evidence through production refit and candidate-bundle
  publication; promotion remains a separate registry action.
- `refit_request.py`: serializable explicit refit input contract.

## Flows

```text
offline raw -> preprocess -> features -> targets -> folds -> selection
            -> datasets -> fold models -> evaluation [-> backtest]

daily raw -> daily processed -> daily features -> explicit feature reference

accepted evaluation/backtests + canonical data -> production models
                                              -> candidate bundle
```

Inputs are explicit requests, configurations, path profiles, and source
references. Outputs are lightweight results/reports and immutable artifact
references; large frames are released after their consuming stage.

Use `ProductionExecutionCoordinator`, `DailyPreparationCoordinator`, and
`ProductionModelRefitCoordinator`. Promotion, daily scoring, and portfolio
decisions are deliberately invoked through `src.registry`, `src.inference`, and
`src.portfolio`, respectively.

Every successful fold-training, evaluation/backtest, and daily-preparation
workflow returns `run_reference` to a complete manifest. Different requested
scopes have separate completion pointers, so a completed fold-training run does
not imply evaluation/backtesting completed. Publication failures are reported as
`run_publication` errors. See [completed runs](../../docs/completed_runs.md).
