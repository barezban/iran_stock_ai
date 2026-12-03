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

Coverage is target-schema-driven. Schema v1 requires three joint quantile
models, two calibrated classifiers, and one ranker per horizon/fold. Explicit
schema v2 requires four joint quantile models, two calibrated classifiers, and
one ranker. Schema v3 requires two joint quantile models
(`Target_MaxReturn` and `Target_MaxAdverseExcursion`), two calibrated
classifiers, and one ranker. Inputs retain dataset and feature-selection
lineage; outputs are lightweight model/prediction references and reports.

The frozen [target schema v2 contract](../../docs/target_schema_v2.md) expands
coverage to four joint quantile models by treating
`Target_PrePeakDrawdown` and `Target_MaxAdverseExcursion` as separate required
routes. Generic offline routing supports all three schema versions; the target
artifact's pinned configuration selects which complete route set is valid. V3
removes pre-peak drawdown and time-to-peak routes rather than emitting
placeholder models for them.

## Public API

Use `UnifiedModelTrainingCoordinator` with a `ModelTrainingConfig` and explicit
dataset catalog. The family packages expose lower-level trainers for focused
use. Do not import refit or registry services through `src.models`.

## Training progress

```python
from src.models.notebook_progress import TrainingNotebookProgressReporter

trainer = UnifiedModelTrainingCoordinator(
    config=config, target_config=target_config, paths=paths,
    progress=TrainingNotebookProgressReporter(rich=True, max_tasks=5, min_interval_seconds=1.0),
)
run = trainer.run(plan, code_version=code_version)
```

Reporting is optional and silent by default. The training dashboard keeps the
overall publication count visible above active and recent models, with target,
horizon, fold, current operation, and elapsed time. It updates one HTML display
with a plain-text representation; use `rich=False` for compact append-only lines
or `LoggingProgressReporter` for application logs. Times update when events
arrive, including after opaque estimator fits; they are not a live heartbeat.
No ETA is extrapolated across differently sized folds and model families.
Reload the module or restart the kernel before the next training run to pick up
reporter changes; an already executing cell retains its existing reporter. Run IDs and
reporters are not part of training configuration or artifact identity.

The overall counter measures completed **model/prediction pairs**, not boosting
iterations. A joint Q10/Q50/Q90 estimator counts as one model. The counter advances
only after the family trainer returns both artifacts and the coordinator verifies
their lineage. Complete coverage is checked before final success. Partial model
publication followed by prediction failure does not count as a completed pair.

Events identify target, horizon, fold and model family. Phases include dataset
loading, optional temporal search (trial and inner-fold starts), estimator fitting,
raw prediction, isotonic calibration for classifiers, evaluation, model publication,
prediction publication and final lineage verification. Stage A finishes before
Stage B starts. Thread workers receive independent context while sharing serialized
completion counters; reporting does not change scheduling or reproducible seeds.

Opaque XGBoost fits report their active operation, not fabricated round percentages
or ETA. Search counters describe attempted trials and inner-fold boundaries, not
successful candidates or equivalent wall-clock effort. Elapsed time updates on
events, not a background timer. Reporting errors warn once without stopping work.
Failures and keyboard interruption retain existing exception semantics and emit
FAILED/CANCELLED status. No resume or automatic model reuse is introduced.
Lower-level trainers remain silent outside a unified-coordinator run context.
