# Feature selection package

`src.feature_selection` owns leakage-safe unsupervised and supervised feature
selection. Keeping it outside `src.features` preserves the package dependency
direction: feature generation does not know about targets or walk-forward folds.

## Structure

- `unsupervised.py` removes duplicate, constant, low-variance, and otherwise
  unsuitable columns without labels.
- `supervised.py` composes label-aware selectors within training boundaries.
- `feature_selector.py` provides common selectors, fit context, and selection
  results. In the standard supervised pipeline, SHAP explanations reuse the
  already-fitted XGBoost importance model instead of fitting a second model.
- `sampling.py` bounds selector training data deterministically: regression is
  balanced across time bins, classification across class/time strata, and
  ranking retains complete daily groups.
- `unsupervised_coordinator.py` and `supervised_coordinator.py` execute each
  phase with reports. The supervised coordinator prepares a joined, purged
  training frame once per fold and reuses it across bounded parallel
  target-specific fits.
- `coordinator.py` composes the two-stage selection graph.
- `artifacts.py` persists immutable selection schemas.

## Flow

```text
feature schema -> unsupervised filtering
               -> prepare fold data once
               -> fold-local supervised selection for every target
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

For multiple targets in one fold, call
`SupervisedFeatureSelectionCoordinator.prepare(...)` once and pass the returned
`PreparedFoldSelectionData` to `run_prepared(...)` for each target. The ordinary
`run(...)` method remains available for a single isolated target and performs
its own preparation.

The default selection-only tree profile uses 120 estimators with maximum depth
4. SHAP is evaluated on at most 2,000 deterministically selected observations.
These deliberately lighter defaults affect feature screening only; they do not
change the hyperparameters used to train final forecasting or ranking models.

Supervised selection uses at most 25,000 rows by default. Sampling never draws
from validation or test dates because it operates only on the already-purged
fold preparation. Set `SelectionSamplingConfig(maximum_rows=None)` to use every
eligible training row.

Target fits use a shared-memory thread pool with three workers by default, while
each selection XGBoost model is limited to two threads. Folds remain sequential
to bound peak memory. Configure `max_parallel_target_fits=1` for serial execution;
unbounded `xgb_n_jobs=-1` is rejected whenever target-level parallelism is enabled.

Supervised selectors must never fit on validation/test observations. Selection
is deterministic for the same inputs and retains source lineage and ordering.

The two-stage coordinator pins one verified feature generation for the run.
On Parquet, unsupervised fitting reads all training dates in feature-column
blocks (`UnsupervisedFeatureSelectionConfig.statistics_block_size`, default 64).
It accumulates missingness and variance decisions, and verifies duplicate
hash matches by exact equality even across blocks. Decisions are applied in
configured filter order. Block-fit provenance hashes ordered per-column
digests and identifies this layout in the metadata. With the default 5,000-row
correlation cap, each block contributes only its evenly spaced sample rows to
the wide ranking matrix. Missingness and variance tie-breaks use all training
rows. Setting the cap to None explicitly requests full-row correlation.
Joblib uses the existing in-memory fit;
supervised preparation projects only the candidate columns for those dates.
The date range limits disk I/O and exact date membership is enforced before
fitting. Use Parquet format 3 for physical projection; joblib remains readable
but deserializes its complete payload. Sampling limits the fit, not the initial
candidate-frame preparation. Large late folds can still require substantial RAM.
# Progress reporting

Pass a shared reporter to `TwoStageFeatureSelectionCoordinator`:

```python
from src.feature_selection.notebook_progress import FeatureSelectionNotebookProgressReporter
from src.feature_selection import TwoStageFeatureSelectionCoordinator

coordinator = TwoStageFeatureSelectionCoordinator(
    paths, progress=FeatureSelectionNotebookProgressReporter(rich=True, max_tasks=5),
)
# coordinator.run(plans=plans, target_names=names, ...)
```

The default remains silent. The dashboard updates one HTML display with a
plain-text representation. It keeps the supervised publication count above all
active tasks and five recently finished tasks. Rows distinguish unsupervised
training windows from supervised target/horizon/fold selections and show status,
task elapsed time, and current operation (including column counters when available).
Shared unsupervised windows do not increment the supervised total. `rich=False`
emits compact append-only lines; unavailable rich displays fall back to text.
The updated reporter takes effect on the next execution of the notebook cell;
an already executing cell retains its existing reporter.
`LoggingProgressReporter` is also supported. Reporting does not enter selection
configuration, training provenance, or data fingerprints.

The overall denominator is the number of requested **supervised schemas**, not
estimated wall-clock work. Each successful publication advances it immediately,
including concurrent target fits. Target-specific events carry horizon/fold/target
identity and announce MI, XGBoost, SHAP, ensemble and publication operations.
Unsupervised training windows have separate task IDs, column-statistics counters
on the projected-read path, and filter-operation statuses. Shared windows are
computed once as before. Preparing inputs and training frames is announced too.

During an opaque fit, the last operation stays visible; no fabricated within-fit
percentage or ETA is emitted. Phase transitions bypass throttling, while repeated
column updates are throttled by the reporter. Elapsed time is measured since run
start and updated when an event arrives, not by a background heartbeat. Failures
and keyboard interruption produce terminal failed/cancelled events and preserve
the original exception. Each execution receives a new run ID. This integration
does not introduce resume behavior or change parallelism.

Lower-level pipelines stay silent outside the two-stage coordinator's run-local
context; context is propagated explicitly to its target-fit thread workers.

## Completed selection-run publication

`TwoStageFeatureSelectionCoordinator.run()` returns `result.run_reference` after
all requested target/horizon/fold schemas have been persisted and revalidated.
The immutable manifest lives under
`data/features/selected_features/runs/feature_selection/<run-id>/manifest.json`;
`LATEST_COMPLETED.json` in the workflow directory activates that exact collection.

The manifest records pinned feature and target inputs, all unsupervised candidate
references, supervised schemas keyed by JSON `[target, horizon, fold]`, the exact
requested key set, fold/configuration identity and the source symbol universe.
Completion is relative to the requested plans/targets: a deliberately smaller
run does not inherit old folds or targets from individual LATEST pointers.

Before publication the coordinator checks persisted schema identity, fold,
candidate membership and feature/target lineage. The shared `RunManifestStore`
verifies direct artifact payload checksums, publishes immutably and activates the
completed pointer atomically. Failure leaves the previous pointer intact; any
already-written individual schemas are not a completed collection by themselves.

Use `RunManifestStore(paths.data_dir, paths.feature_data_dir / 'selected_features'
/ 'runs').read(result.run_reference)` for explicit checksum-verified readback.
`SupervisedSelectionArtifactReader.completed_references()` resolves and verifies
the latest completed collection. Pass a `RunReference` to replay an older complete
run. Dataset building and its notebook use this method by default, never merging
per-key pointers. Missing, corrupt or inconsistent run state fails closed.
`latest_all()` remains a legacy per-key inspection API, not the builder default.
Old selections remain usable through explicit references; historical runs are not
retroactively declared complete.
