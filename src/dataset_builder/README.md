# Dataset builder package

`src.dataset_builder` materializes leakage-safe, model-ready fold datasets from
joined observations, walk-forward plans, and selected feature schemas.

## Structure

- `leakage.py` audits fold boundaries and label availability.
- `ranking_groups.py` creates complete date-based learning-to-rank groups.
- `model_contracts.py` defines dataset identities and payloads.
- `model_materializer.py` builds family/target/horizon/fold matrices.
- `supervised_dataset.py` orchestrates the fold build.
- `model_artifact.py` atomically persists and reloads datasets.

## Flow

```text
joined observations + walk-forward plan + selected schemas
  -> leakage audit -> family-specific materialization
  -> ranking groups/sample weights -> immutable model-dataset artifacts
```

Inputs are explicit feature/target lineage, fold plans, feature-selection
artifacts, and dataset configuration. Outputs are `TargetFoldDataset` objects,
build reports, and references keyed by `ModelDatasetKey`.

## Public API

Use `SupervisedWalkForwardDatasetBuilder` for the complete graph,
`TargetFoldDatasetMaterializer` for one dataset, and the artifact reader/writer
for persistence. `RankingGroupBuilder` is the supported ranking-group utility.

Training, evaluation, and registry behavior are downstream. No selection may be
refit here, and validation/test observations must remain isolated from fitting.

## Optional progress reporting

```python
from src.utils.progress import NotebookProgressReporter

builder = SupervisedWalkForwardDatasetBuilder(
    paths, config=config,
    progress=NotebookProgressReporter(rich=False, min_interval_seconds=1.0),
)
result = builder.build_all(selection_references)
```

The default is silent. Both `build_all()` and `build()` report through the same
path. A unique run ID isolates each invocation. Reporters are not part of
configuration or persisted dataset identity. `LoggingProgressReporter` works
without notebook dependencies; `rich=True` selects an updating notebook display.

Overall progress counts successfully published target/horizon/fold datasets,
including verified reused artifacts, with reuse shown separately. The denominator
is established after reading selection schemas. Input discovery, lineage,
target reading, coverage validation and feature verification are announced first.
Each dataset reports training-provenance validation, selected-feature reading,
joining, leakage checks, materialization of all three splits and ranking groups,
and artifact publication. These are phase announcements, not estimates of their
relative execution cost. No opaque read or calculation produces fabricated
internal percentages or ETA. Elapsed time refreshes on events, not a timer.

Completion advances only after the writer succeeds and the dataset report is
assembled. Final overall completion follows result construction. Exceptions and
keyboard interruption preserve the original exception and produce failed or
cancelled status; a failed write never increments the completed count. Reporting
I/O errors cannot interrupt the build. This adds visibility, not resume behavior
or a change to reading, selection, purging, or training policy.
