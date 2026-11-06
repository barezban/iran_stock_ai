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
from src.dataset_builder.notebook_progress import DatasetNotebookProgressReporter

builder = SupervisedWalkForwardDatasetBuilder(
    paths, config=config,
    progress=DatasetNotebookProgressReporter(rich=True, max_tasks=5, min_interval_seconds=1.0),
)
result = builder.build_all(selection_references)
```

The default is silent. Both `build_all()` and `build()` report through the same
path. A unique run ID isolates each invocation. Reporters are not part of
configuration or persisted dataset identity. `LoggingProgressReporter` works
without notebook dependencies. The dashboard updates one HTML display with a
plain-text representation, keeping total progress and verified reuse visible
above active datasets and the five most recently finished datasets. Rows show
target, horizon, fold, status, elapsed time, and the current operation; preparation
and finalization are shown separately. Set `rich=False` for compact append-only
lines. A failed display falls back to text. Changes apply to the next execution;
an already running cell keeps its existing reporter.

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

## Keys-first reconstruction of selection observations

With the default `drop_rows_with_missing_features=False`, training-provenance
validation first reads only feature Date/Symbol keys. The shared joiner applies
the same universe and key-coverage checks as the full join, then returns target
and label-audit columns without candidate feature values. Maturity filtering,
label-end purging, minimum ranking-group eligibility and deterministic sampling
operate on this narrow table. Sampling and ranking fingerprints are checked
before candidate feature values are loaded.

Candidate values are subsequently matched to sampled Date/Symbol identities in
the exact original order, preserving their dtypes and resetting the sample index.
The original feature/target/index provenance checks remain mandatory. Final
training/validation/test datasets are not reduced to the selection sample.

Candidate provenance is verified in column blocks (constructor option
`provenance_block_size`, default 32). Each Parquet read projects only that block
over the training dates; values are matched to the selected observation identities
before hashing. Ordered pandas row hashes are combined incrementally, preserving
the exact existing DataFrame fingerprint, column order, dtypes and index contract.
No full-width candidate matrix is assembled, even for the sampled observations.
Hash compatibility tests must be run when upgrading pandas.

Memory is approximately one training-date column block, its sampled subset and
row-hash/key vectors, rather than the entire candidate matrix. Reads still cover
all rows in the training date range; physical sampled-row projection is not yet
implemented. Legacy joblib artifacts cannot physically project keys or columns;
they use one full candidate read instead of repeatedly deserializing the panel.
Parquet is required for the reduced-memory path.

The nondefault `drop_rows_with_missing_features=True` policy retains the existing
wide reconstruction path because feature missingness cannot be inferred from
keys. The public `FeatureTargetJoiner.join_keys()` rejects that policy rather
than silently changing which rows are eligible.

## Run-scoped observation-plan reuse

The builder processes schemas by horizon, fold and target, retaining at most one
validated narrow training plan. Compatible schemas reuse the keys/target join,
LabelAvailable filtering and label-end purging. The cache is bound to the run's
verified feature panel and target set; its key includes the complete fold identity
and builder configuration except candidate feature names. Different candidate
schemas may therefore reuse eligibility without reusing feature validation.

Ranking eligibility, deterministic target-specific sampling, sampling-policy and
sample fingerprints, ranking-query checks, and candidate block fingerprints are
still evaluated for every schema. No sampled plan or feature matrix is shared.
Callers receive isolated narrow copies so one schema cannot alter another's plan.
The previous plan is evicted before a different plan is built; the cache is cleared
on completion, failure or interruption and is never retained on the builder.
Result reports remain sorted by their model keys. The value-dependent missingness
policy continues to bypass narrow-plan reuse.

## Early verified dataset reuse

Before reconstructing each schema's training provenance, the builder checks that
model key's `LATEST.json`. Reuse requires matching selection lineage, candidate
and target identities, feature order, fold identity, configuration and implementation
fingerprints. The manifest and dataset payload checksums are verified, as is the
candidate artifact. Input selection schemas, target data and the pinned feature
artifact still undergo the normal run-level validation.

New publications include lightweight join, leakage and materialization audits in
the checksum-protected manifest. These restore the original result reports without
deserializing dataset matrices. A valid hit skips candidate reads, provenance
reconstruction, selected-feature joins, materialization and publication, and emits
`REUSED` progress. Reading checksums still requires disk I/O; this is not a zero-I/O
cache. Only the explicit per-key latest generation is considered, not arbitrary
historical generations.

Missing, incompatible or legacy publications without saved audits use the normal
build path. Legacy outputs therefore require one rebuild before early reuse is
available. Corrupt referenced manifests or matching payloads fail closed rather
than being silently overwritten. No existing immutable artifact is modified.

## Completed dataset-run publication

After all requested schemas produce valid datasets (including early reuse), the
builder publishes a completed collection under
`data/datasets/runs/dataset_building/<run-id>/manifest.json` and atomically activates
`LATEST_COMPLETED.json` in that workflow directory. The result exposes the
lightweight `run_reference`; `build()` continues returning the dataset mapping.

The manifest contains pinned feature/target inputs, exact selection references,
and exact dataset references keyed by JSON `[target, horizon, fold]`, plus requested
key coverage, source symbols, configuration/code identity and result fingerprint.
Datasets are checked against their selection key, fold, feature order and lineage
before publication. The shared run store verifies referenced artifact payload
checksums before activation. A failure or interruption does not activate a partial
collection; individual artifacts already written remain immutable and reusable.

Equivalent repeated builds return the same run identity. A smaller completed build
lists only its requested keys, never adding older per-key latest datasets. Read a
specific collection with `builder.run_store.read(result.run_reference)`.
Model-training default discovery now uses this collection through
`ModelDatasetArtifactReader.completed_references()`. Pass a `RunReference` to read
an explicit historical collection. `ModelDatasetInputLoader.inspect_all()` without
arguments discovers and validates the latest completed collection; supplying a
mapping preserves explicit replay. The training notebook uses the same discovery
before applying any fold filter. Legacy per-key directories are not automatically
treated as complete runs. Missing, corrupt or inconsistent run state fails closed,
without fallback to per-key latest pointers.
