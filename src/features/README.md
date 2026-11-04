# Feature engineering package

`src.features` transforms canonical market histories into leakage-safe,
machine-learning-ready per-symbol and cross-sectional features.

## Responsibilities and structure

- Generator modules (`price_action`, `candlestick`, `trend`, `momentum`,
  `volatility`, `volume`, `ichimoku`, `support_resistance`, and related files)
  produce compact continuous signals.
- `base.py`, `configuration.py`, `registry.py`, `shared_cache.py`, and `utils.py`
  provide generator contracts and reusable calculations.
- `pipeline.py` and `universe_pipeline.py` compose in-memory generation.
- `disk_coordinator.py` persists per-symbol features.
- `cross_sectional.py`, `cross_sectional_pipeline.py`, and
  `disk_cross_sectional.py` add same-date market-relative context.
- `artifact_io.py` and `cross_sectional_artifact.py` enforce atomic artifact
  contracts; `causality.py` provides temporal-leakage checks.

## Flow

```text
processed OHLCV -> per-symbol generators -> per-symbol feature artifacts
                -> date-aligned cross section -> cross-sectional artifact
```

Inputs are validated processed frames/references and feature configuration.
Outputs are feature frames, reports, and immutable artifact references. Feature
generation must use only information available at or before each row's date.

## Public API

Use `FeaturePipeline` or `UniverseFeaturePipeline` in memory and
`DiskBackedFeatureCoordinator` plus `DiskBackedCrossSectionalCoordinator` for
production runs. Read/write through the exported artifact readers and writers.

The package does not depend on targets, feature selection, validation folds, or
models. Daily and offline workflows reuse this code with isolated path profiles.

Successful full-universe feature runs return `run_reference` and activate a
completed collection under the configured feature directory. Partial/failed runs
do not activate a collection. `latest_references()` reads that collection, never
a union of individual pointers. Legacy stores require explicit references or an
upstream coordinator run. See [completed runs](../../docs/completed_runs.md).
# Cross-sectional artifact storage

The default writer uses joblib (physical format 2). To publish Parquet
(format 3), use a kernel with a working `pyarrow.parquet` import and pass
the writer to the panel coordinator:

```python
from src.features import CrossSectionalArtifactWriter, CrossSectionalArtifactWriterConfig

writer = CrossSectionalArtifactWriter(paths, config=CrossSectionalArtifactWriterConfig(
    format_version="3", row_group_size=8192,
))
# Pass artifact_writer=writer when constructing DiskBackedCrossSectionalCoordinator.
```

Each immutable generation contains one sorted panel payload. Parquet row groups
have date statistics; compression levels 1–9 use Zstandard and 0 disables
compression. Existing readers can read either generation through its explicit
reference. Parquet projected reads push column selection and inclusive date
and symbol filters into Arrow. Row-group statistics skip irrelevant groups.
For repeated projections, verify one explicit generation once per run:

```python
panel = reader.open_verified(feature_reference)
keys = panel.read(columns=())
training = panel.read(columns=selected_features, date_start=train_start, date_end=train_end)
```

Opening checks the manifest identity and payload checksums. Reads check file
identity, size and modification/change timestamps before and after scanning.
This assumes the published store is immutable. A new handle performs full
verification again; no checksum decision is cached across runs. Each returned
frame records its source and filters in `attrs["feature_projection"]`.
Legacy joblib reads still deserialize the complete panel on each projection.

To convert the active format-2 single-file generation without rerunning
feature engineering, run `python -m scripts.migrate_cross_sectional` in a
PyArrow-capable environment. It verifies the source checksum and logical
fingerprint, retains the original frame once, compares the Parquet output to
it one row group at a time, and prints a new explicit artifact reference.
Budget RAM for the uncompressed legacy frame plus conversion buffers. By
default existing consumers of LATEST continue using the legacy generation.
Use `--activate` when every consuming kernel supports Parquet. Both original
and converted generations remain readable by explicit reference.

## Progress reporting for disk-backed generation

Both `DiskBackedFeatureCoordinator` and `DiskBackedCrossSectionalCoordinator`
accept an optional shared `progress` reporter. The default is silent:

```python
from src.utils.progress import NotebookProgressReporter

reporter = NotebookProgressReporter(rich=False, min_interval_seconds=1.0)
per_symbol = DiskBackedFeatureCoordinator(factories, paths=paths, progress=reporter)
cross_sectional = DiskBackedCrossSectionalCoordinator(generator, paths=paths, progress=reporter)
```

Use `rich=True` for one updating notebook display, or `LoggingProgressReporter`
for application logs. Each invocation has an independent run ID. Reporting is
outside configuration, context identities, feature metadata and cache keys.
The existing full-universe read/process/write policy and parallelism are unchanged.

Per-symbol generation reports input loading, each active generator and its
completed-generator count, computed stocks, artifact writes/reuse, and final
collection publication. Generator cache hits are explicitly marked. Generator
counts measure operations, not equally expensive individual features. Computed
stocks and published stocks are separate counters: the publication percentage
can remain zero while the full universe is being computed. Workers receive
run-local reporting context explicitly and writes are serialized.

Cross-sectional progress reports per-symbol feature reads, panel assembly,
seven family operations (including operations whose configured subfeatures may
be disabled), output finalization and single-artifact publication. A cached
cross-sectional generator may bypass family computation events entirely; this
is indicated by the validated generator-cache event. No feature-count total is
guessed before generation. Stage completion is emitted only after required
publication succeeds. Under the per-symbol `skip` error policy, partial output
still ends with FAILED status rather than a misleading successful percentage.

Phase changes are announced before potentially long calls. Elapsed time updates
on events, not a background heartbeat; there is no fabricated internal progress
or ETA during an opaque generator, read or write. Reporter transport failures do
not abort generation. Errors and interruption preserve the original exception.
This integration does not add resume or alter model/selection behavior. Lower-level
pipelines and generators remain silent outside a disk coordinator's run context.
