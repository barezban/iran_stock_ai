# Preprocessing package

`src.preprocessing` turns ingested Iranian-market histories into canonical,
validated, disk-backed processed artifacts.

## Responsibilities and modules

- Cleaning: `cleaning.py`, `duplicate_handler.py`, `missing_values.py`, and
  `outliers.py`.
- Market semantics: `adjustment.py`, `alignment.py`, `resampling.py`,
  `filtering.py`, and `normalization.py`.
- Validation and reporting: `validation.py`, `quality_report.py`, and
  `exceptions.py`.
- Composition and storage: `preprocessing_pipeline.py`, `coordinator.py`, and
  `artifact_writer.py`.

## Flow

```text
loaded symbol frames
  -> clean/resolve duplicates
  -> corporate-action and calendar handling
  -> missing/outlier/liquidity policy
  -> financial validation + quality report
  -> immutable processed artifacts
```

Inputs are symbol-indexed frames, preprocessing configuration, and explicit
output paths. Outputs are canonical OHLCV frames, per-symbol artifact
references, and lightweight universe reports.

## Public API

Use `UniversePreprocessingCoordinator` for disk-backed universe processing or
`PreprocessingPipeline` for an in-memory sequence. `ProcessedDataWriter` and
`ProcessedDataReader` are the supported persistence boundary. Individual stage
classes are public for focused composition and tests.

Offline and daily runs share transformations but must receive different
`Paths`. The package must not select features, generate labels, train models,
or resolve registry state.

The universe coordinator publishes a completed-run manifest only after every
requested symbol succeeds. `run_reference` is absent on partial skip-policy
results. `ProcessedDataReader.latest_references()` pins the last complete
universe; individual `latest(symbol)` pointers remain inspection conveniences.
See [completed runs](../../docs/completed_runs.md) for legacy-store migration.
