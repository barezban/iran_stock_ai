# Core package

`src.core` provides dependency-neutral primitives shared by the data, training,
evaluation, registry, inference, and portfolio layers.

## Responsibilities and structure

- `artifacts.py`, `provenance.py`: immutable artifact manifests, references,
  checksums, source lineage, and configuration fingerprints.
- `cache.py`, `registry.py`: reusable cache and component registration tools.
- `dataset.py`, `stock_data.py`, `prediction.py`, `results.py`: common data and
  result contracts.
- `pipeline.py`, `stage.py`, `dependency.py`, `context.py`, `metadata.py`:
  pipeline composition and run metadata.
- `ohlc_validation.py`, `duplicates.py`: canonical low-level data checks.
- `exceptions.py`, `types.py`, `base.py`: shared errors, aliases, and bases.

## Flow

```text
domain payload -> validation/provenance -> ArtifactManifest
                                        -> ArtifactReference
```

The package accepts in-memory values, paths, and metadata and returns immutable
contracts or validation reports. It owns no business workflow and should not
import higher-level packages.

## Public API

Stable imports are re-exported from `src.core`, including `ArtifactReference`,
`ArtifactManifest`, `ArtifactStage`, `CacheManager`, `Pipeline`, `StockData`,
and the shared exception hierarchy. Domain packages should reuse these types
instead of defining incompatible artifact or provenance conventions.

New core utilities must remain domain-neutral, deterministic, type annotated,
and covered by focused unit tests.

`run_manifest.py` provides `RunManifest`, `RunStage`, `RunOutput`, `RunReference`,
and `RunManifestStore` for checksummed, atomic completed-run publication. The store
validates output payloads before activating `LATEST_COMPLETED.json`; it does not
import domain packages. See [completed runs](../../docs/completed_runs.md).
