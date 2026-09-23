# Completed stage collections and pipeline runs

An individual artifact is immutable and atomically published. A **completed-run
manifest** makes a collection of artifacts, or an entire requested workflow, an
explicit completion boundary. The manifest is published only after all requested
stages finish and all referenced manifests and payload checksums validate.

## Completion scopes

| Workflow | Store relative to configured directory | Required completion |
| --- | --- | --- |
| `preprocessing` | `processed_data_dir/runs/` | Every requested symbol has a processed artifact. |
| `per_symbol_features` | `feature_data_dir/runs/` | Every requested symbol has a feature artifact with the exact processed source reference. |
| `fold_training` | `data_dir/runs/` | Ingestion through model training, including held-out prediction artifacts. |
| `offline_evaluation` | `data_dir/runs/` | The full fold graph plus model evaluation. |
| `offline_backtest` | `data_dir/runs/` | The full fold graph, evaluation, and all configured horizon backtests. |
| `daily_preparation` | daily `feature_data_dir/runs/` | Daily ingestion, preprocessing, per-symbol features, and cross-sectional publication. |

The store contains `<workflow>/<run_id>/manifest.json` and one
`<workflow>/LATEST_COMPLETED.json` pointer. Daily preprocessing and feature
collections use their daily path profile as well; they cannot activate offline
collections. Pipeline-run storage follows the configured data/feature roots.

A manifest records:

- Its schema version, deterministic run ID, workflow, and `complete` status.
- The exact expected stage order and the completed stages.
- The expected symbol universe, including exact coverage declarations for symbol stages.
- Named output references with immutable manifest paths, identities and checksums.
- The workflow configuration fingerprint and implementation version.
- Stage-specific details such as fold-plan fingerprint, fold count, horizons,
  training fingerprint, and evaluation acceptance status.
- The existing coordinator execution ID, allowing correlation with logs/results.

The offline inventory includes processed histories, both feature layers, targets,
unsupervised selection candidates, supervised schemas, model datasets, trained
models, predictions, and, when requested, evaluation and backtest outputs. Ingestion
and walk-forward planning are recorded even though they do not have separate
standalone payload artifacts. Domain artifact manifests retain their own full
configuration, schema, source lineage and generation metadata.

`complete` means the requested computation and publication succeeded. It does not
mean evaluation passed its acceptance rules or that a model was promoted. Refitting,
registry promotion, scoring and portfolio decisions retain their separate boundaries;
production bundles and prediction/decision artifacts already publish complete units.

## Failure, retry, and concurrency semantics

1. Domain stages publish immutable artifacts as before.
2. The completion store verifies all declared outputs and coverage.
3. It writes a complete manifest in a temporary directory, flushes it, and
   atomically renames the directory into place.
4. Under a workflow publication lock, it atomically replaces `LATEST_COMPLETED.json`.

A generation or validation failure before activation does not change the previous
completed pointer. Partial symbol generations may remain on disk for reuse. A run
with `error_policy="skip"` and any symbol failures returns its partial report but
has no completed collection reference and does not activate a smaller universe.
An intentionally smaller requested universe can complete, and automatic discovery
then returns exactly that universe, without older leftover symbols.

If manifest publication succeeds but pointer activation fails, the immutable run
manifest may remain unactivated. Discovery never scans directories to infer success;
it uses the pointer. Retrying can reuse that manifest and activate it. An explicit
reference to a valid completed manifest remains readable independently of whether
it is the active pointer.

The same manifest content produces the same run ID and reference. Concurrent
publishers are serialized at activation, with the last successful publisher winning.
This is completion order, not trading-date order. Consumers must still enforce
freshness and use explicit references when a particular dataset/run is required.
Filesystem flush failures after an atomic pointer replacement have the usual
filesystem durability limitations; this is not a distributed transaction.

There is no whole-pipeline rollback and no automatic removal of old artifacts.
A failed evaluation can leave a valid completed `fold_training` run, while the
`offline_evaluation` pointer continues to reference the earlier complete workflow.
Each scope makes its own completion promise.

## Reading and verifying a completed pipeline

```python
from pathlib import Path

from config.paths import Paths
from src.core.run_manifest import RunManifestStore

paths = Paths.from_env()
store = RunManifestStore(Path(paths.data_dir), Path(paths.data_dir) / "runs")
reference = store.latest("offline_evaluation")
manifest = store.read(reference)

for stage in manifest.stages:
    print(stage.name, tuple(stage.outputs))
```

Both `latest()` and `read()` verify the run and its declared output files; they
fail on missing or corrupt outputs. This checksum work adds disk reads but does
not deserialize the feature/model matrices.

Production, fold-training, and daily-preparation results expose `run_reference`.
The `train_models` CLI includes its serialized reference in the JSON result.
Existing `run_id` fields remain the coordinator's execution identity; the completion
reference's `run_id` identifies the richer manifest and need not be identical.

## Discovery and migration from older stores

`ProcessedDataReader.latest_references()` and
`FeatureDataReader.latest_references()` now return the exact symbol collection
from one completed-run manifest. The feature, target and cross-sectional
coordinators use those readers when no explicit references are supplied. They
never merge individual symbol pointers.

Individual `latest(symbol)` methods remain available for explicitly inspecting a
single symbol. Their pointers are not a universe completion guarantee.

Existing artifacts, models, and explicit references remain valid. A legacy store
without a completed collection pointer raises a clear error on automatic universe
discovery. To migrate:

- Run `UniversePreprocessingCoordinator` for the intended full universe, followed
  by the feature coordinator. Identical artifacts can be reused.
- Alternatively, pass a deliberately selected, complete set of explicit artifact
  references to the next coordinator. A successful feature run publishes a completed
  feature collection even when its processed inputs came from a legacy store.

Do not rebuild a completed collection by blindly scanning per-symbol `LATEST`
files: those files can describe different or interrupted runs. No migration or
artifact deletion happens automatically.

## Verification

Tests exercise interrupted per-symbol writes, manifest writes and pointer activation;
retry reuse; incomplete and skipped symbols; stale individual pointers; changed
universes; corruption; concurrent publishers; path confinement; requested pipeline
scope; evaluation failure; and daily/offline isolation. Run the repository tests with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

The environment flag isolates project tests from globally installed pytest plugins
(such as notebook collectors); the project's tests do not require those plugins.
