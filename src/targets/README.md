# Target generation package

`src.targets` creates the future-looking labels used only by offline training,
evaluation, and refitting. It is deliberately absent from daily inference.

## Versioned target-schema contract

The active semantic definitions are frozen in
[`docs/target_schema_v3.md`](../../docs/target_schema_v3.md). Schema v3 publishes
five targets: `Target_MaxReturn`, `Target_MaxAdverseExcursion`,
`Target_ReturnAtLeast10Pct`, `Target_MaxAdverseExcursionAtMost5Pct`, and
`Target_Relevance`. It does not publish pre-peak drawdown or time to peak.
Generation, validation, persistence, and generic offline routing remain
version-aware so immutable schema-v1 and schema-v2 artifacts stay readable.
`TargetConfig.schema_version` selects the schema explicitly.

`TargetConfig.relevance_formula_version` separately versions the relevance
calculation. New schema-v3 generation uses formula v3, which converts stored
decimal `MaxReturn` and maximum-adverse-excursion ratios to percentage-point
numbers and computes `MaxReturn^1.5 / (1 + 0.2 * MaxAdverseExcursion)`.
Historical manifests remain readable under their recorded semantics. Formula version,
target configuration, implementation source, and artifact version all
participate in cache identity, so old and new relevance values cannot be mixed.

## Targets and structure

- `forward_path.py` computes future-window paths for each configured horizon.
- `generator.py`, `binary.py`, and `relevance.py` derive maximum return,
  maximum adverse excursion, binary events, and ranking relevance.
- `schema.py`, `configuration.py`, and `validation.py` define and verify target
  semantics.
- `universe.py` and `assembly.py` create a cross-symbol canonical target set.
- `persistence.py`, `dataset_writer.py`, and `disk_coordinator.py` provide
  cache-backed, partitioned, atomic storage.

## Flow

```text
canonical histories -> horizon forward paths -> continuous/binary/relevance labels
                    -> universe assembly -> validated target artifact
```

Inputs are processed price histories, explicit horizons, thresholds, and an
as-of universe. Outputs include `LabelAvailable`-aware target tables,
validation reports, `TargetDatasetReference`, and lightweight run results.

## Public API

Use `TargetGenerator` for one frame, `UniverseTargetPipeline` for in-memory
universe work, and `DiskBackedTargetUniverseCoordinator` for production.
`PartitionedTargetDatasetReader` and `Writer` are the canonical artifact API.

Every calculation must respect the configured entry lag and horizon. Rows whose
future path is incomplete remain unavailable rather than being silently labeled.

## Optional progress reporting

```python
from src.targets.notebook_progress import TargetNotebookProgressReporter

coordinator = DiskBackedTargetUniverseCoordinator(
    target_config, paths=paths,
    progress=TargetNotebookProgressReporter(rich=True, max_tasks=5, min_interval_seconds=1.0),
)
result = coordinator.run(processed_references)
```

The default remains silent. The dashboard updates one HTML display with a
plain-text representation. Publication status and validated symbol/horizon totals
are shown separately, with cached-stock counts. All active operations and five
recently finished tasks show symbol, horizon, status, elapsed time, and operation.
Input loading, relevance grading, and partition writing retain their own counters.
Repeated grading passes reset their task timer. Use `rich=False` for compact
append-only output or `LoggingProgressReporter` for application logs; unavailable
rich displays fall back to text. The dashboard applies on the next execution of
the notebook cell; a running cell retains its existing reporter. Each execution has an isolated
run ID, propagated explicitly to target worker threads. Reporter configuration
does not enter target configuration, cache identity, or dataset fingerprints.

Progress distinguishes computation from publication:

- Processed inputs: loaded stocks out of the requested universe.
- Generation: validated symbol/horizon sets, counted after a stock's complete
  target set succeeds. Cache hits advance this count and are marked REUSED.
- Per-stock operations: cache lookup, joint forward-path calculation per horizon
  (MR and full-horizon MAE), binary outcomes, relevance scores,
  complete-set validation and optional cache persistence.
- Universe grading: completed date/horizon ranking groups, updated every 100
  groups and at completion. Integrity validation may calculate grades again;
  each pass announces its own start rather than implying it is new generation.
- Publication: checksums/validation, written partitions, manifest activation,
  then successful publication of the market dataset. Existing generations are
  explicitly verified before reuse. Finished partitions alone do not mean that
  the dataset is published.

The generation counter counts complete target sets, not forecasts or independent
individual labels. It can reach 100% while grading and publication are still
pending. Overall publication only completes after the writer and result contract
succeed. Under `error_policy='skip'`, a published partial universe still ends with
FAILED overall status and retains the original failure report.

Failures and keyboard interruption preserve the original exception and emit
terminal status. Output transport errors warn once without aborting calculation.
Phase transitions bypass throttling; repetitive group/partition updates are
throttled. Elapsed time refreshes on events, not a background timer. Opaque calls
do not produce invented percentages or ETA. This does not add resumability or
alter the full-universe execution policy. Lower-level generators, assemblers and
writers remain silent outside the disk coordinator's reporting context.
