# Target generation package

`src.targets` creates the future-looking labels used only by offline training,
evaluation, and refitting. It is deliberately absent from daily inference.

## Targets and structure

- `forward_path.py` computes future-window paths for each configured horizon.
- `generator.py`, `binary.py`, and `relevance.py` derive maximum return,
  drawdown-before-peak, time-to-peak, binary events, and ranking relevance.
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
