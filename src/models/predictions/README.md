# Model prediction artifacts

`src.models.predictions` assembles and persists validation/test predictions from
fold models using one canonical schema per model family.

## Structure

- `contracts.py` defines partitions, expected columns, prediction sets, and
  artifact bundles.
- `assembly.py` converts estimator output into identity-rich prediction rows.
- `engine.py` runs prediction for configured held-out partitions.
- `artifact.py` atomically writes and checksum-validates payloads.

## Flow

```text
fitted fold model + explicit dataset partitions
  -> family-aware assembly -> validation/test prediction payloads
  -> PredictionArtifactReference
```

Outputs retain `Date`, `Symbol`, target, horizon, fold, partition, model and
dataset lineage. Quantile predictions preserve all configured levels;
classifiers preserve raw/calibrated probabilities; rankers preserve scores.

Use `PredictionArtifactEngine` for generation and
`PredictionArtifactReader`/`Writer` for storage. These artifacts are immutable
evaluation inputs and must never contain training-partition predictions labeled
as held out.
