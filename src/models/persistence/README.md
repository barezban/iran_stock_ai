# Fold-model persistence

`src.models.persistence` stores and reloads immutable fold-specific model
artifacts and the evidence required to reproduce their training decisions.

## Structure and flow

- `contracts.py` defines parameter-selection source, fold evidence, attachments,
  write results, and loaded bundles.
- `artifact.py` writes models/manifests atomically and validates checksums while
  reading.

```text
fitted model + ModelTrainingSpec + search/fit evidence
  -> staged payloads -> manifest last -> atomic publication
  -> ModelArtifactBundle
```

Inputs include the native estimator, complete model/dataset identity, ordered
feature schema, actual selected parameters, best iteration, and code/config
fingerprints. Outputs are lightweight references or checksum-verified loaded
bundles.

Use `ModelArtifactWriter` and `ModelArtifactReader`. Artifacts are append-only
evidence: do not overwrite a completed generation or reinterpret fold models as
production models.
