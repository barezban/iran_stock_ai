# Evaluation persistence

`src.evaluation.persistence` is the atomic serialization boundary for complete
evaluation runs.

## Structure and flow

- `contracts.py` defines write results and loaded bundles.
- `codec.py` converts immutable contracts to/from versioned payloads.
- `writer.py` stages payloads, checksums them, writes the manifest last, and
  atomically publishes the generation.
- `reader.py` validates manifests, checksums, schemas, and lineage before decode.

```text
EvaluationRun -> canonical codec -> staged artifact + manifest
              -> EvaluationArtifactReference
reference -> verification -> EvaluationArtifactBundle
```

Inputs are a complete evaluation run, configuration/code fingerprints, and
explicit source references. Outputs are lightweight write references or
checksum-verified bundles.

Use `EvaluationArtifactWriter` and `EvaluationArtifactReader`. Codecs are
internal format machinery; format or schema changes require version changes and
compatibility tests. Partial or corrupted generations must never be returned.
