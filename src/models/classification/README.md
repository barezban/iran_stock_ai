# Classification model package

`src.models.classification` implements the two Stage A binary-event models and
their persisted isotonic calibration.

## Structure

- `estimator.py` adapts the binary XGBoost classifier.
- `calibration.py` fits and applies chronological isotonic calibration.
- `contracts.py` defines metrics, reports, failures, and run results.
- `training.py` composes fitting, calibration, and held-out prediction.
- `artifact.py` reloads the base estimator and calibrator as one bundle.

## Flow

```text
fold dataset -> base classifier fit -> disjoint calibration partition
             -> raw + calibrated validation/test probabilities
             -> calibrated model artifact
```

Inputs are an explicit classifier spec and leakage-safe dataset partitions.
Outputs preserve both probability forms, calibration evidence, metrics, and
model/prediction references.

Use `BinaryClassifierTrainingPipeline` for the complete workflow and
`CalibratedClassifierArtifactReader` for inference-compatible reloads. All
probabilities must be finite in `[0, 1]`; calibration rows must not train the
base estimator.
