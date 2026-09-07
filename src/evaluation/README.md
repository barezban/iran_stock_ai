# Model evaluation package

`src.evaluation` is a read-only consumer of persisted held-out predictions,
datasets, targets, and model references. It computes reproducible evidence and
an acceptance decision without retraining or modifying source artifacts.

## Structure

- `alignment.py` validates the authoritative prediction/label join.
- `oof.py` assembles non-overlapping out-of-fold observations.
- `metrics/` evaluates quantile, classifier, and ranking families.
- `combined.py`, `top_k_signal.py`, `baselines.py`, and `diagnostics.py` cover
  cross-model forecasts, signal behavior, comparators, and robustness slices.
- `acceptance.py` applies configuration-driven pass/fail rules.
- `persistence/` stores the immutable evaluation run.
- `coordinator.py` orchestrates the graph; `request.py` defines explicit input.

## Flow

```text
explicit training run/references -> checksum and lineage validation
  -> label alignment -> OOF assembly -> family/combined/diagnostic metrics
  -> acceptance rules -> atomic EvaluationRunReference
```

Inputs must cover the configured horizons, folds, families, and partitions.
Outputs include per-model, pooled, temporal, baseline, and top-k metrics plus a
lineage-complete acceptance decision.

## Public API

Use `ModelEvaluationCoordinator` with `ModelEvaluationRequest` and
`EvaluationConfig`. Use `EvaluationArtifactReader` for downstream refit and
backtest consumers. Evaluation must never choose parameters using test results.
