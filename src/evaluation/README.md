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

## Evaluation without regime or sector labels

Set `diagnostics.include_regime_slices=False` and
`diagnostics.include_sector_slices=False` explicitly when the referenced feature
generation lacks these labels. Defaults remain strict. With both disabled, the
context reader projects only Date/Symbol identities and still checks alignment.
Temporal and cross-sectional diagnostics, model metrics, baselines, Top-K
analysis, and acceptance thresholds are retained. Saved per-fold and pooled
metrics include undefined `diagnostic__regime__availability` and
`diagnostic__sector__availability` entries explaining the omissions. These are
not evidence of robustness in the omitted dimensions. Rules that require absent
metrics remain inconclusive. The policy changes the configuration/request
fingerprint; preserve the original request and publish a new one.

## Overlapping walk-forward windows

OOF assembly defaults to `overlap_policy="raise"`. For saved runs whose annual
held-out windows overlap at trading-calendar boundaries, explicitly configure
`OOFAssemblyConfig(overlap_policy="earliest_fold_per_date")`. In each separate
family/target/horizon/partition pool, this retains the lowest fold ID's whole
cross-section for each date. It never averages predictions, mixes daily ranking
scores across folds, or chooses using outcomes. Fold IDs must retain their
chronological walk-forward meaning. Duplicate rows within a fold and removal of
an entire fold still fail. Per-fold results and original artifacts are unchanged.

The assembly report fingerprints the policy and dropped row count; persisted
pooled metrics include `oof_dropped_overlap_rows`. The notebook creates a new
request fingerprint for this explicit policy. Pooled performance then describes
the retained sequence, not every prediction from every overlapping window.
