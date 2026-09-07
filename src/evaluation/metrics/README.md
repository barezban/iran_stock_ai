# Evaluation metrics

`src.evaluation.metrics` contains pure, family-specific metric calculations and
shared deterministic grouping/statistical helpers.

## Modules

- `quantile.py`: pinball loss, empirical coverage, interval width, and crossing
  diagnostics.
- `classification.py`: log loss, Brier score, ROC AUC, and calibration bins.
- `ranking.py`: NDCG, MAP/precision-style ranking summaries and relevance-grade
  validation.
- `common.py`: finite-vector checks, correlations, weighted aggregation,
  date-grouping, and stable top-k ordering.

```text
validated aligned observations -> family evaluator -> metric values/diagnostics
```

Inputs are already aligned finite arrays or typed observation contracts. Outputs
are immutable metric records; this package performs no I/O and no acceptance
policy.

Import evaluators and utility functions from `src.evaluation.metrics`. Metric
functions must define empty/degenerate behavior explicitly, use deterministic
aggregation, and remain independent of model implementations.
