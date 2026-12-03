# Decision and portfolio package

`src.portfolio` converts one explicit immutable daily prediction artifact into a
deterministic, risk-constrained target portfolio and auditable order intents. It
does not load models, read `CHAMPION.json`, generate features, or contact brokers.

## Structure

- `prediction_input.py` verifies checksum, schema, date, horizon, champion, and
  feature lineage without resolving “latest”.
- `holdings.py` validates an immutable holdings snapshot and computes NAV/current
  weights.
- `candidate_selector.py` applies Stage B top-k independently per horizon.
- `risk_filter.py` applies corrected Stage A quantile/probability gates and keeps
  machine-readable rejection reasons.
- `horizon_combiner.py` requires and conservatively combines 5/10-candle signals.
- `constraints.py` prefilters tradability, liquidity, sector, and capacity.
- `optimizer.py` applies covariance, risk, turnover, cost, cash, position,
  capacity, sector, and user-requested cardinality constraints.
- `order_intents.py` converts weights into lot-aware quantity deltas and stable
  idempotency keys.
- `decision_audit.py` assembles immutable horizon- and symbol-level rationale.
- `artifact_writer.py` atomically stores decisions and intents;
  `coordinator.py` orchestrates the stages.

## Flow

```text
explicit prediction + holdings + tradability [ + covariance ]
  -> Stage B top-k -> Stage A risk gates -> horizon combination
  -> hard constraints -> deterministic optimization -> order intents
  -> atomic portfolio generation
```

The requested safe-position count comes from `PortfolioDecisionRequest`. If too
few candidates are safe, policy fails closed or retains cash; unsafe names are
never forced into the portfolio.

## Target-schema routing

`PortfolioConfig.target_schema_version` is an explicit compatibility boundary.
Schema v1 continues to consume the historical `Target_MaxDrawdown` quantiles and
`Target_DrawdownAtMost5Pct` safety classifier. Schema v2 requires both
`Target_PrePeakDrawdown` and `Target_MaxAdverseExcursion` quantile forecasts and
uses `Target_MaxAdverseExcursionAtMost5Pct` for the calibrated safety gate. A
schema-v3 portfolio removes pre-peak-drawdown and time-to-peak forecasts from
selection and audit contracts, uses only maximum-return and maximum-adverse-
excursion quantiles, and retains `Target_MaxAdverseExcursionAtMost5Pct` as the
safety gate. Its output schema is version 3, and time-to-peak risk policies are
rejected. A v1 prediction artifact cannot satisfy a v2/v3 portfolio run, and
vice versa.

Candidate, combined-signal, lineage, portfolio-manifest, and decision-audit
contracts retain the canonical downside-safety target identity. Audit schema v2
stores pre-peak drawdown and maximum adverse excursion separately, including
raw/corrected quantiles and crossing-correction flags; schema-v1 runs leave the
MAE audit values empty rather than reinterpreting historical drawdown values;
schema-v3 runs leave both removed pre-peak/time-to-peak audit groups empty.

## Public API and outputs

Use `PortfolioDecisionCoordinator.run(...)` with explicit prediction and
holdings references, or `python -m scripts.build_portfolio`. The lightweight
result contains the artifact reference, selected symbols, counts, and lineage.
`PortfolioDecisionAuditAssembler` exposes detailed horizon/symbol rationale.
Currently the atomic writer payloads are `decisions.joblib` and
`order_intents.joblib`; callers needing the audit must assemble/store it
explicitly until it is added to that persistence contract.

The Python API accepts schema v3 explicitly. The prediction artifact, portfolio
configuration, and audit contract must all record the same target-schema
version; no historical route can stand in for a removed v3 target.
