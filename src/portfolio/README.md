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

## Public API and outputs

Use `PortfolioDecisionCoordinator.run(...)` with explicit prediction and
holdings references, or `python -m scripts.build_portfolio`. The lightweight
result contains the artifact reference, selected symbols, counts, and lineage.
`PortfolioDecisionAuditAssembler` exposes detailed horizon/symbol rationale.
Currently the atomic writer payloads are `decisions.joblib` and
`order_intents.joblib`; callers needing the audit must assemble/store it
explicitly until it is added to that persistence contract.
