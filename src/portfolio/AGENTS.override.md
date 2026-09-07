# src/portfolio/AGENTS.override.md

## The decision and portfolio engine rules

## Recommended architecture

The decision and portfolio engine should be a downstream, deterministic consumer of an immutable daily prediction artifact.

It must never:

- Load or execute models.
- Read `CHAMPION.json` independently.
- Generate features or targets.
- Retrain or promote models.
- Submit broker orders.

Its primary boundary should be:

DailyPreparationCoordinator
          │
          ▼
Explicit daily feature reference
          │
          ▼
DailyInferenceCoordinator ◄── Pinned production champion
          │
          ▼
Immutable prediction reference
          │
          ▼
PortfolioDecisionCoordinator
          │
          ▼
Auditable order intents

## Package responsibilities

src/portfolio/
├── configuration.py
├── contracts.py
├── candidate_selector.py
├── risk_filter.py
├── horizon_combiner.py
├── constraints.py
├── holdings.py
├── optimizer.py
├── order_intents.py
├── decision_audit.py
└── coordinator.py

### `configuration.py`

Define an independent `PortfolioConfig`; do not reuse inference or backtest configuration directly.

It should contain:

- Required horizons: `(5, 10)`.
- Candidate `top_k`.
- Maximum candidate funnel size; final position count is request-owned.
- Horizon weights.
- Minimum calibrated return probability.
- Maximum adverse drawdown probability.
- Maximum downside and uncertainty.
- Minimum expected return.
- Maximum position weight.
- Maximum sector weight.
- Minimum liquidity and tradability rules.
- Maximum order-to-average-volume ratio.
- Cash reserve.
- Turnover limit and penalty.
- Transaction-cost assumptions.
- Risk and correlation penalties.
- Minimum order value.
- Solver, tolerance, timeout and deterministic seed.
- Missing-data and stale-holdings policies.
- Output schema version.

Every policy must participate in a configuration fingerprint.

### `contracts.py`

Use immutable, DataFrame-free public contracts:

- `PortfolioDecisionRequest`
  - Explicit prediction reference.
  - Explicit holdings snapshot/reference.
  - Optional capital override.
  - Optional approved symbol universe.

- `HoldingsSnapshot`
  - Trading date.
  - Cash.
  - Positions and quantities.
  - Reference prices.
  - Portfolio value.
  - Source fingerprint.

- `CandidateSelectionResult`
- `RiskFilterResult`
- `CombinedSignalResult`
- `ConstraintEvaluationResult`
- `OptimizationResult`
- `OrderIntent`
- `PortfolioDecisionResult`

Each result should retain source references, row counts, fingerprints and rejection summaries without retaining large frames.

### `candidate_selector.py`

Select Stage B candidates independently for every horizon:

1. Validate complete `Date × Symbol × Horizon` coverage.
2. Sort by `DailyRank`, then `RankingScore`, then symbol.
3. Select the top `k` symbols per horizon.
4. Preserve rank, score and prediction lineage.
5. Reject duplicates and inconsistent champion generations.

Candidate selection should use Stage B only. Risk filtering belongs to the next stage.

### `risk_filter.py`

Apply Stage A gates to the top-k universe:

- Minimum corrected expected return.
- Minimum calibrated return-event probability.
- Maximum downside risk.
- Maximum uncertainty.
- Maximum calibrated adverse drawdown probability.
- Optional maximum time-to-peak.
- Quantile-crossing correction status policy.

Use corrected quantiles and calibrated probabilities for decisions. Preserve raw values for audit.

The semantics of the drawdown classifier must be explicit. For example, distinguish:

probability of acceptable drawdown

from:

probability of breaching a drawdown limit

Do not infer one from the model name.

Every rejection should have machine-readable reason codes.

### `horizon_combiner.py`

Create one signal per symbol from the 5- and 10-candle forecasts.

Recommended behavior:

- Require complete configured horizon coverage.
- Normalize ranking scores within each horizon before combining.
- Calculate weighted expected return and calibrated probabilities.
- Use conservative aggregation for risk, such as maximum downside and uncertainty.
- Record disagreement between horizons.
- Reject strongly contradictory signals when configured.

Example:

CombinedExpectedReturn = w5 × ER5 + w10 × ER10
CombinedRankScore      = w5 × normalized_rank5 + w10 × normalized_rank10
CombinedDownsideRisk   = max(Downside5, Downside10)
CombinedUncertainty    = max(Uncertainty5, Uncertainty10)
HorizonDisagreement    = abs(ER5 - ER10)

### `constraints.py`

Separate hard eligibility constraints from optimizer constraints.

Pre-optimization checks:

- Symbol is tradable and not suspended.
- Required market data is current.
- Required price exists and is positive.
- Minimum liquidity is satisfied.
- Estimated order capacity is sufficient.
- Sector metadata exists.
- Symbol is not explicitly excluded.

Optimization constraints:

- Long-only weights.
- Maximum position weight.
- Maximum sector exposure.
- Minimum cash reserve.
- Maximum turnover.
- Maximum order size relative to liquidity.
- No sale above available holdings.
- Locked or non-tradable holdings remain fixed.
- Final portfolio cardinality comes explicitly from the user request.

If fewer safe candidates exist than the requested count, fail closed or retain
additional cash—never force an unsafe selection.

### `holdings.py`

Load and validate an immutable holdings snapshot:

- Symbol.
- Quantity.
- Available quantity.
- Average cost.
- Current/reference price.
- Market value.
- Sector.
- Cash balance.
- Snapshot time and trading date.

It should:

- Reject stale snapshots.
- Reject duplicate positions.
- Calculate current weights and net asset value.
- Identify locked positions.
- Produce the optimizer’s current-weight vector.

### `optimizer.py`

Use a deterministic constrained optimization problem.

A suitable objective is:

maximize:
    ExpectedReturn
  - covariance_risk_penalty
  - downside_penalty
  - uncertainty_penalty
  - turnover_penalty
  - estimated_transaction_cost

Conceptually:

μᵀw
- λcov · wᵀΣw
- λdown · downsideᵀw
- λunc · uncertaintyᵀw
- λturn · Σ costᵢ |wᵢ - current_weightᵢ|

Subject to:

0 ≤ weightᵢ ≤ maximum_position_weight
Σ weights ≤ 1 - cash_reserve
sector exposure ≤ maximum_sector_weight
turnover ≤ maximum_turnover
trade valueᵢ ≤ estimated_capacityᵢ
  number of selected positions = requested_position_count

A practical implementation is two-pass:

1. Optimize across all eligible candidates.
2. Keep the requested number of strongest positive target positions and re-optimize
   over that set.

This avoids requiring a mixed-integer solver initially. A later version can use exact cardinality-constrained optimization.

The covariance matrix should use a separately supplied, point-in-time historical return snapshot—not future information and not the model-training dataset implicitly.

### `order_intents.py`

Convert target weights into proposed trades:

target value
− current value
− estimated costs
= requested trade value

Each intent should include:

- Symbol and side.
- Current and target weights.
- Current and target quantities.
- Quantity delta.
- Reference price.
- Gross and estimated net notional.
- Estimated transaction cost.
- Capacity utilization.
- Decision reason.
- Prediction artifact ID.
- Champion bundle/event/generation.
- Holdings snapshot ID.
- Portfolio configuration fingerprint.
- Deterministic idempotency key.

These are order intents only. Broker-specific validation, approval and submission should remain a separate execution layer.

### `decision_audit.py`

Assemble immutable horizon-level Stage-A/Stage-B evidence and symbol-level
decision evidence. Preserve deterministic statuses, all rejection reasons,
market constraints, allocations, intent identifiers and exact stage fingerprints
without retaining the source prediction DataFrame.

### `coordinator.py`

Keep it orchestration-only:

prediction = prediction_reader.read(request.prediction_reference)
holdings = holdings_loader.load(request.holdings_reference)

candidates = candidate_selector.select(prediction)
risk_approved = risk_filter.apply(candidates)
combined = horizon_combiner.combine(risk_approved)

constrained = constraints.evaluate(
    signals=combined,
    holdings=holdings,
)

optimized = optimizer.optimize(
    candidates=constrained,
    holdings=holdings,
)

intents = order_intent_builder.build(
    optimization=optimized,
    holdings=holdings,
)

reference = writer.publish(
    decisions=optimized,
    order_intents=intents,
)

return PortfolioDecisionResult(...)

## Runtime data flow

Daily prediction artifact
   │
   ├── Champion and model lineage
   ├── Stage B scores and ranks
   ├── Corrected quantiles
   └── Calibrated probabilities
   │
   ▼
Top-k per horizon
   │
   ▼
Stage A risk filters
   │
   ▼
5/10-candle signal combination
   │
   ├──────── Holdings and cash
   ├──────── Liquidity/tradability snapshot
   ├──────── Sector metadata
   ├──────── Historical covariance snapshot
   ▼
Constraint evaluation
   │
   ▼
Portfolio optimization
   │
   ▼
User-requested target positions
   │
   ▼
Order intents
   │
   ▼
Atomic decision artifact

This is a DAG. `portfolio` depends downstream on immutable inference artifacts and core contracts; `inference` must never import `portfolio`.

## Recommended implementation order

1. **Configuration**
   - Implement `PortfolioConfig`.
   - Finalize thresholds, constraints, objective coefficients and output columns.
   - Add deterministic configuration fingerprints.

2. **Contracts**
   - Define requests, holdings, candidates, rejected candidates, optimization results, order intents and lightweight final results.
   - Establish exact lineage requirements.

3. **Prediction input validation**
   - Read one explicit prediction artifact.
   - Verify checksum, schema, champion lineage, horizon coverage and trading date.
   - Never resolve “latest” implicitly.

4. **Holdings**
   - Implement immutable holdings snapshots.
   - Calculate NAV, cash and current weights.
   - Validate freshness, quantities and reference prices.

5. **Candidate selection**
   - Select deterministic Stage B top-k candidates independently per horizon.
   - Test ties and incomplete horizon coverage.

6. **Risk filtering**
   - Apply corrected-quantile and calibrated-probability gates.
   - Record all rejection reasons.
   - Test drawdown-probability semantics explicitly.

7. **Horizon combination**
   - Combine 5- and 10-candle signals.
   - Require complete horizon coverage.
   - Add horizon-disagreement measures and conservative risk aggregation.

8. **Tradability and portfolio constraints**
   - Validate liquidity, sectors, suspension status and capacity.
   - Separate pre-filtering constraints from optimization constraints.

9. **Deterministic baseline optimizer**
   - Start with score-weighted or equal-risk weights.
   - Enforce position, sector, cash and capacity limits.
   - Select and reweight the user-requested number of final positions.

10. **Cost- and covariance-aware optimizer**
    - Add covariance risk, turnover and transaction-cost penalties.
    - Add numerical feasibility and deterministic fallback behavior.

11. **Order-intent generation**
    - Convert target weights into quantity deltas.
    - Apply lot sizes, minimum trade value and available-position limits.
    - Generate deterministic idempotency keys.

12. **Atomic persistence**
    - Persist decisions and intents together as one generation.
    - Record prediction, champion, feature, holdings and configuration lineage.
    - Never expose partial output.

13. **Coordinator**
    - Wire the modules together without embedding selection or optimization logic.
    - Explicitly release large frames after publication.

14. **Operational CLI**
    - Add `scripts/build_portfolio.py`.
    - Require explicit prediction and holdings references.
    - Produce JSON containing the decision artifact reference and summary.

15. **End-to-end and failure tests**
    - Two-horizon top-k funnel.
    - Deterministic ties.
    - Risk rejection reasons.
    - Missing-horizon rejection.
    - Stale holdings rejection.
    - Untradable and insufficient-liquidity rejection.
    - Sector and position caps.
    - Cash reserve and capacity.
    - Correlation-aware allocation.
    - Turnover and transaction costs.
    - User-selected final position counts.
    - Insufficient safe candidates.
    - Interrupted atomic publication.
    - Prediction/champion lineage preservation.
    - Deterministic repeated runs.
    - No broker API calls.
