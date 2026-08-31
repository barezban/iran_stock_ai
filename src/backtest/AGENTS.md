# src/backtest/AGENTS.md

## Realistic portfolio backtesting rules

The present package is an event-driven, leakage-safe portfolio backtester. It must consume only persisted held-out predictions and explicit market-data artifacts—not labels or in-sample predictions.

The most important design decision is the exit policy. I recommend this production baseline:

- Backtest horizons 5 and 10 independently.
- Generate signals after session `t` closes.
- Enter at the next tradable session’s `Open`, matching `TargetConfig.entry_lag=1`.
- Hold each position for exactly the configured horizon’s tradable candles.
- Exit at the final holding candle’s `Close` or `Final`, configured explicitly.
- Allow delayed exits when a symbol is suspended or locked at a price limit.
- Use overlapping daily cohorts with a fixed capital sleeve per cohort.
- Add profit targets, stops, trailing stops, and rank replacement later as separate policies.

This baseline most directly measures whether the trained targets and ranking model translate into portfolio performance.

## Recommended architecture

src/backtest/
├── __init__.py
├── configuration.py
├── contracts.py
├── input_loader.py
├── signal_reader.py
├── signal_builder.py
├── market_data.py
├── trading_constraints.py
├── transaction_costs.py
├── execution_model.py
├── exit_policy.py
├── position_tracker.py
├── portfolio_simulator.py
├── benchmark.py
├── metrics.py
├── diagnostics.py
├── reports.py
├── persistence.py
└── coordinator.py

Also add:

data/backtests/

and:

- `Paths.backtest_data_dir`
- `ArtifactStage.BACKTEST`

### Dependency flow

flowchart LR
    A["Accepted EvaluationRunReference"] --> B["Backtest input and lineage validation"]
    C["Processed OHLCV artifacts"] --> B
    D["Cross-sectional context and sector data"] --> B
    E["Explicit benchmark artifact"] --> B

    B --> F["OOF prediction and signal assembly"]
    F --> G["Risk filters and portfolio candidates"]
    G --> H["Orders and pending-order queue"]
    H --> I["Execution, liquidity, costs and price limits"]
    I --> J["Position and cash ledger"]
    J --> K["Daily event-driven simulation"]
    K --> L["Portfolio metrics and diagnostics"]
    L --> M["Atomic backtest artifact"]

## Component responsibilities

### Configuration

`BacktestConfig` should compose focused immutable configurations:

- `SignalPolicyConfig`
  - Stage-B Top-K candidates
  - final buy count
  - minimum calibrated return probability
  - maximum drawdown probability
  - Q10 downside and uncertainty thresholds
- `PortfolioConfig`
  - initial capital
  - maximum positions
  - maximum symbol weight
  - maximum sector exposure
  - cash reserve
  - cohort allocation
- `ExecutionConfig`
  - next-session execution
  - entry and exit price columns
  - partial fills
  - pending-order lifetime
  - lot-size rules
- `LiquidityConfig`
  - maximum participation rate
  - minimum value and volume
  - trailing liquidity window
- `TransactionCostConfig`
  - brokerage
  - exchange fees
  - sell-side tax
  - slippage
  - temporally versioned Iranian fee schedules
- `ExitPolicyConfig`
  - fixed holding period initially
  - later stop, target, trailing stop and rank replacement
- `BenchmarkConfig`
- `BacktestMetricsConfig`

Every configuration must participate in the backtest fingerprint.

### Contracts

Important immutable contracts should include:

- `BacktestKey`
  - horizon
  - prediction partition
  - fold set
  - signal policy
  - execution policy
- `BacktestInputBundle`
  - accepted evaluation reference
  - processed market-data references
  - cross-sectional context reference
  - benchmark reference
  - configuration fingerprint
- `SignalSnapshot`
- `Order`
- `Fill`
- `PendingOrder`
- `Position`
- `Trade`
- `PortfolioSnapshot`
- `BacktestMetrics`
- `BacktestRun`
- `BacktestRunReference`

All monetary calculations should use explicit units and validated finite values.

### Input and signal assembly

The input layer should:

1. Read an explicit accepted `EvaluationRunReference`.
2. Recover the exact model and prediction lineage.
3. Use test OOF predictions by default.
4. Reject overlapping OOF identities.
5. Join predictions by:

Date, Symbol, Horizon, Fold, Partition

6. Assemble:

- Stage-B `RankingScore` and `Rank`
- MR Q10/Q50/Q90
- DD Q10/Q50/Q90
- TP Q10/Q50/Q90
- calibrated probability of achieving the return threshold
- calibrated probability of hitting the drawdown threshold

7. Never read realized targets when constructing orders.

The signal builder should first take the Stage-B Top 10, apply Stage-A risk and confidence filters, and then select the final three.

### Market-data contract

The execution engine needs more than OHLCV. The canonical market frame should contain or derive validated fields for:

- `Date`, `Symbol`
- `Open`, `High`, `Low`, `Close`, `Final`
- `Volume`, `Value`
- tradability/suspension status
- upper and lower permitted prices
- corporate-action status
- adjusted/unadjusted price identity
- sector
- trading calendar membership

Missing tradability or corporate-action information should not silently mean “tradable” or “no action.”

### Event-driven simulation

For each trading date:

1. Execute eligible pending orders at the configured session price.
2. Apply price-limit, suspension and liquidity restrictions.
3. Apply partial fills, slippage and transaction costs.
4. Process scheduled and risk-based exits.
5. Mark positions to market.
6. Update cash, positions and portfolio NAV.
7. Read signals produced after that session’s close.
8. Create orders for the next tradable session.
9. Persist auditable orders, fills and portfolio snapshots.

Positions crossing fold boundaries should continue until their legitimate exit. Fold transitions must not artificially liquidate the portfolio.

### Iranian-market execution considerations

The engine should explicitly model:

- price-limit queues
- suspended symbols
- delayed reopening
- asymmetric buy and sell costs
- sell-side taxes
- low-liquidity partial fills
- maximum participation in daily volume/value
- corporate actions
- `Close` versus `Final` valuation behavior
- historical changes in fees and price-limit rules

With daily OHLC data, queue execution cannot be known exactly. The execution model should therefore offer conservative, neutral and optimistic fill policies, with conservative as the production default.

### Backtest metrics

At minimum:

- Total return and CAGR
- Annualized volatility
- Sharpe and Sortino
- Maximum drawdown and drawdown duration
- Calmar ratio
- Information ratio and tracking error
- Turnover
- Gross and net exposure
- Cash utilization
- Hit rate
- Profit factor
- Average win/loss
- Transaction-cost drag
- Slippage drag
- Fill and cancellation rates
- Suspension-delay statistics
- Maximum symbol and sector concentration
- Capacity estimates
- Performance by year, regime, sector and horizon

The annualization factor should come from the Iranian trading calendar rather than a hard-coded 252 sessions.

### Persistence

One atomic backtest artifact should contain:

data/backtests/<backtest-key>/<artifact-id>/
├── manifest.json
├── summary.json
├── daily_portfolio.parquet
├── orders.parquet
├── fills.parquet
├── trades.parquet
├── positions.parquet
├── exposures.parquet
├── metrics.json
└── diagnostics.json

Its manifest should record complete lineage to:

- evaluation artifact
- prediction artifacts
- processed market artifacts
- diagnostic context
- benchmark
- backtest configuration
- backtest implementation version

## Recommended implementation order

1. **Storage and identity foundation**

   Add `data/backtests`, `Paths.backtest_data_dir`, `ArtifactStage.BACKTEST`, `BacktestKey`, input references and result contracts.

2. **Validated configuration**

   Implement all nested configurations, initially supporting only fixed-horizon exits and next-open entry.

3. **Prediction and signal input**

   Read the accepted evaluation artifact, assemble collision-free test OOF predictions, and validate complete Stage-A/Stage-B coverage.

4. **Market-data reader and calendar**

   Read processed OHLCV artifacts, construct the full tradable panel, align symbols to sessions, and validate execution-critical fields.

5. **Signal builder**

   Combine ranking and forecast outputs, apply risk filters, select Top 10 and final Top 3, and emit orders only after signal close.

6. **Transaction-cost model**

   Implement configurable brokerage, fees, taxes and slippage with effective-date schedules.

7. **Trading constraints and execution model**

   Add suspension handling, price limits, volume participation, partial fills, pending orders and conservative queue assumptions.

8. **Exit policies**

   Implement the fixed-horizon policy first. Then add optional profit target, stop loss, trailing stop, maximum holding and rank replacement independently.

9. **Position and cash ledger**

   Implement accounting invariants for cash, reserved cash, positions, cost basis, realized/unrealized P&L and corporate actions.

10. **Event-driven portfolio simulator**

    Process daily events chronologically, support overlapping cohorts and ensure no future market information enters order creation.

11. **Benchmark engine**

    Support an explicit market index and a point-in-time equal-weight benchmark without survivorship leakage.

12. **Metrics and diagnostics**

    Compute portfolio, trade, execution, capacity, regime and sector diagnostics.

13. **Atomic persistence**

    Publish immutable checksum-verified backtest artifacts and return a lightweight `BacktestRunReference`.

14. **Unified `BacktestCoordinator`**

    Coordinate input validation, signal construction, simulation, analytics, persistence and memory release.

15. **CLI and production integration**

    Add `scripts/backtest_models.py`, then optionally append `portfolio_backtesting` after `model_evaluation` in the production training workflow.

16. **Scenario and regression testing**

    Test suspensions, locked limits, partial fills, corporate actions, fold transitions, overlapping cohorts, insufficient cash and transaction-cost reconciliation.
