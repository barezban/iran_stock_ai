# Event-driven backtest package

`src.backtest` measures whether persisted held-out forecasts and rankings survive
realistic portfolio execution. It never trains models and never uses realized
targets to construct orders.

## Structure

- `signal_reader.py` and `signal_builder.py` validate OOF inputs and build
  after-close candidates.
- `market_data.py`, `calendar.py`, and `trading_constraints.py` establish the
  tradable event stream.
- `execution_model.py`, `transaction_costs.py`, and `exit_policy.py` model fills,
  costs, price limits, suspensions, and exits.
- `position_tracker.py` and `portfolio_simulator.py` maintain cash, positions,
  overlapping cohorts, and NAV.
- `benchmark.py`, `metrics.py`, `diagnostics.py`, and `acceptance.py` produce
  performance evidence and an independent realized-strategy gate.
- `persistence.py`, `request.py`, and `coordinator.py` form the operational API.

When historical exchange-status and regulatory-limit data are unavailable,
`observed_ohlcv_proxy` may infer tradability and executable bounds from observed
OHLCV. This mode is excluded from acceptance by default. A reviewed policy may
set `BacktestAcceptanceConfig.allow_observed_ohlcv_proxy=True`; the resulting
gate can pass, but its immutable rule evidence continues to identify proxy-based
execution assumptions. This opt-in changes the configuration fingerprint and
must not be described as measured exchange-level fill evidence.

The signal panel is target-schema-driven. Schema v3 contains Q10/Q50/Q90
forecasts for maximum return and maximum adverse excursion, two calibrated
classification probabilities, and the relevance ranking score. Its candidate
table deliberately omits the legacy time-to-peak forecast and filter; v1/v2
panels retain their historical routes.

## Flow

```text
accepted evaluation + explicit market/benchmark references
  -> held-out signals -> next-session orders -> constrained fills/costs
  -> position ledger -> daily NAV -> metrics/diagnostics -> backtest gate
  -> atomic BacktestRunReference
```

The production policy keeps a next-Open entry pending for up to 20 market
sessions so a temporary suspension can resolve; if it does not, the unfilled
entry expires visibly. On every tradable bar it
checks Open gaps and then daily Low/High touches for a 3% stop and 10% target.
If both barriers are touched in one daily candle, the conservative stop-first
rule applies. A surviving position times out on its tenth tradable candle at
the configured Close/Final price. Suspensions and adverse locked-limit queues
do not fabricate fills. Exit obligations are durable: after each configured
delay window, any unsold quantity receives a fingerprinted successor
`delayed_exit` order for the next session. This repeats until the lot closes or
the historical calendar ends; only the latter remains unresolved.
Buy/sell charges, event-specific adverse slippage, delays, and partial fills are
all explicit and fingerprinted.

The simulator builds one reusable `(Date, Symbol)` lookup and one indexed
history per symbol before replay. Each open lot then carries incremental exit
state (tradable holding count, running peak, barrier touches, and scheduled
timeout), so a session evaluates only its current row. Mark-to-market and
execution observations use the same lookup. Optional `ProgressReporter`
snapshots expose the current session date, open positions, pending orders,
cumulative fills, and elapsed time without estimating an ETA.

The backtest acceptance gate is distinct from model-evaluation acceptance. It
records pass/fail/inconclusive evidence for realized return, benchmark excess,
Sharpe, drawdown, profit factor, fill rate, cost drag, trade coverage, and
unresolved positions. Backtest artifacts are published even when this gate
fails, so failed runs remain auditable and cannot be confused with missing runs.

## Public API

Use `BacktestCoordinator` with `BacktestExecutionRequest`, `BacktestInputBundle`,
and `BacktestConfig`. Read persisted output via `BacktestArtifactReader`.
Execution assumptions, fee schedules, calendars, and corporate-action policy
must all participate in the backtest fingerprint.
