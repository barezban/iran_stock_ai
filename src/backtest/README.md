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
- `benchmark.py`, `metrics.py`, and `diagnostics.py` produce performance evidence.
- `persistence.py`, `request.py`, and `coordinator.py` form the operational API.

## Flow

```text
accepted evaluation + explicit market/benchmark references
  -> held-out signals -> next-session orders -> constrained fills/costs
  -> position ledger -> daily NAV -> metrics/diagnostics
  -> atomic BacktestRunReference
```

The production baseline enters at the next tradable open, holds each horizon
independently for its configured tradable candles, and exits at the configured
close/final price. Delays and partial fills are explicit.

## Public API

Use `BacktestCoordinator` with `BacktestExecutionRequest`, `BacktestInputBundle`,
and `BacktestConfig`. Read persisted output via `BacktestArtifactReader`.
Execution assumptions, fee schedules, calendars, and corporate-action policy
must all participate in the backtest fingerprint.
