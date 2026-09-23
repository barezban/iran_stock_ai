# Operational scripts

`scripts` contains thin command-line entry points for the production workflows.
Scripts parse external input, construct typed requests and coordinators, print
machine-readable summaries, and leave business policy in `src` packages.

## Commands

| Module | Purpose |
| --- | --- |
| `train_models` | Run raw ingestion through fold-model training. |
| `evaluate_models` | Evaluate persisted held-out predictions. |
| `backtest_models` | Run the event-driven portfolio backtest. |
| `refit_models` | Build a production candidate bundle. |
| `promote_model_bundle` | Explicitly promote a validated candidate. |
| `show_champion` | Inspect the current registry champion. |
| `rollback_model_bundle` | Restore a previously promoted generation. |
| `predict_today` | Score an explicit daily feature artifact. |
| `build_portfolio` | Build decisions and order intents from explicit inputs. |

Run commands from the repository root, for example:

```bash
python -m scripts.train_models --help
python -m scripts.predict_today --help
python -m scripts.build_portfolio --help
```

## Contract

Inputs are CLI arguments and explicit artifact/reference files. Successful
commands emit JSON-friendly lightweight references and summaries; large data
stays in atomic artifacts. `_production_registry.py` contains shared CLI-only
path/version helpers and is not a domain API.

Scripts must not duplicate validation, training, promotion, inference, or
portfolio logic. They should return non-zero on contract failures and never
resolve an implicit “latest” artifact where the underlying coordinator requires
an explicit reference.

`train_models` emits both its execution `run_id` and a `run_reference` identifying
the verified completed pipeline manifest. Use the manifest references for
reproducible downstream work. See [completed runs](../docs/completed_runs.md).
