# Daily inference package

`src.inference` is a scoring-only pipeline. It pins one promoted champion,
validates one prepared daily feature generation, produces all forecasts/ranks,
and publishes one immutable daily prediction artifact.

## Structure

- `configuration.py` defines inference-only horizons, coverage, dtype/missing
  policies, ranking rules, crossing correction, and output schema.
- `contracts.py` defines explicit requests, pinned inputs, family outputs, and
  lightweight results.
- `model_bundle.py` snapshots `CHAMPION.json` once and validates complete model
  coverage.
- `feature_input.py` resolves an explicit daily cross-sectional feature artifact
  and common date; `schema_validation.py` applies each frozen schema exactly.
- Family predictors generate quantiles, raw/calibrated probabilities, and Stage
  B scores/ranks.
- `forecast_assembly.py` creates one wide `Date x Symbol x Horizon` forecast.
- `artifact_writer.py` atomically persists the date-oriented generation.
- `coordinator.py` only orchestrates and releases large frames.

## Flow

```text
pinned champion + explicit daily feature reference
  -> date/schema/dtype validation
  -> quantile + classifier + ranking prediction
  -> corrected/derived wide forecast
  -> data/predictions/daily/<date>/<artifact-id>/
```

Outputs preserve raw and corrected quantiles, raw and calibrated probabilities,
ranking score/rank, derived risk measures, model/schema IDs, champion generation,
and feature lineage.

Use `DailyInferenceCoordinator.run(DailyInferenceRequest(...))` or
`python -m scripts.predict_today`. It must never generate targets, train/refit
models, promote bundles, or repin a champion during a running invocation.
