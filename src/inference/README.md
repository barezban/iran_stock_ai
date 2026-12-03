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

`DailyInferenceConfig.target_schema_version` selects exact live coverage.
Schema v1 retains the historical maximum-drawdown output and six models per
horizon. Schema v2 requires seven models per horizon and emits independent
pre-peak-drawdown, maximum-adverse-excursion, and time-to-peak quantiles.
Schema v3 requires five models per horizon and emits `MaximumReturn` and
`MaximumAdverseExcursion` quantiles plus the calibrated maximum-adverse-excursion
safety probability. Schema-v2 predictions use daily
output schema version 3; the reader continues to verify immutable schema-v1
output version 2 artifacts, while schema-v3 output uses output schema version 4
with schema-v3-derived wide columns and lineage prefixes.

Use `DailyInferenceCoordinator.run(DailyInferenceRequest(...))` or
`python -m scripts.predict_today`. It must never generate targets, train/refit
models, promote bundles, or repin a champion during a running invocation.
The Python API accepts schema v3 explicitly. Operational callers must select a
champion whose complete target-schema coverage matches the requested version;
historical schema-v1/v2 champions remain compatibility inputs.
