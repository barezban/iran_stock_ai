# Feature engineering package

`src.features` transforms canonical market histories into leakage-safe,
machine-learning-ready per-symbol and cross-sectional features.

## Responsibilities and structure

- Generator modules (`price_action`, `candlestick`, `trend`, `momentum`,
  `volatility`, `volume`, `ichimoku`, `support_resistance`, and related files)
  produce compact continuous signals.
- `base.py`, `configuration.py`, `registry.py`, `shared_cache.py`, and `utils.py`
  provide generator contracts and reusable calculations.
- `pipeline.py` and `universe_pipeline.py` compose in-memory generation.
- `disk_coordinator.py` persists per-symbol features.
- `cross_sectional.py`, `cross_sectional_pipeline.py`, and
  `disk_cross_sectional.py` add same-date market-relative context.
- `artifact_io.py` and `cross_sectional_artifact.py` enforce atomic artifact
  contracts; `causality.py` provides temporal-leakage checks.

## Flow

```text
processed OHLCV -> per-symbol generators -> per-symbol feature artifacts
                -> date-aligned cross section -> cross-sectional artifact
```

Inputs are validated processed frames/references and feature configuration.
Outputs are feature frames, reports, and immutable artifact references. Feature
generation must use only information available at or before each row's date.

## Public API

Use `FeaturePipeline` or `UniverseFeaturePipeline` in memory and
`DiskBackedFeatureCoordinator` plus `DiskBackedCrossSectionalCoordinator` for
production runs. Read/write through the exported artifact readers and writers.

The package does not depend on targets, feature selection, validation folds, or
models. Daily and offline workflows reuse this code with isolated path profiles.
