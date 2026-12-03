# Production model registry

`src.registry` is the model control plane. It stores immutable production-model
bundles, evaluates candidate gates, atomically changes the champion pointer, and
records promotion/rollback events.

## Structure

- `contracts.py` defines bundle, coverage, validation, champion, promotion, and
  rollback identities.
- `writer.py` publishes bundles/events atomically; `reader.py` reloads and
  verifies complete generations.
- `acceptance.py` applies evaluation, backtest, coverage, reload, schema, and
  prediction-sanity gates.
- `champion.py` performs locked compare-and-swap promotion of `CHAMPION.json`.
- `rollback.py` restores a previously promoted compatible bundle.
- `io.py` exposes reference JSON helpers; `_codec.py` owns versioned encoding.

## Flow

```text
production model references -> candidate bundle -> acceptance gates
                             -> explicit compare-and-swap promotion
                             -> CHAMPION.json + immutable event

prior promoted bundle -> compatibility validation -> rollback event/pointer
```

Inputs are explicit candidate/bundle/champion references and expected champion
state. Outputs are immutable bundle/event references and `ChampionReference`.

Use `ProductionModelBundleWriter/Reader`, `ChampionPromoter`,
`ChampionPointerReader`, and `RollbackManager`. Promotion is never an automatic
side effect of training/refit. Readers reject partial coverage, checksum drift,
or incompatible lineage, and inference pins one resolved champion per run.

Bundle coverage is target-schema aware. Schema v1 requires three quantile
models, two classifiers, and one ranker per horizon; schema v2 requires four
quantile models, two classifiers, and one ranker; schema v3 requires two
quantile models (`Target_MaxReturn` and `Target_MaxAdverseExcursion`), two
classifiers, and one ranker. The bundle key validates the canonical target
identities, prohibits mixed schema versions across horizons, and must agree
with the target dataset reference's schema version.
