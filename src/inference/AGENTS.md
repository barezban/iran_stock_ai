# src/inference/AGENTS.md

## Inference rules

Daily inference engine

The existing [production.py (line 75)](/Users/mbbarezban/python/iran_stock_ai/src/execution/production.py:75) handles training through model persistence. Daily inference needs its own coordinator and must not regenerate targets or retrain models every day.

Proposed package:

src/inference/
├── configuration.py
├── contracts.py
├── model_bundle.py
├── feature_input.py
├── schema_validation.py
├── quantile_predictor.py
├── classifier_predictor.py
├── ranking_predictor.py
├── forecast_assembly.py
├── artifact_writer.py
└── coordinator.py

Daily inference should:

1. Read the promoted champion bundle explicitly.
2. Read the latest complete cross-sectional feature artifact.
3. Select the latest common valid trading date.
4. Validate exact feature names, order and dtypes for each model.
5. Generate Q10/Q50/Q90 forecasts.
6. Preserve raw quantiles and crossing-corrected quantiles.
7. Generate raw and calibrated classifier probabilities.
8. Generate Stage B ranking scores and daily ranks.
9. Derive:
   - Expected return.
   - Upside potential.
   - Downside risk.
   - Uncertainty.
   - Skewness proxy.
   - Risk-adjusted forecast score.
10. Persist a complete daily prediction artifact with model and feature lineage.

Output:

data/predictions/daily/<trading-date>/

The daily inference engine should be a separate read-only scoring pipeline. It may resolve feature data, but model resolution must happen exclusively through one pinned CHAMPION.json snapshot.

The repository already has a useful foundation in [coordinator.py](/Users/mbbarezban/python/iran_stock_ai/src/inference/coordinator.py), [contracts.py](/Users/mbbarezban/python/iran_stock_ai/src/inference/contracts.py), and [persistence.py](/Users/mbbarezban/python/iran_stock_ai/src/inference/persistence.py). I recommend refactoring these rather than building a second implementation.

Integrated architecture

CHAMPION.json
      │
      ▼
model_bundle.py ───── pin and validate one complete generation
      │
      ├────────────── frozen schemas and loaded models
      │
LATEST feature pointer
      ▼
feature_input.py ──── resolve complete artifact and common date
      │
      ▼
schema_validation.py
      │
      ├── quantile_predictor.py
      ├── classifier_predictor.py
      └── ranking_predictor.py
                 │
                 ▼
        forecast_assembly.py
                 │
                 ▼
         artifact_writer.py
                 │
                 ▼
data/predictions/daily/<date>/

configuration.py

Define inference-only policy:
- Expected horizons and model coverage.
- Quantile levels.
- Risk-score epsilon.
- Feature dtype policy.
- Missing-value and infinity policy.
- Symbol/date completeness policy.
- Quantile crossing correction method.
- Deterministic ranking tie-break rules.
- Output schema and schema version.

Do not reuse ProductionRefitConfig directly. Inference should have its own stable configuration contract.

contracts.py

Keep contracts lightweight and DataFrame-free where possible:
- DailyInferenceRequest
  - Optional as_of_date.
  - Optional explicit feature reference.
  - Optional symbol universe.
- PinnedModelBundle
- FeatureSnapshotReference
- ResolvedInferenceInput
- FamilyPredictionResult
- DailyInferenceResult

The normal request can resolve the latest feature artifact automatically, while tests and reproducibility runs can provide an explicit immutable feature reference.

model_bundle.py

Responsibilities:
1. Read and pin CHAMPION.json exactly once.
2. Verify bundle/event checksums.
3. Validate exact six-model-per-horizon coverage:
   - Three quantile targets.
   - Two classifiers.
   - One ranker.
4. Load every model from that bundle.
5. Verify model, calibrator and frozen-schema fingerprints.
6. Return a single immutable in-memory generation.

No method below this layer should read CHAMPION.json.

feature_input.py

Responsibilities:
1. Resolve CrossSectionalArtifactReader.latest() unless an explicit reference was supplied.
2. Verify the feature manifest and payload checksum.
3. Determine the required feature union from the pinned bundle.
4. Find the latest date on or before as_of_date having:
   - One row per required symbol.
   - No duplicate Date/Symbol.
   - All required feature columns.
   - Acceptable values under the configured missing-value policy.
5. Return the selected date, feature lineage and projected feature frame.

“Complete” should mean complete for the requested or configured active universe. Requiring all historical symbols would incorrectly reject dates where delisted or suspended stocks are absent.

schema_validation.py

Validate separately for every production model:
- Exact feature names.
- No missing or extra feature columns.
- Exact frozen order.
- Exact dtype contract.
- No infinity.
- Missing-value policy.
- Adapter schema equals bundle schema.

A required upstream change is that [FrozenFeatureSchema (line 333)](/Users/mbbarezban/python/iran_stock_ai/src/refit/contracts.py:333) currently stores names and order, but not dtypes. Add an aligned dtype contract, for example:

feature_dtypes: tuple[str, ...]

Its fingerprint and registry serialization must include those dtypes. Inferring expected dtypes from the daily feature artifact would not prove that they match training.

Predictor modules

quantile_predictor.py

- Produce raw Q10/Q50/Q90.
- Apply deterministic crossing correction.
- Preserve both raw and corrected values.
- Record whether correction was applied.

classifier_predictor.py

- Produce raw classifier probability.
- Apply the persisted isotonic calibrator.
- Validate finite values in [0, 1].
- Preserve both probabilities.

ranking_predictor.py

- Produce the Stage B ranking score.
- Rank independently for each Date/Horizon.
- Use deterministic tie-breaking, preferably score descending then symbol ascending.

forecast_assembly.py

The current coordinator produces model-long rows. Assembly should create one row per:
Date × Symbol × Horizon
Suggested output fields include:
- Raw and corrected MR/DD/TP quantiles.
- Raw and calibrated return-event probability.
- Raw and calibrated drawdown-event probability.
- Ranking score.
- Daily rank.
- Champion bundle ID and generation.
- Per-model artifact IDs.
- Frozen-schema fingerprints.
- Feature artifact ID.
- Feature date and data fingerprint.

Derived values should use the corrected maximum-return quantiles:

ExpectedReturn            = MR_Q50
UpsidePotential           = MR_Q90 - MR_Q50
DownsideRisk              = MR_Q50 - MR_Q10
Uncertainty               = MR_Q90 - MR_Q10
SkewnessProxy             = (MR_Q90 - MR_Q50) - (MR_Q50 - MR_Q10)
RiskAdjustedForecastScore = MR_Q50 / (Uncertainty + epsilon)
Keep RiskAdjustedForecastScore distinct from the learned Stage B RankingScore.

artifact_writer.py

Refactor the current persistence implementation to:
data/predictions/daily/<trading-date>/<artifact-id>/
├── predictions.joblib
└── manifest.json

Publication should be atomic:
1. Write into a temporary directory.
2. Flush and checksum payloads.
3. Write the manifest last.
4. Atomically rename the complete generation.
5. Never expose partial output.
The manifest should include champion bundle/event/generation, all model IDs, schema fingerprints, feature reference, selected date, configuration fingerprint, code version and row counts.

coordinator.py

The coordinator should only orchestrate:
champion = bundle_loader.pin_champion()
features = feature_input.resolve(request, champion)
validated = schema_validator.validate(features, champion)

quantiles = quantile_predictor.predict(validated, champion)
classifiers = classifier_predictor.predict(validated, champion)
ranking = ranking_predictor.predict(validated, champion)

forecast = assembler.assemble(
    quantiles=quantiles,
    classifiers=classifiers,
    ranking=ranking,
    lineage=validated.lineage,
)
reference = writer.publish(forecast)
return DailyInferenceResult(...)
It must never call [production.py (line 75)](/Users/mbbarezban/python/iran_stock_ai/src/execution/production.py:75), generate targets, retrain models, select hyperparameters, or promote bundles.

Recommended implementation order
1. Add DailyInferenceConfig and finalize output column names.
2. Extend FrozenFeatureSchema with production dtypes and update registry codecs/fingerprints.
3. Expand inference contracts while retaining lightweight results.
4. Extract champion loading and coverage validation into model_bundle.py.
5. Implement latest-feature and latest-common-date resolution.
6. Implement exact schema and dtype validation.
7. Extract the quantile predictor and test crossing correction.
8. Extract the classifier predictor and verify calibrated/raw outputs.
9. Extract ranking prediction with deterministic daily ranks.
10. Implement wide forecast assembly and derived metrics.
11. Replace persistence.py with the date-oriented atomic artifact_writer.py.
12. Reduce coordinator.py to orchestration and explicit resource cleanup.
13. Update src/inference/__init__.py exports.
14. Add a daily CLI such as scripts/predict_today.py.
15. Add end-to-end and failure-mode tests.

Key integration tests should cover champion pinning during concurrent promotion, incomplete feature dates, exact dtype mismatch, partial model coverage, quantile crossing, corrupted feature/model artifacts, deterministic ranks, complete lineage and interrupted publication.
This design preserves the guarantees already implemented while filling the main gaps: automatic feature/date resolution, exact dtype enforcement, assembled forecasts, derived scores and the requested date-oriented publication layout.
