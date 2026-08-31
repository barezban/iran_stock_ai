# src/evaluation/AGENTS.md

## Evaluating rules

The evaluation framework should be an independent, read-only consumer of persisted model predictions, model references, dataset references, and targets. It must never retrain models or modify prediction artifacts.

Its principal output should be an immutable evaluation run containing:

- Per-model and per-fold metrics.
- Pooled out-of-fold metrics.
- Temporal and regime robustness diagnostics.
- Baseline comparisons.
- Top-K signal performance.
- A reproducible acceptance decision.
- Complete prediction, model, dataset and target lineage.

## Dependency direction

```mermaid
flowchart LR
    Training["UnifiedModelTrainingRun"] --> Inputs["Evaluation input validation"]
    Predictions["Prediction artifacts"] --> Inputs
    Models["Model artifacts"] --> Inputs
    Datasets["Model dataset artifacts"] --> Inputs
    Targets["Canonical target artifact"] --> Inputs

    Inputs --> Alignment["Prediction-label alignment"]
    Alignment --> OOF["OOF assembly"]
    OOF --> Family["Family evaluators"]

    Family --> Quantile["Quantile metrics"]
    Family --> Classifier["Classifier metrics"]
    Family --> Ranking["Ranking metrics"]

    Quantile --> Forecast["Cross-model forecast diagnostics"]
    Classifier --> Forecast
    Ranking --> TopK["Top-K signal simulation"]

    Family --> Robustness["Temporal and regime diagnostics"]
    Family --> Baselines["Baseline comparisons"]

    Forecast --> Acceptance["Acceptance engine"]
    TopK --> Acceptance
    Robustness --> Acceptance
    Baselines --> Acceptance

    Acceptance --> Writer["Atomic evaluation artifact writer"]
    Writer --> Result["Lightweight evaluation references"]
```

## Proposed directory structure

src/evaluation/
├── __init__.py
├── configuration.py
├── contracts.py
├── schema.py
├── inputs.py
├── alignment.py
├── oof.py
│
├── metrics/
│   ├── __init__.py
│   ├── common.py
│   ├── quantile.py
│   ├── classification.py
│   ├── ranking.py
│   ├── calibration.py
│   └── top_k.py
│
├── evaluators/
│   ├── __init__.py
│   ├── quantile.py
│   ├── classification.py
│   ├── ranking.py
│   └── forecast.py
│
├── diagnostics/
│   ├── __init__.py
│   ├── temporal.py
│   ├── robustness.py
│   ├── coverage.py
│   ├── regime.py
│   └── importance.py
│
├── baselines/
│   ├── __init__.py
│   ├── contracts.py
│   ├── forecasting.py
│   ├── classification.py
│   └── ranking.py
│
├── acceptance/
│   ├── __init__.py
│   ├── configuration.py
│   ├── rules.py
│   ├── evaluator.py
│   └── contracts.py
│
├── persistence/
│   ├── __init__.py
│   ├── contracts.py
│   ├── writer.py
│   └── reader.py
│
└── coordinator.py

## 1. Configuration and identity contracts

### `configuration.py`

Define validated configuration for:

- Evaluation partitions: validation, test or both.
- Top-K values.
- Calibration-bin count.
- Minimum observations and trading dates.
- Minimum positive and negative classifier labels.
- Quantile coverage intervals.
- Raw versus corrected quantile evaluation.
- Temporal aggregation frequency.
- Baseline definitions.
- Regime analysis.
- Feature-importance sampling.
- Error policy.
- Acceptance policy.

Suggested contracts:

EvaluationConfig
QuantileEvaluationConfig
ClassifierEvaluationConfig
RankingEvaluationConfig
TopKSignalConfig
RobustnessConfig
ImportanceConfig

### `contracts.py`

Core immutable identities:

EvaluationKey
EvaluationScope
EvaluationPartition
EvaluationInputBundle
EvaluationMetricSet
ModelEvaluationResult
FoldEvaluationResult
PooledEvaluationResult
EvaluationRun
EvaluationArtifactReference

An `EvaluationKey` should identify:

- Model family.
- Target.
- Horizon.
- Fold.
- Partition.
- Model artifact.
- Prediction artifact.
- Dataset artifact.

The evaluation identity must change whenever any source artifact, metric configuration or evaluation implementation changes.

## 2. Input validation

### `inputs.py`

Implement an `EvaluationInputLoader` that consumes explicit references from `UnifiedModelTrainingRun`.

For every trained model, validate:

- Model, prediction and dataset references agree on `ModelKey`.
- Checksums and manifests are valid.
- Model and prediction lineage references the same dataset.
- Prediction feature schema agrees with the trained model.
- All configured targets, horizons and folds are covered.
- Validation and test prediction partitions exist.
- No unexpected duplicate model or prediction artifacts exist.
- All models resolve to one compatible target dataset generation.

The loader should return metadata and lightweight references. It should not keep all prediction DataFrames in memory unnecessarily.

## 3. Prediction-label alignment

### `alignment.py`

Create a single authoritative join contract.

Join keys:

Date
Symbol
Horizon
Fold
Partition
Target

Required validation:

- Unique observation keys.
- Normalized, timezone-naive dates.
- Exact horizon and target agreement.
- `LabelAvailable=True`.
- No training rows in evaluation.
- Validation/test dates exactly match the referenced model dataset.
- Prediction dates occur strictly after the model training cutoff.
- No missing predictions on eligible rows.
- No extra predictions outside the referenced split.
- Numeric and finite prediction values.
- Prediction-domain validation appropriate to the target.

The alignment output should be a validated `EvaluationObservationSet`.

## 4. OOF assembly

### `oof.py`

Implement `OutOfFoldPredictionAssembler`.

Responsibilities:

- Read one prediction artifact at a time.
- Validate it against its exact dataset split.
- Assemble validation and test observations across folds.
- Detect duplicated Date/Symbol/Target/Horizon observations.
- Fail on overlapping test observations unless an explicit deterministic policy exists.
- Preserve fold and partition identities.
- Keep validation and test observations separate.
- Produce pooled OOF tables without averaging away raw values.

For quantiles, retain:

Raw_Q10
Raw_Q50
Raw_Q90
Q10
Q50
Q90
QuantileProjected

For classifiers, retain raw and calibrated probabilities.

For rankers, retain raw score and daily rank.

## 5. Metric primitives

### Quantile metrics

Implement:

- Pinball loss for every quantile.
- Mean pinball loss.
- Q10–Q90 interval coverage.
- Interval width.
- Conditional coverage by target range.
- Raw crossing rate.
- Maximum crossing magnitude.
- Projection frequency.
- Raw versus corrected metric differences.
- Spearman correlation.
- NDCG@K when the target has a defined ranking orientation.

Target orientation must be explicit:

- Maximum Return: higher is better.
- Maximum Drawdown: lower is better.
- Time to Peak: lower is generally better.

Do not silently apply the same ranking direction to every target.

### Classification metrics

Implement:

- Brier score.
- Log loss.
- ROC-AUC.
- PR-AUC.
- Expected calibration error.
- Maximum calibration error.
- Reliability-bin tables.
- Observed positive rate.
- Mean predicted probability.
- Calibration intercept and slope where statistically valid.
- Raw versus calibrated probability comparison.

ROC-AUC should be `None`, rather than fabricated, when only one class exists.

### Ranking metrics

Implement:

- NDCG@10.
- MAP@10.
- Precision@10.
- Daily Spearman.
- Top-K mean relevance grade.
- Rank stability.
- Candidate turnover.
- Performance by daily group size.
- Configured linear/exponential gain contract.

Reuse the ranking-grade maximum already propagated into `RankingModelConfig`.

## 6. Family evaluators

Each evaluator should consume a validated observation set rather than reading artifacts directly.

QuantileModelEvaluator
ClassifierModelEvaluator
RankingModelEvaluator

Each evaluator should return:

- Per-fold validation metrics.
- Per-fold test metrics.
- Pooled validation metrics.
- Pooled test metrics.
- Worst-fold metrics.
- Dispersion across folds.
- Row and date coverage.
- Diagnostic tables.

This keeps metrics independent from I/O and makes them easy to unit test.

## 7. Cross-model forecast evaluation

### `evaluators/forecast.py`

The project ultimately uses the Stage A outputs together. Add a higher-level evaluator that assembles MR, DD and TP forecasts for the same Date/Symbol/Horizon/Fold.

Derive and evaluate:

ExpectedReturn = MR_Q50
UpsidePotential = MR_Q90 - MR_Q50
DownsideRisk = MR_Q50 - MR_Q10
Uncertainty = MR_Q90 - MR_Q10
SkewnessProxy = (MR_Q90 - MR_Q50) - (MR_Q50 - MR_Q10)
RiskAdjustedScore = MR_Q50 / (MR_Q90 - MR_Q10 + epsilon)

It should also combine:

- Calibrated return-event probability.
- Calibrated drawdown-event probability.
- Predicted DD quantiles.
- Predicted TP quantiles.
- Stage B score and rank.

This evaluator verifies whether the complete system ranks stocks better than its individual models.

## 8. Top-K signal simulation

This is not the full portfolio backtester. It is a compact evaluation-time simulation.

### `metrics/top_k.py`

For each trading date and horizon:

1. Sort by model score.
2. Select top K.
3. Calculate equal-weight realized target return.
4. Calculate realized drawdown and time to peak.
5. Apply a simple configurable transaction-cost assumption.
6. Compare with the full universe and baseline ranking.

Metrics:

- Top-K return.
- Top-K excess return.
- Top-K drawdown.
- Hit rate.
- Turnover.
- Daily Sharpe-like statistic.
- Information Ratio.
- Selection coverage.

Keep execution rules, holdings and overlapping positions for the later full backtesting engine.

## 9. Baseline framework

Model acceptance requires comparison with meaningful baselines.

Suggested baselines:

### Quantile

- Expanding historical unconditional quantile.
- Sector historical quantile.
- Rolling target quantile using training data only.

### Classification

- Training-fold class prevalence.
- Sector-specific prevalence.
- Recency-weighted prevalence.

### Ranking

- Previous-period return.
- Medium-term momentum.
- Equal ranking.
- Sector-neutral momentum.

Baseline parameters must only be estimated from each fold’s training partition. Evaluation rows must never influence baseline fitting.

## 10. Robustness diagnostics

### Temporal diagnostics

Report metrics by:

- Fold.
- Year.
- Quarter.
- Recent versus older evaluation periods.
- Horizon.
- Market regime.

### Cross-sectional diagnostics

Report by:

- Sector.
- Liquidity bucket.
- Listing-age bucket.
- Volatility bucket.
- Daily universe size.
- Ranking-group size.

### Stability diagnostics

Measure:

- Worst-fold performance.
- Fold dispersion.
- Prediction distribution drift.
- Calibration drift.
- Ranking turnover.
- Metric degradation in recent periods.

An apparently strong pooled score should not pass acceptance if one recent fold fails badly.

## 11. Feature importance and SHAP diagnostics

These are diagnostics, not acceptance metrics.

Implement:

- Native XGBoost gain and split importance.
- Feature rank stability across folds.
- Optional SHAP evaluation on a deterministic bounded validation sample.
- Sign and magnitude consistency.
- Feature-family aggregation.

SHAP must never be fitted or explained using test rows during model selection. A final locked test explanation may be generated only after the candidate is frozen.

## 12. Model-acceptance engine

Use three decision states:

PASS
FAIL
INCONCLUSIVE

An inconclusive result is appropriate when there are insufficient dates, groups, positive labels or market regimes.

### Acceptance levels

1. **Integrity gates**
   - Complete lineage.
   - Complete target/horizon/fold coverage.
   - No duplicate observations.
   - No training rows.
   - No missing required predictions.
   - Finite metrics.
   - Required class and ranking-group coverage.

2. **Predictive-performance gates**
   - Maximum pinball loss.
   - Minimum interval coverage.
   - Maximum calibration error.
   - Minimum ROC/PR-AUC where defined.
   - Minimum NDCG, MAP and Spearman.
   - Maximum crossing rate.

3. **Baseline-improvement gates**
   - Minimum improvement over the matching leakage-safe baseline.
   - No material recent-period regression.

4. **Robustness gates**
   - Minimum worst-fold performance.
   - Maximum fold dispersion.
   - Minimum number of evaluated dates.
   - No unacceptable sector or regime collapse.

5. **Top-K gates**
   - Positive net excess return.
   - Controlled turnover.
   - Acceptable drawdown.
   - Sufficient selection coverage.

Acceptance thresholds must be configuration-driven and defined before examining locked test results.

A useful two-step policy is:

- `CandidateAcceptance`: validation-only; used for model selection.
- `FinalAcceptance`: runs once on the locked test partitions after the candidate configuration is frozen.

## 13. Evaluation persistence

Output directory:

data/evaluation/
└── runs/
    └── <evaluation-id>/
        ├── manifest.json
        ├── metrics.json
        ├── fold_metrics.parquet
        ├── pooled_metrics.parquet
        ├── calibration_bins.parquet
        ├── temporal_metrics.parquet
        ├── top_k_daily.parquet
        ├── baseline_comparison.parquet
        ├── acceptance.json
        └── importance.parquet

The writer should provide:

- Atomic publication.
- Checksums.
- Immutable content-addressed run IDs.
- Evaluation configuration fingerprint.
- Code fingerprint.
- Complete model, prediction, dataset and target references.
- Row and date counts.
- Acceptance decision.
- Reuse only when the entire identity matches.

The coordinator should return only lightweight `EvaluationRunReference` objects.

## 14. Unified coordinator

ModelEvaluationCoordinator

Suggested workflow:

Validate explicit run references
→ Align predictions with labels
→ Assemble OOF observations
→ Evaluate individual models
→ Generate pooled family metrics
→ Evaluate combined forecasts
→ Run top-K signal simulation
→ Compare against baselines
→ Generate robustness diagnostics
→ Apply acceptance rules
→ Persist one immutable evaluation run
→ Return lightweight references

It should fail closed on:

- Missing model coverage.
- Disconnected lineage.
- Evaluation leakage.
- Prediction collisions.
- Unsupported target orientation.
- Incomplete acceptance evidence.

## Recommended implementation order

1. Add `data/evaluation` to the path configuration.
2. Implement `EvaluationConfig`, identities and result contracts.
3. Implement explicit evaluation input/reference validation.
4. Implement prediction-label alignment.
5. Implement OOF assembly and collision detection.
6. Implement common metric utilities.
7. Implement quantile metrics and evaluator.
8. Implement classifier metrics and evaluator.
9. Implement ranking metrics and evaluator.
10. Implement combined Stage A/Stage B forecast evaluation.
11. Implement compact Top-K signal simulation.
12. Implement leakage-safe baselines.
13. Implement temporal, regime and cross-sectional diagnostics.
14. Implement candidate and final acceptance rules.
15. Implement atomic evaluation persistence.
16. Implement `ModelEvaluationCoordinator`.
17. Add production-training integration as a final `model_evaluation` stage.
18. Add a CLI/script such as `scripts/evaluate_models.py`.
19. Run synthetic, 50-symbol and full-market evaluation tests.
20. Freeze acceptance thresholds before inspecting the final locked test results.

The correct first implementation step is therefore: **create the evaluation path plus `EvaluationConfig`, `EvaluationKey`, input-bundle, metric-result and evaluation-run contracts**.
