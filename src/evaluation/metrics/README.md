# Evaluation metrics: definitions and interpretation

This guide documents the metrics currently emitted by the quantile,
classification and ranking evaluators, rather than every metric proposed in the
project roadmap. Examples below are illustrative, not acceptance thresholds.

## Architecture and reading conventions

| Module | Responsibility |
|---|---|
| [quantile.py](quantile.py) | Quantile losses, coverage, crossing and median-based ranking |
| [classification.py](classification.py) | Binary probability scores, discrimination and calibration |
| [ranking.py](ranking.py) | Daily relevance-grade ranking and coverage diagnostics |
| [common.py](common.py) | Array validation, grouping, correlations, deterministic selection and aggregation |

The flow is `validated aligned observations -> evaluator -> immutable metric records`.
These calculations do not read files, train models, set acceptance policy or
execute trades. The surrounding coordinator adds baseline and diagnostic metrics.
Public imports are available from `src.evaluation.metrics`.

- **Minimize:** smaller is better, subject to comparable targets and populations.
- **Maximize:** larger is better.
- **Diagnostic:** inspect against an expected level or context; bigger is not
  automatically better.
- Returns and drawdowns use fractional units: `0.05` is 5%; an interval width
  of `0.12` is **12 percentage points**, not 12% relative error.
- TimeToPeak uses candles. Its losses cannot be compared numerically with return
  losses to decide which model is better.
- `observations`, `groups`, dates and date ranges describe evidence coverage.
  Counts across models are not counts of unique market observations.

## 1. Quantile forecasting

Schema v1 evaluates maximum return, its legacy pre-peak drawdown target, and
time to peak. Schema v2 evaluates maximum return, `Target_PrePeakDrawdown`,
`Target_MaxAdverseExcursion`, and time to peak as four independent routes.
Schema v3 evaluates only `Target_MaxReturn` and
`Target_MaxAdverseExcursion` as quantile routes; pre-peak drawdown and time to
peak are not evaluation targets in v3. Q10, Q50 and Q90 are conditional
quantiles, not three possible scenarios with equal probabilities. Q50 is a
**median**, not necessarily an expected mean. For loss-magnitude targets,
smaller values are generally preferable; Q90 is therefore not automatically an
optimistic outcome.

Names use `raw_` for original predictions and `effective_` for predictions after
the configured crossing policy. They may be identical when no correction occurs.
`{q}` below denotes a label such as `q10`; `{interval}` usually means `q10_q90`.

| Emitted metric | Definition | Interpretation |
|---|---|---|
| `{prefix}_pinball_loss_{q}` | Mean asymmetric quantile loss at level q | Minimize; zero is perfect. Compare with the same target/horizon baseline. |
| `{prefix}_mean_pinball_loss` | Arithmetic mean of the configured quantile losses | Minimize; summary quantile forecast quality, not a percentage accuracy. |
| `{prefix}_empirical_coverage_{q}` | Fraction with observed target <= predicted quantile | Diagnostic; approximately q for a well-calibrated continuous target. |
| `{prefix}_calibration_error_{q}` | Absolute difference between empirical coverage and q | Minimize; 0.03 means a 3-percentage-point coverage discrepancy. |
| `{prefix}_interval_coverage_{interval}` | Fraction inside the inclusive lower/upper bounds | Diagnostic; Q10–Q90 has nominal coverage 80%. |
| `{prefix}_interval_coverage_error_{interval}` | Absolute difference from nominal interval coverage | Minimize; inspect together with interval width and target discreteness. |
| `{prefix}_mean_interval_width_{interval}` | Mean upper bound minus lower bound | Diagnostic; smaller is informative only if coverage remains adequate. |
| `raw_crossing_rate` | Fraction of rows with any adjacent raw quantiles in decreasing order | Minimize; 0.02 means 2% of rows have crossed quantiles. |
| `raw_maximum_crossing_violation` | Largest positive adjacent reversal | Minimize; uses the target's units, not a probability. |
| `quantile_projection_rate` | Fraction of rows whose effective predictions differ numerically from raw predictions | Diagnostic; the evaluator verifies that artifact projection flags match actual changes. |

### Pinball loss example

For residual `u = observed - predicted_quantile`, the loss is:

```text
loss(q, u) = q * u                 if u >= 0
             (1 - q) * (-u)       otherwise
```

Underpredicting a Q90 forecast is penalized more heavily than overpredicting it.
At Q50, pinball loss is half the median forecast's mean absolute error.
A loss of 0.01 is **not** a claim of 1% average prediction error or 99% accuracy.

### Coverage must be interpreted with width

An interval covering 99% of outcomes may simply be too broad to guide decisions.
For example, a TimeToPeak interval roughly four candles wide in a five-candle
horizon provides little timing precision despite excellent observed coverage.
Conversely, a narrow interval with only 50% coverage is overconfident.

For discrete TimeToPeak or a target with many zeros, ties create jumps in the
empirical distribution. Exact 10%, 50%, 90% or 80% coverage may be unattainable;
excess coverage alone is not proof of a bug. Inclusive endpoints matter.
Raw crossed bounds are evaluated as supplied; correction restores ordering but
does not prove predictive accuracy or calibration.

### Ranking stocks using the median forecast

The quantile evaluator also emits these metrics for each representation:

| Metric | Meaning | Direction |
|---|---|---|
| `{prefix}_daily_spearman` | Mean daily rank correlation between observed targets and predicted medians | Maximize |
| `{prefix}_ndcg_at_{k}` | Daily discounted ranking quality with linear gain | Maximize |
| `{prefix}_precision_at_{k}` | Overlap of predicted and realized deterministic Top-K sets, divided by effective K | Maximize |
| `{prefix}_map_at_{k}` | Mean daily AP@K using realized Top-K membership as relevant | Maximize |
| `{prefix}_top_{k}_mean_realized_target` | Mean actual target among selected stocks, averaged over eligible dates | Maximize for return; minimize for drawdown/time |

Selection favors larger maximum returns and smaller loss magnitudes/times.
Return relevance is shifted upward if necessary to be nonnegative. Downside/time
relevance is the daily maximum minus the observed target, and scores are negated.
Spearman still compares observed versus predicted target values: a good downside
forecast should have **positive**, not negative, correlation.

These Top-K target statistics are not executable portfolio returns. In
particular, maximum future return assumes a future peak; it is not a guaranteed
achievable exit price.

## 2. Binary classifiers

Let `y` be 0 or 1 and `p` be the predicted probability of **y = 1**.
Always confirm the target definition. In schema v1, `DrawdownAtMost5Pct` is the
limited pre-peak-drawdown event. In schema v2,
`MaxAdverseExcursionAtMost5Pct` is the full-horizon limited-adverse-excursion
event. Both encode safety as `1`, not the complementary event of breaching the
configured limit.

`{prefix}` is `raw` or `calibrated`. Calibration adjusts probability values; it
does not guarantee profitable trades or remove temporal distribution changes.

| Emitted metric | Definition and range | How to interpret |
|---|---|---|
| `{prefix}_brier_score` | Mean `(p-y)^2`; [0, 1] | Minimize. Zero is perfect; compare with prevalence baseline because class balance matters. |
| `{prefix}_log_loss` | Mean `-[y log(p) + (1-y) log(1-p)]` | Minimize. Confident mistakes are heavily penalized; probabilities are clipped with configured epsilon for calculation. |
| `{prefix}_roc_auc` | Rank-based positive/negative discrimination; [0, 1] | Maximize. 0.5 is random discrimination; 1 is perfect; ties receive half credit. Not trade success rate. |
| `{prefix}_expected_calibration_error` | Bin-size-weighted mean absolute gap between predicted and observed bin probabilities | Minimize. 0.02 means an average bin gap of 2 percentage points. |
| `{prefix}_maximum_calibration_error` | Largest absolute gap among populated bins | Minimize. Highlights the worst probability bin; sensitive to small samples. |
| `{prefix}_mean_probability` | Mean p | Diagnostic; compare with observed positive frequency. |
| `{prefix}_absolute_probability_bias` | `abs(mean(p) - mean(y))` | Minimize. Zero average bias does not ensure calibration in every bin. |
| `observed_positive_rate` | `mean(y)` | Diagnostic; event frequency, not model quality. |
| `positive_count`, `negative_count` | Counts of each class | Diagnostic; establish support and imbalance. |

ROC-AUC is undefined if either class lacks the configured minimum number of
observations. Do not replace it with 0 or 0.5. AUC measures discrimination, while
Brier/log loss assess probability quality: a model can rank cases reasonably
well yet assign badly calibrated probabilities.

The evaluator also returns calibration-bin summaries through its detailed result:
bin counts, class counts, mean probability and observed event frequency. Bin
strategy and bin count affect ECE/MCE; compare only compatible configurations.
Low pooled calibration error can conceal poor calibration in particular years.

### Calibration improvement metrics

The emitted `calibration_log_loss_improvement`,
`calibration_brier_score_improvement` and
`calibration_expected_calibration_error_improvement` equal:

```text
raw metric - calibrated metric
```

Positive means calibration helped, negative means it hurt. These are absolute
differences, not relative percentages. For example, Brier decreasing from 0.20
to 0.15 gives improvement 0.05. This is distinct from beating a baseline.

An always-negative classifier can have high threshold accuracy for a rare event.
That is why this evaluator emphasizes probability scores and baseline comparisons
rather than interpreting accuracy alone as skill.

## 3. Stage B ranking

The ranker predicts scores, not probabilities or returns. Higher score means
higher predicted desirability **within a date**. Evaluation uses validated integer
relevance grades with the configured maximum, not arbitrary continuous labels.

Metrics are computed within eligible daily cross sections and then macro-averaged
over defined dates. Each such date receives equal weight, unlike pooling all rows
before computing a correlation. Symbol order provides deterministic tie-breaking.
Effective K is `min(requested K, available group size)`; inspect group-size coverage.

| Emitted metric | Meaning | Interpretation |
|---|---|---|
| `ndcg_at_{k}` | Discounted cumulative gain divided by ideal daily DCG | Maximize; [0, 1] when defined. 1 is ideal, not guaranteed profitability. |
| `precision_at_{k}` | Fraction of selected stocks meeting the daily relevance cutoff | Maximize; 0.20 means about two relevant stocks per ten when K=10 is available. |
| `map_at_{k}` | Mean daily average precision at K | Maximize; [0, 1]. Rewards relevant stocks appearing earlier in the list. |
| `daily_spearman` | Mean daily rank correlation between scores and relevance grades | Maximize; [-1, 1]. Near zero is weak ordering; negative means inverse ordering. |
| `top_{k}_mean_relevance` | Daily mean relevance grade among selected stocks, then averaged | Maximize; grade units, not percent return. |

### NDCG details

```text
DCG@K = sum(gain(relevance_at_rank_i) / log2(i + 1)), i = 1..effective_K
NDCG@K = DCG@K / ideal_DCG@K
```

Gain is either `2^grade - 1` or linear `grade`, according to configuration.
Exponential gain strongly emphasizes the best grades. Its supported maximum is
limited by the configured XGBoost grade contract. If ideal gain is zero, NDCG is
undefined rather than artificially perfect. NDCG=0.25 is **not** 25% trade accuracy.
Compare against a baseline using identical gain, grades, K and date universe.

### Precision/MAP: an important implementation distinction

For the **ranker**, a stock is relevant if its grade is at least the grade of the
daily Kth-best stock. All ties at that cutoff qualify, so more than K stocks may
be relevant. For predicted order, let `hit_i` indicate relevance:

```text
AP@K = sum(precision_at_i * hit_i) / min(number_relevant, effective_K)
MAP@K = mean of daily AP@K
```

For the **quantile evaluator**, relevance for precision/AP is membership of the
deterministically selected realized Top-K set; cutoff ties do not expand that set.
Consequently, these similarly named metrics need not be directly comparable
across families. If all ranker grades tie, precision/AP can be 1 without any
discriminative information, while Spearman is undefined. Inspect grade dispersion.

### Ranking coverage diagnostics

| Metric | Interpretation |
|---|---|
| `eligible_date_count`, `excluded_date_count` | Dates included/excluded by daily minimum group-size eligibility |
| `eligible_row_count`, `excluded_row_count` | Corresponding stock-observation counts |
| `mean_relevance_grade` | Mean grade across the evaluated frame; context for Top-K grade |
| `maximum_observed_relevance_grade` | Highest observed grade; useful for label-range checks |
| `mean_ranking_score` | Score-distribution diagnostic; not a return, probability or universal threshold |

All of these have diagnostic direction. Eligibility does not guarantee that every
metric is defined on every eligible date: constant grades/scores can invalidate
correlation. The metric's `groups` count describes defined aggregated groups.

## 4. Baselines, diagnostics and acceptance

The coordinator adds names beyond this package's direct family metrics:

- `baseline__<metric>`: the corresponding metric of a fold-specific baseline
  fitted using training data only. Baselines are keyed by exact target, horizon,
  fold, and partition; the two schema-v2 downside targets never share fitted
  baseline values or acceptance evidence.
- `improvement__<metric>`: `baseline - model` for minimized losses, or
  `model - baseline` for maximized scores. Positive is better; these are absolute
  differences. Improvement for directionless diagnostics is undefined.
- `diagnostic__...`: temporal/cross-sectional/regime/sector summaries. Read the
  dimension, statistic and underlying metric together. A pooled positive
  correlation can coexist with a negative worst-period correlation.
- Additional Top-K signal summaries come from the surrounding signal evaluator,
  not the pure ranking metrics. They are not a substitute for realistic portfolio
  accounting, costs, queues, liquidity and execution simulation.

Fold results describe separate historical experiments. Pooled OOF results combine
the observations retained by the explicit overlap policy and are **not necessarily
the average of fold metrics**. Keep validation and test results separate.

Acceptance is policy, not a property of a single metric. For example, a configured
worst-fold baseline-improvement gate fails if one applicable fold has negative
improvement, even when pooled performance is good. Candidate rules use validation
evidence; final rules use the held-out evidence specified by policy. Check the
recorded acceptance **phase**: a candidate failure is not a separately computed
final-test decision. Do not relax thresholds after looking at test results merely
to obtain PASS.

## 5. Undefined values and common mistakes

`MetricValue.value=None` (displayed as NaN in tables) carries an `undefined_reason`.
It is not zero and does not automatically mean evaluation failed. Typical reasons:

- One classifier class has insufficient observations for AUC.
- Predictions or observed targets are constant, making correlation undefined.
- No eligible group has positive ideal gain for NDCG.
- A regime/sector breakdown was explicitly omitted.
- Baseline improvement has no meaningful direction or its operands are undefined.

Daily macro averages exclude undefined computations and retain coverage metadata.
Inspect the reasons and defined-group counts before interpreting an aggregate.

Do not confuse:

- AUC with accuracy or profitable-trade frequency.
- Quantile coverage with the probability of a positive return.
- High interval coverage with useful precision.
- Ranker relevance hits with achieving the return classifier's 10% event.
- Low aggregate calibration error with stability in all regimes.
- Maximum future return with realized strategy profit.
- A successfully completed evaluator with an accepted model bundle.

## 6. Scope and practical reading order

The current three family evaluators do **not** emit MAE, RMSE, PR-AUC, threshold
accuracy/F1, calibration slope/intercept, rank turnover or feature importance.
Some appear in the project roadmap or other components; they must not be assumed
to exist in these metric sets. Pearson correlation and weighted aggregation are
available as common utilities but are not automatically reported by each family.

Read an evaluation in this order:

1. Confirm lineage, horizons, dates, folds, overlap policy and sample coverage.
2. Inspect undefined metrics and omitted diagnostics.
3. Compare held-out losses/scores against the same fold's baseline.
4. For classifiers, inspect discrimination **and** reliability bins.
5. For quantiles, inspect pinball loss, coverage, width and raw crossings together.
6. For ranking, inspect Top-K metrics alongside daily/temporal correlation and ties.
7. Review worst and recent folds, not just pooled history.
8. Read acceptance rule explanations and the recorded phase.
9. Assess executable returns separately using realistic backtesting.

For development, keep calculations deterministic, explicitly define degenerate
inputs, and test emitted names against this guide when extending the evaluators.
