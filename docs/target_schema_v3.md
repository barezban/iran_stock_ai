# Target schema v3 semantic contract

Status: **Implemented end to end; frozen compatibility contract**  
Decision date: **2026-11-26**

This document fixes the definitions, names, units, ordering, routing, and
compatibility rules for target schema v3. Target calculation, caches, published
artifacts, downstream routing, evaluation, production refit, registry,
inference, portfolio contracts, and production notebooks implement this
contract. Historical artifacts retain their recorded schema semantics.

## Purpose

Schema v3 reduces the production target set to the two forward-path quantities
that directly describe return opportunity and full-horizon entry-relative risk:

1. maximum return;
2. maximum adverse excursion.

It removes pre-peak drawdown and time to peak from active target generation,
model routing, and production prediction schemas. Relevance changes from a
return/time/pre-peak-risk formula to a return/full-horizon-risk formula.

Schema-v1 and schema-v2 artifacts remain immutable historical evidence. Their
constants, decoders, validators, and readers must remain available wherever
backward compatibility is promised.

## Version identities

The coordinated migration uses:

```text
target schema version:      3
relevance formula version:  3
```

Target schema v3 requires relevance formula v3. Formula v3 must not be used to
generate or validate schema-v1 or schema-v2 target artifacts. A completed run,
cache entry, selected-feature artifact, dataset, model, evaluation, refit, or
production bundle must never combine schema/formula versions from different
generations.

The canonical version constants are `TARGET_SCHEMA_V3_VERSION` and
`RELEVANCE_FORMULA_V3_VERSION`; both identities are part of persisted lineage
and compatibility checks.

## Timeline and price conventions

For a decision row dated `t`:

- The decision is made after the candle at `t` is complete.
- Entry occurs after the configured positive `entry_lag`.
- The production default is `entry_lag = 1`, meaning the next available trading
  candle rather than the next calendar day.
- `EntryPrice` uses the configured entry-price column. The production default
  is the entry candle's `Open`.
- A horizon `H` contains exactly `H` available trading candles beginning with
  the entry candle.
- The final required candle is therefore at
  `t + entry_lag + H - 1` in ordered trading observations.
- Return opportunity uses the configured peak-price column. The production
  default is `High`.
- Adverse excursion uses the configured adverse-price column. The production
  default is `Low`.
- `LabelEndDate` is the date of the `H`th horizon candle.

Let:

- `E` be the finite, positive entry price;
- `High_i` and `Low_i` be the high and low of horizon candle `i`;
- `i` range from `1` through `H`.

All target calculations are per symbol and decision row. No other symbol's
future path enters these continuous or binary labels.

## Continuous target definitions

### Maximum return

The maximum-return definition is unchanged:

```text
Target_MaxReturn = max(High_1, ..., High_H) / E - 1
```

It is stored as a decimal return ratio. For example, `0.10` means 10%.

For every available row:

```text
Target_MaxReturn > -1
```

The relevance formula clamps negative maximum-return inputs to zero before
applying the fractional power. This rule prevents invalid values and ensures
that a path with no positive return opportunity receives zero relevance.

### Maximum adverse excursion

Maximum adverse excursion is the largest non-negative loss below the fixed
entry price over the complete horizon:

```text
Target_MaxAdverseExcursion =
    max(1 - min(Low_1, ..., Low_H) / E, 0)
```

It is stored as a decimal loss magnitude. For example, `0.03` means that the
lowest horizon price was 3% below entry.

For every available row:

```text
0 <= Target_MaxAdverseExcursion <= 1
```

This is entry-relative adverse excursion. It is not conventional running-peak
to-trough maximum drawdown and it is not portfolio equity-curve drawdown.

## Removed active targets

Schema v3 does not publish or route these columns:

```text
Target_PrePeakDrawdown
Target_TimeToPeak
```

Consequently, schema-v3 calculation does not depend on:

- the candle offset of the maximum high;
- lows before that peak;
- whether the peak candle's low is included in a pre-peak window;
- a time-decay coefficient.

Historical constants and version-specific logic for these targets must remain
available for reading and validating schema-v1 and schema-v2 artifacts. They
must not be emitted as null, zero, aliased, or fabricated columns in a schema-v3
target table.

Configuration fields that exist only for historical pre-peak or time-to-peak
semantics must not change schema-v3 target values. The schema-v3 semantic
fingerprint should include only active v3 policies, while full historical
configuration payloads may still be retained for audit and decoding.

## Binary outcome definitions

Schema v3 publishes two nullable binary outcomes.

### Return-threshold outcome

```text
Target_ReturnAtLeast10Pct =
    int(Target_MaxReturn >= 0.10)
```

### Maximum-adverse-excursion safety outcome

```text
Target_MaxAdverseExcursionAtMost5Pct =
    int(Target_MaxAdverseExcursion <= 0.05)
```

Both thresholds remain configuration-driven. The `10Pct` and `5Pct` names
above correspond to the production defaults and are encoded in canonical
column names. Comparisons are inclusive at the threshold.

The MAE classifier is a safety outcome:

- `1` means the full-horizon price path did not fall more than the configured
  threshold below entry;
- `0` means maximum adverse excursion exceeded the threshold.

It is not a breach probability. A higher predicted calibrated probability for
this label means safer predicted downside behavior.

Binary labels must be derived from the same stored continuous target values and
configured-dtype threshold representations used by validation, so generation
and validation cannot disagree at a floating-point boundary.

## Relevance formula v3

Stored continuous targets remain decimal ratios. Formula v3 converts both
inputs to percentage-point numbers before applying its power and risk weight:

```text
MaximumReturnPoints = max(100 * Target_MaxReturn, 0)
MaximumAdverseExcursionPoints = 100 * Target_MaxAdverseExcursion

Target_Relevance =
    MaximumReturnPoints ^ relevance_return_power
    / (
        1
        + relevance_maximum_adverse_excursion_weight
          * MaximumAdverseExcursionPoints
      )
```

The frozen production defaults are:

```text
relevance_return_power = 1.5
relevance_maximum_adverse_excursion_weight = 0.2
```

Therefore, the default formula is:

```text
Target_Relevance =
    max(100 * Target_MaxReturn, 0) ^ 1.5
    / (1 + 0.2 * 100 * Target_MaxAdverseExcursion)
```

The following semantics are mandatory:

- Both formula inputs use percentage points, not decimal ratios.
- The denominator is strictly positive because MAE and its weight are
  non-negative.
- Available relevance values are finite and non-negative.
- Unavailable rows have missing relevance.
- Relevance is monotonically non-decreasing in maximum return when MAE is
  fixed.
- Relevance is monotonically non-increasing in MAE when maximum return is
  fixed.
- A non-positive maximum return produces relevance zero.
- Formula v3 has no time-decay term.
- Formula v3 does not consume pre-peak drawdown.

The validated stored continuous arrays are promoted to a calculation dtype
with sufficient precision, scaled to percentage points, evaluated, and then
cast to the configured target float dtype. The configured dtype and all active
formula parameters participate in artifact lineage.

`Target_Relevance` is intentionally not normalized to a global 0-100 range.
Its absolute scale depends on the configured power and weight. Stage-B uses the
bounded cross-sectional relevance grade defined below.

## Cross-sectional relevance grades

The assembled market-wide target dataset appends:

```text
Target_RelevanceGrade
```

This is an auxiliary ranking label, not a sixth target route. The Stage-B
ranker trains on `Target_RelevanceGrade`; `Target_Relevance` remains the
continuous source score used to construct it.

Grades are calculated independently within every available `Date/Horizon`
market group using the existing deterministic policy:

1. Rank relevance in ascending order using average ranks for ties.
2. Convert ranks to percentiles with `(average_rank - 1) / (group_size - 1)`.
3. Multiply by `relevance_grade_count - 1` and round to the nearest integer.
4. Use zero for the least relevant grade and `relevance_grade_count - 1` for
   the most relevant grade.
5. Assign identical grades to tied relevance values.
6. Assign the neutral midpoint `(relevance_grade_count - 1) // 2` to a
   singleton or constant-relevance group.
7. Leave the grade missing when `LabelAvailable=False`.

The production default `relevance_grade_count = 32` therefore produces grades
from 0 through 31. Relevance grading must remain independent of input row
order.

## Availability and missing values

`LabelAvailable=True` only when all of the following exist:

- the configured entry candle and valid entry price;
- all `H` horizon candles;
- the final horizon date.

For an available schema-v3 row:

- `EntryDate`, `EntryPrice`, and `LabelEndDate` are present;
- both continuous targets are finite;
- both binary labels are present;
- `Target_Relevance` is finite;
- the assembled market-wide dataset has a relevance grade.

When the complete horizon is unavailable:

- `LabelAvailable=False`;
- `LabelEndDate` is missing;
- both continuous targets are missing;
- both binary outcomes are missing;
- relevance and relevance grade are missing;
- `EntryDate` and `EntryPrice` may remain known when the entry candle exists but
  the complete horizon does not.

Adding or removing target columns does not change the label window. Walk-forward
purging and maturity remain based on `LabelEndDate` for the complete configured
horizon.

## Canonical schema-v3 column order

Identity and audit columns remain:

```text
Date
Symbol
Horizon
EntryDate
EntryPrice
LabelEndDate
LabelAvailable
```

The stable per-symbol target order is:

```text
Target_MaxReturn
Target_MaxAdverseExcursion
Target_ReturnAtLeast10Pct
Target_MaxAdverseExcursionAtMost5Pct
Target_Relevance
```

The complete per-symbol target table therefore has exactly twelve columns:
seven identity/audit columns followed by five active target columns.

The assembled market-wide target dataset appends, as its final column:

```text
Target_RelevanceGrade
```

The assembled dataset therefore has thirteen columns. Column names, order,
dtypes, missing-value rules, and version identity are contractual; readers and
validators must reject missing, duplicated, unexpected, or reordered columns.

## Model routing and complete coverage

Schema v3 routes targets as follows:

### Quantile regression

```text
Target_MaxReturn
Target_MaxAdverseExcursion
```

One joint estimator is trained per target and produces Q10, Q50, and Q90. Two
quantile targets therefore require two estimators, not six independently routed
single-quantile estimators.

### Calibrated binary classification

```text
Target_ReturnAtLeast10Pct
Target_MaxAdverseExcursionAtMost5Pct
```

Each classifier produces a raw probability and an out-of-sample calibrated
probability using the configured chronological calibration policy.

### Ranking

```text
Target_Relevance
```

The ranking dataset uses `Target_RelevanceGrade` as its model response while
retaining `Target_Relevance` as source-label lineage.

For every `(horizon, fold)` pair, complete schema-v3 coverage is:

| Layer and family | Required models | Target coverage |
| --- | ---: | --- |
| Stage A quantile | 2 | Maximum return and maximum adverse excursion |
| Stage A classification | 2 | Return threshold and MAE safety threshold |
| Stage B ranking | 1 | Relevance grade |
| **Total** | **5** | **2 + 2 + 1** |

With production horizons `(5, 10)`, one complete fold contains ten models. A
run with `F` folds requires `10 * F` fold models. Production refit requires five
fold-independent models per horizon and ten across both horizons.

Feature selection, dataset construction, training, evaluation, production
refit, registry validation, and inference must fail closed when any required
route is missing, duplicated, unexpected, or associated with a different
schema/formula generation. A five-model bundle does not satisfy schema v3
merely by having the correct count; it must contain the exact five canonical
target identities above.

## Evaluation semantics

Both continuous targets receive independent Q10/Q50/Q90 forecasts, metrics,
training-only empirical-quantile baselines, fold evidence, and pooled evidence.

`Target_MaxAdverseExcursion` is a non-negative loss magnitude:

- lower realized MAE is safer;
- quantile values still follow ordinary ascending order `Q10 <= Q50 <= Q90`;
- the downside-risk interpretation of its quantiles must not be confused with
  the maximum-return interpretation;
- its metrics and baseline must remain under its own canonical target identity.

Both classifiers receive independent prevalence baselines and calibrated
probability metrics. Ranking evaluation continues to use the relevance grade
and daily cross-sectional groups.

Candidate and final acceptance configurations are versioned evidence. Because
schema v3 aggregates over two quantile targets instead of schema v2's four,
schema-v2 aggregate gate observations cannot be relabeled as schema-v3 evidence.
Any schema-v3 acceptance thresholds must be declared before examining the new
final-test results.

## Production prediction and portfolio expectations

A schema-v3 production prediction generation contains routes for only the five
models defined above. It must not require or fabricate PrePeakDrawdown or
TimeToPeak predictions, model IDs, feature-schema fingerprints, candidate
fields, filters, or audit columns.

MAE quantiles and the calibrated MAE-safety probability remain distinct:

- MAE Q10/Q50/Q90 forecast the distribution of adverse-excursion magnitude;
- the classifier estimates the probability that MAE remains at or below the
  configured safety threshold.

Portfolio policies may use either or both, but their semantic identities must
be recorded explicitly.

## Persistence, discovery, and compatibility

Schema v3 is a breaking target and model-generation change.

- Existing schema-v1 and schema-v2 caches, manifests, completed runs, selected
  features, datasets, models, evaluations, refits, and bundles remain immutable.
- No v1/v2 target column may be renamed or reinterpreted as a v3 column.
- V3 cache and artifact identities must include schema version 3, relevance
  formula version 3, active thresholds, active formula parameters, configured
  dtypes, price-column conventions, horizons, entry lag, source fingerprints,
  and implementation identity.
- V3 automatic discovery must resolve one compatible completed collection and
  pin it. It must not combine per-key latest pointers from different runs.
- Explicit replay of historical v1/v2 artifacts remains permitted through
  their version-aware readers.
- A v3 run must reject v1/v2 selected-feature, dataset, evaluation, refit, or
  bundle lineage even when individual target names overlap.
- Promotion and inference must reject partial or mixed-version model bundles.

Activating schema v3 requires regenerating the downstream chain beginning with
targets. Existing processed-price and feature artifacts may be reused only when
their own lineage remains compatible and is explicitly pinned.

## Worked examples

### Example 1: return threshold reached, large adverse excursion

Assume `E = 100`, `H = 3`, and:

| Horizon candle | High | Low |
| ---: | ---: | ---: |
| 1 | 110 | 98 |
| 2 | 106 | 94 |
| 3 | 95 | 70 |

Then:

```text
Target_MaxReturn = 110 / 100 - 1 = 0.10
Target_MaxAdverseExcursion = 1 - 70 / 100 = 0.30
Target_ReturnAtLeast10Pct = 1
Target_MaxAdverseExcursionAtMost5Pct = 0
```

Under the default relevance formula:

```text
Target_Relevance = 10^1.5 / (1 + 0.2 * 30)
                 = 31.6227766 / 7
                 ~= 4.5175395
```

### Example 2: same return opportunity, lower adverse excursion

For maximum return `0.10` and MAE `0.03`:

```text
Target_Relevance = 10^1.5 / (1 + 0.2 * 3)
                 = 31.6227766 / 1.6
                 ~= 19.7642354
```

The second path receives higher relevance because it offers the same maximum
return with lower full-horizon entry-relative risk.

## Relationship to an executable stop/target strategy

Schema-v3 relevance is a return-potential/full-horizon-risk ranking label. It
does not simulate a trading policy's first event, fill price, transaction cost,
slippage, or timeout return.

In particular, MaxReturn and MAE alone do not determine whether a profit target
or stop loss was touched first. A stock can breach a stop before later reaching
a high maximum return. Exact 3% stop/10% target evaluation therefore remains an
event-driven backtesting concern and must not be inferred from this relevance
score.

## Migration consequences

To produce schema-v3 evidence, rebuild the downstream chain in this order:

```text
schema-v3 targets
-> supervised feature selection for five target routes
-> walk-forward datasets
-> five-model-per-horizon/fold training
-> candidate and conditional final evaluation
-> strategy backtesting
-> production refit
-> candidate bundle
-> explicit promotion
```

Schema-v2 selected features, datasets, models, evaluations, and production
bundles are not schema-v3 evidence and cannot be promoted as such.

## Operational boundaries

Implementing this contract does not regenerate, delete, publish, or activate an
artifact automatically, and it never changes the live champion pointer. Users
must rerun the target-to-training chain and explicitly promote an accepted v3
bundle. An executable stop-loss/take-profit strategy target remains outside this
schema; it belongs to event-driven backtesting.
