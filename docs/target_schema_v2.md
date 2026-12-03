# Target schema v2 semantic contract

Status: **Implemented; relevance formula amended**  
Decision date: **2026-11-21**

This document fixes the definitions and names for target schema v2. Explicit
schema-v2 target generation, validation, persistence, supervised selection,
walk-forward dataset construction, and fold-model routing are implemented. The
configuration default remains schema v1 so existing artifacts continue to
publish and route `Target_MaxDrawdown` until an explicit migration selects v2.
Evaluation validates complete schema-v2 coverage and produces independent
metrics and leakage-safe baselines for both downside targets. Production refit,
registry, and daily inference now require complete `4 + 2 + 1` schema-v2
coverage, preserve independent downside model/schema lineage, and publish the
expanded daily forecast. Portfolio contracts still require their coordinated
schema-v2 migration.

## Scope

Target schema v2 will:

1. Preserve the current drawdown-before-peak calculation under the unambiguous
   name `Target_PrePeakDrawdown`.
2. Add `Target_MaxAdverseExcursion`, measuring downside from entry over the
   entire forecast horizon.
3. Derive the drawdown-safety classifier from maximum adverse excursion.
4. Continue deriving ranking relevance from pre-peak drawdown.

This contract applies to target generation, validation, persistence, training,
evaluation, production refitting, inference, and portfolio decision inputs.

## Timeline and price conventions

For a decision row dated `t`:

- The decision is made after the candle at `t` is complete.
- Entry occurs after the configured positive `entry_lag`. The production
  default is the next available trading candle, not the next calendar day.
- `EntryPrice` uses the configured entry-price column. The production default
  is the entry candle's `Open`.
- A horizon `H` contains exactly `H` trading candles beginning with the entry
  candle.
- Peak prices use the configured peak-price column, whose production default is
  `High`.
- Adverse prices use the configured downside-price column, whose production
  default is `Low`.
- `LabelEndDate` is the date of the `H`th horizon candle.

Let:

- `E` be the positive entry price.
- `High_i` and `Low_i` be the high and low of horizon candle `i`, where
  `i` ranges from `1` through `H`.
- `p` be the earliest offset whose `High_p` equals the maximum horizon high.

The earliest occurrence is used when the maximum high is tied.

## Continuous target definitions

### Maximum return

The existing maximum-return definition is unchanged:

```text
Target_MaxReturn = max(High_1, ..., High_H) / E - 1
```

### Pre-peak drawdown

`Target_PrePeakDrawdown` is the non-negative loss magnitude below entry while
waiting for the maximum-return peak:

```text
Target_PrePeakDrawdown = max(1 - min(Low_1, ..., Low_p) / E, 0)
```

The production default includes the peak candle's low. Daily OHLC data cannot
establish whether that candle's high or low occurred first, so this is the
conservative convention for the path to the peak.

If a future configuration excludes the peak candle, the eligible lows are
`Low_1, ..., Low_(p-1)`. When the peak is on the entry candle and no candle is
eligible, pre-peak drawdown is zero.

This target is a semantic rename of the schema-v1 `Target_MaxDrawdown`. Given
identical processed input and configuration:

```text
v2.Target_PrePeakDrawdown == v1.Target_MaxDrawdown
```

### Maximum adverse excursion

`Target_MaxAdverseExcursion` is the largest non-negative loss below entry over
the complete horizon:

```text
Target_MaxAdverseExcursion = max(1 - min(Low_1, ..., Low_H) / E, 0)
```

It measures excursion from a fixed entry price. It is not conventional
peak-to-trough maximum drawdown, which uses a running prior peak as its
denominator.

### Time to peak

The existing time-to-peak definition is unchanged:

```text
Target_TimeToPeak = p
```

It is a one-based trading-candle offset, so its valid range is `1..H`.

## Required continuous-target invariants

For every available label row:

```text
0 <= Target_PrePeakDrawdown <= 1
0 <= Target_MaxAdverseExcursion <= 1
Target_MaxAdverseExcursion >= Target_PrePeakDrawdown
1 <= Target_TimeToPeak <= H
```

The relation between the two downside targets is mandatory because the
pre-peak low window is a subset of the full-horizon low window.

## Binary outcome definitions

The return classifier remains unchanged:

```text
Target_ReturnAtLeast10Pct = int(Target_MaxReturn >= 0.10)
```

The schema-v2 downside classifier is:

```text
Target_MaxAdverseExcursionAtMost5Pct =
    int(Target_MaxAdverseExcursion <= 0.05)
```

It is a safety outcome:

- `1` means price did not move more than 5% below entry anywhere in the
  complete horizon.
- `0` means the maximum adverse excursion exceeded 5%.

The threshold remains configuration-driven; `10Pct` and `5Pct` above are the
production defaults and form part of the generated column names.

Schema v2 will not publish the ambiguous name `Target_DrawdownAtMost5Pct` as an
active alias.

## Relevance definition

The relevance score continues to penalize the path to the maximum-return
opportunity. Stored return and drawdown targets remain decimal ratios, but
formula version 2 converts both inputs to percentage-point numbers:

```text
MaxReturnPct = 100 * Target_MaxReturn
PrePeakDrawdownPct = 100 * Target_PrePeakDrawdown

Target_Relevance =
    max(MaxReturnPct, 0) ^ relevance_return_power
    * exp(-relevance_time_decay * Target_TimeToPeak)
    / (1 + relevance_drawdown_weight * PrePeakDrawdownPct)
```

For example, a 10% return and 5% pre-peak drawdown enter the formula as `10`
and `5`, not `0.10` and `0.05`. Formula version 1 retains the former ratio-based
calculation only for validating immutable historical artifacts. New target
generation uses formula version 2, and the version is persisted in
`TargetConfig` so caches and published datasets cannot mix the two definitions.

`Target_MaxAdverseExcursion` does not enter the relevance formula in schema v2.
Changing the ranking objective to include full-horizon risk requires a separate
review and schema decision.

Cross-sectional `Target_RelevanceGrade` continues to be derived from
`Target_Relevance` within each available `Date`/`Horizon` market group.

## Availability and missing values

`LabelAvailable=True` only when the entry candle and all `H` horizon candles
exist. For an available row, all continuous targets and both binary outcomes
must be present.

When the complete horizon is unavailable:

- `LabelAvailable=False`.
- `LabelEndDate` is missing.
- All continuous targets, including both downside targets, are missing.
- Both binary outcomes and relevance are missing.
- `EntryDate` and `EntryPrice` may still be known when an entry candle exists
  but the complete horizon does not.

Both downside targets use the same `LabelAvailable` and `LabelEndDate`; adding
maximum adverse excursion does not lengthen the label window or change
walk-forward purging boundaries.

## Canonical schema-v2 target order

The stable target-column order will be:

```text
Target_MaxReturn
Target_PrePeakDrawdown
Target_MaxAdverseExcursion
Target_TimeToPeak
Target_ReturnAtLeast10Pct
Target_MaxAdverseExcursionAtMost5Pct
Target_Relevance
```

The market-wide assembled dataset appends:

```text
Target_RelevanceGrade
```

The identity and audit columns remain:

```text
Date
Symbol
Horizon
EntryDate
EntryPrice
LabelEndDate
LabelAvailable
```

## Quantile-model coverage

All four continuous targets are independently trainable quantile-forecasting
targets in schema v2, in this canonical order:

```text
Target_MaxReturn
Target_PrePeakDrawdown
Target_MaxAdverseExcursion
Target_TimeToPeak
```

One joint Q10/Q50/Q90 estimator is trained for each target. “Four quantile
models” therefore means four target-specific estimators, each of which produces
all three configured quantiles; it does not mean twelve independently routed
single-quantile estimators.

For every `(horizon, fold)` pair, complete offline model coverage is:

| Layer and family | Required models | Target coverage |
| --- | ---: | --- |
| Stage A quantile | 4 | Maximum return, pre-peak drawdown, maximum adverse excursion, time to peak |
| Stage A classification | 2 | Return threshold, maximum-adverse-excursion safety threshold |
| Stage B ranking | 1 | Relevance grade |
| **Total** | **7** | **4 + 2 + 1** |

With the production horizons `(5, 10)`, one complete fold therefore contains
14 models. A run with `F` folds requires `14 * F` fold models. Production refit
requires seven fold-independent models per horizon and fourteen across both
horizons.

Feature selection and walk-forward dataset construction must create separate
supervised artifacts for both downside targets. They may select different
features because the targets describe different portions of the future path.

Training, evaluation, candidate-bundle assembly, production refit, registry
validation, and daily inference must fail closed when any one of the four
quantile target routes is missing or duplicated. Neither downside target is an
optional diagnostic route in schema v2.

Quantile evaluation treats both downside targets as non-negative loss
magnitudes for which lower values are preferable. Each receives its own
target-specific training-fold baseline, fold metrics, candidate-gate result,
and final-test result; their evidence must not be pooled under a generic
“drawdown” identity.

Schema-v1 routing continues to require three quantile targets and six total
models per horizon. Explicit schema-v2 offline routing requires four quantile
targets and seven total models per horizon. A schema-v1 model bundle must never
satisfy schema-v2 coverage merely by renaming its existing drawdown model.

## Worked example

Assume `E = 100`, `H = 3`, and the forward path is:

| Horizon candle | High | Low |
| ---: | ---: | ---: |
| 1 | 110 | 98 |
| 2 | 106 | 94 |
| 3 | 95 | 70 |

The earliest maximum high is on candle `p = 1`. With the peak candle included:

```text
Target_MaxReturn = 110 / 100 - 1 = 0.10
Target_PrePeakDrawdown = 1 - 98 / 100 = 0.02
Target_MaxAdverseExcursion = 1 - 70 / 100 = 0.30
Target_TimeToPeak = 1
Target_ReturnAtLeast10Pct = 1
Target_MaxAdverseExcursionAtMost5Pct = 0
```

The example deliberately distinguishes the path-to-opportunity risk from total
holding-horizon downside.

## Migration and compatibility decisions

- This is a breaking target-schema change and will use target schema version
  `2` when implemented.
- Existing schema-v1 datasets and models remain immutable historical artifacts.
- Schema-v2 readers and automatic discovery must not silently reinterpret
  `Target_MaxDrawdown` as a schema-v2 column.
- Old `Target_MaxDrawdown` values must match new `Target_PrePeakDrawdown` values
  in migration comparisons made from identical inputs.
- Formula-v1 relevance values and grades remain readable historical evidence.
  Formula-v2 values and grades may change because return and pre-peak drawdown
  enter the formula as percentage points.
- The new downside-safety label may change from `1` to `0` relative to the old
  pre-peak safety event, but cannot change from `0` to `1` solely because of the
  wider adverse-price window.
- Unrelated uses of maximum drawdown, including equity-curve drawdown,
  portfolio drawdown, and historical risk features, are outside this rename.

## Non-goals of this specification step

This document does not yet:

- Change constants, configuration classes, schemas, or generated DataFrames.
- Change per-symbol cache identities or published target manifests.
- Change the live training, evaluation, refit, registry, or inference coverage
  from `3 + 2 + 1` to the frozen schema-v2 requirement of `4 + 2 + 1`.
- Change classifier, relevance, evaluation, portfolio, or notebook behavior.
- Regenerate, delete, or activate any persisted artifact.

Those changes must occur in later implementation steps against this frozen
contract.
