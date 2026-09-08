# Random 50-symbol real-data pipeline evaluation

## Scope

This report records a sequential execution of the offline data-to-dataset pipeline
against 50 symbols sampled from the 633 CSV files in `data/raw`. The run used random
seed `42`; the ordered sample has fingerprint
`2d49430f6b16090977241acd131147b70f0690f1046a156f83f1377e65d0e6ff`.

All outputs were isolated under:

```text
data/experiments/random_50_seed_42_2d49430f6b16/
```

The run did not update the normal offline `LATEST.json` files, production models,
the registry, or `CHAMPION.json`.

## Sample

The selected symbols were:

```text
آسیا، انتخاب، اوان، بالاس، بانیان، بمولد، تیپیکو، ثرود، ثفارس، ثمسکن،
جم پیلن، حتوکا، حکشتی، خزامیا، خچرخش، دتوزیع، ددانا، رکیش، زفارس، ساروم،
ساینا، سبجنو، ستران، سشرق، سمتاز، شاوان، شرانل، شسپا، شپاکسا، غگلستا،
فاراک، فایرا، فزر، فسبزوار، فولاژ، فوکا، نان، نماد، وبوعلی، وخاور،
ولغدر، پارسان، پدرخش، پکویر، چکاوه، کربن، کفرا، کفپارس، کپارس، کپرور
```

## Results

| Stage | Result | Wall time |
|---|---:|---:|
| Data loading | 50/50 symbols; no failures | 0.363 s |
| Preprocessing | 141,547 input rows; 141,507 output rows | 1.245 s |
| Per-symbol features | 50/50 symbols; 141,507 rows; 1,431 features per symbol | 149.782 s |
| Cross-sectional features | 141,507 rows; 1,577 feature columns | 22.744 s |
| Target generation | 283,014 rows; horizons 5 and 10 | 15.325 s |
| Walk-forward planning | 283,014 joined rows; one fold per horizon | 18.716 s |
| Two-stage feature selection | 1 reusable unsupervised schema; 12 supervised schemas | 548.040 s |
| Model-dataset construction | 12 persisted target/horizon/fold datasets | 58.951 s |
| Persisted-dataset checksum reload | Passed | 0.051 s |

Total measured pipeline time was approximately 815.217 seconds (13 minutes 35
seconds). Feature selection was the dominant cost at about 67% of the measured
runtime. Selected supervised schemas contained 4 to 27 features, with a mean of 13.

The market history represented in the target artifact spans 2001-03-25 through
2026-07-08.

## Optimized feature-selection rerun

On 2026-09-08, feature selection alone was rerun against the same persisted
cross-sectional feature artifact, target dataset, 50-symbol universe, and first
leakage-safe fold for horizons 5 and 10. No loading, preprocessing, feature
generation, target generation, walk-forward planning, or dataset construction
was rerun.

| Measurement | Original | Optimized |
|---|---:|---:|
| Feature-selection wall time | 548.040 s | 132.427 s |
| Speedup | 1.00x | 4.14x |
| Runtime reduction | - | 75.84% |
| Supervised schemas | 12 | 12 |

Holding every other previously measured stage constant, this would reduce the
complete data-to-dataset run from 815.217 seconds to approximately 399.604
seconds (about 6 minutes 40 seconds). Feature selection would fall from about
67% to about 33% of that projected runtime.

The optimized phase timings were:

| Phase | Wall time |
|---|---:|
| Shared unsupervised selection | 9.778 s |
| Horizon-5 fold preparation | 6.391 s |
| Horizon-5 six-target supervised batch | 50.589 s |
| Horizon-10 fold preparation | 7.258 s |
| Horizon-10 six-target supervised batch | 49.455 s |
| Complete coordinator run | 132.427 s |

The run used three concurrent target fits and two XGBoost threads per fit. Each
horizon's joined and purged fold frame was prepared once and shared by all six
target workers. Selection models used 120 trees at depth 4, and SHAP reused the
already-fitted XGBoost importance model with its 2,000-row explanation cap.
Folds remained sequential. Maximum resident-set size was approximately 3.91 GB,
and the operating system reported no swap activity.

The 25,000-row deterministic training cap did not activate in this bounded
first-fold benchmark: horizon 5 had 11,358 eligible rows and horizon 10 had
11,262. Ranking-group validation retained 11,346 and 11,250 rows respectively.
Consequently, this result measures prepared-data reuse, lighter selector models,
XGBoost/SHAP model reuse, and controlled parallelism, but not the additional
benefit expected from row sampling on larger later folds.

All 12 newly published selection artifacts were reloaded through
`SupervisedSelectionArtifactReader`, verifying their checksums, target and fold
lineage, sampling provenance, and selected-feature schemas. They contain 2 to 32
selected features, with a mean of 12.67. Only the experiment-local selection
artifacts and their `LATEST.json` pointers were updated.

## Artifact lineage

- Cross-sectional feature artifact:
  `2997c7a8399c56c0ec1f5f339ebddcb8beff86c1c0f37c0046d89c827d53e436`
- Target dataset:
  `c8244270a5fed8c6345c270047d4d0bbd52198f61d7e69225ffe411cf89e00c8`
- Dataset-construction result fingerprint:
  `334d489d38f2c6e640897197a760ccdb5ffa936f2b144a76f9a96183b5f7c853`

The inspected persisted dataset was `Target_DrawdownAtMost5Pct`, horizon 5,
fold 0. It has 10 ordered features, 11,358 training rows, 2,236 validation rows,
and 2,244 test rows. Its artifact ID is
`84a7c581b2b406da93973f1379e2b42f4242bc9fa3f75823e49e54620ef1c06f`
and its data fingerprint is
`6f38f15bfc50a92d94046e0ff27253dd0a1d84835e00eab586e5008d897f0bad`.
Reloading it through `ModelDatasetArtifactReader` verified its manifest, payload
checksum, selection lineage, fold identity, and feature order.

## Evaluation boundary

The default history produced 18 folds per horizon. To keep this data-pipeline
evaluation bounded, the completed run used the first leakage-safe fold for each
horizon. This still exercised both horizons and all six model targets, producing
12 datasets. A full historical selection would require 216 supervised selection
fits and should be scheduled as a separate long-running benchmark.

This execution evaluates ingestion, transformation, temporal planning, feature
selection, persistence, lineage, and runtime against real stored market data. It
does **not** evaluate predictive accuracy, ranking quality, or portfolio returns,
because model fitting, inference, and backtesting were outside the requested
stages.

## Issues found

1. `CrossSectionalConfig` defaults include `VOL_Turnover` and
   `VOL_TurnoverMA20`, while `VolumeFeatures` intentionally does not generate
   turnover without shares-outstanding data. The successful run used strict
   validation with `liquidity_feature_columns=("VOL_AmihudIlliquidity20",)`.
   The package-wide default remains a configuration defect to resolve.
2. Walk-forward fingerprints embedded NumPy arrays in a mapping, which triggered
   pickle fallback and could change after cross-process artifact reload. Fold date
   arrays are now converted to canonical integer lists before hashing, and a
   serialization regression test covers the behavior.

The isolated experiment directory also contains partial feature-selection
generations from an earlier full-fold attempt. They are not referenced by the 12
final model-dataset manifests; consumers must use explicit artifact references,
not directory enumeration.
