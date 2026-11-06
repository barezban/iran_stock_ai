# Generated feature quality audit

Computed from all observed Date/Symbol rows of the saved feature panel. Missing means pandas isna; constant means exactly one distinct nonmissing value across the entire panel. Entirely missing features have zero distinct values and are counted separately. The threshold is strictly greater than 50%.

The Parquet migration was read after verifying that its recorded logical data fingerprint and converted_from reference match the original notebook artifact. No generators or feature selection were rerun.

- rows: 178934
- features: 1577
- symbols: 34
- first_date: 2001-03-25 00:00:00
- last_date: 2026-07-08 00:00:00
- high_missing: 31
- all_missing: 2
- constant: 1
- overlap: 0
- flagged: 32
- original_artifact: 0e9bbcd8baf1d8168e1bd3ef9dbbe80b18dafb10c36c98224487b8e4093a8553
- analyzed_artifact: 6d4c6a2d531caabdea36dd49604e37fe3ac4c234fcd449ea1b72d82e4a2fc917
- data_fingerprint: 7c858b2ad8ea674352ab5ff2613d313d63ba4ca36caba137d60073bdb1e3c6df

## By generator

| generator | features | high_missing | all_missing | constant | flagged |
| --- | --- | --- | --- | --- | --- |
| CandlestickFeatures | 101 | 0 | 0 | 1 | 1 |
| ConsecutiveFeatures | 57 | 0 | 0 | 0 | 0 |
| CrossSectionalFeatures | 146 | 5 | 1 | 0 | 5 |
| ExpansionContractionFeatures | 69 | 0 | 0 | 0 | 0 |
| GapFeatures | 33 | 0 | 0 | 0 | 0 |
| IchimokuFeatures | 130 | 0 | 0 | 0 | 0 |
| MomentumFeatures | 333 | 0 | 0 | 0 | 0 |
| MovingAverageFeatures | 39 | 0 | 0 | 0 | 0 |
| PriceActionFeatures | 33 | 0 | 0 | 0 | 0 |
| RiskFeatures | 9 | 0 | 0 | 0 | 0 |
| RollingPositionFeatures | 128 | 0 | 0 | 0 | 0 |
| StatisticalFeatures | 85 | 5 | 1 | 0 | 5 |
| SupportResistanceFeatures | 115 | 0 | 0 | 0 | 0 |
| SwingStructureFeatures | 82 | 21 | 0 | 0 | 21 |
| TimeFeatures | 23 | 0 | 0 | 0 | 0 |
| TrendFeatures | 74 | 0 | 0 | 0 | 0 |
| VolatilityFeatures | 27 | 0 | 0 | 0 | 0 |
| VolumeFeatures | 93 | 0 | 0 | 0 | 0 |

## Complete flagged feature list

| feature | generator | missing_pct | distinct_nonmissing | constant_value |
| --- | --- | --- | --- | --- |
| CS_SectorLeadershipComposite | CrossSectionalFeatures | 100.0000% | 0 | — |
| STAT_VolatilityAsymmetry5 | StatisticalFeatures | 100.0000% | 0 | — |
| SS_SwingSignalScore | SwingStructureFeatures | 99.9659% | 61 | — |
| SS_PivotLowPrice20 | SwingStructureFeatures | 98.6347% | 1080 | — |
| SS_PivotHighPrice20 | SwingStructureFeatures | 98.5855% | 1206 | — |
| SS_PivotHighPrice10 | SwingStructureFeatures | 97.3538% | 1901 | — |
| SS_PivotLowPrice10 | SwingStructureFeatures | 97.3392% | 1761 | — |
| SS_SwingHighRejectionStrength | SwingStructureFeatures | 96.1422% | 1691 | — |
| SS_PivotHighPrice5 | SwingStructureFeatures | 95.1295% | 2974 | — |
| SS_SwingLowRejectionStrength | SwingStructureFeatures | 95.0859% | 1636 | — |
| SS_PivotLowPrice5 | SwingStructureFeatures | 95.0244% | 2738 | — |
| SS_OutsideBarRangeRatio | SwingStructureFeatures | 94.0352% | 4471 | — |
| SS_PivotHighPrice3 | SwingStructureFeatures | 92.4749% | 4014 | — |
| SS_PivotLowPrice3 | SwingStructureFeatures | 92.1954% | 3762 | — |
| CS_SR_BreakoutPressure_StrengthZScore | CrossSectionalFeatures | 91.5025% | 2576 | — |
| SS_TrailingLowBreakdownPct20 | SwingStructureFeatures | 91.1912% | 8392 | — |
| SS_TrailingHighBreakoutPct20 | SwingStructureFeatures | 88.1398% | 10799 | — |
| SS_TrailingLowBreakdownPct10 | SwingStructureFeatures | 87.3635% | 11285 | — |
| CS_TRN_TrendAgreement_StrengthZScore | CrossSectionalFeatures | 86.4799% | 7 | — |
| SS_TrailingHighBreakoutPct10 | SwingStructureFeatures | 84.7653% | 13086 | — |
| SS_TrailingLowBreakdownPct5 | SwingStructureFeatures | 82.3896% | 14746 | — |
| SS_TrailingHighBreakoutPct5 | SwingStructureFeatures | 80.4291% | 15953 | — |
| SS_TrailingLowBreakdownPct3 | SwingStructureFeatures | 77.8432% | 17791 | — |
| SS_TrailingHighBreakoutPct3 | SwingStructureFeatures | 76.3343% | 18637 | — |
| SS_InsideBarRangeRatio | SwingStructureFeatures | 75.9241% | 3892 | — |
| STAT_UpsideVolatility5 | StatisticalFeatures | 72.2283% | 40144 | — |
| STAT_DownsideVolatility5 | StatisticalFeatures | 71.7119% | 40348 | — |
| STAT_VolatilityAsymmetry10 | StatisticalFeatures | 55.1667% | 77854 | — |
| CS_MA_PriceAboveMAStack_StrengthZScore | CrossSectionalFeatures | 52.8754% | 30 | — |
| STAT_VolatilityAsymmetry20 | StatisticalFeatures | 52.3824% | 83541 | — |
| CS_MA_EMAAlignmentScore_StrengthZScore | CrossSectionalFeatures | 50.9987% | 47 | — |
| CND_Deliberation | CandlestickFeatures | 0.0380% | 1 | 0.0 |

## Interpretation

These are descriptive full-panel statistics, not a training-fitted feature filter. Missingness can reflect warm-up windows, unavailable source inputs, or conditional feature definitions. Constant indicators may be valid but uninformative in this sample. Diagnose generators before changing them; any learned exclusion for modeling should be fitted only on each training fold. Per-symbol constancy and near-constant features are outside this audit.

## Source-level findings

- `STAT_VolatilityAsymmetry5` has an impossible availability condition in the current source (`src/features/statistical.py`, lines 412–432): upside and downside rolling standard deviations each require three observations of their respective sign within five rows. Both cannot be available simultaneously. Their subtraction therefore stays missing. This warrants a formula/design correction, not simple imputation.
- `SS_PivotHighPrice*` and `SS_PivotLowPrice*` are event-conditioned prices: the generator masks values outside detected pivots (`src/features/swing_structure.py`, around line 498). Their high missingness is expected from this representation.
- `SS_SwingSignalScore` propagates sparse components: it subtracts low and high rejection strengths and requires every component to be nonmissing (`src/features/swing_structure.py`, lines 1460–1501). Only 61 of the 178,934 rows have a value. Review whether absent events should have a neutral value, while keeping unavailable history distinct.
- `CS_SectorLeadershipComposite` aggregates configured sector-leadership columns (`src/features/cross_sectional.py`, line 4284). Its complete absence warrants checking sector inputs and configured component availability; this audit does not establish which prerequisite is missing.
- Cross-sectional strength z-scores explicitly mask insufficient groups and zero dispersion. The robust variant also masks zero median absolute deviation (`src/features/cross_sectional.py`, line 1793). This is a possible explanation for sparse z-scores of discrete signals, not a measured attribution of every missing row.
- `CND_Deliberation` is zero on all 178,866 nonmissing rows, with 68 missing rows. The related score and threshold logic should be reviewed before deciding whether this reflects event rarity or a definition issue. Constancy alone does not prove a bug.

No feature values, generators, selection settings, or notebook cells were modified by this audit.
