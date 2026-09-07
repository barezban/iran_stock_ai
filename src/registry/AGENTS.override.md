# src/registry/AGENTS.override.md

## Registry rules

Fold models should remain immutable evaluation evidence; production models need a separate identity, training contract, persistence path, and promotion lifecycle.

One important rule: do not represent a production model as fold_id=-1. Introduce a fold-independent ProductionModelKey.

Recommended package structure

src/
├── refit/
│   ├── __init__.py
│   ├── configuration.py
│   ├── contracts.py
│   ├── parameter_selection.py
│   ├── feature_schema_selection.py
│   ├── calibration_split.py
│   └── training.py
│
├── registry/
    ├── __init__.py
    ├── contracts.py
    ├── reader.py
    ├── writer.py
    ├── champion.py
│   └── rollback.py
│
└── execution/
    └── refit.py

Production models and registry metadata can live beneath the existing data/models boundary:

data/models/
├── trained/                 # Existing fold-specific models
├── production/              # Immutable refitted model generations
└── registry/
    ├── bundles/             # Immutable bundle manifests
    ├── events/              # Promotion/rollback audit records
    └── CHAMPION.json        # Atomically replaced pointer

Step-by-step implementation order: 

1. Production-refit configuration and identities

Implement in refit/configuration.py and refit/contracts.py:

 ProductionModelKeyfamily
   target
   horizon
   backend
   quantiles
   no fold identity

ProductionRefitKeyas-of date
  target-data generation
  feature-data generation
  refit configuration fingerprint

ProductionRefitConfigrequired horizons and targets
   recency-weight decay
   parameter-selection policy
   feature-schema stability policy
   classifier calibration-window policy
   minimum calibration observations/classes
   rank-group requirements
   error policy

 SelectedParameterSet
 FrozenFeatureSchema
 ProductionTrainingSpec
 ProductionModelReference
 ProductionRefitPlan
 ProductionRefitRun

Required model coverage should be exactly six models per horizon:
 Three joint multi-quantile models: MR, DD, TP
 Two calibrated classifiers
 One ranker

Test identity determinism, invalid combinations, exact coverage, fingerprints, and absence of fold IDs.

2. Make completed fold evidence reconstructable

Before parameter selection, ensure every fold artifact exposes:
 Actual estimator parameters, not only their fingerprint
 Best iteration
 Inner-search result and selected candidate
 Model, dataset and feature-selection references
 Validation/test evaluation reference
 Training cutoff

The current artifacts record an estimator-parameter fingerprint and best_iteration, but the refit layer must be able to reconstruct and validate the actual parameter values reliably.
Persist a canonical JSON parameter snapshot if the existing model reader cannot provide an equally strict contract.

Tests should detect:
 Missing parameter values
 Fingerprint mismatch
 Partial fold coverage
 Mixed evaluation generations
 Duplicate fold evidence

3. Deterministic hyperparameter selection

Implement parameter_selection.py.

For every family, target and horizon:
 Read only completed fold models referenced by the accepted evaluation.
 Validate that all expected folds are present.
 Select parameters using inner-search or validation evidence.
 Do not use test metrics to choose among parameter candidates.
 Use test evaluation only as a final eligibility gate.
 Derive a fixed production n_estimators from completed-fold best_iteration values, such as a  configured median or recency-weighted median.
 Return a checksum-protected SelectedParameterSet.

Using a fixed boosting-round count is important because the final quantile and ranking fits should use all mature observations without sacrificing a validation subset merely for early stopping.
Test deterministic tie-breaking, family-specific metrics, fold-order independence and rejection of test-driven selection.

4. Freeze one feature schema per target and horizon

Implement feature_schema_selection.py.

Aggregate existing fold-specific supervised-selection schemas using a deterministic stability policy:
 Minimum fold inclusion frequency
 Mean or recency-weighted feature rank
 Maximum feature count
 Optional mandatory features
 Stable tie-breaking by feature name
 Exact availability in the current cross-sectional artifact

Do not rerun supervised selection on all mature labels. That would produce a schema not covered by the historical OOF evidence.

The output should be one FrozenFeatureSchema for each:

family / target / horizon

The ranker schema is selected for Target_Relevance, while its actual training label remains Target_RelevanceGrade.

Test schema stability, unavailable columns, empty intersections, duplicated names and source-lineage consistency.

5. Temporal classifier calibration splitter

Implement calibration_split.py.

For each classifier target and horizon:
 Use only LabelAvailable=True observations.
 Sort by normalized Date, then Symbol.
 Reserve the latest configured temporal interval for isotonic calibration.
 Keep all earlier observations for base-estimator fitting.
 Prohibit date overlap.
 Require sufficient dates, rows, positives and negatives.
 Preserve complete cross-sectional dates where practical.
 Record split dates and observation fingerprints.

The final classifier bundle uses all mature observations collectively, but the base classifier must not fit the rows used to train its calibrator.

Test chronology, class sufficiency, exact boundary behavior and deterministic splitting.

6. Build the production refit observation set

The coordinator should read:
 The explicit canonical cross-sectional feature reference
 The explicit canonical target reference
 Frozen feature schemas
 The refit as-of date
 It should then:
 Use the validated feature-target join contract.
 Restrict targets to LabelAvailable=True.
 Exclude dates after the refit as-of date.
 Enforce the correct horizon and target.
 Calculate recency weights from the final mature cutoff.
 Reject duplicate Date/Symbol/Horizon observations.
 Materialize only the columns in the frozen schema.

This data must come from canonical feature and target artifacts—not by concatenating old fold datasets—because fold datasets do not contain every currently mature observation.

7. Production estimator refitting

Refactor or adapt the existing family wrappers rather than duplicating XGBoost logic.

 Quantile models:
   One joint Q10/Q50/Q90 estimator per continuous target and horizon
   All mature labeled observations
   Frozen parameters and boosting rounds
   No evaluation-fold predictions

 Classifiers:
   Base estimator on the pre-calibration partition
   Isotonic calibrator on the final temporal calibration partition
   Persist calibrator with the base model
   Validate probability range and calibration reproducibility

 Ranker:
   All mature labeled observations
   Strict Date grouping
   Complete daily groups only
   Relevance-grade range validation
   Recency weights transformed consistently into group weights

Add production-aware model persistence rather than weakening the historical ModelTrainingSpec contract.

8. Candidate bundle contracts and persistence

Implement registry contracts for:
   ModelBundleKey
   ProductionModelBundle
   ProductionModelBundleReference
   BundleCoverageReport
   BundleValidationReport
   PromotionDecision
   PromotionEvent
   RollbackEvent
   ChampionReference

A bundle must contain complete, unique model coverage for every configured horizon. Its manifest should retain:
   Every production model reference
   Frozen parameter references
   Frozen feature-schema references
   Canonical feature and target references
   Accepted evaluation reference
   Accepted backtest references
   Refit as-of date and mature cutoffs
   Code and configuration fingerprints

The bundle writer must be immutable, atomic and checksum verified.

9. Production-candidate acceptance gates

A refitted model has consumed its mature training data, so in-sample metrics must not be treated as new evidence of predictive performance.

Promotion should combine:
   Historical OOF evaluation must be PASS.
   Required realistic backtests must be accepted.
   Parameter and schema choices must derive only from that evaluated fold run.
   Bundle coverage must be complete.
   Every model must reload successfully.
   Feature order and schema must match.
   Classifier probabilities must be finite and within [0, 1].
   Quantile outputs must be finite, with raw values preserved and crossing policy validated.
   Ranker scores must be finite.
   Training and calibration dates must respect the declared as-of date.
   All lineage and checksums must validate.

If a genuinely independent evaluation of the refitted estimator itself is required, a temporal promotion holdout must be excluded from refitting. It is not valid to evaluate the refitted model on the same mature observations used for fitting.

10. Atomic registry writer and reader

Implement:
   registry/writer.py: immutable bundle and event publication
   registry/reader.py: checksum-verifying bundle resolution

The reader should never silently resolve an unrelated LATEST model. Daily inference should receive an explicit ChampionReference, then verify every referenced model and schema.

11. Atomic champion promotion

Implement registry/champion.py.

Promotion sequence:
   Acquire a registry lock.
   Re-read the current champion.
   Apply compare-and-swap against the expected previous champion.
   Validate the complete candidate bundle.
   Persist an immutable promotion event.
   Write a temporary champion pointer.
   fsync the file and directory.
   Atomically replace CHAMPION.json.
   Re-read and verify it.
   Release the lock.

Only the small champion pointer is mutable. Model artifacts and bundle manifests remain immutable.

12. Rollback support

Implement registry/rollback.py.

Rollback should:
   Select a previously promoted, checksum-valid bundle.
   Never delete or modify a model bundle.
   Require an expected current champion to prevent concurrent overwrite.
   Write an immutable rollback event with reason and operator.
   Atomically replace the champion pointer.
   Verify the restored bundle before returning.

Test rollback to a missing, corrupt, incompatible or already-current bundle.

13. Unified production refit coordinator

Implement ProductionModelRefitCoordinator in execution/refit.py.

Its ordered phases should be:
   Validate accepted evaluation and backtest references.
   Validate completed fold-model coverage.
   Select hyperparameters.
   Freeze feature schemas.
   Build mature refit observations.
   Create classifier calibration partitions.
   Train quantile models.
   Train classifiers and calibrators.
   Train rankers.
   Persist production models.
   Assemble and persist the candidate bundle.
   Run promotion gates.
   Optionally promote through the registry.
   Release large frames and return lightweight references.
   Refitting and promotion should be separable. A useful API is:

candidate = refitter.run(request, code_version=...)
champion = promoter.promote(
    candidate.bundle_reference,
    expected_champion=current_champion,
)

This allows review, shadow testing or manual approval between fitting and promotion.

14. Daily-inference integration

After the registry is stable:
   Daily inference reads only CHAMPION.json.
   It loads the entire champion bundle as one consistent generation.
   It rejects partial horizon or family coverage.
   It applies the frozen production feature schema in exact order.
   It records the champion bundle ID in every prediction and decision artifact.
   A running inference process should pin one champion for the entire run, even if promotion occurs concurrently.

Do not automatically add promotion to the existing raw-to-evaluation coordinator initially. Promotion is a control-plane action and should remain explicit until the workflow has operational approval controls.

15. CLI and integration tests

Recommended scripts:
   scripts/refit_models.py
   scripts/promote_model_bundle.py
   scripts/show_champion.py
   scripts/rollback_model_bundle.py

Final tests should include:
   Full synthetic two-horizon refit
   Exact six-model-per-horizon coverage
   Deterministic repeated refitting
   Interrupted candidate publication
   Interrupted champion replacement
   Concurrent promotion conflict
   Corrupted model or bundle detection
   Classifier calibration leakage checks
   Incomplete ranking-group rejection
   Champion loading by daily inference
   Successful rollback to the prior generation
