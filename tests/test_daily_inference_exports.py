"""Public API contract for the daily inference package."""

from __future__ import annotations

import src.inference as inference


EXPECTED_PUBLIC_API = {
    "AssembledForecastResult",
    "ChampionModelBundleLoader",
    "ClassifierPredictionBatch",
    "DAILY_DECISION_PAYLOAD",
    "DAILY_INFERENCE_FORMAT_VERSION",
    "DAILY_INFERENCE_SCHEMA_VERSION",
    "DAILY_PREDICTION_PAYLOAD",
    "DRAWDOWN_CLASSIFICATION_TARGET",
    "RETURN_CLASSIFICATION_TARGET",
    "DailyClassifierPredictor",
    "DailyDecisionArtifactWriter",
    "DailyDecisionResult",
    "DailyFeatureInputResolver",
    "DailyForecastAssembler",
    "DailyInferenceConfig",
    "DailyInferenceCoordinator",
    "DailyInferenceOutputSchema",
    "DailyInferenceRequest",
    "DailyInferenceResult",
    "DailyInferenceSchemaValidator",
    "DailyPredictionArtifactReader",
    "DailyPredictionArtifactWriter",
    "DailyQuantilePredictor",
    "DailyRankingPredictor",
    "DateSelectionPolicy",
    "FamilyPredictionResult",
    "FeatureDtypePolicy",
    "FeatureSnapshotReference",
    "ForecastAssemblyBatch",
    "InfinityPolicy",
    "LoadedChampionModelBundle",
    "LoadedDailyArtifact",
    "LoadedInferenceInput",
    "MissingValuePolicy",
    "PinnedModelBundle",
    "QuantileCrossingMethod",
    "QuantilePredictionBatch",
    "RankingPredictionBatch",
    "RankingTieMethod",
    "ResolvedInferenceInput",
    "SymbolCompletenessPolicy",
    "ValidatedInferenceFeatures",
}


def test_daily_inference_public_api_is_complete_and_resolvable() -> None:
    """Expose every stable inference contract from one package entry point."""
    assert set(inference.__all__) == EXPECTED_PUBLIC_API
    assert all(hasattr(inference, name) for name in inference.__all__)


def test_daily_inference_public_api_has_no_duplicates() -> None:
    """Keep wildcard imports deterministic and unambiguous."""
    assert len(inference.__all__) == len(set(inference.__all__))
