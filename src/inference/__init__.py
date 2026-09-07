"""Production daily inference pinned to the atomic champion registry pointer."""

from .artifact_writer import (
    DAILY_DECISION_PAYLOAD,
    DAILY_INFERENCE_FORMAT_VERSION,
    DAILY_INFERENCE_SCHEMA_VERSION,
    DAILY_PREDICTION_PAYLOAD,
    DailyDecisionArtifactWriter,
    DailyPredictionArtifactReader,
    DailyPredictionArtifactWriter,
    LoadedDailyArtifact,
)
from .classifier_predictor import (
    ClassifierPredictionBatch,
    DailyClassifierPredictor,
)
from .configuration import (
    DRAWDOWN_CLASSIFICATION_TARGET,
    RETURN_CLASSIFICATION_TARGET,
    DailyInferenceConfig,
    DailyInferenceOutputSchema,
    DateSelectionPolicy,
    FeatureDtypePolicy,
    InfinityPolicy,
    MissingValuePolicy,
    QuantileCrossingMethod,
    RankingTieMethod,
    SymbolCompletenessPolicy,
)
from .contracts import (
    AssembledForecastResult,
    DailyDecisionResult,
    DailyInferenceRequest,
    DailyInferenceResult,
    FamilyPredictionResult,
    FeatureSnapshotReference,
    PinnedModelBundle,
    ResolvedInferenceInput,
)
from .coordinator import DailyInferenceCoordinator
from .feature_input import DailyFeatureInputResolver, LoadedInferenceInput
from .forecast_assembly import DailyForecastAssembler, ForecastAssemblyBatch
from .model_bundle import ChampionModelBundleLoader, LoadedChampionModelBundle
from .quantile_predictor import DailyQuantilePredictor, QuantilePredictionBatch
from .ranking_predictor import DailyRankingPredictor, RankingPredictionBatch
from .schema_validation import (
    DailyInferenceSchemaValidator,
    ValidatedInferenceFeatures,
)

__all__ = [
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
    "LoadedDailyArtifact",
    "LoadedChampionModelBundle",
    "LoadedInferenceInput",
    "MissingValuePolicy",
    "PinnedModelBundle",
    "QuantileCrossingMethod",
    "QuantilePredictionBatch",
    "RankingTieMethod",
    "RankingPredictionBatch",
    "ResolvedInferenceInput",
    "SymbolCompletenessPolicy",
    "ValidatedInferenceFeatures",
]
