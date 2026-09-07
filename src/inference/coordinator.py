"""Scoring-only orchestration for champion-pinned daily inference.

Daily market-data preparation ends before this module is entered.  The
coordinator accepts an immutable feature reference through
``DailyInferenceRequest`` and deliberately owns no ingestion, preprocessing,
feature generation, target generation, training, refitting, or promotion
dependency.
"""

from __future__ import annotations

from typing import Protocol

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.features.cross_sectional_artifact import CrossSectionalArtifactReader

from .artifact_writer import DailyPredictionArtifactWriter
from .classifier_predictor import (
    ClassifierPredictionBatch,
    DailyClassifierPredictor,
)
from .configuration import DailyInferenceConfig
from .contracts import (
    DailyInferenceRequest,
    DailyInferenceResult,
    ResolvedInferenceInput,
)
from .feature_input import DailyFeatureInputResolver, LoadedInferenceInput
from .forecast_assembly import DailyForecastAssembler, ForecastAssemblyBatch
from .model_bundle import ChampionModelBundleLoader, LoadedChampionModelBundle
from .quantile_predictor import DailyQuantilePredictor, QuantilePredictionBatch
from .ranking_predictor import DailyRankingPredictor, RankingPredictionBatch
from .schema_validation import (
    DailyInferenceSchemaValidator,
    ValidatedInferenceFeatures,
)


class _ModelBundleLoader(Protocol):
    def pin_champion(self) -> LoadedChampionModelBundle: ...


class _FeatureInputResolver(Protocol):
    def resolve(
        self,
        request: DailyInferenceRequest,
        bundle: LoadedChampionModelBundle,
    ) -> LoadedInferenceInput: ...


class _SchemaValidator(Protocol):
    def validate(
        self,
        feature_input: LoadedInferenceInput,
        bundle: LoadedChampionModelBundle,
    ) -> ValidatedInferenceFeatures: ...


class _QuantilePredictor(Protocol):
    def predict(
        self,
        features: ValidatedInferenceFeatures,
        bundle: LoadedChampionModelBundle,
    ) -> QuantilePredictionBatch: ...


class _ClassifierPredictor(Protocol):
    def predict(
        self,
        features: ValidatedInferenceFeatures,
        bundle: LoadedChampionModelBundle,
    ) -> ClassifierPredictionBatch: ...


class _RankingPredictor(Protocol):
    def predict(
        self,
        features: ValidatedInferenceFeatures,
        bundle: LoadedChampionModelBundle,
    ) -> RankingPredictionBatch: ...


class _ForecastAssembler(Protocol):
    def assemble(
        self,
        *,
        quantiles: QuantilePredictionBatch,
        classifiers: ClassifierPredictionBatch,
        ranking: RankingPredictionBatch,
        lineage: ResolvedInferenceInput,
    ) -> ForecastAssemblyBatch: ...


class _PredictionWriter(Protocol):
    def publish(
        self,
        forecast: ForecastAssemblyBatch,
        *,
        code_version: str,
    ) -> ArtifactReference: ...


class DailyInferenceCoordinator:
    """Run the fixed pin, resolve, validate, predict, assemble, publish graph.

    ``pin`` is called once at the run boundary. All subsequent work uses only
    immutable references contained in that resolved bundle, so an overlapping
    promotion cannot mix generations within this run. Prepared daily features
    enter through the request's explicit artifact reference; preparation itself
    is intentionally outside this scoring coordinator.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: DailyInferenceConfig | None = None,
        model_bundle_loader: _ModelBundleLoader | None = None,
        feature_input_resolver: _FeatureInputResolver | None = None,
        schema_validator: _SchemaValidator | None = None,
        quantile_predictor: _QuantilePredictor | None = None,
        classifier_predictor: _ClassifierPredictor | None = None,
        ranking_predictor: _RankingPredictor | None = None,
        forecast_assembler: _ForecastAssembler | None = None,
        feature_reader: CrossSectionalArtifactReader | None = None,
        prediction_writer: _PredictionWriter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")
        self.model_bundle_loader = model_bundle_loader or ChampionModelBundleLoader(
            paths,
            config=self.config,
        )
        if feature_input_resolver is not None and feature_reader is not None:
            raise ValueError(
                "Provide feature_input_resolver or feature_reader, not both."
            )
        self.feature_input_resolver = (
            feature_input_resolver
            or DailyFeatureInputResolver(
                paths,
                config=self.config,
                feature_reader=feature_reader,
            )
        )
        self.schema_validator = schema_validator or DailyInferenceSchemaValidator(
            self.config
        )
        self.quantile_predictor = quantile_predictor or DailyQuantilePredictor(
            self.config
        )
        self.classifier_predictor = classifier_predictor or DailyClassifierPredictor(
            self.config
        )
        self.ranking_predictor = ranking_predictor or DailyRankingPredictor(self.config)
        self.forecast_assembler = forecast_assembler or DailyForecastAssembler(
            self.config
        )
        self.prediction_writer = prediction_writer or DailyPredictionArtifactWriter(
            paths, config=self.config
        )

    def run(
        self,
        request: DailyInferenceRequest,
        *,
        code_version: str,
    ) -> DailyInferenceResult:
        if not isinstance(request, DailyInferenceRequest):
            raise TypeError("request must be DailyInferenceRequest.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version must be non-blank.")
        champion = features = validated = None
        quantiles = classifiers = ranking = forecast = None
        try:
            # The only control-plane read: pin one champion for the entire run.
            champion = self.model_bundle_loader.pin_champion()
            features = self.feature_input_resolver.resolve(request, champion)
            validated = self.schema_validator.validate(features, champion)

            quantiles = self.quantile_predictor.predict(validated, champion)
            classifiers = self.classifier_predictor.predict(validated, champion)
            ranking = self.ranking_predictor.predict(validated, champion)

            forecast = self.forecast_assembler.assemble(
                quantiles=quantiles,
                classifiers=classifiers,
                ranking=ranking,
                lineage=validated.lineage,
            )
            reference = self.prediction_writer.publish(
                forecast,
                code_version=code_version.strip(),
            )
            lineage = forecast.lineage
            snapshot = lineage.feature_snapshot
            bundle = lineage.bundle
            return DailyInferenceResult(
                inference_date=snapshot.trading_date,
                prediction_reference=reference,
                feature_reference=snapshot.feature_reference,
                champion_bundle_id=bundle.bundle_id,
                champion_generation=bundle.generation,
                champion_event_id=bundle.event_id,
                horizons=bundle.horizons,
                symbol_count=len(snapshot.symbols),
                row_count=forecast.summary.row_count,
                configuration_fingerprint=self.config.configuration_fingerprint,
                request_fingerprint=request.data_fingerprint,
            )
        finally:
            # Drop every run-local object that may retain a large DataFrame or model.
            forecast = ranking = classifiers = quantiles = None
            validated = features = champion = None


__all__ = ["DailyInferenceCoordinator"]
