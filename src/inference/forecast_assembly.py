"""Assemble model-long family predictions into one wide daily forecast."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.constants import (
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models.contracts import ModelFamily
from src.refit import ProductionModelKey

from .classifier_predictor import ClassifierPredictionBatch
from .configuration import (
    DRAWDOWN_CLASSIFICATION_TARGET,
    RETURN_CLASSIFICATION_TARGET,
    DailyInferenceConfig,
)
from .contracts import AssembledForecastResult, ResolvedInferenceInput
from .quantile_predictor import QuantilePredictionBatch
from .ranking_predictor import RankingPredictionBatch


_IDENTITY = ("Date", "Symbol")
_COMMON_LINEAGE = (
    "ChampionBundleId",
    "ChampionGeneration",
    "ModelArtifactId",
)
_QUANTILE_INPUT_VALUES = (
    "RawQ10",
    "Q10",
    "RawQ50",
    "Q50",
    "RawQ90",
    "Q90",
    "QuantileCrossingCorrected",
)
_QUANTILE_TARGETS = (
    (TARGET_MAX_RETURN, "MaximumReturn"),
    (TARGET_MAX_DRAWDOWN, "MaximumDrawdown"),
    (TARGET_TIME_TO_PEAK, "TimeToPeak"),
)
_CLASSIFIER_TARGETS = (
    (RETURN_CLASSIFICATION_TARGET, "ReturnAtLeast10Pct"),
    (DRAWDOWN_CLASSIFICATION_TARGET, "DrawdownAtMost5Pct"),
)
_FAMILY_COLUMNS = {
    ModelFamily.QUANTILE: (
        "Date",
        "Symbol",
        "Horizon",
        "Target",
        "ModelFamily",
        *_COMMON_LINEAGE,
        *_QUANTILE_INPUT_VALUES,
    ),
    ModelFamily.CLASSIFICATION: (
        "Date",
        "Symbol",
        "Horizon",
        "Target",
        "ModelFamily",
        *_COMMON_LINEAGE,
        "RawProbability",
        "CalibratedProbability",
    ),
    ModelFamily.RANKING: (
        "Date",
        "Symbol",
        "Horizon",
        "Target",
        "ModelFamily",
        *_COMMON_LINEAGE,
        "RankingScore",
        "DailyRank",
    ),
}


@dataclass(slots=True)
class ForecastAssemblyBatch:
    """Run-local wide forecast plus its lightweight persisted-result contract."""

    summary: AssembledForecastResult
    dataframe: pd.DataFrame
    lineage: ResolvedInferenceInput

    def __post_init__(self) -> None:
        if not isinstance(self.summary, AssembledForecastResult):
            raise TypeError("summary must be AssembledForecastResult.")
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        snapshot = getattr(self.lineage, "feature_snapshot", None)
        if getattr(snapshot, "trading_date", None) != self.summary.trading_date:
            raise ArtifactContractError(
                "Wide forecast lineage differs from its lightweight summary."
            )
        if len(self.dataframe) != self.summary.row_count:
            raise ArtifactContractError(
                "Wide forecast rows differ from its lightweight summary."
            )
        if tuple(self.dataframe.columns) != self.summary.output_columns:
            raise ArtifactContractError(
                "Wide forecast columns differ from its lightweight summary."
            )
        if fingerprint(self.dataframe) != self.summary.forecast_data_fingerprint:
            raise ArtifactContractError(
                "Wide forecast data differs from its lightweight summary."
            )


class DailyForecastAssembler:
    """Create one complete forecast row per date, symbol and horizon."""

    def __init__(self, config: DailyInferenceConfig | None = None) -> None:
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")

    def assemble(
        self,
        *,
        quantiles: QuantilePredictionBatch,
        classifiers: ClassifierPredictionBatch,
        ranking: RankingPredictionBatch,
        lineage: ResolvedInferenceInput,
    ) -> ForecastAssemblyBatch:
        """Validate, pivot and derive a complete schema-versioned forecast."""
        family_batches = (quantiles, classifiers, ranking)
        identity = self._identity(lineage)
        self._validate_family_batches(
            family_batches,
            lineage,
            symbol_count=len(identity),
        )

        parts: list[pd.DataFrame] = []
        for horizon in self.config.horizons:
            result = identity.copy(deep=True)
            result["Horizon"] = horizon
            for target, prefix in _QUANTILE_TARGETS:
                key = self._key(ModelFamily.QUANTILE, target, horizon)
                model = self._model_slice(quantiles.dataframe, identity, key, lineage)
                for name in _QUANTILE_INPUT_VALUES:
                    result[f"{prefix}{name}"] = model[name].to_numpy(copy=True)
                self._add_model_lineage(result, model, lineage, key, prefix)
            for target, prefix in _CLASSIFIER_TARGETS:
                key = self._key(ModelFamily.CLASSIFICATION, target, horizon)
                model = self._model_slice(classifiers.dataframe, identity, key, lineage)
                result[f"{prefix}RawProbability"] = model["RawProbability"].to_numpy(
                    copy=True
                )
                result[f"{prefix}CalibratedProbability"] = model[
                    "CalibratedProbability"
                ].to_numpy(copy=True)
                lineage_prefix = (
                    "ReturnClassifier"
                    if target == RETURN_CLASSIFICATION_TARGET
                    else "DrawdownClassifier"
                )
                self._add_model_lineage(
                    result,
                    model,
                    lineage,
                    key,
                    lineage_prefix,
                )
            ranking_key = self._key(ModelFamily.RANKING, TARGET_RELEVANCE, horizon)
            ranking_model = self._model_slice(
                ranking.dataframe,
                identity,
                ranking_key,
                lineage,
            )
            result["RankingScore"] = ranking_model["RankingScore"].to_numpy(copy=True)
            result["DailyRank"] = ranking_model["DailyRank"].to_numpy(copy=True)
            self._add_model_lineage(
                result,
                ranking_model,
                lineage,
                ranking_key,
                "Ranking",
            )
            self._add_derived_metrics(result)
            self._add_common_lineage(result, lineage)
            parts.append(result)

        forecast = pd.concat(parts, ignore_index=True, sort=False).sort_values(
            ["Date", "Horizon", "Symbol"],
            kind="stable",
            ignore_index=True,
        )
        missing = set(self.config.output.columns).difference(forecast.columns)
        extra = set(forecast.columns).difference(self.config.output.columns)
        if missing or extra:
            raise ArtifactContractError(
                f"Wide forecast schema differs from configuration; "
                f"missing={sorted(missing)}, extra={sorted(extra)}."
            )
        forecast = forecast.loc[:, list(self.config.output.columns)]
        forecast_fingerprint = fingerprint(forecast)
        summary = AssembledForecastResult(
            trading_date=lineage.feature_snapshot.trading_date,
            horizons=self.config.horizons,
            family_results=tuple(batch.summary for batch in family_batches),
            output_columns=tuple(forecast.columns),
            symbol_count=len(identity),
            row_count=len(forecast),
            forecast_data_fingerprint=forecast_fingerprint,
        )
        return ForecastAssemblyBatch(
            summary=summary,
            dataframe=forecast,
            lineage=lineage,
        )

    def _validate_family_batches(
        self,
        batches: tuple[
            QuantilePredictionBatch,
            ClassifierPredictionBatch,
            RankingPredictionBatch,
        ],
        lineage: ResolvedInferenceInput,
        *,
        symbol_count: int,
    ) -> None:
        expected_types = (
            QuantilePredictionBatch,
            ClassifierPredictionBatch,
            RankingPredictionBatch,
        )
        expected_families = (
            ModelFamily.QUANTILE,
            ModelFamily.CLASSIFICATION,
            ModelFamily.RANKING,
        )
        expected_all_keys = self.config.expected_model_keys()
        bundle = lineage.bundle
        if tuple(bundle.model_keys) != expected_all_keys:
            raise ArtifactContractError(
                "Champion coverage differs from inference configuration."
            )
        if (
            tuple(sorted(value.key for value in bundle.model_references))
            != expected_all_keys
            or tuple(sorted(value.key for value in bundle.feature_schemas))
            != expected_all_keys
        ):
            raise ArtifactContractError(
                "Champion models and schemas do not exactly cover configuration."
            )
        if tuple(bundle.horizons) != self.config.horizons:
            raise ArtifactContractError("Champion horizons differ from configuration.")
        for batch, expected_type, family in zip(
            batches,
            expected_types,
            expected_families,
            strict=True,
        ):
            if not isinstance(batch, expected_type):
                raise TypeError(f"{family.value} batch has the wrong type.")
            expected_keys = tuple(
                key for key in expected_all_keys if key.family is family
            )
            if (
                batch.summary.family is not family
                or batch.summary.model_keys != expected_keys
                or batch.summary.trading_date != lineage.feature_snapshot.trading_date
                or tuple(batch.dataframe.columns) != _FAMILY_COLUMNS[family]
                or fingerprint(batch.dataframe)
                != batch.summary.prediction_data_fingerprint
            ):
                raise ArtifactContractError(
                    f"{family.value} predictions are incomplete or changed."
                )
            expected_rows = symbol_count * len(expected_keys)
            if batch.summary.row_count != expected_rows:
                raise ArtifactContractError(
                    f"{family.value} prediction coverage is incomplete or unexpected."
                )

    @staticmethod
    def _identity(lineage: ResolvedInferenceInput) -> pd.DataFrame:
        snapshot = lineage.feature_snapshot
        symbols = tuple(sorted(snapshot.symbols))
        if not symbols:
            raise ArtifactContractError("Resolved lineage has no inference symbols.")
        return pd.DataFrame(
            {
                "Date": [snapshot.trading_date] * len(symbols),
                "Symbol": symbols,
            }
        )

    def _model_slice(
        self,
        frame: pd.DataFrame,
        identity: pd.DataFrame,
        key: ProductionModelKey,
        lineage: ResolvedInferenceInput,
    ) -> pd.DataFrame:
        selected = frame.loc[
            (frame["Horizon"] == key.horizon)
            & (frame["Target"] == key.target_name)
            & (frame["ModelFamily"] == key.family.value)
        ].copy(deep=False)
        if len(selected) != len(identity) or selected.duplicated(list(_IDENTITY)).any():
            raise ArtifactContractError(
                f"Prediction coverage is incomplete or duplicated for {key.name}."
            )
        selected = selected.sort_values(
            list(_IDENTITY), kind="stable", ignore_index=True
        )
        if not selected.loc[:, list(_IDENTITY)].equals(identity):
            raise ArtifactContractError(
                f"Prediction identities differ from features for {key.name}."
            )
        bundle = lineage.bundle
        references = {value.key: value for value in bundle.model_references}
        expected_model_id = references[key].reference.artifact_id
        if (
            set(selected["ChampionBundleId"].astype(str)) != {bundle.bundle_id}
            or set(selected["ChampionGeneration"].astype(int)) != {bundle.generation}
            or set(selected["ModelArtifactId"].astype(str)) != {expected_model_id}
        ):
            raise ArtifactContractError(
                f"Prediction lineage differs from the champion for {key.name}."
            )
        return selected

    def _key(
        self,
        family: ModelFamily,
        target: str,
        horizon: int,
    ) -> ProductionModelKey:
        matches = tuple(
            key
            for key in self.config.expected_model_keys()
            if key.family is family
            and key.target_name == target
            and key.horizon == horizon
        )
        if len(matches) != 1:
            raise ArtifactContractError("Inference model key is ambiguous.")
        return matches[0]

    @staticmethod
    def _add_model_lineage(
        result: pd.DataFrame,
        model: pd.DataFrame,
        lineage: ResolvedInferenceInput,
        key: ProductionModelKey,
        prefix: str,
    ) -> None:
        result[f"{prefix}ModelArtifactId"] = model["ModelArtifactId"].to_numpy(
            copy=True
        )
        schemas = {value.key: value for value in lineage.bundle.feature_schemas}
        result[f"{prefix}FeatureSchemaFingerprint"] = schemas[key].data_fingerprint

    def _add_derived_metrics(self, result: pd.DataFrame) -> None:
        q10 = result["MaximumReturnQ10"].to_numpy(dtype=np.float64)
        q50 = result["MaximumReturnQ50"].to_numpy(dtype=np.float64)
        q90 = result["MaximumReturnQ90"].to_numpy(dtype=np.float64)
        upside = q90 - q50
        downside = q50 - q10
        uncertainty = q90 - q10
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            risk_adjusted = q50 / (uncertainty + self.config.risk_score_epsilon)
        derived = {
            "ExpectedReturn": q50,
            "UpsidePotential": upside,
            "DownsideRisk": downside,
            "Uncertainty": uncertainty,
            "SkewnessProxy": upside - downside,
            "RiskAdjustedForecastScore": risk_adjusted,
        }
        if not all(np.isfinite(values).all() for values in derived.values()):
            raise ArtifactContractError("Derived forecast metrics must be finite.")
        for name, values in derived.items():
            result[name] = values

    def _add_common_lineage(
        self,
        result: pd.DataFrame,
        lineage: ResolvedInferenceInput,
    ) -> None:
        snapshot = lineage.feature_snapshot
        bundle = lineage.bundle
        feature_fingerprint = getattr(snapshot, "feature_data_fingerprint", None)
        if not isinstance(feature_fingerprint, str) or not feature_fingerprint:
            raise ArtifactContractError("Feature snapshot fingerprint is unavailable.")
        result["ChampionBundleId"] = bundle.bundle_id
        result["ChampionGeneration"] = bundle.generation
        result["ChampionEventId"] = bundle.event_id
        result["FeatureArtifactId"] = snapshot.feature_reference.artifact_id
        result["FeatureDataFingerprint"] = feature_fingerprint
        result["InferenceConfigurationFingerprint"] = (
            self.config.configuration_fingerprint
        )


__all__ = ["DailyForecastAssembler", "ForecastAssemblyBatch"]
