"""Stage B ranking prediction with deterministic daily ranks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models.contracts import ModelFamily
from src.refit import ProductionModelKey

from .configuration import DailyInferenceConfig
from .contracts import FamilyPredictionResult
from .model_bundle import LoadedChampionModelBundle
from .schema_validation import ValidatedInferenceFeatures


@dataclass(slots=True)
class RankingPredictionBatch:
    """Run-local ranking predictions plus a lightweight family summary."""

    summary: FamilyPredictionResult
    dataframe: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.summary, FamilyPredictionResult):
            raise TypeError("summary must be FamilyPredictionResult.")
        if self.summary.family is not ModelFamily.RANKING:
            raise ArtifactContractError("Ranking batch summary has the wrong family.")
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if len(self.dataframe) != self.summary.row_count:
            raise ArtifactContractError(
                "Ranking batch rows differ from its lightweight summary."
            )
        if tuple(self.dataframe.columns) != self.summary.output_columns:
            raise ArtifactContractError(
                "Ranking batch columns differ from its lightweight summary."
            )
        if fingerprint(self.dataframe) != self.summary.prediction_data_fingerprint:
            raise ArtifactContractError(
                "Ranking batch data differs from its lightweight summary."
            )


class DailyRankingPredictor:
    """Generate Stage B scores and deterministic ranks per date and horizon."""

    def __init__(self, config: DailyInferenceConfig | None = None) -> None:
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")

    def predict(
        self,
        features: ValidatedInferenceFeatures,
        bundle: LoadedChampionModelBundle,
    ) -> RankingPredictionBatch:
        """Predict every configured ranker from the pinned champion generation."""
        keys = tuple(
            key for key in bundle.expected_keys if key.family is ModelFamily.RANKING
        )
        expected_keys = tuple(
            key
            for key in self.config.expected_model_keys()
            if key.family is ModelFamily.RANKING
        )
        if keys != expected_keys:
            raise ArtifactContractError(
                "Champion ranking coverage differs from inference configuration."
            )
        if any(key not in bundle.models for key in keys):
            raise ArtifactContractError("A champion ranking model is unavailable.")

        identity = features.dataframe
        parts = tuple(
            self._predict_model(
                identity,
                features.for_model(key),
                key,
                bundle.models[key],
                bundle_id=bundle.pinned.bundle_id,
                generation=bundle.pinned.generation,
            )
            for key in keys
        )
        if not parts:
            raise ArtifactContractError("No ranking predictions were generated.")
        predictions = pd.concat(parts, ignore_index=True, sort=False)
        predictions = self._assign_daily_ranks(predictions)
        predictions = predictions.sort_values(
            ["Date", "Horizon", "Symbol"],
            kind="stable",
            ignore_index=True,
        )
        prediction_fingerprint = fingerprint(predictions)
        summary = FamilyPredictionResult(
            family=ModelFamily.RANKING,
            trading_date=features.snapshot.trading_date,
            model_keys=keys,
            output_columns=tuple(predictions.columns),
            row_count=len(predictions),
            prediction_data_fingerprint=prediction_fingerprint,
        )
        return RankingPredictionBatch(summary=summary, dataframe=predictions)

    @staticmethod
    def _predict_model(
        identity: pd.DataFrame,
        X: pd.DataFrame,
        key: ProductionModelKey,
        loaded: object,
        *,
        bundle_id: str,
        generation: int,
    ) -> pd.DataFrame:
        adapter = getattr(loaded, "adapter", None)
        if (
            key.family is not ModelFamily.RANKING
            or getattr(adapter, "model_key", None) != key
            or len(identity) != len(X)
            or not identity.index.equals(X.index)
        ):
            raise ArtifactContractError(
                f"Loaded ranking adapter or feature identity differs for {key.name}."
            )
        try:
            score = np.asarray(adapter.predict_score(X), dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                f"Ranking prediction failed for {key.name}."
            ) from error
        if score.shape != (len(X),) or not np.isfinite(score).all():
            raise ArtifactContractError(
                f"Ranking scores must be a finite vector for {key.name}."
            )
        return pd.DataFrame(
            {
                "Date": identity["Date"].to_numpy(copy=True),
                "Symbol": identity["Symbol"].astype(str).to_numpy(copy=True),
                "Horizon": key.horizon,
                "Target": key.target_name,
                "ModelFamily": key.family.value,
                "ChampionBundleId": bundle_id,
                "ChampionGeneration": generation,
                "ModelArtifactId": loaded.reference.reference.artifact_id,
                "RankingScore": score.copy(),
            }
        )

    def _assign_daily_ranks(self, predictions: pd.DataFrame) -> pd.DataFrame:
        if self.config.ranking_tie_method != "score_desc_symbol_asc":
            raise ArtifactContractError("Ranking tie-break policy is unsupported.")
        ranked = predictions.sort_values(
            ["Date", "Horizon", "RankingScore", "Symbol"],
            ascending=[True, True, False, True],
            kind="stable",
            ignore_index=True,
        )
        ranked["DailyRank"] = (
            ranked.groupby(["Date", "Horizon"], sort=False).cumcount() + 1
        ).astype("int64")
        return ranked


__all__ = ["DailyRankingPredictor", "RankingPredictionBatch"]
