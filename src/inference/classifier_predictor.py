"""Raw and isotonic-calibrated classifier inference for daily scoring."""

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
class ClassifierPredictionBatch:
    """Run-local classifier predictions plus a lightweight family summary."""

    summary: FamilyPredictionResult
    dataframe: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.summary, FamilyPredictionResult):
            raise TypeError("summary must be FamilyPredictionResult.")
        if self.summary.family is not ModelFamily.CLASSIFICATION:
            raise ArtifactContractError(
                "Classifier batch summary has the wrong family."
            )
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if len(self.dataframe) != self.summary.row_count:
            raise ArtifactContractError(
                "Classifier batch rows differ from its lightweight summary."
            )
        if tuple(self.dataframe.columns) != self.summary.output_columns:
            raise ArtifactContractError(
                "Classifier batch columns differ from its lightweight summary."
            )
        if fingerprint(self.dataframe) != self.summary.prediction_data_fingerprint:
            raise ArtifactContractError(
                "Classifier batch data differs from its lightweight summary."
            )


class DailyClassifierPredictor:
    """Generate raw probabilities and apply each persisted isotonic calibrator."""

    def __init__(self, config: DailyInferenceConfig | None = None) -> None:
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")

    def predict(
        self,
        features: ValidatedInferenceFeatures,
        bundle: LoadedChampionModelBundle,
    ) -> ClassifierPredictionBatch:
        """Predict every configured classifier from one pinned generation."""
        keys = tuple(
            key
            for key in bundle.expected_keys
            if key.family is ModelFamily.CLASSIFICATION
        )
        expected_keys = tuple(
            key
            for key in self.config.expected_model_keys()
            if key.family is ModelFamily.CLASSIFICATION
        )
        if keys != expected_keys:
            raise ArtifactContractError(
                "Champion classifier coverage differs from inference configuration."
            )
        if any(key not in bundle.models for key in keys):
            raise ArtifactContractError("A champion classifier is unavailable.")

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
            raise ArtifactContractError("No classifier predictions were generated.")
        predictions = pd.concat(parts, ignore_index=True, sort=False).sort_values(
            ["Date", "Horizon", "Target", "Symbol"],
            kind="stable",
            ignore_index=True,
        )
        prediction_fingerprint = fingerprint(predictions)
        summary = FamilyPredictionResult(
            family=ModelFamily.CLASSIFICATION,
            trading_date=features.snapshot.trading_date,
            model_keys=keys,
            output_columns=tuple(predictions.columns),
            row_count=len(predictions),
            prediction_data_fingerprint=prediction_fingerprint,
        )
        return ClassifierPredictionBatch(summary=summary, dataframe=predictions)

    @classmethod
    def _predict_model(
        cls,
        identity: pd.DataFrame,
        X: pd.DataFrame,
        key: ProductionModelKey,
        loaded: object,
        *,
        bundle_id: str,
        generation: int,
    ) -> pd.DataFrame:
        adapter = getattr(loaded, "adapter", None)
        classifier = getattr(loaded, "calibrated_classifier", None)
        calibrator = getattr(classifier, "calibrator", None)
        report = getattr(loaded, "report", None)
        if (
            key.family is not ModelFamily.CLASSIFICATION
            or getattr(adapter, "model_key", None) != key
            or getattr(classifier, "adapter", None) is not adapter
            or calibrator is None
            or getattr(calibrator, "model_key_fingerprint", None)
            != key.data_fingerprint
            or getattr(calibrator, "data_fingerprint", None)
            != getattr(report, "calibrator_fingerprint", None)
            or len(identity) != len(X)
            or not identity.index.equals(X.index)
        ):
            raise ArtifactContractError(
                f"Classifier or persisted calibrator lineage differs for {key.name}."
            )
        try:
            raw = cls._probabilities(
                classifier.predict_raw_probability(X),
                rows=len(X),
                name=f"raw probabilities for {key.name}",
            )
            calibrated = cls._probabilities(
                calibrator.predict(raw),
                rows=len(X),
                name=f"calibrated probabilities for {key.name}",
            )
        except ArtifactContractError:
            raise
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                f"Classifier probability generation failed for {key.name}."
            ) from error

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
                "RawProbability": raw,
                "CalibratedProbability": calibrated,
            }
        )

    @staticmethod
    def _probabilities(value: object, *, rows: int, name: str) -> np.ndarray:
        try:
            probabilities = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(f"{name} must be numeric.") from error
        if (
            probabilities.shape != (rows,)
            or not np.isfinite(probabilities).all()
            or ((probabilities < 0.0) | (probabilities > 1.0)).any()
        ):
            raise ArtifactContractError(f"{name} must be a finite vector in [0, 1].")
        return probabilities.copy()


__all__ = ["ClassifierPredictionBatch", "DailyClassifierPredictor"]
