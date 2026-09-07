"""Inference-owned quantile prediction and deterministic crossing correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models.contracts import ModelFamily
from src.models.quantile import quantile_label
from src.refit import ProductionModelKey

from .configuration import DailyInferenceConfig
from .contracts import FamilyPredictionResult
from .model_bundle import LoadedChampionModelBundle
from .schema_validation import ValidatedInferenceFeatures


@dataclass(slots=True)
class QuantilePredictionBatch:
    """Run-local long-form quantile predictions plus a lightweight summary."""

    summary: FamilyPredictionResult
    dataframe: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.summary, FamilyPredictionResult):
            raise TypeError("summary must be FamilyPredictionResult.")
        if self.summary.family is not ModelFamily.QUANTILE:
            raise ArtifactContractError("Quantile batch summary has the wrong family.")
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if len(self.dataframe) != self.summary.row_count:
            raise ArtifactContractError(
                "Quantile batch rows differ from its lightweight summary."
            )
        if tuple(self.dataframe.columns) != self.summary.output_columns:
            raise ArtifactContractError(
                "Quantile batch columns differ from its lightweight summary."
            )
        if fingerprint(self.dataframe) != self.summary.prediction_data_fingerprint:
            raise ArtifactContractError(
                "Quantile batch data differs from its lightweight summary."
            )


class DailyQuantilePredictor:
    """Predict every champion quantile model and correct crossed rows."""

    def __init__(self, config: DailyInferenceConfig | None = None) -> None:
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")

    def predict(
        self,
        features: ValidatedInferenceFeatures,
        bundle: LoadedChampionModelBundle,
    ) -> QuantilePredictionBatch:
        """Return raw and inference-corrected Q10/Q50/Q90 predictions."""
        keys = tuple(
            key for key in bundle.expected_keys if key.family is ModelFamily.QUANTILE
        )
        expected_keys = tuple(
            key
            for key in self.config.expected_model_keys()
            if key.family is ModelFamily.QUANTILE
        )
        if keys != expected_keys:
            raise ArtifactContractError(
                "Champion quantile coverage differs from inference configuration."
            )
        if any(key not in bundle.models for key in keys):
            raise ArtifactContractError("A champion quantile model is unavailable.")

        frame = features.dataframe
        parts = tuple(
            self._predict_model(
                frame,
                features.for_model(key),
                key,
                bundle.models[key],
                bundle_id=bundle.pinned.bundle_id,
                generation=bundle.pinned.generation,
            )
            for key in keys
        )
        if not parts:
            raise ArtifactContractError("No quantile predictions were generated.")
        predictions = pd.concat(parts, ignore_index=True, sort=False).sort_values(
            ["Date", "Horizon", "Target", "Symbol"],
            kind="stable",
            ignore_index=True,
        )
        prediction_fingerprint = fingerprint(predictions)
        summary = FamilyPredictionResult(
            family=ModelFamily.QUANTILE,
            trading_date=features.snapshot.trading_date,
            model_keys=keys,
            output_columns=tuple(predictions.columns),
            row_count=len(predictions),
            prediction_data_fingerprint=prediction_fingerprint,
        )
        return QuantilePredictionBatch(summary=summary, dataframe=predictions)

    def _predict_model(
        self,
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
            key.family is not ModelFamily.QUANTILE
            or getattr(adapter, "model_key", None) != key
            or len(identity) != len(X)
            or not identity.index.equals(X.index)
        ):
            raise ArtifactContractError(
                f"Loaded quantile adapter or feature identity differs for {key.name}."
            )
        try:
            prediction = adapter.predict_quantiles(X)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                f"Quantile prediction failed for {key.name}."
            ) from error
        labels = tuple(quantile_label(value) for value in self.config.quantiles)
        raw_frame = getattr(prediction, "raw_values", None)
        if (
            not isinstance(raw_frame, pd.DataFrame)
            or tuple(raw_frame.columns) != labels
            or raw_frame.shape != (len(X), len(labels))
            or not raw_frame.index.equals(X.index)
        ):
            raise ArtifactContractError(
                f"Raw quantile output schema is invalid for {key.name}."
            )
        try:
            raw = raw_frame.to_numpy(dtype=np.float64, copy=True)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                f"Raw quantile output is non-numeric for {key.name}."
            ) from error
        corrected, crossing_corrected = self.correct_crossings(raw)
        result = pd.DataFrame(
            {
                "Date": identity["Date"].to_numpy(copy=True),
                "Symbol": identity["Symbol"].astype(str).to_numpy(copy=True),
                "Horizon": key.horizon,
                "Target": key.target_name,
                "ModelFamily": key.family.value,
                "ChampionBundleId": bundle_id,
                "ChampionGeneration": generation,
                "ModelArtifactId": loaded.reference.reference.artifact_id,
            }
        )
        for index, label in enumerate(labels):
            result[f"Raw{label}"] = raw[:, index]
            result[label] = corrected[:, index]
        result["QuantileCrossingCorrected"] = crossing_corrected
        return result

    def correct_crossings(
        self,
        raw_values: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project each row onto the non-decreasing cone using deterministic PAVA."""
        try:
            raw = np.asarray(raw_values, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Raw quantile values must be numeric."
            ) from error
        if (
            raw.ndim != 2
            or raw.shape[1] != len(self.config.quantiles)
            or not np.isfinite(raw).all()
        ):
            raise ArtifactContractError(
                "Raw quantile values must be a finite rows-by-quantiles matrix."
            )
        if self.config.quantile_crossing_method != "isotonic_projection":
            raise ArtifactContractError("Quantile crossing policy is unsupported.")

        corrected = raw.copy()
        crossing_rows = np.any(np.diff(raw, axis=1) < 0.0, axis=1)
        for row_index in np.flatnonzero(crossing_rows):
            levels: list[float] = []
            weights: list[int] = []
            for raw_value in raw[row_index]:
                levels.append(float(raw_value))
                weights.append(1)
                while len(levels) >= 2 and levels[-2] > levels[-1]:
                    total_weight = weights[-2] + weights[-1]
                    pooled = (
                        levels[-2] * weights[-2] + levels[-1] * weights[-1]
                    ) / total_weight
                    levels[-2:] = [pooled]
                    weights[-2:] = [total_weight]
            corrected[row_index] = np.repeat(levels, weights)
        if not np.isfinite(corrected).all() or (np.diff(corrected, axis=1) < 0.0).any():
            raise ArtifactContractError("Quantile crossing correction failed.")
        return corrected, crossing_rows


__all__ = ["DailyQuantilePredictor", "QuantilePredictionBatch"]
