"""Explicit, checksum-verified daily-prediction input for portfolio construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_dtype, is_integer_dtype
from pandas.api.types import is_numeric_dtype

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.inference.artifact_writer import DailyPredictionArtifactReader, LoadedDailyArtifact
from src.inference.configuration import DailyInferenceConfig
from src.refit import ProductionModelKey

from .configuration import PortfolioConfig
from .contracts import (
    PortfolioDecisionRequest,
    PortfolioLineage,
)


class _PredictionReader(Protocol):
    def read(self, reference: ArtifactReference) -> LoadedDailyArtifact: ...


def _sha256(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ArtifactContractError(f"{name} must be a lowercase SHA-256 digest.")
    return value


def _positive_integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ArtifactContractError(f"{name} must be a positive integer.")
    return value


def _model_lineage_columns(
    key: ProductionModelKey,
    config: DailyInferenceConfig,
) -> tuple[str, str]:
    try:
        prefix = config.lineage_prefix(key)
    except (TypeError, ValueError) as error:
        raise ArtifactContractError(
            f"Unsupported prediction model lineage key: {key.name}."
        ) from error
    return f"{prefix}ModelArtifactId", f"{prefix}FeatureSchemaFingerprint"


@dataclass(slots=True)
class ValidatedPortfolioPredictionInput:
    """Run-local prediction frame paired with immutable validated lineage."""

    request: PortfolioDecisionRequest
    lineage: PortfolioLineage
    dataframe: pd.DataFrame
    symbols: tuple[str, ...]
    horizons: tuple[int, ...]
    validation_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.request, PortfolioDecisionRequest):
            raise TypeError("request must be PortfolioDecisionRequest.")
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        if self.request.prediction_reference != self.lineage.prediction_reference:
            raise ArtifactContractError(
                "Validated lineage differs from the requested prediction artifact."
            )
        if not isinstance(self.dataframe, pd.DataFrame) or self.dataframe.empty:
            raise TypeError("dataframe must be a non-empty pandas DataFrame.")
        symbols = tuple(self.symbols)
        horizons = tuple(self.horizons)
        if not symbols or tuple(sorted(set(symbols))) != symbols:
            raise ValueError("symbols must be unique, non-empty and sorted.")
        if (
            not horizons
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in horizons
            )
            or tuple(sorted(set(horizons))) != horizons
        ):
            raise ValueError("horizons must be unique, positive and increasing.")
        observed_symbols = tuple(sorted(self.dataframe["Symbol"].astype(str).unique()))
        observed_horizons = tuple(
            sorted(int(value) for value in self.dataframe["Horizon"].unique())
        )
        if observed_symbols != symbols or observed_horizons != horizons:
            raise ArtifactContractError(
                "Validated prediction coverage differs from its summary."
            )
        if fingerprint(self.dataframe) != self.lineage.prediction_data_fingerprint:
            raise ArtifactContractError(
                "Validated predictions changed after checksum verification."
            )
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(
            self,
            "validation_fingerprint",
            fingerprint(
                {
                    "request": self.request.data_fingerprint,
                    "lineage": self.lineage.data_fingerprint,
                    "symbols": symbols,
                    "horizons": horizons,
                    "rows": len(self.dataframe),
                }
            ),
        )

    @property
    def trading_date(self) -> pd.Timestamp:
        return self.lineage.trading_date


class PortfolioPredictionInputValidator:
    """Load and validate exactly the prediction generation named by a request.

    This class deliberately has no method for discovering ``LATEST.json`` or a
    date directory. The caller must supply an immutable ``ArtifactReference``.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: PortfolioConfig | None = None,
        inference_config: DailyInferenceConfig | None = None,
        prediction_reader: _PredictionReader | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or PortfolioConfig()
        self.inference_config = inference_config or DailyInferenceConfig.from_target_config(
            self.config.target_config
        )
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")
        if not isinstance(self.inference_config, DailyInferenceConfig):
            raise TypeError("inference_config must be DailyInferenceConfig.")
        if (
            self.inference_config.horizons != self.config.horizons
            or self.inference_config.target_schema_version
            != self.config.target_schema_version
            or self.inference_config.return_threshold
            != self.config.return_threshold
            or self.inference_config.maximum_drawdown_threshold
            != self.config.maximum_drawdown_threshold
        ):
            raise ValueError(
                "Portfolio and inference configurations must use identical target "
                "schema, thresholds, and horizons."
            )
        self.prediction_reader = prediction_reader or DailyPredictionArtifactReader(
            paths
        )

    def read(
        self,
        request: PortfolioDecisionRequest,
    ) -> ValidatedPortfolioPredictionInput:
        """Read only ``request.prediction_reference`` and fail closed on drift."""
        if not isinstance(request, PortfolioDecisionRequest):
            raise TypeError("request must be PortfolioDecisionRequest.")
        if request.position_count > self.config.candidate_selection.top_k:
            raise ArtifactContractError(
                "Requested position_count cannot exceed the configured top_k."
            )
        reference = request.prediction_reference
        self._validate_explicit_location(reference)
        loaded = self.prediction_reader.read(reference)
        if loaded.reference != reference:
            raise ArtifactContractError(
                "Prediction reader returned a different artifact generation."
            )
        frame = loaded.dataframe
        manifest = loaded.manifest
        if manifest.attributes.get("artifact_kind") != "daily_champion_predictions":
            raise ArtifactContractError(
                "Portfolio construction requires a daily prediction artifact."
            )
        if tuple(frame.columns) != self.inference_config.output.columns:
            raise ArtifactContractError(
                "Prediction columns differ from the exact daily inference schema."
            )
        assert self.inference_config.output is not None
        if (
            manifest.schema_version != self.inference_config.output.schema_version
            or manifest.attributes.get("output_schema_version")
            != self.inference_config.output.schema_version
        ):
            raise ArtifactContractError(
                "Prediction schema version is unsupported by portfolio construction."
            )
        if (
            manifest.attributes.get("inference_configuration_fingerprint")
            != manifest.configuration_fingerprint
            or manifest.configuration_fingerprint
            != self.inference_config.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Prediction inference-configuration lineage is inconsistent."
            )

        self._validate_column_types_and_values(frame)
        date, symbols = self._validate_identity_and_coverage(frame, manifest.attributes)
        common = self._validate_common_lineage(frame, manifest.attributes)
        model_ids = self._validate_model_lineage(frame, manifest.attributes)
        self._validate_source_lineage(
            loaded,
            feature_artifact_id=common[3],
            bundle_id=common[0],
            event_id=common[2],
            model_ids=model_ids,
        )
        feature_reference = self._source_reference(
            loaded,
            artifact_id=common[3],
            stage=ArtifactStage.FEATURES,
        )
        if (
            manifest.attributes.get("feature_manifest_path")
            != feature_reference.manifest_path
            or manifest.attributes.get("feature_manifest_sha256")
            != feature_reference.manifest_sha256
            or manifest.attributes.get("feature_schema_version")
            != feature_reference.schema_version
        ):
            raise ArtifactContractError(
                "Prediction feature reference differs from manifest lineage."
            )
        lineage = PortfolioLineage(
            trading_date=date,
            prediction_reference=reference,
            prediction_data_fingerprint=manifest.data_fingerprint,
            feature_reference=feature_reference,
            feature_data_fingerprint=common[4],
            champion_bundle_id=common[0],
            champion_generation=common[1],
            champion_event_id=common[2],
            holdings_snapshot_id=request.holdings.snapshot_id,
            holdings_data_fingerprint=request.holdings.data_fingerprint,
            configuration_fingerprint=self.config.configuration_fingerprint,
            output_schema_fingerprint=self.config.output_schema_fingerprint,
            requested_position_count=request.position_count,
            target_schema_version=self.config.target_schema_version,
        )
        return ValidatedPortfolioPredictionInput(
            request=request,
            lineage=lineage,
            dataframe=frame,
            symbols=symbols,
            horizons=self.config.horizons,
        )

    def _validate_column_types_and_values(self, frame: pd.DataFrame) -> None:
        if not is_datetime64_dtype(frame["Date"].dtype):
            raise ArtifactContractError("Prediction Date must use a datetime dtype.")
        if not is_integer_dtype(frame["Horizon"].dtype):
            raise ArtifactContractError("Prediction Horizon must use an integer dtype.")
        if not is_integer_dtype(frame["DailyRank"].dtype):
            raise ArtifactContractError("Prediction DailyRank must use an integer dtype.")
        if (frame["DailyRank"] <= 0).any():
            raise ArtifactContractError("Prediction DailyRank must be positive.")
        crossing_columns = tuple(
            name
            for name in self.inference_config.output.prediction_columns
            if name.endswith("QuantileCrossingCorrected")
        )
        if any(not is_bool_dtype(frame[name].dtype) for name in crossing_columns):
            raise ArtifactContractError(
                "Quantile-crossing indicators must use boolean dtypes."
            )
        numeric_columns = tuple(
            name
            for name in self.inference_config.output.prediction_columns
            if name not in crossing_columns
        )
        for name in numeric_columns:
            if not is_numeric_dtype(frame[name].dtype) or is_bool_dtype(
                frame[name].dtype
            ):
                raise ArtifactContractError(
                    f"Prediction column {name!r} must use a numeric dtype."
                )
            try:
                finite = np.isfinite(frame[name].to_numpy(dtype=np.float64))
            except (TypeError, ValueError, OverflowError) as error:
                raise ArtifactContractError(
                    f"Prediction column {name!r} must contain finite numbers."
                ) from error
            if not finite.all():
                raise ArtifactContractError(
                    f"Prediction column {name!r} must contain finite numbers."
                )
        probability_columns = tuple(
            name for name in numeric_columns if name.endswith("Probability")
        )
        if any(
            ((frame[name] < 0.0) | (frame[name] > 1.0)).any()
            for name in probability_columns
        ):
            raise ArtifactContractError(
                "Prediction probabilities must remain within [0, 1]."
            )

    def _validate_explicit_location(self, reference: ArtifactReference) -> None:
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.PREDICTIONS
        ):
            raise ArtifactContractError(
                "An explicit prediction artifact reference is required."
            )
        manifest_path = reference.resolve(Path(self.paths.data_dir))
        expected_root = Path(self.paths.prediction_data_dir) / "daily"
        if expected_root != manifest_path and expected_root not in manifest_path.parents:
            raise ArtifactContractError(
                "Prediction reference is outside the daily prediction store."
            )
        if manifest_path.name != "manifest.json":
            raise ArtifactContractError(
                "Prediction reference must point to an immutable manifest.json."
            )

    def _validate_identity_and_coverage(
        self,
        frame: pd.DataFrame,
        attributes: Mapping[str, object],
    ) -> tuple[pd.Timestamp, tuple[str, ...]]:
        if frame.empty or frame.duplicated(["Date", "Symbol", "Horizon"]).any():
            raise ArtifactContractError(
                "Prediction identities must be non-empty and unique."
            )
        try:
            dates = pd.to_datetime(frame["Date"], errors="raise")
        except (TypeError, ValueError) as error:
            raise ArtifactContractError("Prediction dates are invalid.") from error
        if (
            dates.isna().any()
            or dates.dt.tz is not None
            or not dates.equals(dates.dt.normalize())
            or dates.nunique() != 1
        ):
            raise ArtifactContractError(
                "Predictions must contain one timezone-naive normalized trading date."
            )
        date = pd.Timestamp(dates.iloc[0])
        selected_date = str(attributes.get("selected_trading_date", ""))
        inference_date = str(attributes.get("inference_date", ""))
        expected_date = date.date().isoformat()
        if selected_date != expected_date or inference_date != expected_date:
            raise ArtifactContractError(
                "Prediction trading date differs from its manifest lineage."
            )

        try:
            horizons = tuple(sorted(int(value) for value in frame["Horizon"].unique()))
        except (TypeError, ValueError, OverflowError) as error:
            raise ArtifactContractError("Prediction horizons are invalid.") from error
        if horizons != self.config.horizons or any(
            float(value) != int(value) for value in frame["Horizon"]
        ):
            raise ArtifactContractError(
                "Prediction horizon coverage differs from portfolio configuration."
            )
        symbol_series = frame["Symbol"]
        if symbol_series.isna().any() or any(
            not isinstance(value, str) or not value.strip() for value in symbol_series
        ):
            raise ArtifactContractError("Prediction symbols must be non-blank strings.")
        symbols_by_horizon = tuple(
            tuple(
                sorted(
                    frame.loc[frame["Horizon"] == horizon, "Symbol"].astype(str)
                )
            )
            for horizon in horizons
        )
        if not symbols_by_horizon or any(
            values != symbols_by_horizon[0] for values in symbols_by_horizon
        ):
            raise ArtifactContractError(
                "Every prediction horizon must cover the same symbol universe."
            )
        symbols = symbols_by_horizon[0]
        expected_rows = len(symbols) * len(horizons)
        expected_counts = {
            "row_count": expected_rows,
            "symbol_count": len(symbols),
            "horizon_count": len(horizons),
        }
        if len(frame) != expected_rows or any(
            attributes.get(name) != value for name, value in expected_counts.items()
        ):
            raise ArtifactContractError(
                "Prediction manifest counts differ from complete horizon coverage."
            )
        return date, symbols

    def _validate_common_lineage(
        self,
        frame: pd.DataFrame,
        attributes: Mapping[str, object],
    ) -> tuple[str, int, str, str, str]:
        bundle_id = _sha256(
            attributes.get("champion_bundle_id"),
            "champion_bundle_id",
        )
        _sha256(
            attributes.get("champion_bundle_fingerprint"),
            "champion_bundle_fingerprint",
        )
        event_id = _sha256(
            attributes.get("champion_event_id"),
            "champion_event_id",
        )
        feature_id = _sha256(
            attributes.get("feature_artifact_id"),
            "feature_artifact_id",
        )
        feature_data = _sha256(
            attributes.get("feature_data_fingerprint"),
            "feature_data_fingerprint",
        )
        generation = _positive_integer(
            attributes.get("champion_generation"),
            "champion_generation",
        )
        inference_configuration = _sha256(
            attributes.get("inference_configuration_fingerprint"),
            "inference_configuration_fingerprint",
        )
        _sha256(
            attributes.get("training_configuration_fingerprint"),
            "training_configuration_fingerprint",
        )
        expected = {
            "ChampionBundleId": bundle_id,
            "ChampionGeneration": generation,
            "ChampionEventId": event_id,
            "FeatureArtifactId": feature_id,
            "FeatureDataFingerprint": feature_data,
            "InferenceConfigurationFingerprint": inference_configuration,
        }
        for column, value in expected.items():
            if set(frame[column]) != {value}:
                raise ArtifactContractError(
                    f"Prediction rows differ from manifest lineage in {column}."
                )
        return bundle_id, generation, event_id, feature_id, feature_data

    def _validate_model_lineage(
        self,
        frame: pd.DataFrame,
        attributes: Mapping[str, object],
    ) -> tuple[str, ...]:
        expected_keys = self.inference_config.expected_model_keys()
        expected_count = len(expected_keys)
        if (
            attributes.get("model_count") != expected_count
            or attributes.get("feature_schema_count") != expected_count
        ):
            raise ArtifactContractError(
                "Prediction manifest does not declare exact model coverage."
            )
        model_ids: list[str] = []
        for key in expected_keys:
            model_column, schema_column = _model_lineage_columns(
                key,
                self.inference_config,
            )
            model_id = _sha256(
                attributes.get(f"model_artifact_id:{key.name}"),
                f"model_artifact_id:{key.name}",
            )
            schema_fingerprint = _sha256(
                attributes.get(f"feature_schema_fingerprint:{key.name}"),
                f"feature_schema_fingerprint:{key.name}",
            )
            rows = frame["Horizon"] == key.horizon
            if not rows.any() or set(frame.loc[rows, model_column]) != {model_id}:
                raise ArtifactContractError(
                    f"Prediction model lineage is incomplete for {key.name}."
                )
            if set(frame.loc[rows, schema_column]) != {schema_fingerprint}:
                raise ArtifactContractError(
                    f"Prediction feature-schema lineage is incomplete for {key.name}."
                )
            model_ids.append(model_id)
        if len(model_ids) != len(set(model_ids)):
            raise ArtifactContractError(
                "Each required model must have a distinct artifact identity."
            )
        return tuple(model_ids)

    @staticmethod
    def _validate_source_lineage(
        loaded: LoadedDailyArtifact,
        *,
        feature_artifact_id: str,
        bundle_id: str,
        event_id: str,
        model_ids: tuple[str, ...],
    ) -> None:
        expected_ids = {feature_artifact_id, bundle_id, event_id, *model_ids}
        observed_ids = {value.artifact_id for value in loaded.manifest.source_artifacts}
        if observed_ids != expected_ids:
            raise ArtifactContractError(
                "Prediction source artifacts differ from exact champion lineage."
            )
        model_lineage_ids = {bundle_id, event_id, *model_ids}
        if any(
            value.stage is not ArtifactStage.MODELS
            for value in loaded.manifest.source_artifacts
            if value.artifact_id in model_lineage_ids
        ):
            raise ArtifactContractError(
                "Champion bundle, event and model sources must be model artifacts."
            )

    @staticmethod
    def _source_reference(
        loaded: LoadedDailyArtifact,
        *,
        artifact_id: str,
        stage: ArtifactStage,
    ) -> ArtifactReference:
        matches = tuple(
            value
            for value in loaded.manifest.source_artifacts
            if value.artifact_id == artifact_id and value.stage is stage
        )
        if len(matches) != 1:
            raise ArtifactContractError(
                "Prediction manifest lacks its exact feature artifact reference."
            )
        return matches[0]


__all__ = [
    "PortfolioPredictionInputValidator",
    "ValidatedPortfolioPredictionInput",
]
