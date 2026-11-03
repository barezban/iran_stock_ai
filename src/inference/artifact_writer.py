"""Date-oriented atomic persistence for daily predictions and decisions."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import pandas as pd

from config.constants import (
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import (
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models.contracts import ModelFamily

from .configuration import (
    DRAWDOWN_CLASSIFICATION_TARGET,
    RETURN_CLASSIFICATION_TARGET,
    DailyInferenceConfig,
)
from .contracts import DailyDecisionResult
from .forecast_assembly import ForecastAssemblyBatch

if TYPE_CHECKING:
    from src.registry import ResolvedChampion


DAILY_INFERENCE_SCHEMA_VERSION = "2"
DAILY_INFERENCE_FORMAT_VERSION = "1"
DAILY_PREDICTION_PAYLOAD = "predictions.joblib"
DAILY_DECISION_PAYLOAD = "decisions.joblib"


def _fsync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _columns(frame: pd.DataFrame) -> tuple[ArtifactColumn, ...]:
    identity = {"Date", "Symbol", "Horizon"}
    lineage = {
        name
        for name in frame.columns
        if name.endswith("ArtifactId")
        or name.endswith("Fingerprint")
        or name.startswith("Champion")
    }
    return tuple(
        ArtifactColumn(
            str(name),
            str(frame[name].dtype),
            bool(frame[name].isna().any()),
            "identity"
            if name in identity
            else "lineage"
            if name in lineage
            else "prediction",
        )
        for name in frame.columns
    )


def _validate_code_version(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("code_version must be non-blank.")
    return value.strip()


def _trading_date(frame: pd.DataFrame) -> pd.Timestamp:
    if not isinstance(frame, pd.DataFrame) or frame.empty or "Date" not in frame:
        raise ArtifactContractError("Daily artifact must contain non-empty Date rows.")
    try:
        dates = pd.to_datetime(frame["Date"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ArtifactContractError("Daily artifact dates are invalid.") from error
    if dates.isna().any() or getattr(dates.dt, "tz", None) is not None:
        raise ArtifactContractError("Daily artifact dates must be timezone-naive.")
    normalized = dates.dt.normalize()
    if not dates.equals(normalized) or normalized.nunique() != 1:
        raise ArtifactContractError(
            "A daily artifact must contain one normalized trading date."
        )
    return pd.Timestamp(normalized.iloc[0])


def _relative_manifest_path(paths: Paths, manifest_path: Path) -> str:
    try:
        return manifest_path.relative_to(Path(paths.data_dir)).as_posix()
    except ValueError as error:
        raise ArtifactContractError(
            "Prediction storage must be located beneath the configured data directory."
        ) from error


@dataclass(frozen=True, slots=True)
class LoadedDailyArtifact:
    """Checksum-verified immutable daily prediction or decision payload."""

    reference: ArtifactReference
    dataframe: pd.DataFrame
    manifest: ArtifactManifest


@dataclass(frozen=True, slots=True)
class _PredictionPublicationLineage:
    """Minimal lineage required to validate and publish a wide forecast."""

    bundle_reference: object
    champion: object
    model_references: tuple[object, ...]
    feature_schemas: tuple[object, ...]
    training_configuration_fingerprint: str
    feature_reference: ArtifactReference
    feature_data_fingerprint: str

    @classmethod
    def from_forecast(
        cls,
        forecast: ForecastAssemblyBatch,
    ) -> _PredictionPublicationLineage:
        resolved = forecast.lineage
        bundle = resolved.bundle
        snapshot = resolved.feature_snapshot
        return cls(
            bundle_reference=bundle.bundle_reference,
            champion=bundle.champion,
            model_references=tuple(bundle.model_references),
            feature_schemas=tuple(bundle.feature_schemas),
            training_configuration_fingerprint=bundle.configuration_fingerprint,
            feature_reference=snapshot.feature_reference,
            feature_data_fingerprint=snapshot.feature_data_fingerprint,
        )

    @classmethod
    def from_resolved_champion(
        cls,
        champion: ResolvedChampion,
        feature_reference: ArtifactReference,
        feature_data_fingerprint: str,
    ) -> _PredictionPublicationLineage:
        bundle = champion.bundle.bundle
        return cls(
            bundle_reference=champion.bundle.reference,
            champion=champion.champion,
            model_references=tuple(bundle.model_references),
            feature_schemas=tuple(bundle.feature_schemas),
            training_configuration_fingerprint=bundle.configuration_fingerprint,
            feature_reference=feature_reference,
            feature_data_fingerprint=feature_data_fingerprint,
        )

    @property
    def bundle_id(self) -> str:
        return self.bundle_reference.reference.artifact_id

    @property
    def bundle_fingerprint(self) -> str:
        return self.bundle_reference.bundle_fingerprint

    @property
    def event_reference(self) -> ArtifactReference:
        return self.champion.event_reference

    @property
    def generation(self) -> int:
        return self.champion.generation

    @property
    def expected_keys(self) -> tuple[object, ...]:
        return tuple(self.bundle_reference.key.required_model_keys)


class _AtomicDateArtifactStore:
    """Publish an immutable generation without exposing an incomplete directory."""

    def __init__(self, paths: Paths, subdirectory: str) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.prediction_data_dir) / subdirectory

    def publish(
        self,
        frame: pd.DataFrame,
        *,
        trading_date: pd.Timestamp,
        name: str,
        payload_name: str,
        schema_version: str,
        configuration_fingerprint: str,
        code_version: str,
        sources: tuple[ArtifactReference, ...],
        attributes: dict[str, object],
        producer: str,
    ) -> ArtifactReference:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("artifact frame must be a non-empty DataFrame.")
        code_version = _validate_code_version(code_version)
        date_label = trading_date.date().isoformat()
        staging_root = self.root / ".staging"
        locks_root = self.root / ".locks"
        staging_root.mkdir(parents=True, exist_ok=True)
        locks_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f"{date_label}-", dir=staging_root))
        try:
            payload_path = temporary / payload_name
            joblib.dump(frame, payload_path)
            _fsync_file(payload_path)
            partition = ArtifactPartition(
                relative_path=payload_name,
                sha256=sha256_file(payload_path),
                size_bytes=payload_path.stat().st_size,
                rows=len(frame),
            )
            manifest = ArtifactManifest.create(
                stage=ArtifactStage.PREDICTIONS,
                name=name,
                schema_version=schema_version,
                storage_format="joblib",
                format_version=DAILY_INFERENCE_FORMAT_VERSION,
                producer=producer,
                configuration_fingerprint=configuration_fingerprint,
                data_fingerprint=fingerprint(frame),
                code_version=code_version,
                source_artifacts=sources,
                columns=_columns(frame),
                partitions=(partition,),
                rows=len(frame),
                attributes=attributes,
            )
            # The manifest is written last and only after the payload is durable.
            temporary_manifest = temporary / "manifest.json"
            temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
            _fsync_file(temporary_manifest)
            _fsync_directory(temporary)

            date_root = self.root / date_label
            final_directory = date_root / manifest.artifact_id
            with self._lock(locks_root / f"{date_label}.lock"):
                date_root.mkdir(parents=True, exist_ok=True)
                if final_directory.exists():
                    existing_path = final_directory / "manifest.json"
                    existing = ArtifactManifest.from_json(
                        existing_path.read_text(encoding="utf-8")
                    )
                    if existing.artifact_id != manifest.artifact_id:
                        raise ArtifactContractError(
                            "Existing daily generation has a conflicting identity."
                        )
                    existing.verify_partitions(final_directory)
                else:
                    os.replace(temporary, final_directory)
                    _fsync_directory(date_root)
                    _fsync_directory(self.root)
            manifest_path = final_directory / "manifest.json"
            return manifest.reference(
                manifest_path=_relative_manifest_path(self.paths, manifest_path),
                manifest_sha256=sha256_file(manifest_path),
            )
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    @staticmethod
    @contextmanager
    def _lock(lock_path: Path):
        with lock_path.open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class DailyPredictionArtifactWriter:
    """Atomically publish one complete wide forecast under its trading date."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: DailyInferenceConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")
        self._store = _AtomicDateArtifactStore(paths, "daily")

    def write(
        self,
        frame: pd.DataFrame,
        champion: ResolvedChampion,
        feature_reference: ArtifactReference,
        *,
        code_version: str,
    ) -> ArtifactReference:
        """Compatibility API for callers holding a resolved registry champion."""
        feature_data_fingerprint = ""
        if (
            isinstance(frame, pd.DataFrame)
            and not frame.empty
            and "FeatureDataFingerprint" in frame
        ):
            feature_data_fingerprint = str(frame["FeatureDataFingerprint"].iloc[0])
        lineage = _PredictionPublicationLineage.from_resolved_champion(
            champion,
            feature_reference,
            feature_data_fingerprint,
        )
        return self._publish(frame, lineage, code_version=code_version)

    def publish(
        self,
        forecast: ForecastAssemblyBatch,
        *,
        code_version: str,
    ) -> ArtifactReference:
        """Publish a validated assembled forecast using only its pinned lineage."""
        if not isinstance(forecast, ForecastAssemblyBatch):
            raise TypeError("forecast must be ForecastAssemblyBatch.")
        if (
            fingerprint(forecast.dataframe)
            != forecast.summary.forecast_data_fingerprint
        ):
            raise ArtifactContractError(
                "Assembled forecast changed before publication."
            )
        lineage = _PredictionPublicationLineage.from_forecast(forecast)
        return self._publish(forecast.dataframe, lineage, code_version=code_version)

    def _publish(
        self,
        frame: pd.DataFrame,
        lineage: _PredictionPublicationLineage,
        *,
        code_version: str,
    ) -> ArtifactReference:
        date = self._validate_forecast(frame, lineage)
        model_references = lineage.model_references
        feature_schemas = lineage.feature_schemas
        feature_reference = lineage.feature_reference
        attributes: dict[str, object] = {
            "artifact_kind": "daily_champion_predictions",
            "champion_bundle_id": lineage.bundle_id,
            "champion_bundle_fingerprint": lineage.bundle_fingerprint,
            "champion_event_id": lineage.event_reference.artifact_id,
            "champion_generation": lineage.generation,
            "feature_artifact_id": feature_reference.artifact_id,
            "feature_manifest_path": feature_reference.manifest_path,
            "feature_manifest_sha256": feature_reference.manifest_sha256,
            "feature_schema_version": feature_reference.schema_version,
            "feature_data_fingerprint": lineage.feature_data_fingerprint,
            "selected_trading_date": date.date().isoformat(),
            "inference_date": date.date().isoformat(),
            "output_schema_version": self.config.output.schema_version,
            "inference_configuration_fingerprint": self.config.configuration_fingerprint,
            "training_configuration_fingerprint": lineage.training_configuration_fingerprint,
            "row_count": len(frame),
            "symbol_count": frame["Symbol"].nunique(),
            "horizon_count": frame["Horizon"].nunique(),
            "model_count": len(model_references),
            "feature_schema_count": len(feature_schemas),
        }
        references_by_key = {value.key: value for value in model_references}
        schemas_by_key = {value.key: value for value in feature_schemas}
        for key in self.config.expected_model_keys():
            attributes[f"model_artifact_id:{key.name}"] = references_by_key[
                key
            ].reference.artifact_id
            attributes[f"feature_schema_fingerprint:{key.name}"] = schemas_by_key[
                key
            ].data_fingerprint
        sources = _unique_sources(
            (
                lineage.event_reference,
                lineage.bundle_reference.reference,
                feature_reference,
                *(value.reference for value in model_references),
            )
        )
        return self._store.publish(
            frame,
            trading_date=date,
            name=f"daily_champion_predictions:{date.date().isoformat()}",
            payload_name=DAILY_PREDICTION_PAYLOAD,
            schema_version=self.config.output.schema_version,
            configuration_fingerprint=self.config.configuration_fingerprint,
            code_version=code_version,
            sources=sources,
            attributes=attributes,
            producer=type(self).__name__,
        )

    def _validate_forecast(
        self,
        frame: pd.DataFrame,
        lineage: _PredictionPublicationLineage,
    ) -> pd.Timestamp:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ArtifactContractError("Daily forecast must be a non-empty DataFrame.")
        if tuple(frame.columns) != self.config.output.columns:
            raise ArtifactContractError(
                "Daily forecast columns differ from the configured output schema."
            )
        if (
            not isinstance(lineage.feature_reference, ArtifactReference)
            or lineage.feature_reference.stage is not ArtifactStage.FEATURES
        ):
            raise ArtifactContractError(
                "feature_reference must identify a feature artifact."
            )
        date = _trading_date(frame)
        if frame.duplicated(["Date", "Symbol", "Horizon"]).any():
            raise ArtifactContractError("Daily forecast identities must be unique.")
        expected_keys = self.config.expected_model_keys()
        if lineage.expected_keys != expected_keys:
            raise ArtifactContractError(
                "Champion model coverage differs from inference configuration."
            )
        expected_horizons = self.config.horizons
        observed_horizons = tuple(sorted(frame["Horizon"].unique()))
        symbols_by_horizon = tuple(
            tuple(sorted(frame.loc[frame["Horizon"] == horizon, "Symbol"].astype(str)))
            for horizon in expected_horizons
        )
        if (
            observed_horizons != expected_horizons
            or not symbols_by_horizon
            or any(symbols != symbols_by_horizon[0] for symbols in symbols_by_horizon)
            or len(frame) != len(symbols_by_horizon[0]) * len(expected_horizons)
        ):
            raise ArtifactContractError(
                "Daily forecast must completely cover every symbol and horizon."
            )
        self._validate_common_lineage(frame, lineage)
        self._validate_model_lineage(frame, lineage)
        return date

    def _validate_common_lineage(
        self,
        frame: pd.DataFrame,
        lineage: _PredictionPublicationLineage,
    ) -> None:
        expected = {
            "ChampionBundleId": lineage.bundle_id,
            "ChampionGeneration": lineage.generation,
            "ChampionEventId": lineage.event_reference.artifact_id,
            "FeatureArtifactId": lineage.feature_reference.artifact_id,
            "FeatureDataFingerprint": lineage.feature_data_fingerprint,
            "InferenceConfigurationFingerprint": self.config.configuration_fingerprint,
        }
        for column, value in expected.items():
            if set(frame[column]) != {value}:
                raise ArtifactContractError(
                    f"Every forecast row must contain the expected {column}."
                )
        if not _is_sha256(lineage.feature_data_fingerprint):
            raise ArtifactContractError(
                "Every forecast row must contain one feature data fingerprint."
            )

    def _validate_model_lineage(
        self,
        frame: pd.DataFrame,
        lineage: _PredictionPublicationLineage,
    ) -> None:
        references = {value.key: value for value in lineage.model_references}
        schemas = {value.key: value for value in lineage.feature_schemas}
        expected_keys = self.config.expected_model_keys()
        if (
            tuple(sorted(references)) != expected_keys
            or tuple(sorted(schemas)) != expected_keys
        ):
            raise ArtifactContractError(
                "Champion model and schema lineage is incomplete."
            )
        for key in expected_keys:
            model_column, schema_column = _lineage_columns(key)
            rows = frame["Horizon"] == key.horizon
            if set(frame.loc[rows, model_column].astype(str)) != {
                references[key].reference.artifact_id
            } or set(frame.loc[rows, schema_column].astype(str)) != {
                schemas[key].data_fingerprint
            }:
                raise ArtifactContractError(
                    f"Daily forecast model lineage differs for {key.name}."
                )


class DailyDecisionArtifactWriter:
    """Persist downstream decisions while preserving exact champion lineage."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self._store = _AtomicDateArtifactStore(paths, "decisions")

    def write(
        self,
        frame: pd.DataFrame,
        prediction_reference: ArtifactReference,
        champion: ResolvedChampion,
        *,
        code_version: str,
    ) -> DailyDecisionResult:
        prediction = DailyPredictionArtifactReader(self.paths).read(
            prediction_reference
        )
        bundle_id = champion.bundle.reference.reference.artifact_id
        generation = champion.champion.generation
        if (
            prediction.manifest.attributes.get("champion_bundle_id") != bundle_id
            or prediction.manifest.attributes.get("champion_generation") != generation
            or prediction.manifest.attributes.get("champion_event_id")
            != champion.champion.event_reference.artifact_id
        ):
            raise ArtifactContractError(
                "Decision champion differs from its source prediction run."
            )
        self._validate_decision_columns(frame, bundle_id, generation)
        date = _trading_date(frame)
        reference = self._store.publish(
            frame,
            trading_date=date,
            name=f"daily_champion_decisions:{date.date().isoformat()}",
            payload_name=DAILY_DECISION_PAYLOAD,
            schema_version=DAILY_INFERENCE_SCHEMA_VERSION,
            configuration_fingerprint=prediction.manifest.configuration_fingerprint,
            code_version=code_version,
            sources=_unique_sources(
                (
                    prediction_reference,
                    champion.champion.event_reference,
                    champion.bundle.reference.reference,
                )
            ),
            attributes={
                "artifact_kind": "daily_champion_decisions",
                "champion_bundle_id": bundle_id,
                "champion_bundle_fingerprint": champion.bundle.reference.bundle_fingerprint,
                "champion_event_id": champion.champion.event_reference.artifact_id,
                "champion_generation": generation,
                "prediction_artifact_id": prediction_reference.artifact_id,
                "selected_trading_date": date.date().isoformat(),
                "inference_date": date.date().isoformat(),
                "row_count": len(frame),
                "symbol_count": frame["Symbol"].nunique(),
            },
            producer=type(self).__name__,
        )
        return DailyDecisionResult(
            reference, prediction_reference, bundle_id, generation, len(frame)
        )

    @staticmethod
    def _validate_decision_columns(
        frame: pd.DataFrame, bundle_id: str, generation: int
    ) -> None:
        required = {"Date", "Symbol", "ChampionBundleId", "ChampionGeneration"}
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or not required.issubset(frame.columns)
        ):
            raise ArtifactContractError(
                "Daily decisions lack required champion identity columns."
            )
        if set(frame["ChampionBundleId"].astype(str)) != {bundle_id}:
            raise ArtifactContractError(
                "Every decision must identify the pinned champion bundle."
            )
        if set(frame["ChampionGeneration"].astype(int)) != {generation}:
            raise ArtifactContractError(
                "Every decision must identify the pinned champion generation."
            )


class DailyPredictionArtifactReader:
    """Load an explicit immutable daily artifact without resolving latest state."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths

    def read(self, reference: ArtifactReference) -> LoadedDailyArtifact:
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.PREDICTIONS
        ):
            raise TypeError("reference must identify a prediction artifact.")
        manifest = reference.load(Path(self.paths.data_dir), verify_partitions=True)
        kind = manifest.attributes.get("artifact_kind")
        payload_name = (
            DAILY_PREDICTION_PAYLOAD
            if kind == "daily_champion_predictions"
            else DAILY_DECISION_PAYLOAD
        )
        if (
            kind not in {"daily_champion_predictions", "daily_champion_decisions"}
            or manifest.schema_version != DAILY_INFERENCE_SCHEMA_VERSION
            or manifest.format_version != DAILY_INFERENCE_FORMAT_VERSION
            or manifest.storage_format != "joblib"
            or {value.relative_path for value in manifest.partitions} != {payload_name}
            or not isinstance(manifest.attributes.get("champion_bundle_id"), str)
            or manifest.attributes.get("row_count") != manifest.rows
        ):
            raise ArtifactContractError(
                "Reference is not a supported daily champion artifact."
            )
        manifest_path = reference.resolve(Path(self.paths.data_dir))
        expected_date = str(manifest.attributes.get("selected_trading_date", ""))
        if (
            manifest_path.name != "manifest.json"
            or manifest_path.parent.name != reference.artifact_id
            or manifest_path.parent.parent.name != expected_date
        ):
            raise ArtifactContractError(
                "Daily artifact is not stored under its date and artifact ID."
            )
        frame = joblib.load(manifest_path.parent / payload_name)
        if (
            not isinstance(frame, pd.DataFrame)
            or len(frame) != manifest.rows
            or fingerprint(frame) != manifest.data_fingerprint
            or _columns(frame) != manifest.columns
            or _trading_date(frame).date().isoformat() != expected_date
        ):
            raise ArtifactContractError("Daily artifact payload validation failed.")
        bundle_id = str(manifest.attributes["champion_bundle_id"])
        generation = int(manifest.attributes["champion_generation"])
        if kind == "daily_champion_predictions":
            required = {
                "Date",
                "Symbol",
                "Horizon",
                "ChampionBundleId",
                "ChampionGeneration",
            }
            if not required.issubset(frame.columns):
                raise ArtifactContractError(
                    "Daily forecast identity columns are missing."
                )
            if set(frame["ChampionBundleId"].astype(str)) != {bundle_id} or set(
                frame["ChampionGeneration"].astype(int)
            ) != {generation}:
                raise ArtifactContractError(
                    "Daily forecast champion lineage is inconsistent."
                )
        else:
            DailyDecisionArtifactWriter._validate_decision_columns(
                frame, bundle_id, generation
            )
        return LoadedDailyArtifact(reference, frame, manifest)


def _lineage_columns(key: object) -> tuple[str, str]:
    if key.family is ModelFamily.QUANTILE:
        prefixes = {
            TARGET_MAX_RETURN: "MaximumReturn",
            TARGET_MAX_DRAWDOWN: "MaximumDrawdown",
            TARGET_TIME_TO_PEAK: "TimeToPeak",
        }
    elif key.family is ModelFamily.CLASSIFICATION:
        prefixes = {
            RETURN_CLASSIFICATION_TARGET: "ReturnClassifier",
            DRAWDOWN_CLASSIFICATION_TARGET: "DrawdownClassifier",
        }
    elif key.family is ModelFamily.RANKING:
        prefixes = {TARGET_RELEVANCE: "Ranking"}
    else:
        prefixes = {}
    try:
        prefix = prefixes[key.target_name]
    except (AttributeError, KeyError) as error:
        raise ArtifactContractError(
            "Unsupported production model lineage key."
        ) from error
    return f"{prefix}ModelArtifactId", f"{prefix}FeatureSchemaFingerprint"


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _unique_sources(
    values: tuple[ArtifactReference, ...],
) -> tuple[ArtifactReference, ...]:
    result: dict[str, ArtifactReference] = {}
    for value in values:
        existing = result.setdefault(value.artifact_id, value)
        if existing != value:
            raise ArtifactContractError(
                "Artifact lineage contains conflicting references."
            )
    return tuple(sorted(result.values(), key=lambda value: value.artifact_id))


__all__ = [
    "DAILY_DECISION_PAYLOAD",
    "DAILY_INFERENCE_FORMAT_VERSION",
    "DAILY_INFERENCE_SCHEMA_VERSION",
    "DAILY_PREDICTION_PAYLOAD",
    "DailyDecisionArtifactWriter",
    "DailyPredictionArtifactReader",
    "DailyPredictionArtifactWriter",
    "LoadedDailyArtifact",
]
