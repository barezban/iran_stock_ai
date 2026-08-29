"""Canonical atomic persistence and loading for per-symbol feature matrices."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterator, cast

import joblib
import pandas as pd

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

from .base import FeatureSet


FEATURE_ARTIFACT_SCHEMA_VERSION = "1"
FEATURE_ARTIFACT_FORMAT_VERSION = "1"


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


@dataclass(frozen=True, slots=True)
class FeatureDataWriterConfig:
    """Physical storage policy for one canonical feature artifact."""

    compression: int = 3
    schema_version: str = FEATURE_ARTIFACT_SCHEMA_VERSION
    format_version: str = FEATURE_ARTIFACT_FORMAT_VERSION
    producer: str = "FeatureDataWriter"

    def __post_init__(self) -> None:
        if not isinstance(self.compression, int) or isinstance(self.compression, bool):
            raise TypeError("compression must be an integer.")
        if not 0 <= self.compression <= 9:
            raise ValueError("compression must be between zero and nine.")
        for name in ("schema_version", "format_version", "producer"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")
            normalized = value.strip()
            if not normalized:
                raise ValueError(f"{name} cannot be blank.")
            object.__setattr__(self, name, normalized)


@dataclass(frozen=True, slots=True)
class FeatureDataWriteResult:
    """Published feature generation and its lightweight reference."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    reused: bool


@dataclass(frozen=True, slots=True)
class FeatureDataReadResult:
    """One validated canonical feature set loaded from disk."""

    symbol: str
    feature_set: FeatureSet
    manifest: ArtifactManifest
    reference: ArtifactReference


class FeatureDataWriter:
    """Atomically publish immutable feature generations under ``data/features``."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: FeatureDataWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.config = config or FeatureDataWriterConfig()
        if not isinstance(self.config, FeatureDataWriterConfig):
            raise TypeError("config must be FeatureDataWriterConfig.")
        if paths.feature_data_dir is None or paths.data_dir is None:
            raise ValueError("Feature and root data directories must be configured.")
        self.root = Path(paths.feature_data_dir) / "symbols"

    def write(
        self,
        symbol: str,
        feature_set: FeatureSet,
        *,
        source_reference: ArtifactReference,
        configuration_fingerprint: str,
        code_version: str,
    ) -> FeatureDataWriteResult:
        """Validate and atomically publish one generated feature matrix."""
        normalized_symbol = self._validate_input(
            symbol,
            feature_set,
            source_reference,
        )
        symbol_root = self._symbol_root(normalized_symbol)
        symbol_root.mkdir(parents=True, exist_ok=True)

        with self._publication_lock(symbol_root):
            temporary_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=symbol_root))
            try:
                payload = feature_set.dataframe.copy(deep=False)
                payload.attrs = {}
                payload_path = temporary_dir / "features.joblib"
                joblib.dump(payload, payload_path, compress=self.config.compression)
                _fsync_file(payload_path)
                partition = ArtifactPartition(
                    relative_path=payload_path.name,
                    sha256=sha256_file(payload_path),
                    size_bytes=payload_path.stat().st_size,
                    rows=len(payload),
                )
                manifest = self._manifest(
                    normalized_symbol,
                    feature_set,
                    payload,
                    partition,
                    source_reference=source_reference,
                    configuration_fingerprint=configuration_fingerprint,
                    code_version=code_version,
                )
                generation_dir = symbol_root / manifest.artifact_id
                manifest_path = generation_dir / "manifest.json"
                if generation_dir.exists():
                    existing = self._validate_existing(generation_dir, manifest)
                    reference = self._reference(existing, manifest_path)
                    self._publish_latest(symbol_root, reference)
                    return FeatureDataWriteResult(
                        generation_dir,
                        manifest_path,
                        existing,
                        reference,
                        True,
                    )

                temporary_manifest = temporary_dir / "manifest.json"
                temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary_dir)
                os.replace(temporary_dir, generation_dir)
                _fsync_directory(symbol_root)
                reference = self._reference(manifest, manifest_path)
                self._publish_latest(symbol_root, reference)
                return FeatureDataWriteResult(
                    generation_dir,
                    manifest_path,
                    manifest,
                    reference,
                    False,
                )
            finally:
                if "payload" in locals():
                    del payload
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)

    def _validate_input(
        self,
        symbol: str,
        feature_set: FeatureSet,
        source_reference: ArtifactReference,
    ) -> str:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-blank string.")
        normalized = symbol.strip()
        if not isinstance(feature_set, FeatureSet):
            raise TypeError("feature_set must be a FeatureSet.")
        frame = feature_set.dataframe
        if frame.empty or not frame.columns.is_unique or not frame.index.is_unique:
            raise ArtifactContractError(
                "Feature matrix must be non-empty with unique columns and index."
            )
        if not feature_set.feature_columns:
            raise ArtifactContractError("FeatureSet contains no generated features.")
        missing_owners = set(feature_set.feature_columns).difference(
            feature_set.feature_owners
        )
        if missing_owners:
            raise ArtifactContractError(
                f"Feature columns have no generator owners: {sorted(missing_owners)}."
            )
        if not isinstance(source_reference, ArtifactReference):
            raise TypeError("source_reference must be an ArtifactReference.")
        if (
            source_reference.stage is not ArtifactStage.PROCESSED
            or source_reference.name != normalized
        ):
            raise ArtifactContractError(
                "Feature source must be the matching processed artifact."
            )
        source_manifest = source_reference.load(Path(self.paths.data_dir))
        if source_manifest.rows != len(frame):
            raise ArtifactContractError(
                "Feature rows must remain aligned with the processed source."
            )
        source_schema = tuple((value.name, value.dtype) for value in source_manifest.columns)
        observed_source = tuple(
            (name, str(frame[name].dtype))
            for name, _dtype in source_schema
            if name in frame
        )
        if observed_source != source_schema:
            raise ArtifactContractError(
                "Feature output does not preserve the processed source schema."
            )
        source_columns = [name for name, _dtype in source_schema]
        if fingerprint(frame.loc[:, source_columns]) != source_manifest.data_fingerprint:
            raise ArtifactContractError(
                "Feature output altered processed source values or row alignment."
            )
        return normalized

    def _manifest(
        self,
        symbol: str,
        feature_set: FeatureSet,
        payload: pd.DataFrame,
        partition: ArtifactPartition,
        *,
        source_reference: ArtifactReference,
        configuration_fingerprint: str,
        code_version: str,
    ) -> ArtifactManifest:
        feature_columns = set(feature_set.feature_columns)
        columns = tuple(
            ArtifactColumn(
                name=str(column),
                dtype=str(payload[column].dtype),
                nullable=bool(payload[column].isna().any()),
                role="feature" if column in feature_columns else "source",
            )
            for column in payload.columns
        )
        source_columns = tuple(
            str(value)
            for value in feature_set.metadata.get(
                "source_columns",
                tuple(column for column in payload if column not in feature_columns),
            )
        )
        generator_order = tuple(
            str(value)
            for value in feature_set.metadata.get("generator_order", ())
        )
        attributes = {
            "symbol": symbol,
            "feature_count": feature_set.num_features,
            "source_columns_json": json.dumps(
                source_columns,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "generator_order_json": json.dumps(
                generator_order,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "feature_groups_json": json.dumps(
                feature_set.feature_groups,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "feature_owners_json": json.dumps(
                feature_set.feature_owners,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
        return ArtifactManifest.create(
            stage=ArtifactStage.FEATURES,
            name=symbol,
            schema_version=self.config.schema_version,
            storage_format="joblib",
            format_version=self.config.format_version,
            producer=self.config.producer,
            configuration_fingerprint=configuration_fingerprint,
            data_fingerprint=fingerprint(payload),
            code_version=code_version,
            source_artifacts=(source_reference,),
            columns=columns,
            partitions=(partition,),
            rows=len(payload),
            attributes=attributes,
        )

    def _validate_existing(
        self,
        generation_dir: Path,
        expected: ArtifactManifest,
    ) -> ArtifactManifest:
        manifest_path = generation_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactContractError("Existing feature generation has no manifest.")
        existing = ArtifactManifest.from_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing.artifact_id != expected.artifact_id:
            raise ArtifactContractError(
                "Existing feature generation identity is inconsistent."
            )
        existing.verify_partitions(generation_dir)
        return existing

    def _reference(
        self,
        manifest: ArtifactManifest,
        manifest_path: Path,
    ) -> ArtifactReference:
        data_root = Path(self.paths.data_dir)
        try:
            relative_path = manifest_path.relative_to(data_root).as_posix()
        except ValueError as error:
            raise ArtifactContractError(
                "Feature manifest must reside beneath paths.data_dir."
            ) from error
        return manifest.reference(
            manifest_path=relative_path,
            manifest_sha256=sha256_file(manifest_path),
        )

    def _symbol_root(self, symbol: str) -> Path:
        digest = sha256(symbol.encode("utf-8")).hexdigest()
        return self.root / digest[:2] / digest

    @staticmethod
    @contextmanager
    def _publication_lock(symbol_root: Path) -> Iterator[None]:
        with (symbol_root / ".publish.lock").open("a+b") as lock_file:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _publish_latest(
        symbol_root: Path,
        reference: ArtifactReference,
    ) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".latest-",
            suffix=".json",
            dir=symbol_root,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(reference.to_json())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, symbol_root / "LATEST.json")
            _fsync_directory(symbol_root)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


class FeatureDataReader:
    """Discover and load checksum-valid canonical feature artifacts."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if paths.feature_data_dir is None or paths.data_dir is None:
            raise ValueError("Feature and root data directories must be configured.")
        self.paths = paths
        self.root = Path(paths.feature_data_dir) / "symbols"

    def latest(self, symbol: str) -> ArtifactReference:
        """Return the latest published feature reference for one symbol."""
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-blank string.")
        normalized = symbol.strip()
        digest = sha256(normalized.encode("utf-8")).hexdigest()
        latest_path = self.root / digest[:2] / digest / "LATEST.json"
        if not latest_path.is_file():
            raise ArtifactContractError(
                f"No feature artifact is published for symbol {normalized!r}."
            )
        reference = ArtifactReference.from_json(
            latest_path.read_text(encoding="utf-8")
        )
        if reference.stage is not ArtifactStage.FEATURES or reference.name != normalized:
            raise ArtifactContractError(
                "Feature latest reference has an inconsistent identity."
            )
        return reference

    def latest_references(self) -> tuple[ArtifactReference, ...]:
        """Discover latest feature references without loading their matrices."""
        if not self.root.exists():
            return ()
        references = tuple(
            ArtifactReference.from_json(path.read_text(encoding="utf-8"))
            for path in self.root.glob("*/*/LATEST.json")
        )
        if any(value.stage is not ArtifactStage.FEATURES for value in references):
            raise ArtifactContractError(
                "Feature storage contains a latest reference for another stage."
            )
        names = tuple(value.name for value in references)
        if len(names) != len(set(name.casefold() for name in names)):
            raise ArtifactContractError(
                "Feature storage contains duplicate normalized symbols."
            )
        return tuple(sorted(references, key=lambda value: value.name))

    def read(self, reference: ArtifactReference) -> FeatureDataReadResult:
        """Load one feature matrix and reconstruct its FeatureSet identity."""
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be an ArtifactReference.")
        if reference.stage is not ArtifactStage.FEATURES:
            raise ArtifactContractError("Reference is not a feature artifact.")
        data_root = Path(self.paths.data_dir)
        manifest = reference.load(data_root, verify_partitions=True)
        if len(manifest.partitions) != 1:
            raise ArtifactContractError(
                "A per-symbol feature artifact must contain exactly one partition."
            )
        manifest_path = reference.resolve(data_root)
        payload_path = manifest.partitions[0].resolve(manifest_path.parent)
        value = joblib.load(payload_path)
        if not isinstance(value, pd.DataFrame):
            raise ArtifactContractError("Feature artifact payload is not a DataFrame.")
        self._validate_frame(value, manifest)
        groups = cast(
            dict[str, list[object]],
            self._json_mapping(manifest, "feature_groups_json", list),
        )
        owners = cast(
            dict[str, str],
            self._json_mapping(manifest, "feature_owners_json", str),
        )
        if any(
            any(not isinstance(column, str) for column in columns)
            for columns in groups.values()
        ):
            raise ArtifactContractError(
                "Feature group metadata must contain column-name strings."
            )
        grouped_columns = {
            str(column) for columns in groups.values() for column in columns
        }
        if grouped_columns != set(owners):
            raise ArtifactContractError(
                "Feature group and owner metadata describe different columns."
            )
        source_columns = self._json_string_list(
            manifest,
            "source_columns_json",
        )
        generator_order = self._json_string_list(
            manifest,
            "generator_order_json",
        )
        feature_set = FeatureSet(
            dataframe=value,
            metadata={
                "symbol": reference.name,
                "artifact_reference": reference,
                "source_artifacts": manifest.source_artifacts,
                "source_columns": source_columns,
                "generator_order": generator_order,
            },
        )
        for group, raw_columns in groups.items():
            columns = [str(column) for column in raw_columns]
            group_owners = tuple(dict.fromkeys(str(owners[column]) for column in columns))
            for owner in group_owners:
                feature_set.add_feature_group(
                    group,
                    [column for column in columns if owners[column] == owner],
                    owner_name=owner,
                )
        if set(owners) != set(feature_set.feature_columns):
            raise ArtifactContractError(
                "Feature owner metadata does not match grouped feature columns."
            )
        manifest_features = {
            column.name for column in manifest.columns if column.role == "feature"
        }
        if manifest_features != set(feature_set.feature_columns):
            raise ArtifactContractError(
                "Feature groups do not match the manifest column roles."
            )
        if feature_set.num_features != manifest.attributes["feature_count"]:
            raise ArtifactContractError(
                "Feature group metadata does not match the manifest feature count."
            )
        return FeatureDataReadResult(
            symbol=reference.name,
            feature_set=feature_set,
            manifest=manifest,
            reference=reference,
        )

    @staticmethod
    def _json_mapping(
        manifest: ArtifactManifest,
        attribute: str,
        value_type: type,
    ) -> dict[str, object]:
        try:
            raw = json.loads(str(manifest.attributes[attribute]))
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                f"Feature manifest attribute {attribute!r} is invalid."
            ) from error
        if not isinstance(raw, dict) or any(
            not isinstance(key, str) or not isinstance(value, value_type)
            for key, value in raw.items()
        ):
            raise ArtifactContractError(
                f"Feature manifest attribute {attribute!r} has invalid types."
            )
        return raw

    @staticmethod
    def _json_string_list(
        manifest: ArtifactManifest,
        attribute: str,
    ) -> tuple[str, ...]:
        try:
            raw = json.loads(str(manifest.attributes[attribute]))
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                f"Feature manifest attribute {attribute!r} is invalid."
            ) from error
        if not isinstance(raw, list) or any(
            not isinstance(value, str) for value in raw
        ):
            raise ArtifactContractError(
                f"Feature manifest attribute {attribute!r} must be a string list."
            )
        return tuple(raw)

    @staticmethod
    def _validate_frame(frame: pd.DataFrame, manifest: ArtifactManifest) -> None:
        if frame.empty or not frame.columns.is_unique or not frame.index.is_unique:
            raise ArtifactContractError("Loaded feature matrix structure is invalid.")
        if len(frame) != manifest.rows or fingerprint(frame) != manifest.data_fingerprint:
            raise ArtifactContractError(
                "Loaded feature matrix does not match its manifest."
            )
        observed = tuple(
            (str(column), str(frame[column].dtype), bool(frame[column].isna().any()))
            for column in frame.columns
        )
        expected = tuple(
            (column.name, column.dtype, column.nullable)
            for column in manifest.columns
        )
        if observed != expected:
            raise ArtifactContractError("Loaded feature matrix schema is invalid.")
