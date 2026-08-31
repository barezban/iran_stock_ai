"""Reusable contracts for canonical, disk-backed pipeline artifacts.

The contracts in this module deliberately do not prescribe a serializer. A
preprocessing writer may use Parquet while a model writer uses Joblib, but both
publish the same immutable lineage, schema, partition, and integrity metadata.
All persisted paths are POSIX-style paths relative to an explicitly supplied
artifact root, making manifests portable between machines and deployments.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TypeAlias

from .exceptions import ArtifactContractError


ARTIFACT_CONTRACT_VERSION = 1
_SHA256_LENGTH = 64
JsonScalar: TypeAlias = str | int | float | bool | None


class ArtifactStage(StrEnum):
    """Authoritative storage boundary that owns an artifact."""

    RAW = "raw"
    PROCESSED = "processed"
    FEATURES = "features"
    TARGETS = "targets"
    DATASETS = "datasets"
    MODELS = "models"
    PREDICTIONS = "predictions"
    EVALUATION = "evaluation"
    BACKTEST = "backtest"


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of one file without loading it into memory."""
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path.")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    normalized = value.strip().lower()
    if len(normalized) != _SHA256_LENGTH or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ArtifactContractError(f"{field_name} must be a SHA-256 hex digest.")
    return normalized


def _validate_non_blank(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ArtifactContractError(f"{field_name} cannot be blank.")
    return normalized


def _validate_relative_path(value: str, field_name: str) -> str:
    normalized = _validate_non_blank(value, field_name)
    if "\\" in normalized:
        raise ArtifactContractError(f"{field_name} must use POSIX path separators.")
    candidate = PurePosixPath(normalized)
    if (
        candidate.is_absolute()
        or candidate == PurePosixPath(".")
        or ".." in candidate.parts
    ):
        raise ArtifactContractError(
            f"{field_name} must be a safe path relative to its artifact root."
        )
    return candidate.as_posix()


def _normalize_scalar(value: object, field_name: str) -> JsonScalar:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ArtifactContractError(f"{field_name} must contain finite numbers.")
        return value
    raise ArtifactContractError(
        f"{field_name} values must be JSON scalar values; received "
        f"{type(value).__name__}."
    )


def _immutable_scalars(
    values: Mapping[str, object],
    field_name: str,
) -> Mapping[str, JsonScalar]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{field_name} must be a mapping.")
    normalized: dict[str, JsonScalar] = {}
    for raw_key, raw_value in sorted(values.items(), key=lambda item: str(item[0])):
        key = _validate_non_blank(raw_key, f"{field_name} key")
        if key in normalized:
            raise ArtifactContractError(f"{field_name} contains duplicate keys.")
        normalized[key] = _normalize_scalar(raw_value, field_name)
    return MappingProxyType(normalized)


def _resolve_relative(root: Path, relative_path: str) -> Path:
    if not isinstance(root, Path):
        raise TypeError("root must be a pathlib.Path.")
    resolved_root = root.expanduser().resolve()
    resolved = (resolved_root / PurePosixPath(relative_path)).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ArtifactContractError("Artifact path escapes its configured root.")
    return resolved


@dataclass(frozen=True, slots=True)
class ArtifactColumn:
    """Portable description of one tabular artifact column."""

    name: str
    dtype: str
    nullable: bool
    role: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _validate_non_blank(self.name, "column name"))
        object.__setattr__(
            self, "dtype", _validate_non_blank(self.dtype, "column dtype")
        )
        if not isinstance(self.nullable, bool):
            raise TypeError("column nullable must be boolean.")
        if self.role is not None:
            object.__setattr__(
                self,
                "role",
                _validate_non_blank(self.role, "column role"),
            )

    def to_dict(self) -> dict[str, JsonScalar]:
        """Return a JSON-compatible representation."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class ArtifactPartition:
    """Integrity and partition metadata for one physical artifact file."""

    relative_path: str
    sha256: str
    size_bytes: int
    rows: int
    partition_values: Mapping[str, JsonScalar] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "relative_path",
            _validate_relative_path(self.relative_path, "partition relative_path"),
        )
        object.__setattr__(
            self, "sha256", _validate_sha256(self.sha256, "partition sha256")
        )
        for name in ("size_bytes", "rows"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"partition {name} must be an integer.")
            if value < 0:
                raise ArtifactContractError(f"partition {name} cannot be negative.")
        object.__setattr__(
            self,
            "partition_values",
            _immutable_scalars(self.partition_values, "partition_values"),
        )

    def resolve(self, root: Path) -> Path:
        """Resolve the partition beneath its explicitly supplied artifact root."""
        return _resolve_relative(root, self.relative_path)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation."""
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "rows": self.rows,
            "partition_values": dict(self.partition_values),
        }


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    """Lightweight immutable pointer to one published artifact manifest."""

    artifact_id: str
    stage: ArtifactStage
    name: str
    manifest_path: str
    manifest_sha256: str
    schema_version: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "artifact_id", _validate_sha256(self.artifact_id, "artifact_id")
        )
        try:
            stage = ArtifactStage(self.stage)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "stage is not a supported artifact stage."
            ) from error
        object.__setattr__(self, "stage", stage)
        object.__setattr__(
            self, "name", _validate_non_blank(self.name, "artifact name")
        )
        object.__setattr__(
            self,
            "manifest_path",
            _validate_relative_path(self.manifest_path, "manifest_path"),
        )
        object.__setattr__(
            self,
            "manifest_sha256",
            _validate_sha256(self.manifest_sha256, "manifest_sha256"),
        )
        object.__setattr__(
            self,
            "schema_version",
            _validate_non_blank(self.schema_version, "schema_version"),
        )

    def resolve(self, root: Path) -> Path:
        """Resolve the referenced manifest beneath an artifact-store root."""
        return _resolve_relative(root, self.manifest_path)

    def load(self, root: Path, *, verify_partitions: bool = False) -> ArtifactManifest:
        """Load the manifest and validate reference identity and file integrity."""
        manifest_path = self.resolve(root)
        if not manifest_path.is_file():
            raise ArtifactContractError(
                f"Artifact manifest does not exist: {manifest_path}."
            )
        if sha256_file(manifest_path) != self.manifest_sha256:
            raise ArtifactContractError(
                "Artifact manifest checksum does not match its reference."
            )
        manifest = ArtifactManifest.from_json(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.artifact_id != self.artifact_id
            or manifest.stage != self.stage
            or manifest.name != self.name
            or manifest.schema_version != self.schema_version
        ):
            raise ArtifactContractError(
                "Artifact reference identity does not match its manifest."
            )
        if verify_partitions:
            manifest.verify_partitions(manifest_path.parent)
        return manifest

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible representation."""
        return {
            "artifact_id": self.artifact_id,
            "stage": self.stage.value,
            "name": self.name,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "schema_version": self.schema_version,
        }

    def to_json(self) -> str:
        """Serialize the reference deterministically."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> ArtifactReference:
        """Parse and validate a serialized artifact reference."""
        if not isinstance(payload, str):
            raise TypeError("payload must be a string.")
        try:
            values = json.loads(payload)
            if not isinstance(values, dict):
                raise TypeError("reference root must be an object")
            return cls(**values)
        except ArtifactContractError:
            raise
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Artifact reference JSON is invalid."
            ) from error


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Self-describing contract for one immutable canonical artifact generation."""

    artifact_id: str
    stage: ArtifactStage
    name: str
    schema_version: str
    storage_format: str
    format_version: str
    created_at_utc: datetime
    producer: str
    configuration_fingerprint: str
    data_fingerprint: str
    code_version: str
    source_artifacts: tuple[ArtifactReference, ...]
    columns: tuple[ArtifactColumn, ...]
    partition_by: tuple[str, ...]
    partitions: tuple[ArtifactPartition, ...]
    rows: int
    attributes: Mapping[str, JsonScalar] = field(default_factory=dict)
    contract_version: int = ARTIFACT_CONTRACT_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "artifact_id", _validate_sha256(self.artifact_id, "artifact_id")
        )
        try:
            stage = ArtifactStage(self.stage)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "stage is not a supported artifact stage."
            ) from error
        object.__setattr__(self, "stage", stage)
        for name in (
            "name",
            "schema_version",
            "storage_format",
            "format_version",
            "producer",
            "code_version",
        ):
            object.__setattr__(
                self, name, _validate_non_blank(getattr(self, name), name)
            )
        object.__setattr__(
            self,
            "configuration_fingerprint",
            _validate_sha256(
                self.configuration_fingerprint, "configuration_fingerprint"
            ),
        )
        object.__setattr__(
            self,
            "data_fingerprint",
            _validate_sha256(self.data_fingerprint, "data_fingerprint"),
        )
        if not isinstance(self.created_at_utc, datetime):
            raise TypeError("created_at_utc must be a datetime.")
        if (
            self.created_at_utc.tzinfo is None
            or self.created_at_utc.utcoffset() != UTC.utcoffset(self.created_at_utc)
        ):
            raise ArtifactContractError("created_at_utc must be timezone-aware UTC.")
        object.__setattr__(self, "created_at_utc", self.created_at_utc.astimezone(UTC))
        if self.contract_version != ARTIFACT_CONTRACT_VERSION:
            raise ArtifactContractError(
                f"Unsupported artifact contract version: {self.contract_version}."
            )
        if not isinstance(self.rows, int) or isinstance(self.rows, bool):
            raise TypeError("rows must be an integer.")
        if self.rows < 0:
            raise ArtifactContractError("rows cannot be negative.")

        sources = tuple(self.source_artifacts)
        columns = tuple(self.columns)
        partition_by = tuple(
            _validate_non_blank(value, "partition_by value")
            for value in self.partition_by
        )
        partitions = tuple(self.partitions)
        if any(not isinstance(value, ArtifactReference) for value in sources):
            raise TypeError("source_artifacts must contain ArtifactReference values.")
        if any(not isinstance(value, ArtifactColumn) for value in columns):
            raise TypeError("columns must contain ArtifactColumn values.")
        if any(not isinstance(value, ArtifactPartition) for value in partitions):
            raise TypeError("partitions must contain ArtifactPartition values.")
        if not partitions:
            raise ArtifactContractError(
                "An artifact manifest requires at least one partition."
            )
        self._require_unique(
            (value.artifact_id for value in sources), "source artifact IDs"
        )
        self._require_unique((value.name for value in columns), "column names")
        self._require_unique(iter(partition_by), "partition_by values")
        self._require_unique(
            (value.relative_path for value in partitions), "partition paths"
        )
        expected_keys = set(partition_by)
        for partition in partitions:
            if set(partition.partition_values) != expected_keys:
                raise ArtifactContractError(
                    "Every partition must define exactly the configured partition_by values."
                )
        if sum(value.rows for value in partitions) != self.rows:
            raise ArtifactContractError(
                "Manifest rows must equal the sum of partition rows."
            )
        object.__setattr__(self, "source_artifacts", sources)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "partition_by", partition_by)
        object.__setattr__(self, "partitions", partitions)
        object.__setattr__(
            self,
            "attributes",
            _immutable_scalars(self.attributes, "attributes"),
        )
        if self.artifact_id != self._semantic_artifact_id():
            raise ArtifactContractError(
                "artifact_id does not match the manifest's semantic identity."
            )

    @classmethod
    def create(
        cls,
        *,
        stage: ArtifactStage,
        name: str,
        schema_version: str,
        storage_format: str,
        format_version: str,
        producer: str,
        configuration_fingerprint: str,
        data_fingerprint: str,
        code_version: str,
        partitions: Sequence[ArtifactPartition],
        rows: int,
        source_artifacts: Sequence[ArtifactReference] = (),
        columns: Sequence[ArtifactColumn] = (),
        partition_by: Sequence[str] = (),
        attributes: Mapping[str, JsonScalar] | None = None,
        created_at_utc: datetime | None = None,
    ) -> ArtifactManifest:
        """Create a manifest with a deterministic semantic artifact identity."""
        normalized_stage = ArtifactStage(stage)
        normalized_name = _validate_non_blank(name, "name")
        normalized_schema_version = _validate_non_blank(
            schema_version, "schema_version"
        )
        normalized_storage_format = _validate_non_blank(
            storage_format, "storage_format"
        )
        normalized_format_version = _validate_non_blank(
            format_version, "format_version"
        )
        normalized_producer = _validate_non_blank(producer, "producer")
        normalized_code_version = _validate_non_blank(code_version, "code_version")
        normalized_configuration = _validate_sha256(
            configuration_fingerprint, "configuration_fingerprint"
        )
        normalized_data = _validate_sha256(data_fingerprint, "data_fingerprint")
        normalized_sources = tuple(source_artifacts)
        normalized_columns = tuple(columns)
        normalized_partition_by = tuple(partition_by)
        normalized_partitions = tuple(partitions)
        normalized_attributes = dict(_immutable_scalars(attributes or {}, "attributes"))
        identity = {
            "contract_version": ARTIFACT_CONTRACT_VERSION,
            "stage": normalized_stage.value,
            "name": normalized_name,
            "schema_version": normalized_schema_version,
            "storage_format": normalized_storage_format,
            "format_version": normalized_format_version,
            "producer": normalized_producer,
            "configuration_fingerprint": normalized_configuration,
            "data_fingerprint": normalized_data,
            "code_version": normalized_code_version,
            "source_artifacts": [value.to_dict() for value in normalized_sources],
            "columns": [value.to_dict() for value in normalized_columns],
            "partition_by": list(normalized_partition_by),
            "partitions": [value.to_dict() for value in normalized_partitions],
            "rows": rows,
            "attributes": normalized_attributes,
        }
        artifact_id = hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        return cls(
            artifact_id=artifact_id,
            stage=normalized_stage,
            name=normalized_name,
            schema_version=normalized_schema_version,
            storage_format=normalized_storage_format,
            format_version=normalized_format_version,
            created_at_utc=created_at_utc or datetime.now(UTC),
            producer=normalized_producer,
            configuration_fingerprint=normalized_configuration,
            data_fingerprint=normalized_data,
            code_version=normalized_code_version,
            source_artifacts=normalized_sources,
            columns=normalized_columns,
            partition_by=normalized_partition_by,
            partitions=normalized_partitions,
            rows=rows,
            attributes=normalized_attributes,
        )

    @staticmethod
    def _require_unique(values: Iterable[str], description: str) -> None:
        items = tuple(values)
        if len(items) != len(set(items)):
            raise ArtifactContractError(
                f"Artifact manifest contains duplicate {description}."
            )

    def _semantic_artifact_id(self) -> str:
        identity = {
            "contract_version": self.contract_version,
            "stage": self.stage.value,
            "name": self.name,
            "schema_version": self.schema_version,
            "storage_format": self.storage_format,
            "format_version": self.format_version,
            "producer": self.producer,
            "configuration_fingerprint": self.configuration_fingerprint,
            "data_fingerprint": self.data_fingerprint,
            "code_version": self.code_version,
            "source_artifacts": [value.to_dict() for value in self.source_artifacts],
            "columns": [value.to_dict() for value in self.columns],
            "partition_by": list(self.partition_by),
            "partitions": [value.to_dict() for value in self.partitions],
            "rows": self.rows,
            "attributes": dict(self.attributes),
        }
        return hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    def verify_partitions(self, root: Path) -> None:
        """Validate existence, byte size, and checksum of every partition file."""
        for partition in self.partitions:
            path = partition.resolve(root)
            if not path.is_file():
                raise ArtifactContractError(
                    f"Artifact partition does not exist: {partition.relative_path}."
                )
            if path.stat().st_size != partition.size_bytes:
                raise ArtifactContractError(
                    f"Artifact partition size mismatch: {partition.relative_path}."
                )
            if sha256_file(path) != partition.sha256:
                raise ArtifactContractError(
                    f"Artifact partition checksum mismatch: {partition.relative_path}."
                )

    def to_dict(self) -> dict[str, object]:
        """Return the canonical JSON-compatible representation."""
        return {
            "artifact_id": self.artifact_id,
            "stage": self.stage.value,
            "name": self.name,
            "schema_version": self.schema_version,
            "storage_format": self.storage_format,
            "format_version": self.format_version,
            "created_at_utc": self.created_at_utc.isoformat(),
            "producer": self.producer,
            "configuration_fingerprint": self.configuration_fingerprint,
            "data_fingerprint": self.data_fingerprint,
            "code_version": self.code_version,
            "source_artifacts": [value.to_dict() for value in self.source_artifacts],
            "columns": [value.to_dict() for value in self.columns],
            "partition_by": list(self.partition_by),
            "partitions": [value.to_dict() for value in self.partitions],
            "rows": self.rows,
            "attributes": dict(self.attributes),
            "contract_version": self.contract_version,
        }

    def to_json(self) -> str:
        """Serialize deterministically for stable checksums and references."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, payload: str) -> ArtifactManifest:
        """Parse and validate a serialized artifact manifest."""
        if not isinstance(payload, str):
            raise TypeError("payload must be a string.")
        try:
            values = json.loads(payload)
            if not isinstance(values, dict):
                raise TypeError("manifest root must be an object")
            values["stage"] = ArtifactStage(values["stage"])
            values["created_at_utc"] = datetime.fromisoformat(values["created_at_utc"])
            values["source_artifacts"] = tuple(
                ArtifactReference(**value) for value in values["source_artifacts"]
            )
            values["columns"] = tuple(
                ArtifactColumn(**value) for value in values["columns"]
            )
            values["partition_by"] = tuple(values["partition_by"])
            values["partitions"] = tuple(
                ArtifactPartition(**value) for value in values["partitions"]
            )
            return cls(**values)
        except ArtifactContractError:
            raise
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Artifact manifest JSON is invalid.") from error

    def reference(
        self, *, manifest_path: str, manifest_sha256: str
    ) -> ArtifactReference:
        """Create a lightweight reference after a writer publishes the manifest."""
        return ArtifactReference(
            artifact_id=self.artifact_id,
            stage=self.stage,
            name=self.name,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            schema_version=self.schema_version,
        )
