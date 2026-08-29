"""Atomic single-file persistence for market-wide cross-sectional features."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence, cast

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


CROSS_SECTIONAL_ARTIFACT_SCHEMA_VERSION = "2"
CROSS_SECTIONAL_ARTIFACT_FORMAT_VERSION = "2"
CROSS_SECTIONAL_ARTIFACT_NAME = "market_cross_sectional"
CROSS_SECTIONAL_PAYLOAD_NAME = "cross_sectional.joblib"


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
class CrossSectionalArtifactWriterConfig:
    """Physical policy for one complete market-wide feature file."""

    compression: int = 3
    schema_version: str = CROSS_SECTIONAL_ARTIFACT_SCHEMA_VERSION
    format_version: str = CROSS_SECTIONAL_ARTIFACT_FORMAT_VERSION
    producer: str = "CrossSectionalArtifactWriter"

    def __post_init__(self) -> None:
        if not isinstance(self.compression, int) or isinstance(self.compression, bool):
            raise TypeError("compression must be an integer.")
        if not 0 <= self.compression <= 9:
            raise ValueError("compression must be between zero and nine.")
        for name in ("schema_version", "format_version", "producer"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")
            object.__setattr__(self, name, value.strip())


@dataclass(frozen=True, slots=True)
class CrossSectionalArtifactWriteResult:
    """Published market generation and its lightweight reference."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    reused: bool


@dataclass(frozen=True, slots=True)
class CrossSectionalPartitionReadResult:
    """Compatibility envelope for the artifact's single physical file."""

    dataframe: pd.DataFrame
    partition: ArtifactPartition
    manifest: ArtifactManifest
    reference: ArtifactReference


class CrossSectionalArtifactWriter:
    """Atomically publish one complete cross-sectional DataFrame."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: CrossSectionalArtifactWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if paths.feature_data_dir is None or paths.data_dir is None:
            raise ValueError("Feature and root data directories must be configured.")
        self.paths = paths
        self.config = config or CrossSectionalArtifactWriterConfig()
        if not isinstance(self.config, CrossSectionalArtifactWriterConfig):
            raise TypeError("config must be CrossSectionalArtifactWriterConfig.")
        self.root = Path(paths.feature_data_dir) / "cross_sectional"

    def write(
        self,
        feature_set: FeatureSet,
        *,
        source_references: Sequence[ArtifactReference],
        configuration_fingerprint: str,
        code_version: str,
        date_column: str,
        symbol_column: str,
    ) -> CrossSectionalArtifactWriteResult:
        """Validate and publish the full market panel as one immutable file."""
        if not isinstance(feature_set, FeatureSet):
            raise TypeError("feature_set must be a FeatureSet.")
        sources = self._validate_sources(source_references)
        payload = feature_set.dataframe.sort_values(
            [date_column, symbol_column], kind="stable", ignore_index=True
        ).copy(deep=True)
        payload.attrs = {}
        self._validate_frame(payload, date_column=date_column, symbol_column=symbol_column)
        groups = feature_set.feature_groups
        owners = feature_set.feature_owners
        source_columns = tuple(
            str(value)
            for value in feature_set.metadata.get(
                "source_columns",
                tuple(column for column in payload if column not in owners),
            )
        )
        feature_names = set(owners)
        columns = tuple(
            ArtifactColumn(
                name=str(name),
                dtype=str(payload[name].dtype),
                nullable=bool(payload[name].isna().any()),
                role="feature" if name in feature_names else "source",
            )
            for name in payload
        )
        data_fingerprint = fingerprint(payload)
        self.root.mkdir(parents=True, exist_ok=True)
        with self._publication_lock():
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
            try:
                path = temporary / CROSS_SECTIONAL_PAYLOAD_NAME
                joblib.dump(payload, path, compress=self.config.compression)
                _fsync_file(path)
                partition = ArtifactPartition(
                    relative_path=path.name,
                    sha256=sha256_file(path),
                    size_bytes=path.stat().st_size,
                    rows=len(payload),
                )
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.FEATURES,
                    name=CROSS_SECTIONAL_ARTIFACT_NAME,
                    schema_version=self.config.schema_version,
                    storage_format="joblib",
                    format_version=self.config.format_version,
                    producer=self.config.producer,
                    configuration_fingerprint=configuration_fingerprint,
                    data_fingerprint=data_fingerprint,
                    code_version=code_version,
                    source_artifacts=sources,
                    columns=columns,
                    partition_by=(),
                    partitions=(partition,),
                    rows=len(payload),
                    attributes={
                        "artifact_kind": "cross_sectional",
                        "storage_layout": "single_file",
                        "date_column": date_column,
                        "symbol_column": symbol_column,
                        "start_date": pd.Timestamp(payload[date_column].min()).isoformat(),
                        "end_date": pd.Timestamp(payload[date_column].max()).isoformat(),
                        "feature_count": len(owners),
                        "source_artifact_count": len(sources),
                        "source_columns_json": json.dumps(source_columns, ensure_ascii=False),
                        "feature_groups_json": json.dumps(groups, ensure_ascii=False),
                        "feature_owners_json": json.dumps(owners, ensure_ascii=False),
                    },
                )
                generation = self.root / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    existing = ArtifactManifest.from_json(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    if existing.artifact_id != manifest.artifact_id:
                        raise ArtifactContractError(
                            "Existing cross-sectional generation identity is inconsistent."
                        )
                    existing.verify_partitions(generation)
                    reference = self._reference(existing, manifest_path)
                    self._publish_latest(reference)
                    return CrossSectionalArtifactWriteResult(
                        generation, manifest_path, existing, reference, True
                    )
                manifest_file = temporary / "manifest.json"
                manifest_file.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(manifest_file)
                _fsync_directory(temporary)
                os.replace(temporary, generation)
                _fsync_directory(self.root)
                reference = self._reference(manifest, manifest_path)
                self._publish_latest(reference)
                return CrossSectionalArtifactWriteResult(
                    generation, manifest_path, manifest, reference, False
                )
            finally:
                del payload
                if temporary.exists():
                    shutil.rmtree(temporary)

    @staticmethod
    def _validate_frame(
        frame: pd.DataFrame, *, date_column: str, symbol_column: str
    ) -> None:
        if frame.empty or not frame.columns.is_unique:
            raise ArtifactContractError("Cross-sectional output is structurally invalid.")
        if date_column not in frame or symbol_column not in frame:
            raise ArtifactContractError("Cross-sectional identifiers are missing.")
        dates = frame[date_column]
        if (
            not pd.api.types.is_datetime64_any_dtype(dates.dtype)
            or dates.isna().any()
            or not dates.eq(dates.dt.normalize()).all()
        ):
            raise ArtifactContractError("Cross-sectional Date values are invalid.")
        if frame.duplicated([date_column, symbol_column]).any():
            raise ArtifactContractError("Cross-sectional output has duplicate observations.")

    def _validate_sources(
        self, references: Sequence[ArtifactReference]
    ) -> tuple[ArtifactReference, ...]:
        sources = tuple(references)
        if not sources:
            raise ValueError("source_references cannot be empty.")
        if any(
            not isinstance(value, ArtifactReference)
            or value.stage is not ArtifactStage.FEATURES
            or value.name == CROSS_SECTIONAL_ARTIFACT_NAME
            for value in sources
        ):
            raise ArtifactContractError(
                "Cross-sectional sources must be per-symbol feature artifacts."
            )
        if len({value.artifact_id for value in sources}) != len(sources):
            raise ArtifactContractError("Cross-sectional source artifacts must be unique.")
        ordered = tuple(sorted(sources, key=lambda value: value.name))
        data_root = Path(self.paths.data_dir)
        for reference in ordered:
            manifest = reference.load(data_root)
            if manifest.attributes.get("symbol") != reference.name or len(manifest.partitions) != 1:
                raise ArtifactContractError(
                    "Cross-sectional lineage must resolve to canonical per-symbol artifacts."
                )
        return ordered

    @contextmanager
    def _publication_lock(self) -> Iterator[None]:
        with (self.root / ".publish.lock").open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _reference(
        self, manifest: ArtifactManifest, manifest_path: Path
    ) -> ArtifactReference:
        return manifest.reference(
            manifest_path=manifest_path.relative_to(Path(self.paths.data_dir)).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        )

    def _publish_latest(self, reference: ArtifactReference) -> None:
        descriptor, name = tempfile.mkstemp(prefix=".latest-", suffix=".json", dir=self.root)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(reference.to_json())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.root / "LATEST.json")
            _fsync_directory(self.root)
        finally:
            if temporary.exists():
                temporary.unlink()


class CrossSectionalArtifactReader:
    """Read the complete cross-sectional artifact, optionally filtering rows."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.root = Path(paths.feature_data_dir) / "cross_sectional"

    def latest(self) -> ArtifactReference:
        path = self.root / "LATEST.json"
        if not path.is_file():
            raise ArtifactContractError("No cross-sectional artifact is published.")
        reference = ArtifactReference.from_json(path.read_text(encoding="utf-8"))
        if reference.stage is not ArtifactStage.FEATURES or reference.name != CROSS_SECTIONAL_ARTIFACT_NAME:
            raise ArtifactContractError("Cross-sectional latest identity is invalid.")
        return reference

    def read(self, reference: ArtifactReference | None = None) -> FeatureSet:
        """Load and validate the complete market-wide feature set."""
        resolved = reference or self.latest()
        parts = tuple(self.iter_partitions(resolved))
        if not parts:
            raise ArtifactContractError("Cross-sectional artifact contains no rows.")
        frame = pd.concat(
            [part.dataframe for part in parts], ignore_index=True, copy=False
        ).sort_values(
            [str(parts[0].manifest.attributes["date_column"]),
             str(parts[0].manifest.attributes["symbol_column"])],
            kind="stable",
            ignore_index=True,
        )
        groups, owners = self.feature_identity(parts[0].manifest)
        feature_set = FeatureSet(
            frame,
            metadata={
                "source_columns": tuple(
                    json.loads(str(parts[0].manifest.attributes["source_columns_json"]))
                ),
                "source_artifacts": parts[0].manifest.source_artifacts,
                "artifact_reference": resolved,
            },
        )
        for group, columns in groups.items():
            for owner in dict.fromkeys(owners[column] for column in columns):
                feature_set.add_feature_group(
                    group,
                    [column for column in columns if owners[column] == owner],
                    owner_name=owner,
                )
        return feature_set

    def iter_partitions(
        self,
        reference: ArtifactReference,
        *,
        symbols: tuple[str, ...] | None = None,
        date_start: pd.Timestamp | None = None,
        date_end: pd.Timestamp | None = None,
        columns: tuple[str, ...] | None = None,
    ) -> Iterator[CrossSectionalPartitionReadResult]:
        """Yield the artifact's single file after applying optional filters."""
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be an ArtifactReference.")
        if symbols is not None and (
            not isinstance(symbols, tuple) or not symbols
            or any(not isinstance(value, str) or not value.strip() for value in symbols)
        ):
            raise ValueError("symbols must be a non-empty tuple of names or None.")
        for name, value in (("date_start", date_start), ("date_end", date_end)):
            if value is not None:
                normalized = pd.Timestamp(value)
                if pd.isna(normalized) or normalized.tz is not None or normalized != normalized.normalize():
                    raise ValueError(f"{name} must be a timezone-naive normalized date.")
                if name == "date_start":
                    date_start = normalized
                else:
                    date_end = normalized
        if date_start is not None and date_end is not None and date_start > date_end:
            raise ValueError("date_start cannot follow date_end.")
        data_root = Path(self.paths.data_dir)
        manifest = reference.load(data_root, verify_partitions=True)
        single_file = manifest.attributes.get("storage_layout") == "single_file"
        if (
            reference.name != CROSS_SECTIONAL_ARTIFACT_NAME
            or manifest.attributes.get("artifact_kind") != "cross_sectional"
        ):
            raise ArtifactContractError("Reference is not a cross-sectional artifact.")
        if single_file and len(manifest.partitions) != 1:
            raise ArtifactContractError("Single-file cross-sectional lineage is invalid.")
        requested = columns or tuple(value.name for value in manifest.columns)
        unknown = set(requested).difference(value.name for value in manifest.columns)
        if unknown:
            raise ArtifactContractError(
                f"Requested cross-sectional columns are absent: {sorted(unknown)}."
            )
        expected_schema = tuple((item.name, item.dtype) for item in manifest.columns)
        date_column = str(manifest.attributes["date_column"])
        symbol_column = str(manifest.attributes["symbol_column"])
        if not single_file:
            legacy_identity = fingerprint(
                {
                    "partitions": tuple(value.sha256 for value in manifest.partitions),
                    "rows": manifest.rows,
                    "columns": tuple((value.name, value.dtype) for value in manifest.columns),
                }
            )
            if legacy_identity != manifest.data_fingerprint:
                raise ArtifactContractError("Legacy cross-sectional identity is invalid.")
        total_rows = 0
        for partition in manifest.partitions:
            if not single_file:
                partition_start = pd.Timestamp(partition.partition_values["DateStart"])
                partition_end = pd.Timestamp(partition.partition_values["DateEnd"])
                if date_start is not None and partition_end < date_start:
                    continue
                if date_end is not None and partition_start > date_end:
                    continue
            value = joblib.load(partition.resolve(reference.resolve(data_root).parent))
            if not isinstance(value, pd.DataFrame):
                raise ArtifactContractError("Cross-sectional payload is not a DataFrame.")
            observed_schema = tuple((str(column), str(value[column].dtype)) for column in value)
            if len(value) != partition.rows or observed_schema != expected_schema:
                raise ArtifactContractError("Cross-sectional payload validation failed.")
            if single_file and fingerprint(value) != manifest.data_fingerprint:
                raise ArtifactContractError("Cross-sectional data fingerprint is invalid.")
            total_rows += len(value)
            mask = pd.Series(True, index=value.index)
            if symbols is not None:
                mask &= value[symbol_column].isin(symbols)
            if date_start is not None:
                mask &= value[date_column] >= date_start
            if date_end is not None:
                mask &= value[date_column] <= date_end
            projected = value.loc[mask, requested].copy(deep=True).reset_index(drop=True)
            if not projected.empty:
                yield CrossSectionalPartitionReadResult(
                    projected, partition, manifest, reference
                )
        if single_file and total_rows != manifest.rows:
            raise ArtifactContractError("Cross-sectional row count is invalid.")

    @staticmethod
    def feature_identity(
        manifest: ArtifactManifest,
    ) -> tuple[dict[str, list[str]], dict[str, str]]:
        try:
            groups = json.loads(str(manifest.attributes["feature_groups_json"]))
            owners = json.loads(str(manifest.attributes["feature_owners_json"]))
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Cross-sectional feature identity is invalid.") from error
        if not isinstance(groups, dict) or not isinstance(owners, dict):
            raise ArtifactContractError("Cross-sectional feature identity is invalid.")
        return cast(dict[str, list[str]], groups), cast(dict[str, str], owners)
