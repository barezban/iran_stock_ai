"""Atomic partitioned persistence for training-ready universe targets."""

from __future__ import annotations
from .progress import phase
from src.utils.progress import ProgressStatus

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator, Literal, TypeAlias, cast
from urllib.parse import quote

import joblib
import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import (
    ArtifactContractError,
    DataValidationError,
    TargetGenerationError,
)

from .assembly import TARGET_RELEVANCE_GRADE, UniverseTargetSet
from .configuration import TargetConfig
from .schema import TargetNameSchema
from .versioning import LEGACY_RELEVANCE_FORMULA_VERSION


PartitionColumn: TypeAlias = Literal["Symbol", "Horizon", "Date"]
TARGET_DATASET_FORMAT_VERSION = "1"


def _target_config_from_mapping(values: dict[str, object]) -> TargetConfig:
    """Reconstruct configuration while preserving historical formula semantics."""
    normalized = dict(values)
    normalized.setdefault(
        "relevance_formula_version",
        LEGACY_RELEVANCE_FORMULA_VERSION,
    )
    return TargetConfig(**cast(dict[str, Any], normalized))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
class PartitionedTargetWriterConfig:
    """Storage policy for one content-addressed target dataset generation."""

    dataset_name: str = "market_targets"
    partition_by: tuple[PartitionColumn, ...] = ("Horizon", "Date")
    available_only: bool = False
    compression: int = 3
    format_version: str = TARGET_DATASET_FORMAT_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_name, str):
            raise TypeError("dataset_name must be a string.")
        dataset_name = self.dataset_name.strip()
        if not dataset_name or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
            for character in dataset_name
        ):
            raise ValueError(
                "dataset_name may contain only letters, digits, '.', '_', and '-'."
            )
        object.__setattr__(self, "dataset_name", dataset_name)
        if isinstance(self.partition_by, (str, bytes)):
            raise TypeError("partition_by must be a tuple of partition columns.")
        partition_by = tuple(self.partition_by)
        allowed = {"Symbol", "Horizon", "Date"}
        if not partition_by:
            raise ValueError("partition_by cannot be empty.")
        if len(set(partition_by)) != len(partition_by) or any(
            column not in allowed for column in partition_by
        ):
            raise ValueError(
                "partition_by must contain unique Symbol, Horizon, and/or Date values."
            )
        object.__setattr__(self, "partition_by", partition_by)
        if not isinstance(self.available_only, bool):
            raise TypeError("available_only must be boolean.")
        if not isinstance(self.compression, int) or isinstance(self.compression, bool):
            raise TypeError("compression must be an integer.")
        if not 0 <= self.compression <= 9:
            raise ValueError("compression must be between zero and nine.")
        if not isinstance(self.format_version, str) or not self.format_version.strip():
            raise ValueError("format_version must be a non-blank string.")
        object.__setattr__(self, "format_version", self.format_version.strip())


@dataclass(frozen=True, slots=True)
class TargetPartitionManifest:
    """Integrity and grouping metadata for one physical partition."""

    relative_path: str
    partition_values: dict[str, str | int]
    rows: int
    symbols: int
    sha256: str


@dataclass(frozen=True, slots=True)
class TargetDatasetManifest:
    """Self-describing manifest for a complete target dataset generation."""

    dataset_id: str
    dataset_name: str
    format_version: str
    schema_version: str
    created_at_utc: str
    source_fingerprint: str
    source_artifacts: tuple[ArtifactReference, ...]
    data_fingerprint: str
    target_config: dict[str, object]
    partition_by: tuple[str, ...]
    available_only: bool
    columns: tuple[str, ...]
    rows: int
    symbols: tuple[str, ...]
    horizons: tuple[int, ...]
    start_date: str
    end_date: str
    partitions: tuple[TargetPartitionManifest, ...]
    relevance_formula_version: str = LEGACY_RELEVANCE_FORMULA_VERSION

    def to_json(self) -> str:
        """Serialize manifest using a deterministic human-readable encoding."""
        payload = asdict(self)
        payload["source_artifacts"] = [
            value.to_dict() for value in self.source_artifacts
        ]
        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> TargetDatasetManifest:
        """Parse and structurally validate serialized manifest JSON."""
        try:
            values = json.loads(payload)
            values["partition_by"] = tuple(values["partition_by"])
            values["columns"] = tuple(values["columns"])
            values["symbols"] = tuple(values["symbols"])
            values["horizons"] = tuple(values["horizons"])
            values["source_artifacts"] = tuple(
                ArtifactReference(**item)
                for item in values.get("source_artifacts", ())
            )
            raw_target_config = values["target_config"]
            if not isinstance(raw_target_config, dict):
                raise TypeError("target_config must be an object.")
            target_config = _target_config_from_mapping(raw_target_config)
            values["target_config"] = asdict(target_config)
            # Older manifests stored the formula only inside target_config.
            # Normalize the top-level lineage field from the reconstructed
            # configuration in every case; a dataclass default or stale outer
            # value must never override the authoritative nested identity.
            values["relevance_formula_version"] = (
                target_config.relevance_formula_version
            )
            values["partitions"] = tuple(
                TargetPartitionManifest(**item) for item in values["partitions"]
            )
            manifest = cls(**values)
        except (
            ArtifactContractError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as error:
            raise TargetGenerationError("Target dataset manifest is invalid.") from error
        if not manifest.dataset_id or not manifest.partitions or manifest.rows <= 0:
            raise TargetGenerationError("Target dataset manifest is incomplete.")
        expected_columns = (
            *TargetNameSchema(target_config).dataset_columns,
            TARGET_RELEVANCE_GRADE,
        )
        if (
            manifest.schema_version != target_config.schema_version
            or manifest.relevance_formula_version
            != target_config.relevance_formula_version
            or manifest.columns != expected_columns
        ):
            raise TargetGenerationError(
                "Target dataset manifest schema is inconsistent with its "
                "target configuration."
            )
        return manifest


@dataclass(frozen=True, slots=True)
class TargetDatasetReference:
    """Immutable pointer to one canonical universe-target manifest."""

    dataset_id: str
    dataset_name: str
    manifest_path: str
    manifest_sha256: str
    schema_version: str
    data_fingerprint: str

    def __post_init__(self) -> None:
        for name in (
            "dataset_id",
            "dataset_name",
            "manifest_path",
            "manifest_sha256",
            "schema_version",
            "data_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")
        if Path(self.dataset_id).name != self.dataset_id:
            raise ValueError("dataset_id must be a safe path component.")
        relative = Path(self.manifest_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("manifest_path must be a safe relative path.")
        for name in ("dataset_id", "manifest_sha256", "data_fingerprint"):
            value = getattr(self, name)
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")

    def resolve(self, data_root: Path) -> Path:
        """Resolve this reference without permitting escape from ``data_root``."""
        root = Path(data_root).expanduser().resolve()
        resolved = (root / self.manifest_path).resolve()
        if root not in resolved.parents:
            raise TargetGenerationError("Target reference escapes the data root.")
        return resolved

    def load(
        self,
        data_root: Path,
        *,
        verify_partitions: bool = False,
    ) -> TargetDatasetManifest:
        """Load the referenced manifest and validate its immutable identity."""
        path = self.resolve(data_root)
        if not path.is_file() or _sha256_file(path) != self.manifest_sha256:
            raise TargetGenerationError("Target reference manifest failed integrity validation.")
        manifest = TargetDatasetManifest.from_json(path.read_text(encoding="utf-8"))
        if (
            manifest.dataset_id != self.dataset_id
            or manifest.dataset_name != self.dataset_name
            or manifest.schema_version != self.schema_version
            or manifest.data_fingerprint != self.data_fingerprint
            or path.parent.name != self.dataset_id
            or path.parent.parent.name != self.dataset_name
        ):
            raise TargetGenerationError("Target reference identity is inconsistent.")
        if verify_partitions:
            for partition in manifest.partitions:
                payload = PartitionedTargetDatasetWriter._safe_partition_path(
                    path.parent, partition.relative_path
                )
                if not payload.is_file() or _sha256_file(payload) != partition.sha256:
                    raise TargetGenerationError(
                        f"Target partition {partition.relative_path!r} failed integrity validation."
                    )
        return manifest

    def to_dict(self) -> dict[str, str]:
        """Return a deterministic JSON-compatible representation."""
        return {
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "schema_version": self.schema_version,
            "data_fingerprint": self.data_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class TargetDatasetWriteResult:
    """Published dataset location, manifest, and reuse status."""

    dataset_dir: Path
    manifest_path: Path
    manifest: TargetDatasetManifest
    reused: bool


@dataclass(frozen=True, slots=True)
class TargetDatasetFilter:
    """Validated row and column projection for iterative target reads."""

    symbols: tuple[str, ...] | None = None
    horizons: tuple[int, ...] | None = None
    date_start: pd.Timestamp | str | None = None
    date_end: pd.Timestamp | str | None = None
    available: bool | None = None
    columns: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.symbols is not None:
            symbols = tuple(self.symbols)
            if not symbols or any(not isinstance(value, str) or not value.strip() for value in symbols):
                raise ValueError("symbols must contain non-blank strings.")
            symbols = tuple(value.strip() for value in symbols)
            if len(set(symbols)) != len(symbols):
                raise ValueError("symbols cannot contain duplicates.")
            object.__setattr__(self, "symbols", symbols)
        if self.horizons is not None:
            horizons = tuple(self.horizons)
            if not horizons or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in horizons
            ):
                raise ValueError("horizons must contain positive integers.")
            if len(set(horizons)) != len(horizons):
                raise ValueError("horizons cannot contain duplicates.")
            object.__setattr__(self, "horizons", horizons)
        for name in ("date_start", "date_end"):
            value = getattr(self, name)
            if value is not None:
                date = pd.Timestamp(value)
                if pd.isna(date) or date.tz is not None or date != date.normalize():
                    raise ValueError(f"{name} must be a normalized date.")
                object.__setattr__(self, name, date)
        if (
            self.date_start is not None
            and self.date_end is not None
            and self.date_start > self.date_end
        ):
            raise ValueError("date_start cannot follow date_end.")
        if self.available is not None and not isinstance(self.available, bool):
            raise TypeError("available must be boolean or None.")
        if self.columns is not None:
            columns = tuple(self.columns)
            if not columns or any(not isinstance(value, str) or not value.strip() for value in columns):
                raise ValueError("columns must contain non-blank names.")
            if len(set(columns)) != len(columns):
                raise ValueError("columns cannot contain duplicates.")
            object.__setattr__(self, "columns", columns)


@dataclass(frozen=True, slots=True)
class TargetDatasetPartitionReadResult:
    """One filtered physical target partition and its manifest identity."""

    dataframe: pd.DataFrame
    partition: TargetPartitionManifest
    manifest: TargetDatasetManifest
    manifest_path: Path


class PartitionedTargetDatasetWriter:
    """Write and read immutable, content-addressed target dataset generations.

    Joblib is used deliberately as the dependency-free project storage backend:
    it preserves pandas nullable integer and datetime dtypes without requiring a
    separately installed Parquet engine. Every physical partition has a SHA-256
    checksum, and publication occurs by atomically renaming a fully written
    temporary generation directory. Existing generations are never overwritten.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: PartitionedTargetWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.config = config or PartitionedTargetWriterConfig()
        if not isinstance(self.config, PartitionedTargetWriterConfig):
            raise TypeError("config must be PartitionedTargetWriterConfig.")
        target_data_dir = self.paths.target_data_dir
        if target_data_dir is None:  # guarded by Paths.__post_init__ at runtime
            raise ValueError("paths.target_data_dir must be configured.")
        self.root = (
            Path(target_data_dir)
            / "universe"
            / self.config.dataset_name
        )
        self.last_manifest: TargetDatasetManifest | None = None

    def write(
        self,
        target_set: UniverseTargetSet,
        *,
        source_references: tuple[ArtifactReference, ...] = (),
    ) -> TargetDatasetWriteResult:
        """Validate, partition, and atomically publish one immutable generation."""
        if not isinstance(target_set, UniverseTargetSet):
            raise TypeError("target_set must be a UniverseTargetSet instance.")
        phase("validating target dataset before publication")
        validated = UniverseTargetSet(target_set.dataframe, target_set.config)
        sources = self._validate_source_references(source_references)
        frame = (
            validated.available_frame()
            if self.config.available_only
            else validated.dataframe.copy(deep=True)
        )
        if frame.empty:
            raise DataValidationError("No target rows are available for persistence.")
        frame = frame.reset_index(drop=True)
        data_fingerprint = fingerprint(frame)
        dataset_id = fingerprint(
            {
                "source_fingerprint": validated.data_fingerprint,
                "data_fingerprint": data_fingerprint,
                "target_config": validated.config,
                "writer_config": self.config,
                "source_artifacts": tuple(value.to_dict() for value in sources),
            }
        )
        self.root.mkdir(parents=True, exist_ok=True)
        dataset_dir = self.root / dataset_id
        manifest_path = dataset_dir / "manifest.json"

        with self._publication_lock():
            if dataset_dir.is_dir():
                phase("verifying existing target dataset for reuse")
                manifest = self._load_manifest_path(manifest_path)
                self._validate_manifest_contract(
                    manifest,
                    target_config=validated.config,
                    expected_dataset_id=dataset_id,
                    expected_source_fingerprint=validated.data_fingerprint,
                    expected_data_fingerprint=data_fingerprint,
                    expected_source_artifacts=sources,
                )
                self._validate_partition_files(dataset_dir, manifest)
                self._publish_latest(manifest_path, manifest)
                self.last_manifest = manifest
                return TargetDatasetWriteResult(
                    dataset_dir, manifest_path, manifest, True
                )

            temporary_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
            try:
                partitions = self._write_partitions(temporary_dir, frame)
                schema = TargetNameSchema(validated.config)
                manifest = TargetDatasetManifest(
                    dataset_id=dataset_id,
                    dataset_name=self.config.dataset_name,
                    format_version=self.config.format_version,
                    schema_version=schema.version,
                    relevance_formula_version=validated.config.relevance_formula_version,
                    created_at_utc=datetime.now(UTC).isoformat(),
                    source_fingerprint=validated.data_fingerprint,
                    source_artifacts=sources,
                    data_fingerprint=data_fingerprint,
                    target_config=asdict(validated.config),
                    partition_by=tuple(self.config.partition_by),
                    available_only=self.config.available_only,
                    columns=tuple(str(column) for column in frame.columns),
                    rows=len(frame),
                    symbols=tuple(sorted(frame[schema.symbol].unique().tolist())),
                    horizons=tuple(
                        sorted(int(value) for value in frame[schema.horizon].unique())
                    ),
                    start_date=pd.Timestamp(frame[schema.date].min()).isoformat(),
                    end_date=pd.Timestamp(frame[schema.date].max()).isoformat(),
                    partitions=partitions,
                )
                temporary_manifest = temporary_dir / "manifest.json"
                temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary_dir)
                os.replace(temporary_dir, dataset_dir)
                _fsync_directory(self.root)
            except Exception:
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)
                raise

            phase("activating published target manifest")
            self._publish_latest(manifest_path, manifest)
            self.last_manifest = manifest
            return TargetDatasetWriteResult(dataset_dir, manifest_path, manifest, False)

    def read(
        self,
        manifest_path: Path | str | None = None,
    ) -> UniverseTargetSet:
        """Load and checksum-validate a complete published target dataset."""
        resolved = (
            self._latest_manifest_path()
            if manifest_path is None
            else Path(manifest_path).expanduser().resolve()
        )
        manifest = self._load_manifest_path(resolved)
        dataset_dir = resolved.parent
        target_config = _target_config_from_mapping(manifest.target_config)
        self._validate_manifest_contract(
            manifest,
            target_config=target_config,
            expected_dataset_id=dataset_dir.name,
        )
        frames = self._load_partition_frames(dataset_dir, manifest)
        frame = pd.concat(frames, axis=0, ignore_index=True, copy=False)
        schema = TargetNameSchema(target_config)
        frame = frame.sort_values(
            [schema.date, schema.horizon, schema.symbol],
            kind="stable",
            ignore_index=True,
        )
        if tuple(frame.columns) != manifest.columns or len(frame) != manifest.rows:
            raise TargetGenerationError(
                "Loaded target partitions do not match the manifest schema or row count."
            )
        if fingerprint(frame) != manifest.data_fingerprint:
            raise TargetGenerationError(
                "Loaded target dataset fingerprint does not match its manifest."
            )
        target_set = UniverseTargetSet(frame, target_config)
        self.last_manifest = manifest
        return target_set

    def iter_partitions(
        self,
        manifest_path: Path | str | None = None,
        *,
        filter: TargetDatasetFilter | None = None,
    ) -> Iterator[TargetDatasetPartitionReadResult]:
        """Yield matching partitions one at a time without market-wide assembly."""
        query = filter or TargetDatasetFilter()
        if not isinstance(query, TargetDatasetFilter):
            raise TypeError("filter must be TargetDatasetFilter.")
        resolved = (
            self._latest_manifest_path()
            if manifest_path is None
            else Path(manifest_path).expanduser().resolve()
        )
        manifest = self._load_manifest_path(resolved)
        target_config = _target_config_from_mapping(manifest.target_config)
        self._validate_manifest_contract(
            manifest,
            target_config=target_config,
            expected_dataset_id=resolved.parent.name,
        )
        unknown = set(query.columns or ()).difference(manifest.columns)
        if unknown:
            raise DataValidationError(
                f"Requested target columns are absent: {sorted(unknown)}."
            )
        schema = TargetNameSchema(target_config)
        for partition in manifest.partitions:
            if not self._partition_matches(partition, query):
                continue
            path = self._safe_partition_path(resolved.parent, partition.relative_path)
            if not path.is_file() or _sha256_file(path) != partition.sha256:
                raise TargetGenerationError(
                    f"Target partition {partition.relative_path!r} failed integrity validation."
                )
            value = joblib.load(path)
            if (
                not isinstance(value, pd.DataFrame)
                or len(value) != partition.rows
                or tuple(value.columns) != manifest.columns
            ):
                raise TargetGenerationError(
                    f"Target partition {partition.relative_path!r} is invalid."
                )
            mask = pd.Series(True, index=value.index)
            if query.symbols is not None:
                mask &= value[schema.symbol].isin(query.symbols)
            if query.horizons is not None:
                mask &= value[schema.horizon].isin(query.horizons)
            if query.date_start is not None:
                mask &= value[schema.date] >= query.date_start
            if query.date_end is not None:
                mask &= value[schema.date] <= query.date_end
            if query.available is not None:
                mask &= value[schema.label_available].eq(query.available)
            selected = value.loc[mask]
            if selected.empty:
                del value, selected
                continue
            columns = query.columns or manifest.columns
            yield TargetDatasetPartitionReadResult(
                dataframe=selected.loc[:, columns].copy(deep=True).reset_index(drop=True),
                partition=partition,
                manifest=manifest,
                manifest_path=resolved,
            )
            del value, selected

    def read_filtered(
        self,
        manifest_path: Path | str | None = None,
        *,
        filter: TargetDatasetFilter | None = None,
    ) -> pd.DataFrame:
        """Materialize a filtered result when an in-memory table is required."""
        parts = tuple(self.iter_partitions(manifest_path, filter=filter))
        if parts:
            return pd.concat(
                [value.dataframe for value in parts],
                ignore_index=True,
                copy=False,
            )
        query = filter or TargetDatasetFilter()
        if manifest_path is None:
            resolved = self._latest_manifest_path()
        else:
            resolved = Path(manifest_path).expanduser().resolve()
        manifest = self._load_manifest_path(resolved)
        return pd.DataFrame(columns=query.columns or manifest.columns)

    @staticmethod
    def _partition_matches(
        partition: TargetPartitionManifest,
        query: TargetDatasetFilter,
    ) -> bool:
        values = partition.partition_values
        if query.symbols is not None and "Symbol" in values:
            if str(values["Symbol"]) not in query.symbols:
                return False
        if query.horizons is not None and "Horizon" in values:
            if int(values["Horizon"]) not in query.horizons:
                return False
        if "Date" in values:
            date = pd.Timestamp(str(values["Date"]))
            if query.date_start is not None and date < query.date_start:
                return False
            if query.date_end is not None and date > query.date_end:
                return False
        return True

    def _write_partitions(
        self,
        temporary_dir: Path,
        frame: pd.DataFrame,
    ) -> tuple[TargetPartitionManifest, ...]:
        manifests: list[TargetPartitionManifest] = []
        group_columns = list(self.config.partition_by)
        grouped = frame.groupby(
            group_columns,
            sort=True,
            observed=True,
            dropna=False,
        )
        total_partitions = grouped.ngroups
        phase("writing target partitions", task="partitions", total=total_partitions, unit="partitions")
        for partition_number, (raw_key, group) in enumerate(grouped):
            key = raw_key if isinstance(raw_key, tuple) else (raw_key,)
            values: dict[str, str | int] = {
                column: self._manifest_partition_value(column, value)
                for column, value in zip(group_columns, key, strict=True)
            }
            relative_dir = Path(*(
                f"{column}={self._path_partition_value(column, value)}"
                for column, value in values.items()
            ))
            partition_dir = temporary_dir / relative_dir
            partition_dir.mkdir(parents=True, exist_ok=True)
            partition_path = partition_dir / f"part-{partition_number:06d}.joblib"
            stored = group.reset_index(drop=True)
            joblib.dump(stored, partition_path, compress=self.config.compression)
            _fsync_file(partition_path)
            manifests.append(
                TargetPartitionManifest(
                    relative_path=partition_path.relative_to(temporary_dir).as_posix(),
                    partition_values=values,
                    rows=len(stored),
                    symbols=int(stored["Symbol"].nunique()),
                    sha256=_sha256_file(partition_path),
                )
            )
            phase("writing target partitions", task="partitions", completed=len(manifests),
                  total=total_partitions, unit="partitions", status=ProgressStatus.RUNNING)
        if not manifests:
            raise DataValidationError("Partitioning produced no target artifacts.")
        phase("target partitions written (manifest publication pending)", task="partitions",
              completed=len(manifests), total=total_partitions, unit="partitions", status=ProgressStatus.COMPLETED)
        return tuple(manifests)

    def _load_partition_frames(
        self,
        dataset_dir: Path,
        manifest: TargetDatasetManifest,
    ) -> list[pd.DataFrame]:
        self._validate_partition_files(dataset_dir, manifest)
        frames: list[pd.DataFrame] = []
        for partition in manifest.partitions:
            path = self._safe_partition_path(dataset_dir, partition.relative_path)
            value = joblib.load(path)
            if not isinstance(value, pd.DataFrame):
                raise TargetGenerationError(
                    f"Target partition {partition.relative_path!r} is not a DataFrame."
                )
            if len(value) != partition.rows:
                raise TargetGenerationError(
                    f"Target partition {partition.relative_path!r} row count is invalid."
                )
            frames.append(value)
        return frames

    def _validate_partition_files(
        self,
        dataset_dir: Path,
        manifest: TargetDatasetManifest,
    ) -> None:
        for partition in manifest.partitions:
            path = self._safe_partition_path(dataset_dir, partition.relative_path)
            if not path.is_file() or _sha256_file(path) != partition.sha256:
                raise TargetGenerationError(
                    f"Target partition {partition.relative_path!r} failed integrity validation."
                )

    @staticmethod
    def _safe_partition_path(dataset_dir: Path, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise TargetGenerationError("Manifest contains an unsafe partition path.")
        resolved = (dataset_dir / candidate).resolve()
        if dataset_dir.resolve() not in resolved.parents:
            raise TargetGenerationError("Manifest partition escapes its dataset root.")
        return resolved

    def _validate_manifest_contract(
        self,
        manifest: TargetDatasetManifest,
        *,
        target_config: TargetConfig,
        expected_dataset_id: str,
        expected_source_fingerprint: str | None = None,
        expected_data_fingerprint: str | None = None,
        expected_source_artifacts: tuple[ArtifactReference, ...] | None = None,
    ) -> None:
        expected_columns = (
            *TargetNameSchema(target_config).dataset_columns,
            TARGET_RELEVANCE_GRADE,
        )
        invalid = (
            manifest.dataset_id != expected_dataset_id
            or manifest.dataset_name != self.config.dataset_name
            or manifest.format_version != self.config.format_version
            or manifest.schema_version != target_config.schema_version
            or manifest.relevance_formula_version
            != target_config.relevance_formula_version
            or manifest.target_config != asdict(target_config)
            or manifest.partition_by != tuple(self.config.partition_by)
            or manifest.available_only != self.config.available_only
            or manifest.columns != expected_columns
            or any(
                value.stage is not ArtifactStage.PROCESSED
                for value in manifest.source_artifacts
            )
            or len({value.artifact_id for value in manifest.source_artifacts})
            != len(manifest.source_artifacts)
        )
        if invalid:
            raise TargetGenerationError(
                "Target dataset manifest does not match the current writer contract."
            )
        if (
            expected_source_fingerprint is not None
            and manifest.source_fingerprint != expected_source_fingerprint
        ) or (
            expected_data_fingerprint is not None
            and manifest.data_fingerprint != expected_data_fingerprint
        ):
            raise TargetGenerationError(
                "Target dataset manifest fingerprint does not match the input."
            )
        if (
            expected_source_artifacts is not None
            and manifest.source_artifacts != expected_source_artifacts
        ):
            raise TargetGenerationError(
                "Target dataset manifest processed lineage does not match the input."
            )

    def _validate_source_references(
        self,
        references: tuple[ArtifactReference, ...],
    ) -> tuple[ArtifactReference, ...]:
        if not isinstance(references, tuple):
            raise TypeError("source_references must be a tuple.")
        if any(
            not isinstance(value, ArtifactReference)
            or value.stage is not ArtifactStage.PROCESSED
            for value in references
        ):
            raise TargetGenerationError(
                "Target dataset sources must be processed artifact references."
            )
        if len({value.artifact_id for value in references}) != len(references):
            raise TargetGenerationError("Processed source references must be unique.")
        ordered = tuple(sorted(references, key=lambda value: value.name))
        data_root = Path(self.paths.data_dir)
        for reference in ordered:
            reference.load(data_root)
        return ordered

    def _load_manifest_path(self, path: Path) -> TargetDatasetManifest:
        if not path.is_file():
            raise TargetGenerationError(f"Target dataset manifest not found: {path}.")
        return TargetDatasetManifest.from_json(path.read_text(encoding="utf-8"))

    def _latest_manifest_path(self) -> Path:
        latest = self.root / "LATEST.json"
        if not latest.is_file():
            raise TargetGenerationError("No latest target dataset has been published.")
        try:
            payload = json.loads(latest.read_text(encoding="utf-8"))
            dataset_id = payload["dataset_id"]
            manifest_sha256 = payload["manifest_sha256"]
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise TargetGenerationError("Latest target dataset pointer is invalid.") from error
        if not isinstance(dataset_id, str) or Path(dataset_id).name != dataset_id:
            raise TargetGenerationError("Latest target dataset identity is unsafe.")
        manifest_path = self.root / dataset_id / "manifest.json"
        if (
            not manifest_path.is_file()
            or _sha256_file(manifest_path) != manifest_sha256
        ):
            raise TargetGenerationError(
                "Latest target dataset manifest failed integrity validation."
            )
        return manifest_path

    def _publish_latest(
        self,
        manifest_path: Path,
        manifest: TargetDatasetManifest,
    ) -> None:
        payload = json.dumps(
            {
                "dataset_id": manifest.dataset_id,
                "manifest_sha256": _sha256_file(manifest_path),
            },
            indent=2,
            sort_keys=True,
        )
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".LATEST-",
            suffix=".json",
            dir=self.root,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.root / "LATEST.json")
            _fsync_directory(self.root)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    @contextmanager
    def _publication_lock(self) -> Iterator[None]:
        lock_path = self.root / ".publish.lock"
        with lock_path.open("a+b") as lock_file:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _manifest_partition_value(
        column: str,
        value: object,
    ) -> str | int:
        if column == "Date":
            return pd.Timestamp(str(value)).strftime("%Y-%m-%d")
        if column == "Horizon":
            return int(str(value))
        return str(value)

    @staticmethod
    def _path_partition_value(column: str, value: str | int) -> str:
        if column == "Symbol":
            return quote(str(value), safe="")
        return str(value)


class PartitionedTargetDatasetReader:
    """Read full or filtered target datasets without exposing write methods."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: PartitionedTargetWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self._storage = PartitionedTargetDatasetWriter(paths, config=config)

    @property
    def root(self) -> Path:
        return self._storage.root

    def latest_reference(
        self,
        dataset_name: str | None = None,
    ) -> TargetDatasetReference:
        """Resolve a canonical latest target without assuming writer defaults."""
        name = dataset_name or self._storage.config.dataset_name
        validated = PartitionedTargetWriterConfig(dataset_name=name).dataset_name
        root = Path(self.paths.target_data_dir) / "universe" / validated
        latest = root / "LATEST.json"
        if not latest.is_file():
            raise TargetGenerationError(
                f"No latest target dataset has been published for {validated!r}."
            )
        try:
            payload = json.loads(latest.read_text(encoding="utf-8"))
            dataset_id = str(payload["dataset_id"])
            expected_sha = str(payload["manifest_sha256"])
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise TargetGenerationError("Latest target dataset pointer is invalid.") from error
        manifest_path = root / dataset_id / "manifest.json"
        if (
            Path(dataset_id).name != dataset_id
            or not manifest_path.is_file()
            or _sha256_file(manifest_path) != expected_sha
        ):
            raise TargetGenerationError(
                "Latest target dataset manifest failed integrity validation."
            )
        return self.reference(manifest_path)

    def reference(self, manifest_path: Path | str) -> TargetDatasetReference:
        """Build a validated reference from an explicit target manifest."""
        path = Path(manifest_path).expanduser().resolve()
        data_root = Path(self.paths.data_dir).expanduser().resolve()
        if data_root not in path.parents:
            raise TargetGenerationError("Target manifest is outside the configured data root.")
        manifest = TargetDatasetManifest.from_json(path.read_text(encoding="utf-8"))
        reference = TargetDatasetReference(
            dataset_id=manifest.dataset_id,
            dataset_name=manifest.dataset_name,
            manifest_path=path.relative_to(data_root).as_posix(),
            manifest_sha256=_sha256_file(path),
            schema_version=manifest.schema_version,
            data_fingerprint=manifest.data_fingerprint,
        )
        reference.load(data_root)
        return reference

    def read_reference(
        self,
        reference: TargetDatasetReference,
    ) -> UniverseTargetSet:
        """Load a target generation using its manifest-recorded storage policy."""
        storage, path = self._storage_for_reference(reference)
        return storage.read(path)

    def read_filtered_reference(
        self,
        reference: TargetDatasetReference,
        *,
        filter: TargetDatasetFilter | None = None,
    ) -> pd.DataFrame:
        """Read a projection using manifest policy rather than current defaults."""
        storage, path = self._storage_for_reference(reference)
        return storage.read_filtered(path, filter=filter)

    def _storage_for_reference(
        self,
        reference: TargetDatasetReference,
    ) -> tuple[PartitionedTargetDatasetWriter, Path]:
        if not isinstance(reference, TargetDatasetReference):
            raise TypeError("reference must be a TargetDatasetReference.")
        data_root = Path(self.paths.data_dir)
        manifest = reference.load(data_root)
        config = PartitionedTargetWriterConfig(
            dataset_name=manifest.dataset_name,
            partition_by=manifest.partition_by,
            available_only=manifest.available_only,
            format_version=manifest.format_version,
        )
        return PartitionedTargetDatasetWriter(self.paths, config=config), reference.resolve(data_root)

    def read(
        self,
        manifest_path: Path | str | None = None,
    ) -> UniverseTargetSet:
        """Load the complete validated target dataset."""
        return self._storage.read(manifest_path)

    def iter_partitions(
        self,
        manifest_path: Path | str | None = None,
        *,
        filter: TargetDatasetFilter | None = None,
    ) -> Iterator[TargetDatasetPartitionReadResult]:
        """Yield filtered target partitions incrementally."""
        return self._storage.iter_partitions(manifest_path, filter=filter)

    def read_filtered(
        self,
        manifest_path: Path | str | None = None,
        *,
        filter: TargetDatasetFilter | None = None,
    ) -> pd.DataFrame:
        """Materialize only target observations matching the filter."""
        return self._storage.read_filtered(manifest_path, filter=filter)
