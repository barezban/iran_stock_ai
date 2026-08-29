"""Atomic canonical persistence for cleaned per-symbol market data."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterator

import joblib
import pandas as pd

from config.constants import DATE_COLUMN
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
from src.core.stock_data import StockData


PROCESSED_ARTIFACT_SCHEMA_VERSION = "1"
PROCESSED_ARTIFACT_FORMAT_VERSION = "1"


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
class ProcessedDataWriterConfig:
    """Physical format and compression policy for cleaned stock artifacts."""

    compression: int = 3
    schema_version: str = PROCESSED_ARTIFACT_SCHEMA_VERSION
    format_version: str = PROCESSED_ARTIFACT_FORMAT_VERSION
    producer: str = "ProcessedDataWriter"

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
class ProcessedDataWriteResult:
    """Published processed artifact and its lightweight canonical reference."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    reused: bool


@dataclass(frozen=True, slots=True)
class ProcessedDataReadResult:
    """One validated processed frame and the lineage reference that loaded it."""

    symbol: str
    dataframe: pd.DataFrame
    manifest: ArtifactManifest
    reference: ArtifactReference


class ProcessedDataWriter:
    """Atomically publish immutable cleaned data under ``data/processed``.

    A generation is content addressed and never overwritten. Publication first
    completes in a temporary sibling directory and then uses an atomic rename.
    Only the small ``LATEST.json`` reference is replaceable.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: ProcessedDataWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.config = config or ProcessedDataWriterConfig()
        if not isinstance(self.config, ProcessedDataWriterConfig):
            raise TypeError("config must be ProcessedDataWriterConfig.")
        if self.paths.processed_data_dir is None or self.paths.data_dir is None:
            raise ValueError("Processed and root data directories must be configured.")
        self.root = Path(self.paths.processed_data_dir) / "symbols"

    def write(
        self,
        stock: StockData,
        *,
        configuration_fingerprint: str,
        code_version: str,
    ) -> ProcessedDataWriteResult:
        """Validate and atomically publish one cleaned in-memory stock."""
        if not isinstance(stock, StockData):
            raise TypeError("stock must be a StockData instance.")
        StockData.validate_frame(
            stock.data,
            require_sorted=True,
            enforce_price_bounds=True,
            enforce_positive_prices=True,
            allow_missing_prices=False,
        )
        symbol_root = self._symbol_root(stock.symbol)
        symbol_root.mkdir(parents=True, exist_ok=True)

        with self._publication_lock(symbol_root):
            temporary_dir = Path(
                tempfile.mkdtemp(prefix=".tmp-", dir=symbol_root)
            )
            try:
                payload_path = temporary_dir / "processed.joblib"
                joblib.dump(
                    stock.data,
                    payload_path,
                    compress=self.config.compression,
                )
                _fsync_file(payload_path)
                partition = ArtifactPartition(
                    relative_path=payload_path.name,
                    sha256=sha256_file(payload_path),
                    size_bytes=payload_path.stat().st_size,
                    rows=stock.row_count,
                )
                manifest = self._manifest(
                    stock,
                    partition,
                    configuration_fingerprint=configuration_fingerprint,
                    code_version=code_version,
                )
                generation_dir = symbol_root / manifest.artifact_id
                manifest_path = generation_dir / "manifest.json"

                if generation_dir.exists():
                    existing = self._validate_existing(
                        generation_dir,
                        expected=manifest,
                    )
                    reference = self._reference(existing, manifest_path)
                    self._publish_latest(symbol_root, reference)
                    return ProcessedDataWriteResult(
                        artifact_dir=generation_dir,
                        manifest_path=manifest_path,
                        manifest=existing,
                        reference=reference,
                        reused=True,
                    )

                temporary_manifest = temporary_dir / "manifest.json"
                temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary_dir)
                os.replace(temporary_dir, generation_dir)
                _fsync_directory(symbol_root)

                reference = self._reference(manifest, manifest_path)
                self._publish_latest(symbol_root, reference)
                return ProcessedDataWriteResult(
                    artifact_dir=generation_dir,
                    manifest_path=manifest_path,
                    manifest=manifest,
                    reference=reference,
                    reused=False,
                )
            finally:
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)

    def _manifest(
        self,
        stock: StockData,
        partition: ArtifactPartition,
        *,
        configuration_fingerprint: str,
        code_version: str,
    ) -> ArtifactManifest:
        columns = tuple(
            ArtifactColumn(
                name=str(column),
                dtype=str(stock.data[column].dtype),
                nullable=bool(stock.data[column].isna().any()),
                role="observation_key" if column == DATE_COLUMN else "data",
            )
            for column in stock.data.columns
        )
        attributes: dict[str, str | int | bool | None] = {
            "symbol": stock.symbol,
            "start_date": stock.start_date.isoformat(),
            "end_date": stock.end_date.isoformat(),
            "index_name": (
                str(stock.data.index.name) if stock.data.index.name is not None else None
            ),
            "index_dtype": str(stock.data.index.dtype),
        }
        if stock.provenance is not None:
            attributes.update(
                source_sha256=stock.provenance.source_sha256,
                source_size_bytes=stock.provenance.source_size_bytes,
                loader_name=stock.provenance.loader_name,
                loader_config_sha256=stock.provenance.loader_config_sha256,
            )
        return ArtifactManifest.create(
            stage=ArtifactStage.PROCESSED,
            name=stock.symbol,
            schema_version=self.config.schema_version,
            storage_format="joblib",
            format_version=self.config.format_version,
            producer=self.config.producer,
            configuration_fingerprint=configuration_fingerprint,
            data_fingerprint=fingerprint(stock.data),
            code_version=code_version,
            partitions=(partition,),
            rows=stock.row_count,
            columns=columns,
            attributes=attributes,
        )

    def _validate_existing(
        self,
        generation_dir: Path,
        *,
        expected: ArtifactManifest,
    ) -> ArtifactManifest:
        manifest_path = generation_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactContractError(
                "Existing processed generation has no manifest."
            )
        existing = ArtifactManifest.from_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing.artifact_id != expected.artifact_id:
            raise ArtifactContractError(
                "Existing processed generation identity is inconsistent."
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
            relative_manifest = manifest_path.relative_to(data_root).as_posix()
        except ValueError as error:
            raise ArtifactContractError(
                "Processed manifest must reside beneath paths.data_dir."
            ) from error
        return manifest.reference(
            manifest_path=relative_manifest,
            manifest_sha256=sha256_file(manifest_path),
        )

    @staticmethod
    @contextmanager
    def _publication_lock(symbol_root: Path) -> Iterator[None]:
        lock_path = symbol_root / ".publish.lock"
        with lock_path.open("a+b") as lock_file:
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

    def _symbol_root(self, symbol: str) -> Path:
        symbol_digest = sha256(symbol.encode("utf-8")).hexdigest()
        return self.root / symbol_digest[:2] / symbol_digest


class ProcessedDataReader:
    """Discover and load canonical processed frames for downstream stages."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if paths.processed_data_dir is None or paths.data_dir is None:
            raise ValueError("Processed and root data directories must be configured.")
        self.paths = paths
        self.root = Path(paths.processed_data_dir) / "symbols"

    def latest(self, symbol: str) -> ArtifactReference:
        """Return the latest published processed reference for one symbol."""
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-blank string.")
        normalized = symbol.strip()
        digest = sha256(normalized.encode("utf-8")).hexdigest()
        latest_path = self.root / digest[:2] / digest / "LATEST.json"
        if not latest_path.is_file():
            raise ArtifactContractError(
                f"No processed artifact is published for symbol {normalized!r}."
            )
        reference = ArtifactReference.from_json(
            latest_path.read_text(encoding="utf-8")
        )
        if reference.stage is not ArtifactStage.PROCESSED or reference.name != normalized:
            raise ArtifactContractError(
                "Processed latest reference has an inconsistent identity."
            )
        return reference

    def latest_references(self) -> tuple[ArtifactReference, ...]:
        """Discover latest processed references without loading their frames."""
        if not self.root.exists():
            return ()
        references = tuple(
            ArtifactReference.from_json(path.read_text(encoding="utf-8"))
            for path in self.root.glob("*/*/LATEST.json")
        )
        if any(value.stage is not ArtifactStage.PROCESSED for value in references):
            raise ArtifactContractError(
                "Processed storage contains a latest reference for another stage."
            )
        names = tuple(value.name for value in references)
        if len(names) != len(set(name.casefold() for name in names)):
            raise ArtifactContractError(
                "Processed storage contains duplicate normalized symbols."
            )
        return tuple(sorted(references, key=lambda value: value.name))

    def read(self, reference: ArtifactReference) -> ProcessedDataReadResult:
        """Load one checksum- and schema-validated processed DataFrame."""
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be an ArtifactReference.")
        if reference.stage is not ArtifactStage.PROCESSED:
            raise ArtifactContractError("Reference is not a processed-data artifact.")
        manifest = reference.load(Path(self.paths.data_dir), verify_partitions=True)
        if len(manifest.partitions) != 1:
            raise ArtifactContractError(
                "A per-symbol processed artifact must contain exactly one partition."
            )
        manifest_path = reference.resolve(Path(self.paths.data_dir))
        payload_path = manifest.partitions[0].resolve(manifest_path.parent)
        value = joblib.load(payload_path)
        if not isinstance(value, pd.DataFrame):
            raise ArtifactContractError("Processed artifact payload is not a DataFrame.")
        self._validate_frame(value, manifest, reference.name)
        return ProcessedDataReadResult(
            symbol=reference.name,
            dataframe=value,
            manifest=manifest,
            reference=reference,
        )

    @staticmethod
    def _validate_frame(
        frame: pd.DataFrame,
        manifest: ArtifactManifest,
        symbol: str,
    ) -> None:
        StockData.validate_frame(
            frame,
            require_sorted=True,
            enforce_price_bounds=True,
            enforce_positive_prices=True,
            allow_missing_prices=False,
        )
        if len(frame) != manifest.rows or fingerprint(frame) != manifest.data_fingerprint:
            raise ArtifactContractError(
                f"Processed payload for {symbol!r} does not match its manifest."
            )
        observed_schema = tuple(
            (str(column), str(frame[column].dtype), bool(frame[column].isna().any()))
            for column in frame.columns
        )
        expected_schema = tuple(
            (column.name, column.dtype, column.nullable)
            for column in manifest.columns
        )
        if observed_schema != expected_schema:
            raise ArtifactContractError(
                f"Processed payload schema for {symbol!r} is inconsistent."
            )
