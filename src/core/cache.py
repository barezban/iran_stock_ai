"""Content-addressed, metadata-backed cache infrastructure."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Iterator, Mapping

import joblib
import numpy as np
import pandas as pd

from .exceptions import CacheCorruptionError, CacheMissError


CACHE_SCHEMA_VERSION = 1
SERIALIZER = "joblib"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_file(path: Path) -> None:
    """Flush a completed file to durable storage before publication."""
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    """Flush directory entry changes where the platform supports it."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        # Some filesystems do not support fsync on directories.
        pass
    finally:
        os.close(descriptor)


def _json_value(value: Any) -> Any:
    """Convert common configuration values to stable JSON-compatible data."""
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_value(item) for item in value), key=repr)
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported stable JSON value: {type(value).__name__}")


def fingerprint(value: Any) -> str:
    """Return a deterministic SHA-256 fingerprint for data or configuration."""
    digest = hashlib.sha256()

    if isinstance(value, pd.DataFrame):
        digest.update(b"pandas.DataFrame\0")
        digest.update(
            json.dumps(
                {
                    "columns": [str(column) for column in value.columns],
                    "dtypes": [str(dtype) for dtype in value.dtypes],
                    "index_names": [str(name) for name in value.index.names],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        )
        digest.update(pd.util.hash_pandas_object(value, index=True).values.tobytes())
        return digest.hexdigest()

    if isinstance(value, pd.Series):
        digest.update(b"pandas.Series\0")
        digest.update(str(value.name).encode())
        digest.update(str(value.dtype).encode())
        digest.update(pd.util.hash_pandas_object(value, index=True).values.tobytes())
        return digest.hexdigest()

    if isinstance(value, np.ndarray) and value.dtype.hasobject is False:
        digest.update(b"numpy.ndarray\0")
        digest.update(str(value.dtype).encode())
        digest.update(repr(value.shape).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
        return digest.hexdigest()

    try:
        normalized = _json_value(value)
        payload = json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        payload = pickle.dumps(value, protocol=5)
    digest.update(payload)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    """Immutable identity for one reproducible cached computation."""

    namespace: str
    name: str
    version: str
    input_fingerprint: str
    config_fingerprint: str
    code_version: str = ""

    def __post_init__(self) -> None:
        for field_name in ("namespace", "name", "version", "input_fingerprint"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"Cache identity {field_name} cannot be empty.")

    @property
    def digest(self) -> str:
        """Stable digest used for safe cache filenames."""
        payload = json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def create(
        cls,
        *,
        namespace: str,
        name: str,
        input_data: Any,
        config: Any = None,
        version: str = "1",
        code_version: str = "",
    ) -> "CacheIdentity":
        """Build an identity by fingerprinting explicit inputs and configuration."""
        return cls(
            namespace=namespace,
            name=name,
            version=version,
            input_fingerprint=fingerprint(input_data),
            config_fingerprint=fingerprint(config),
            code_version=code_version,
        )


@dataclass(frozen=True, slots=True)
class CacheMetadata:
    """Metadata required to validate and reproduce a cache artifact."""

    schema_version: int
    identity: CacheIdentity
    identity_digest: str
    artifact_file: str
    artifact_sha256: str
    serializer: str
    created_at_utc: str
    python_version: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "CacheMetadata":
        try:
            values = json.loads(payload)
            values["identity"] = CacheIdentity(**values["identity"])
            return cls(**values)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise CacheCorruptionError("Cache metadata is invalid.") from exc


class CacheManager:
    """Persist and validate artifacts using explicit cache identities."""

    def __init__(self, cache_dir: str | os.PathLike[str]) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, identity: CacheIdentity) -> Path:
        directory = self.cache_dir / identity.digest[:2]
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _metadata_path(self, identity: CacheIdentity) -> Path:
        return self._entry_dir(identity) / f"{identity.digest}.json"

    def _lock_path(self, identity: CacheIdentity) -> Path:
        return self._entry_dir(identity) / f"{identity.digest}.lock"

    @contextmanager
    def _locked(self, identity: CacheIdentity) -> Iterator[None]:
        lock_path = self._lock_path(identity)
        with lock_path.open("a+b") as lock_file:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_metadata(self, identity: CacheIdentity) -> CacheMetadata:
        metadata_path = self._metadata_path(identity)
        if not metadata_path.is_file():
            raise CacheMissError(f"Cache miss for {identity.namespace}/{identity.name}.")
        metadata = CacheMetadata.from_json(metadata_path.read_text(encoding="utf-8"))
        if metadata.schema_version != CACHE_SCHEMA_VERSION:
            raise CacheMissError("Cache schema version is no longer supported.")
        if metadata.serializer != SERIALIZER:
            raise CacheCorruptionError("Cache serializer metadata is unsupported.")
        if metadata.identity != identity or metadata.identity_digest != identity.digest:
            raise CacheCorruptionError("Cache identity metadata does not match the request.")
        return metadata

    def _artifact_path(
        self,
        identity: CacheIdentity,
        metadata: CacheMetadata,
    ) -> Path:
        expected_name = (
            f"{identity.digest}.{metadata.artifact_sha256}.joblib"
        )
        if (
            Path(metadata.artifact_file).name != metadata.artifact_file
            or metadata.artifact_file != expected_name
        ):
            raise CacheCorruptionError("Cache metadata contains an unsafe artifact path.")
        return self._entry_dir(identity) / metadata.artifact_file

    def metadata(self, identity: CacheIdentity) -> CacheMetadata:
        """Return validated metadata for an existing cache identity."""
        with self._locked(identity):
            metadata = self._read_metadata(identity)
            self._artifact_path(identity, metadata)
            return metadata

    def exists(self, identity: CacheIdentity) -> bool:
        """Return whether a complete, checksum-valid cache entry exists."""
        try:
            metadata = self._read_metadata(identity)
            artifact_path = self._artifact_path(identity, metadata)
            return (
                artifact_path.is_file()
                and _sha256_file(artifact_path) == metadata.artifact_sha256
            )
        except (CacheMissError, CacheCorruptionError, OSError):
            return False

    def load(self, identity: CacheIdentity) -> Any:
        """Load an artifact after identity and checksum validation."""
        with self._locked(identity):
            metadata = self._read_metadata(identity)
            artifact_path = self._artifact_path(identity, metadata)
            if not artifact_path.is_file():
                raise CacheCorruptionError("Cache artifact is missing.")
            if _sha256_file(artifact_path) != metadata.artifact_sha256:
                raise CacheCorruptionError("Cache artifact checksum does not match metadata.")
            try:
                return joblib.load(artifact_path)
            except Exception as exc:
                raise CacheCorruptionError("Cache artifact cannot be deserialized.") from exc

    def save(self, identity: CacheIdentity, obj: Any) -> CacheMetadata:
        """Atomically publish an artifact and its reproducibility metadata."""
        with self._locked(identity):
            entry_dir = self._entry_dir(identity)
            file_descriptor, temporary_name = tempfile.mkstemp(
                dir=entry_dir,
                prefix=f".{identity.digest}.",
                suffix=".tmp",
            )
            os.close(file_descriptor)
            temporary_path = Path(temporary_name)
            try:
                joblib.dump(obj, temporary_path)
                _fsync_file(temporary_path)
                artifact_sha256 = _sha256_file(temporary_path)
                artifact_name = f"{identity.digest}.{artifact_sha256}.joblib"
                artifact_path = entry_dir / artifact_name
                os.replace(temporary_path, artifact_path)
                _fsync_directory(entry_dir)

                metadata = CacheMetadata(
                    schema_version=CACHE_SCHEMA_VERSION,
                    identity=identity,
                    identity_digest=identity.digest,
                    artifact_file=artifact_name,
                    artifact_sha256=artifact_sha256,
                    serializer=SERIALIZER,
                    created_at_utc=datetime.now(UTC).isoformat(),
                    python_version=platform.python_version(),
                )
                metadata_descriptor, metadata_name = tempfile.mkstemp(
                    dir=entry_dir,
                    prefix=f".{identity.digest}.",
                    suffix=".json.tmp",
                )
                try:
                    with os.fdopen(metadata_descriptor, "w", encoding="utf-8") as stream:
                        stream.write(metadata.to_json())
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(metadata_name, self._metadata_path(identity))
                    _fsync_directory(entry_dir)
                finally:
                    Path(metadata_name).unlink(missing_ok=True)

                for old_artifact in entry_dir.glob(f"{identity.digest}.*.joblib"):
                    if old_artifact != artifact_path:
                        old_artifact.unlink(missing_ok=True)
                return metadata
            finally:
                temporary_path.unlink(missing_ok=True)

    def invalidate(self, identity: CacheIdentity) -> bool:
        """Remove one cache identity and return whether anything was deleted."""
        deleted = False
        with self._locked(identity):
            metadata_path = self._metadata_path(identity)
            if metadata_path.exists():
                metadata_path.unlink()
                deleted = True
            for artifact in self._entry_dir(identity).glob(
                f"{identity.digest}.*.joblib"
            ):
                artifact.unlink()
                deleted = True
        return deleted
