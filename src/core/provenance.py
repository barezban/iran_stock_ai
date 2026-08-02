"""Immutable source provenance for reproducible data ingestion."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


DATAFRAME_PROVENANCE_ATTR = "iran_stock_ai.source_provenance"


def _canonicalize(value: Any) -> Any:
    """Convert configuration values to deterministic JSON-compatible data."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _canonicalize(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def configuration_fingerprint(config: object) -> str:
    """Return a stable SHA-256 identity for a loader configuration."""
    payload = json.dumps(
        _canonicalize(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """Audit identity for one successfully ingested source file."""

    source_path: Path
    source_sha256: str
    source_size_bytes: int
    source_modified_at: datetime
    loaded_at: datetime
    loader_name: str
    loader_config_sha256: str

    def __post_init__(self) -> None:
        if not self.source_path.is_absolute():
            raise ValueError("Provenance source_path must be absolute.")
        digests = (self.source_sha256, self.loader_config_sha256)
        if any(
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in digests
        ):
            raise ValueError("Provenance fingerprints must be SHA-256 hex digests.")
        if self.source_size_bytes <= 0:
            raise ValueError("Provenance source size must be positive.")
        if not self.loader_name.strip():
            raise ValueError("Provenance loader name cannot be blank.")
        if self.source_modified_at.tzinfo is None or self.loaded_at.tzinfo is None:
            raise ValueError("Provenance timestamps must be timezone-aware.")

    @classmethod
    def capture(
        cls,
        source: Path,
        *,
        loader_name: str,
        config: object,
    ) -> SourceProvenance:
        """Capture source content and loader configuration identities."""
        resolved = source.expanduser().resolve()
        stat = resolved.stat()
        return cls(
            source_path=resolved,
            source_sha256=_sha256_file(resolved),
            source_size_bytes=stat.st_size,
            source_modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            loaded_at=datetime.now(UTC),
            loader_name=loader_name,
            loader_config_sha256=configuration_fingerprint(config),
        )
