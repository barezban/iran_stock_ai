"""Immutable contracts for persisted trained-model artifacts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from src.core.artifacts import ArtifactManifest, ArtifactReference

from ..estimators import XGBoostEstimatorAdapter


MODEL_ARTIFACT_SCHEMA_VERSION = "1"
MODEL_ARTIFACT_FORMAT_VERSION = "1"
MODEL_NATIVE_PAYLOAD = "model.ubj"

_SAFE_ATTACHMENT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RESERVED_NAMES = frozenset({MODEL_NATIVE_PAYLOAD, "manifest.json", "LATEST.json"})


@dataclass(frozen=True, slots=True)
class ModelArtifactAttachment:
    """One immutable, checksum-protected auxiliary model payload.

    Attachments are intentionally opaque to the persistence layer.  A later
    classifier trainer can therefore publish an isotonic calibrator without
    coupling this generic artifact contract to a particular serializer.
    """

    name: str
    payload: bytes
    media_type: str = "application/octet-stream"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("attachment name must be a string.")
        name = self.name.strip()
        if not _SAFE_ATTACHMENT_NAME.fullmatch(name) or name in _RESERVED_NAMES:
            raise ValueError("attachment name must be a safe, non-reserved file name.")
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ValueError("attachment payload must be non-empty bytes.")
        if not isinstance(self.media_type, str) or not self.media_type.strip():
            raise ValueError("attachment media_type cannot be blank.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "media_type", self.media_type.strip())


@dataclass(frozen=True, slots=True)
class ModelArtifactWriteResult:
    """Result of atomically publishing one trained-model generation."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    reused: bool


@dataclass(frozen=True, slots=True)
class ModelArtifactBundle:
    """A validated native adapter and its persisted artifact metadata."""

    adapter: XGBoostEstimatorAdapter
    reference: ArtifactReference
    manifest: ArtifactManifest
    attachments: Mapping[str, bytes] = field(default_factory=dict)
    attachment_media_types: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.adapter, XGBoostEstimatorAdapter):
            raise TypeError("adapter must be XGBoostEstimatorAdapter.")
        if not isinstance(self.reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        if not isinstance(self.manifest, ArtifactManifest):
            raise TypeError("manifest must be ArtifactManifest.")
        attachments = dict(self.attachments)
        media_types = dict(self.attachment_media_types)
        if set(attachments) != set(media_types):
            raise ValueError("Every attachment must have one media type.")
        if any(not isinstance(value, bytes) for value in attachments.values()):
            raise TypeError("Loaded attachment values must be bytes.")
        object.__setattr__(self, "attachments", MappingProxyType(attachments))
        object.__setattr__(
            self,
            "attachment_media_types",
            MappingProxyType(media_types),
        )
