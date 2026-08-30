"""Public trained-model artifact persistence API."""

from .artifact import ModelArtifactReader, ModelArtifactWriter
from .contracts import (
    MODEL_ARTIFACT_FORMAT_VERSION,
    MODEL_ARTIFACT_SCHEMA_VERSION,
    MODEL_NATIVE_PAYLOAD,
    ModelArtifactAttachment,
    ModelArtifactBundle,
    ModelArtifactWriteResult,
)

__all__ = [
    "MODEL_ARTIFACT_FORMAT_VERSION",
    "MODEL_ARTIFACT_SCHEMA_VERSION",
    "MODEL_NATIVE_PAYLOAD",
    "ModelArtifactAttachment",
    "ModelArtifactBundle",
    "ModelArtifactReader",
    "ModelArtifactWriteResult",
    "ModelArtifactWriter",
]
