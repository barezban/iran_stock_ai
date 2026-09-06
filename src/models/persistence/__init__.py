"""Public trained-model artifact persistence API."""

from .artifact import ModelArtifactReader, ModelArtifactWriter
from .contracts import (
    MODEL_ARTIFACT_FORMAT_VERSION,
    MODEL_ARTIFACT_SCHEMA_VERSION,
    MODEL_NATIVE_PAYLOAD,
    MODEL_TRAINING_EVIDENCE_PAYLOAD,
    MODEL_TRAINING_EVIDENCE_SCHEMA_VERSION,
    FoldTrainingEvidence,
    ModelArtifactAttachment,
    ModelArtifactBundle,
    ModelArtifactWriteResult,
    ParameterSelectionSource,
)

__all__ = [
    "MODEL_ARTIFACT_FORMAT_VERSION",
    "MODEL_ARTIFACT_SCHEMA_VERSION",
    "MODEL_NATIVE_PAYLOAD",
    "MODEL_TRAINING_EVIDENCE_PAYLOAD",
    "MODEL_TRAINING_EVIDENCE_SCHEMA_VERSION",
    "FoldTrainingEvidence",
    "ModelArtifactAttachment",
    "ModelArtifactBundle",
    "ModelArtifactReader",
    "ModelArtifactWriteResult",
    "ModelArtifactWriter",
    "ParameterSelectionSource",
]
