"""Atomic persistence public API for model-evaluation runs."""

from .contracts import (
    ACCEPTANCE_PAYLOAD,
    EVALUATION_ARTIFACT_FORMAT_VERSION,
    EVALUATION_ARTIFACT_NAME,
    EVALUATION_ARTIFACT_SCHEMA_VERSION,
    EVALUATION_PAYLOADS,
    FOLD_METRICS_PAYLOAD,
    POOLED_METRICS_PAYLOAD,
    RUN_METADATA_PAYLOAD,
    EvaluationArtifactBundle,
    EvaluationArtifactWriteResult,
)
from .reader import EvaluationArtifactReader
from .writer import EvaluationArtifactWriter

__all__ = [
    "ACCEPTANCE_PAYLOAD",
    "EVALUATION_ARTIFACT_FORMAT_VERSION",
    "EVALUATION_ARTIFACT_NAME",
    "EVALUATION_ARTIFACT_SCHEMA_VERSION",
    "EVALUATION_PAYLOADS",
    "FOLD_METRICS_PAYLOAD",
    "POOLED_METRICS_PAYLOAD",
    "RUN_METADATA_PAYLOAD",
    "EvaluationArtifactBundle",
    "EvaluationArtifactReader",
    "EvaluationArtifactWriter",
    "EvaluationArtifactWriteResult",
]
