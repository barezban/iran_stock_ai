"""Immutable contracts for persisted model-evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.artifacts import ArtifactManifest

from ..contracts import EvaluationRun, EvaluationRunReference


EVALUATION_ARTIFACT_SCHEMA_VERSION = "1"
EVALUATION_ARTIFACT_FORMAT_VERSION = "1"
EVALUATION_ARTIFACT_NAME = "model_evaluation:run"

RUN_METADATA_PAYLOAD = "run.json"
FOLD_METRICS_PAYLOAD = "fold_metrics.json"
POOLED_METRICS_PAYLOAD = "pooled_metrics.json"
ACCEPTANCE_PAYLOAD = "acceptance.json"
EVALUATION_PAYLOADS = (
    RUN_METADATA_PAYLOAD,
    FOLD_METRICS_PAYLOAD,
    POOLED_METRICS_PAYLOAD,
    ACCEPTANCE_PAYLOAD,
)


@dataclass(frozen=True, slots=True)
class EvaluationArtifactWriteResult:
    """Result of atomically publishing one evaluation generation."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: EvaluationRunReference
    run: EvaluationRun
    reused: bool

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_dir, Path) or not isinstance(
            self.manifest_path, Path
        ):
            raise TypeError(
                "artifact_dir and manifest_path must be pathlib.Path values."
            )
        if not isinstance(self.manifest, ArtifactManifest):
            raise TypeError("manifest must be ArtifactManifest.")
        if not isinstance(self.reference, EvaluationRunReference):
            raise TypeError("reference must be EvaluationRunReference.")
        if not isinstance(self.run, EvaluationRun):
            raise TypeError("run must be EvaluationRun.")
        if self.reference.reference.artifact_id != self.manifest.artifact_id:
            raise ValueError("Evaluation manifest and reference differ.")
        if self.reference.evaluation_fingerprint != self.run.data_fingerprint:
            raise ValueError("Evaluation reference and run fingerprints differ.")
        if not isinstance(self.reused, bool):
            raise TypeError("reused must be boolean.")


@dataclass(frozen=True, slots=True)
class EvaluationArtifactBundle:
    """Checksum-verified evaluation run and its persisted metadata."""

    run: EvaluationRun
    manifest: ArtifactManifest
    reference: EvaluationRunReference

    def __post_init__(self) -> None:
        if not isinstance(self.run, EvaluationRun):
            raise TypeError("run must be EvaluationRun.")
        if not isinstance(self.manifest, ArtifactManifest):
            raise TypeError("manifest must be ArtifactManifest.")
        if not isinstance(self.reference, EvaluationRunReference):
            raise TypeError("reference must be EvaluationRunReference.")
        if self.reference.reference.artifact_id != self.manifest.artifact_id:
            raise ValueError("Evaluation manifest and reference differ.")
        if (
            self.reference.evaluation_fingerprint != self.run.data_fingerprint
            or self.manifest.data_fingerprint != self.run.data_fingerprint
        ):
            raise ValueError("Loaded evaluation identities differ.")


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
    "EvaluationArtifactWriteResult",
]
