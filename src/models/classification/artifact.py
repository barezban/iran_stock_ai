"""Validated reconstruction of calibrated classifier artifacts."""

from __future__ import annotations

from dataclasses import dataclass

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.exceptions import ArtifactContractError

from ..persistence import ModelArtifactBundle, ModelArtifactReader
from .calibration import (
    ISOTONIC_CALIBRATOR_ATTACHMENT,
    CalibratedBinaryClassifier,
    IsotonicCalibrationModel,
)
from .estimator import BinaryXGBoostClassifierAdapter


@dataclass(frozen=True, slots=True)
class CalibratedClassifierArtifactBundle:
    model: CalibratedBinaryClassifier
    artifact: ModelArtifactBundle


class CalibratedClassifierArtifactReader:
    """Load native classifier bytes and their checksum-bound JSON calibrator."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.model_reader = ModelArtifactReader(paths)

    def read(self, reference: ArtifactReference) -> CalibratedClassifierArtifactBundle:
        artifact = self.model_reader.read(reference, BinaryXGBoostClassifierAdapter)
        payload = artifact.attachments.get(ISOTONIC_CALIBRATOR_ATTACHMENT)
        if payload is None:
            raise ArtifactContractError(
                "Classifier artifact has no isotonic calibrator."
            )
        if (
            artifact.attachment_media_types.get(ISOTONIC_CALIBRATOR_ATTACHMENT)
            != "application/json"
        ):
            raise ArtifactContractError("Classifier calibrator media type is invalid.")
        try:
            calibrator = IsotonicCalibrationModel.from_bytes(payload)
            model = CalibratedBinaryClassifier(
                adapter=artifact.adapter,
                calibrator=calibrator,
            )
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Classifier calibrator failed identity validation."
            ) from error
        return CalibratedClassifierArtifactBundle(model=model, artifact=artifact)
