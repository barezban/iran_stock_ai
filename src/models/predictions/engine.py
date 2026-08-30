"""Unified prediction publication façade for all trained model families."""

from __future__ import annotations

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.dataset_builder import TargetFoldDataset

from ..contracts import ModelTrainingSpec
from ..quantile import JointQuantilePrediction
from .artifact import PredictionArtifactWriter
from .assembly import ModelPredictionAssembler
from .contracts import PredictionArtifactWriteResult


class PredictionArtifactEngine:
    """Assemble aligned fold outputs and publish one lineage-complete artifact."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        assembler: ModelPredictionAssembler | None = None,
        writer: PredictionArtifactWriter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.assembler = assembler or ModelPredictionAssembler()
        self.writer = writer or PredictionArtifactWriter(paths)
        if not isinstance(self.assembler, ModelPredictionAssembler):
            raise TypeError("assembler must be ModelPredictionAssembler.")
        if not isinstance(self.writer, PredictionArtifactWriter):
            raise TypeError("writer must be PredictionArtifactWriter.")

    def publish_quantiles(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        *,
        validation: JointQuantilePrediction,
        test: JointQuantilePrediction,
        code_version: str,
    ) -> PredictionArtifactWriteResult:
        value = self.assembler.assemble_quantiles(
            specification,
            dataset,
            model_reference,
            validation=validation,
            test=test,
        )
        return self.writer.write(value, code_version=code_version)

    def publish_classifier(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        *,
        raw_validation: object,
        calibrated_validation: object,
        raw_test: object,
        calibrated_test: object,
        code_version: str,
    ) -> PredictionArtifactWriteResult:
        value = self.assembler.assemble_classifier(
            specification,
            dataset,
            model_reference,
            raw_validation=raw_validation,
            calibrated_validation=calibrated_validation,
            raw_test=raw_test,
            calibrated_test=calibrated_test,
        )
        return self.writer.write(value, code_version=code_version)

    def publish_ranking(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
        model_reference: ArtifactReference,
        *,
        validation_score: object,
        test_score: object,
        code_version: str,
    ) -> PredictionArtifactWriteResult:
        value = self.assembler.assemble_ranking(
            specification,
            dataset,
            model_reference,
            validation_score=validation_score,
            test_score=test_score,
        )
        return self.writer.write(value, code_version=code_version)
