"""Compose application completion records without owning domain persistence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.run_manifest import RunOutput, RunStage

if TYPE_CHECKING:
    from .daily_preparation import (
        DailyPersistedCrossSectionalResult,
        DailyPreparationResult,
    )
    from .production import FoldModelTrainingResult


def artifact_outputs(
    values: Mapping[object, ArtifactReference],
) -> dict[str, RunOutput]:
    """Retain exact named references in a JSON-safe stage inventory."""
    return {str(key): RunOutput.artifact(value) for key, value in values.items()}


def preparation_stages(
    result: (
        DailyPreparationResult
        | DailyPersistedCrossSectionalResult
        | FoldModelTrainingResult
    ),
) -> tuple[RunStage, ...]:
    """The shared raw-to-feature graph, including the nonpersistent input stage."""
    return (
        RunStage(
            "ingestion", details={"symbol_count": str(len(result.processed_artifacts))}
        ),
        RunStage(
            "preprocessing",
            artifact_outputs(result.processed_artifacts),
            symbol_stage=ArtifactStage.PROCESSED,
        ),
        RunStage(
            "per_symbol_features",
            artifact_outputs(result.per_symbol_feature_artifacts),
            symbol_stage=ArtifactStage.FEATURES,
        ),
        RunStage(
            "cross_sectional_features",
            {
                "universe": RunOutput.artifact(result.cross_sectional_reference),
            },
        ),
    )


def training_stages(
    result: FoldModelTrainingResult,
    *,
    candidate_artifacts: Mapping[str, ArtifactReference],
    planning_details: Mapping[str, str],
) -> tuple[RunStage, ...]:
    """Inventory the full offline fold graph, including held-out predictions."""
    selections = artifact_outputs(result.selection_artifacts)
    selections.update(
        {
            f"candidate:{k}": RunOutput.artifact(v)
            for k, v in candidate_artifacts.items()
        }
    )
    models = {
        f"model:{key.name}": RunOutput.artifact(ref)
        for key, ref in result.model_references.items()
    }
    models.update(
        {
            f"prediction:{key.name}": RunOutput.artifact(ref)
            for key, ref in result.prediction_references.items()
        }
    )
    return (
        *preparation_stages(result),
        RunStage("targets", {"universe": RunOutput(result.target_reference.to_dict())}),
        RunStage("walk_forward_planning", details=planning_details),
        RunStage("feature_selection", selections),
        RunStage("dataset_building", artifact_outputs(result.dataset_artifacts)),
        RunStage(
            "model_training",
            models,
            {
                "training_fingerprint": result.model_training.data_fingerprint,
                "model_count": str(len(result.model_references)),
            },
        ),
    )
