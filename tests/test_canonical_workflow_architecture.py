"""Ensure only the canonical production workflow remains publicly reachable."""

from __future__ import annotations

import importlib.util

import src.dataset_builder as dataset_builder
import src.execution as execution
import src.features as features
import src.preprocessing as preprocessing


def test_removed_compatibility_modules_are_not_importable() -> None:
    removed_modules = (
        "src.features.selection_artifact",
        "src.features.supervised_selection",
        "src.dataset_builder.artifact_writer",
        "src.dataset_builder.configuration",
        "src.dataset_builder.coordinator",
        "src.dataset_builder.joiner",
        "src.dataset_builder.materializer",
        "src.dataset_builder.selected_feature_input",
        "src.dataset_builder.walk_forward",
    )

    assert all(importlib.util.find_spec(name) is None for name in removed_modules)


def test_removed_workflow_names_are_absent_from_public_packages() -> None:
    removed_preprocessing = {
        "BoundedPreprocessingConfig",
        "BoundedPreprocessingCoordinator",
        "BoundedPreprocessingReport",
        "BoundedPreprocessingResult",
    }
    removed_features = {
        "SelectedFeatureArtifactReader",
        "SelectedFeatureArtifactWriter",
        "SelectedFeatureSchema",
        "SelectedFeatureWriteResult",
        "SupervisedFeatureSelectionConfig",
        "SupervisedFeatureSelectionReport",
        "SupervisedFeatureSelectionResult",
    }
    removed_dataset_builder = {
        "FoldDatasetArtifactReader",
        "FoldDatasetArtifactWriter",
        "FoldDatasetMaterializer",
        "HorizonFoldDataset",
        "SelectedFeatureInputLoader",
        "SelectedFeatureValueReader",
        "WalkForwardDatasetBuilder",
    }

    assert all(not hasattr(preprocessing, name) for name in removed_preprocessing)
    assert all(not hasattr(features, name) for name in removed_features)
    assert all(not hasattr(dataset_builder, name) for name in removed_dataset_builder)


def test_canonical_workflow_names_remain_public() -> None:
    assert execution.ProductionExecutionCoordinator
    assert preprocessing.UniversePreprocessingCoordinator
    assert features.TwoStageFeatureSelectionCoordinator
    assert dataset_builder.SupervisedWalkForwardDatasetBuilder
    assert dataset_builder.TargetFoldDataset
