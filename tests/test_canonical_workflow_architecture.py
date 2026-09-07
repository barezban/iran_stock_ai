"""Ensure only the canonical production workflow remains publicly reachable."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import src.dataset_builder as dataset_builder
import src.execution as execution
import src.feature_selection as feature_selection
import src.features as features
import src.models as models
import src.preprocessing as preprocessing
import src.refit as refit
import src.registry as registry


_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
_FEATURE_ROOT = _SOURCE_ROOT / "features"
_FORBIDDEN_FEATURE_DEPENDENCIES = (
    "src.backtest",
    "src.dataset_builder",
    "src.evaluation",
    "src.feature_selection",
    "src.models",
    "src.targets",
    "src.validation",
)


def _top_level_package_graph() -> dict[str, set[str]]:
    packages = {
        path.name
        for path in _SOURCE_ROOT.iterdir()
        if path.is_dir() and any(path.rglob("*.py"))
    }
    graph = {name: set() for name in packages}
    for path in _SOURCE_ROOT.rglob("*.py"):
        relative = path.relative_to(_SOURCE_ROOT)
        owner = relative.parts[0]
        if owner not in packages:
            continue
        raw_module = ("src", *relative.with_suffix("").parts)
        is_package = raw_module[-1] == "__init__"
        module = raw_module[:-1] if is_package else raw_module
        package = module if is_package else module[:-1]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.level:
                    parents = node.level - 1
                    base = package[:-parents] if parents else package
                    imported_modules = (".".join((*base, node.module)),)
                else:
                    imported_modules = (node.module,)
            else:
                continue
            for imported in imported_modules:
                parts = imported.split(".")
                if (
                    len(parts) >= 2
                    and parts[0] == "src"
                    and parts[1] in packages
                    and parts[1] != owner
                ):
                    graph[owner].add(parts[1])
    return graph


def _cyclic_packages(graph: dict[str, set[str]]) -> set[str]:
    incoming = {name: 0 for name in graph}
    for dependencies in graph.values():
        for dependency in dependencies:
            incoming[dependency] += 1
    ready = sorted(name for name, count in incoming.items() if count == 0)
    visited: set[str] = set()
    while ready:
        name = ready.pop()
        visited.add(name)
        for dependency in graph[name]:
            incoming[dependency] -= 1
            if incoming[dependency] == 0:
                ready.append(dependency)
    return set(graph).difference(visited)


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
    assert execution.DailyPreparationCoordinator
    assert execution.ProductionExecutionCoordinator
    assert execution.ProductionModelRefitCoordinator
    assert preprocessing.UniversePreprocessingCoordinator
    assert feature_selection.TwoStageFeatureSelectionCoordinator
    assert refit.ProductionModelArtifactReader
    assert registry.ChampionPromoter
    assert dataset_builder.SupervisedWalkForwardDatasetBuilder
    assert dataset_builder.TargetFoldDataset


def test_feature_engine_does_not_export_training_time_selection() -> None:
    assert not hasattr(features, "TwoStageFeatureSelectionCoordinator")
    assert not hasattr(features, "SupervisedFeatureSelectionCoordinator")
    assert not hasattr(features, "FeatureSelectionPipeline")


def test_model_package_does_not_export_deployment_workflows() -> None:
    assert not hasattr(models, "ProductionModelKey")
    assert not hasattr(models, "ProductionModelRefitCoordinator")


def test_feature_engine_has_no_downstream_training_dependencies() -> None:
    violations: list[str] = []
    for path in sorted(_FEATURE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported_modules = (node.module,)
            elif isinstance(node, ast.Import):
                imported_modules = tuple(alias.name for alias in node.names)
            else:
                continue
            if any(
                imported == prefix or imported.startswith(f"{prefix}.")
                for imported in imported_modules
                for prefix in _FORBIDDEN_FEATURE_DEPENDENCIES
            ):
                violations.append(f"{path.relative_to(_SOURCE_ROOT)}:{node.lineno}")

    assert not violations, f"Feature-engine dependency violations: {violations}"


def test_top_level_source_package_graph_is_acyclic() -> None:
    graph = _top_level_package_graph()

    assert not _cyclic_packages(graph)
    assert graph["models"].isdisjoint(
        {"backtest", "evaluation", "execution", "inference", "refit", "registry"}
    )
    assert graph["refit"].isdisjoint({"execution", "inference", "registry"})
    assert graph["registry"].isdisjoint({"execution", "inference"})
