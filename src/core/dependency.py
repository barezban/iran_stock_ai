"""Pipeline dependency-graph validation and stable ordering."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Protocol, TypeVar

from .exceptions import PipelineDependencyError


class DependencyStage(Protocol):
    """Minimum stage interface required for dependency validation."""

    name: str
    dependencies: Sequence[str]


StageT = TypeVar("StageT", bound=DependencyStage)


class DependencyManager:
    """Validate and order a directed acyclic stage dependency graph."""

    @classmethod
    def validate(
        cls,
        stages: Iterable[StageT],
        *,
        require_order: bool = True,
    ) -> tuple[StageT, ...]:
        """Validate the graph and optionally require executable input order."""
        stage_tuple = tuple(stages)
        stage_by_name = cls._stage_mapping(stage_tuple)
        dependencies = cls._dependency_mapping(stage_tuple, stage_by_name)
        ordered = cls._topological_order(stage_tuple, dependencies)

        if require_order:
            supplied_names = tuple(stage.name for stage in stage_tuple)
            ordered_names = tuple(stage.name for stage in ordered)
            if supplied_names != ordered_names:
                position = {name: index for index, name in enumerate(supplied_names)}
                violations = [
                    f"{stage.name} requires {dependency} before it"
                    for stage in stage_tuple
                    for dependency in dependencies[stage.name]
                    if position[dependency] > position[stage.name]
                ]
                detail = "; ".join(violations)
                raise PipelineDependencyError(
                    f"Pipeline stages are out of dependency order: {detail}."
                )
        return stage_tuple

    @classmethod
    def topological_sort(cls, stages: Iterable[StageT]) -> tuple[StageT, ...]:
        """Return a stable dependency-respecting order for a valid graph."""
        stage_tuple = tuple(stages)
        stage_by_name = cls._stage_mapping(stage_tuple)
        dependencies = cls._dependency_mapping(stage_tuple, stage_by_name)
        return cls._topological_order(stage_tuple, dependencies)

    @staticmethod
    def _stage_mapping(stages: tuple[StageT, ...]) -> dict[str, StageT]:
        names: list[str] = []
        for stage in stages:
            name = getattr(stage, "name", None)
            if not isinstance(name, str) or not name.strip():
                raise PipelineDependencyError(
                    "Every pipeline stage must have a non-blank string name."
                )
            names.append(name)

        duplicates = sorted(
            name for name, count in Counter(names).items() if count > 1
        )
        if duplicates:
            raise PipelineDependencyError(
                f"Duplicate pipeline stage names: {', '.join(duplicates)}."
            )
        return {stage.name: stage for stage in stages}

    @staticmethod
    def _dependency_mapping(
        stages: tuple[StageT, ...],
        stage_by_name: dict[str, StageT],
    ) -> dict[str, tuple[str, ...]]:
        graph: dict[str, tuple[str, ...]] = {}
        known_names = set(stage_by_name)

        for stage in stages:
            raw_dependencies = getattr(stage, "dependencies", None)
            if isinstance(raw_dependencies, str) or not isinstance(
                raw_dependencies,
                Sequence,
            ):
                raise PipelineDependencyError(
                    f"Dependencies for {stage.name} must be a sequence of names."
                )
            dependencies = tuple(raw_dependencies)
            if any(
                not isinstance(dependency, str) or not dependency.strip()
                for dependency in dependencies
            ):
                raise PipelineDependencyError(
                    f"Dependencies for {stage.name} must be non-blank strings."
                )
            duplicate_dependencies = sorted(
                name
                for name, count in Counter(dependencies).items()
                if count > 1
            )
            if duplicate_dependencies:
                raise PipelineDependencyError(
                    f"Stage {stage.name} repeats dependencies: "
                    f"{', '.join(duplicate_dependencies)}."
                )
            if stage.name in dependencies:
                raise PipelineDependencyError(
                    f"Stage {stage.name} cannot depend on itself."
                )
            unknown = sorted(set(dependencies).difference(known_names))
            if unknown:
                raise PipelineDependencyError(
                    f"Stage {stage.name} has unknown dependencies: "
                    f"{', '.join(unknown)}."
                )
            graph[stage.name] = dependencies
        return graph

    @staticmethod
    def _topological_order(
        stages: tuple[StageT, ...],
        dependencies: dict[str, tuple[str, ...]],
    ) -> tuple[StageT, ...]:
        stage_by_name = {stage.name: stage for stage in stages}
        supplied_position = {
            stage.name: index for index, stage in enumerate(stages)
        }
        indegree = {
            name: len(required) for name, required in dependencies.items()
        }
        dependents: dict[str, list[str]] = {name: [] for name in dependencies}
        for name, required in dependencies.items():
            for dependency in required:
                dependents[dependency].append(name)

        ready = sorted(
            (name for name, degree in indegree.items() if degree == 0),
            key=supplied_position.__getitem__,
        )
        ordered_names: list[str] = []
        while ready:
            name = ready.pop(0)
            ordered_names.append(name)
            for dependent in sorted(
                dependents[name],
                key=supplied_position.__getitem__,
            ):
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
                    ready.sort(key=supplied_position.__getitem__)

        if len(ordered_names) != len(stages):
            cyclic = sorted(name for name, degree in indegree.items() if degree > 0)
            raise PipelineDependencyError(
                f"Pipeline dependency cycle detected among: {', '.join(cyclic)}."
            )
        return tuple(stage_by_name[name] for name in ordered_names)
