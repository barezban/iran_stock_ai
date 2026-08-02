"""Typed pipeline-stage contract with fitted and cache identity state."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Generic, Self, TypeVar

from .base import BaseComponent
from .cache import CacheIdentity


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class PipelineStage(
    BaseComponent[InputT, OutputT],
    Generic[InputT, OutputT],
):
    """Base contract for one ordered pipeline transformation.

    Parameters affecting output must be declared in ``cache_config``. Stateful
    implementations must additionally override ``fitted_state``.
    """

    def __init__(
        self,
        name: str,
        dependencies: Sequence[str] | None = None,
        cache: bool = False,
        cache_version: str = "1",
        cache_config: Mapping[str, Any] | None = None,
    ) -> None:
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Pipeline stage name cannot be blank.")
        normalized_dependencies = tuple(dependencies or ())
        if any(
            not isinstance(dependency, str) or not dependency.strip()
            for dependency in normalized_dependencies
        ):
            raise ValueError("Pipeline stage dependencies must be non-blank strings.")
        normalized_version = str(cache_version).strip()
        if not normalized_version:
            raise ValueError("cache_version cannot be blank.")

        self.name = normalized_name
        self.dependencies = normalized_dependencies
        self.cache_enabled = bool(cache)
        self.cache_version = normalized_version
        self._cache_config: Mapping[str, Any] = MappingProxyType(
            dict(cache_config or {})
        )
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        """Return whether this stage has completed fitting successfully."""
        return self._is_fitted

    def mark_fitted(self) -> None:
        """Mark the stage fitted after the pipeline completes ``fit``."""
        self._is_fitted = True

    def mark_unfitted(self) -> None:
        """Revoke fitted status before a new fit attempt."""
        self._is_fitted = False

    def fitted_state(self) -> Mapping[str, Any]:
        """Return stable learned values that affect transformed output."""
        return {}

    def cache_parameters(self) -> Mapping[str, Any]:
        """Return stable configured and fitted parameters for cache identity."""
        return {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "dependencies": self.dependencies,
            "config": self._cache_config,
            "fitted_state": self.fitted_state(),
        }

    def cache_identity(self, data: InputT) -> CacheIdentity:
        """Build the content-addressed identity for this stage and input."""
        return CacheIdentity.create(
            namespace="pipeline_stage",
            name=self.name,
            version=self.cache_version,
            input_data=data,
            config=self.cache_parameters(),
        )

    def fit_transform(self, data: InputT) -> OutputT:
        """Fit, mark fitted, and transform data outside pipeline orchestration."""
        self.mark_unfitted()
        self.fit(data)
        self.mark_fitted()
        return self.transform(data)

    @abstractmethod
    def fit(self, data: InputT) -> Self:
        """Learn stage state and return ``self``."""
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: InputT) -> OutputT:
        """Transform data using the learned state."""
        raise NotImplementedError
