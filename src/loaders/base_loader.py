"""Typed abstract contract for data loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


SourceT = TypeVar("SourceT")
ResultT = TypeVar("ResultT")


class BaseLoader(ABC, Generic[SourceT, ResultT]):
    """Load one typed result from a typed source request.

    Implementations must return their declared result type and document the
    validation guarantees provided at their boundary.
    """

    @abstractmethod
    def load(self, source: SourceT) -> ResultT:
        """Load and validate data from ``source``."""
        raise NotImplementedError
