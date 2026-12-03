"""Stage-local preprocessing progress contracts without notebook dependencies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Protocol, runtime_checkable


class PreprocessingProgressStatus(str, Enum):
    """Lifecycle values emitted by full-universe preprocessing."""

    STARTED = "started"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class PreprocessingProgressEvent:
    """Absolute preprocessing progress snapshot safe to adapt to any UI."""

    run_id: str
    task_id: str
    status: PreprocessingProgressStatus
    completed: int
    total: int
    operation: str
    elapsed_seconds: float
    symbol: str | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "task_id", "operation"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string.")
        if not isinstance(self.status, PreprocessingProgressStatus):
            raise TypeError("status must be PreprocessingProgressStatus.")
        for name in ("completed", "total"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if self.completed > self.total:
            raise ValueError("completed cannot exceed total.")
        if (
            isinstance(self.elapsed_seconds, bool)
            or not isinstance(self.elapsed_seconds, Real)
            or not math.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0
        ):
            raise ValueError("elapsed_seconds must be finite and nonnegative.")


@runtime_checkable
class PreprocessingProgressReporter(Protocol):
    """Callback accepted by the preprocessing coordinator."""

    def report(self, event: PreprocessingProgressEvent) -> None:
        """Receive one absolute progress snapshot."""


class NullPreprocessingProgressReporter:
    """Default no-op reporter."""

    def report(self, event: PreprocessingProgressEvent) -> None:
        del event
