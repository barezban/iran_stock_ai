"""Structured, optional progress reporting independent of computational identity.

Coordinators own counters and emit absolute snapshots, not increments. Emit
``COMPLETED`` only after required publication succeeds. Nested operations use
distinct task IDs and an optional parent ID; reporters never infer a global
percentage by adding unlike work units. Reporters are safe for threads within
one process, not process-shared: route process-worker events to the coordinator.
"""

from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from threading import RLock
from typing import Callable, Protocol, TextIO, runtime_checkable


class ProgressStatus(str, Enum):
    """Lifecycle events; REUSED denotes a successfully reused task artifact."""

    STARTED = "started"
    RUNNING = "running"
    REUSED = "reused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES = frozenset({ProgressStatus.COMPLETED, ProgressStatus.REUSED,
                               ProgressStatus.FAILED, ProgressStatus.CANCELLED})


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """Immutable snapshot of one task in one execution.

    ``completed`` counts finished units, not estimated computational effort.
    ``total=None`` means indeterminate progress. ETA is optional and supplied
    by a coordinator with knowledge of workload; reporters never invent it.
    A new execution must use a new run_id. Failed/cancelled events may have
    completed all computation units while publication itself failed.
    """

    run_id: str
    stage: str
    task_id: str
    status: ProgressStatus
    completed: int = 0
    total: int | None = None
    unit: str = "tasks"
    parent_task_id: str | None = None
    operation: str | None = None
    message: str | None = None
    symbol: str | None = None
    target: str | None = None
    horizon: int | None = None
    fold: int | None = None
    elapsed_seconds: float | None = None
    eta_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "stage", "task_id", "unit"):
            self._text(name, required=True)
        for name in ("parent_task_id", "operation", "message", "symbol", "target"):
            self._text(name, required=False)
        if not isinstance(self.status, ProgressStatus):
            raise TypeError("status must be ProgressStatus")
        for name in ("completed", "total", "horizon", "fold"):
            value = getattr(self, name)
            if value is None and name != "completed":
                continue
            minimum = 1 if name == "horizon" else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.total is not None and self.completed > self.total:
            raise ValueError("completed cannot exceed total")
        if self.status in {ProgressStatus.COMPLETED, ProgressStatus.REUSED}:
            if self.total is not None and self.completed != self.total:
                raise ValueError("Successful terminal snapshots must complete all units")
        if self.parent_task_id == self.task_id:
            raise ValueError("A task cannot be its own parent")
        for name in ("elapsed_seconds", "eta_seconds"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Real)
                                      or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.status in TERMINAL_STATUSES and self.eta_seconds is not None:
            raise ValueError("Terminal snapshots must not carry an ETA")

    def _text(self, name: str, *, required: bool) -> None:
        value = getattr(self, name)
        if value is None and not required:
            return
        if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n\t"):
            raise ValueError(f"{name} must be nonblank single-line text")

    @property
    def fraction(self) -> float | None:
        """Measured work fraction; unknown/empty totals have no percentage."""
        return self.completed / self.total if self.total else None


@runtime_checkable
class ProgressReporter(Protocol):
    """Minimal callback accepted by coordinators; no notebook dependency."""

    def report(self, event: ProgressEvent) -> None:
        """Receive a snapshot. Reporter I/O must not alter computation."""
        ...


class NullProgressReporter:
    """Default no-op reporter for silent and reproducible operation."""

    def report(self, event: ProgressEvent) -> None:
        pass


def format_progress(event: ProgressEvent) -> str:
    """Render a compact single-line status without rich-output dependencies."""
    fraction = event.fraction
    # A failure with all work counted must not look like successful completion.
    bar = ""
    if fraction is not None and event.status not in {ProgressStatus.FAILED, ProgressStatus.CANCELLED}:
        filled = int(20 * fraction)
        bar = f"[{'#' * filled}{'-' * (20 - filled)}] {fraction:.0%} "
    count = f"{event.completed}/{event.total if event.total is not None else '?'} {event.unit}"
    parts = [f"{event.stage} | {event.task_id} | {event.status.value} | {bar}{count}"]
    for name in ("operation", "symbol", "target", "horizon", "fold"):
        value = getattr(event, name)
        if value is not None:
            parts.append(f"{name}={value}")
    if event.elapsed_seconds is not None:
        parts.append(f"elapsed={event.elapsed_seconds:.1f}s")
    if event.eta_seconds is not None:
        parts.append(f"ETA~{event.eta_seconds:.1f}s")
    if event.message:
        parts.append(event.message)
    return " | ".join(parts)


class _ThrottledReporter:
    """Serialize writes; throttle running updates per run/stage/task.

    Lifecycle events always pass through. Terminal tasks release throttle
    state. This transport does not validate task ordering or aggregate counters:
    those belong to the coordinator. Output failures are logged, never raised.
    """

    def __init__(self, *, min_interval_seconds: float = 1.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if (isinstance(min_interval_seconds, bool) or not isinstance(min_interval_seconds, Real)
                or not math.isfinite(min_interval_seconds) or min_interval_seconds < 0):
            raise ValueError("min_interval_seconds must be finite and nonnegative")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._interval = float(min_interval_seconds)
        self._clock = clock
        self._lock = RLock()
        self._last: dict[tuple[str, str, str], float] = {}
        self._error_logged = False

    def report(self, event: ProgressEvent) -> None:
        if not isinstance(event, ProgressEvent):
            raise TypeError("event must be ProgressEvent")
        with self._lock:
            key = (event.run_id, event.stage, event.task_id)
            now = self._clock()
            last = self._last.get(key)
            if event.status is ProgressStatus.RUNNING and last is not None and now-last < self._interval:
                return
            self._last[key] = now
            try:
                self._write(event)
            except Exception:
                if not self._error_logged:
                    self._error_logged = True
                    try:
                        logging.getLogger(__name__).warning("Progress output failed; computation continues", exc_info=True)
                    except Exception:
                        pass
            finally:
                if event.status in TERMINAL_STATUSES:
                    self._last.pop(key, None)

    def _write(self, event: ProgressEvent) -> None:
        raise NotImplementedError


class LoggingProgressReporter(_ThrottledReporter):
    """Emit normal log records without configuring global logging handlers."""

    def __init__(self, logger: logging.Logger | None = None, *,
                 min_interval_seconds: float = 1.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(min_interval_seconds=min_interval_seconds, clock=clock)
        self.logger = logger if logger is not None else logging.getLogger("iran_stock_ai.progress")

    def _write(self, event: ProgressEvent) -> None:
        level = logging.ERROR if event.status is ProgressStatus.FAILED else logging.INFO
        self.logger.log(level, format_progress(event), extra={"progress_event": event})


class NotebookProgressReporter(_ThrottledReporter):
    """One updating text display with recent tasks; stdout fallback outside kernels.

    IPython is imported lazily. No ipywidgets requirement. Set rich=False for
    notebook viewers that hide rich output. The bounded display is presentation
    only, not an audit history; use LoggingProgressReporter for durable logs.
    """

    def __init__(self, *, rich: bool = True, max_tasks: int = 8,
                 stream: TextIO | None = None, min_interval_seconds: float = 1.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(min_interval_seconds=min_interval_seconds, clock=clock)
        if type(rich) is not bool:
            raise TypeError("rich must be boolean")
        if type(max_tasks) is not int or max_tasks < 1:
            raise ValueError("max_tasks must be a positive integer")
        self._rich = rich
        self._max_tasks = max_tasks
        self._stream = stream if stream is not None else sys.stdout
        self._handle = None
        self._lines: dict[tuple[str, str, str], str] = {}

    def _write(self, event: ProgressEvent) -> None:
        key = (event.run_id, event.stage, event.task_id)
        self._lines.pop(key, None)
        self._lines[key] = format_progress(event)
        while len(self._lines) > self._max_tasks:
            del self._lines[next(iter(self._lines))]
        if self._rich:
            try:
                from IPython import get_ipython
                from IPython.display import display

                if getattr(get_ipython(), "kernel", None) is not None:
                    content = {"text/plain": "\n".join(self._lines.values())}
                    if self._handle is None:
                        self._handle = display(content, raw=True, display_id=True)
                    else:
                        self._handle.update(content, raw=True)
                    if self._handle is not None:
                        return
            except Exception:
                pass
            self._rich = False
        print(format_progress(event), file=self._stream, flush=True)
