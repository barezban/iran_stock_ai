"""Run-local feature progress, never part of feature/cache identities."""
from __future__ import annotations

import logging
from contextvars import ContextVar
from functools import wraps
from dataclasses import replace
from threading import RLock
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from src.utils.progress import ProgressEvent, ProgressStatus, ProgressReporter


class StockFeatureProgressReporter:
    """Display market-level stock counts while hiding generator-level events.

    Generation completes after all generators succeed; publication is a separate
    phase because this coordinator writes outputs after universe computation.
    The wrapped reporter retains its own throttling and rendering policy.
    """

    def __init__(self, reporter: ProgressReporter) -> None:
        if not isinstance(reporter, ProgressReporter):
            raise TypeError("reporter must implement ProgressReporter.report")
        self.reporter = reporter

    def report(self, event: ProgressEvent) -> None:
        if event.task_id not in {"reading", "generation", "publication"}:
            # Do not hide errors or interruptions from individual stocks.
            if event.status not in {ProgressStatus.FAILED, ProgressStatus.CANCELLED}:
                return
        if event.task_id == "publication":
            event = replace(event, unit="stocks", operation="stocks published")
        self.reporter.report(event)

_run: ContextVar[FeatureProgress | None] = ContextVar("feature_progress", default=None)
_symbol: ContextVar[str | None] = ContextVar("feature_progress_symbol", default=None)
_generators: ContextVar[tuple[int, int]] = ContextVar("feature_progress_generators", default=(0, 0))


class FeatureProgress:
    """Serialized event transport; units distinguish generation from publication."""

    def __init__(self, reporter: Any, stage: str) -> None:
        self.reporter, self.stage = reporter, stage
        self.run_id, self.started = uuid4().hex, monotonic()
        self.lock = RLock()
        self.total: int | None = None
        self.published = 0
        self.reused = 0
        self.warned = False

    def emit(self, task: str, status: ProgressStatus, **kwargs: Any) -> None:
        with self.lock:
            event = ProgressEvent(self.run_id, self.stage, task, status,
                                  elapsed_seconds=monotonic()-self.started, **kwargs)
            try:
                self.reporter.report(event)
            except Exception:
                if not self.warned:
                    self.warned = True
                    try:
                        logging.getLogger(__name__).warning("Feature progress output failed", exc_info=True)
                    except Exception:
                        pass

    def overall(self, status: ProgressStatus = ProgressStatus.RUNNING) -> None:
        self.emit("publication", status, completed=self.published, total=self.total,
                  unit="artifacts", message=f"Verified reused artifacts: {self.reused}")


class CrossSectionalGroupProgressReporter:
    """Display stocks read and groups completed in their respective phases."""

    def __init__(self, reporter: ProgressReporter) -> None:
        if not isinstance(reporter, ProgressReporter):
            raise TypeError("reporter must implement ProgressReporter.report")
        self.reporter = reporter

    def report(self, event: ProgressEvent) -> None:
        if event.task_id == "reading":
            event = replace(event, message=f"{event.completed} / {event.total} stocks read")
        elif event.task_id == "cross_sectional_groups":
            event = replace(event, message=f"{event.completed} / {event.total} feature groups generated")
        elif event.status not in {ProgressStatus.FAILED, ProgressStatus.CANCELLED}:
            if event.task_id == "publication":
                return
            event = replace(event, completed=0, total=None, unit="operations")
        self.reporter.report(event)


def progress() -> FeatureProgress | None:
    return _run.get()


def phase(operation: str, *, task: str | None = None, symbol: str | None = None,
          completed: int = 0, total: int | None = None, unit: str = "operations",
          status: ProgressStatus = ProgressStatus.STARTED, message: str | None = None) -> None:
    run = _run.get()
    if run is not None:
        symbol = symbol if symbol is not None else _symbol.get()
        run.emit(task or (f"stock:{symbol}" if symbol is not None else "panel"), status,
                 parent_task_id="publication", operation=operation, symbol=symbol,
                 completed=completed, total=total, unit=unit, message=message)


def generator_plan(total: int) -> None:
    _generators.set((0, total))


def generator_event(name: str, *, finished: bool = False, cached: bool = False) -> None:
    completed, total = _generators.get()
    if finished:
        completed += 1
        _generators.set((completed, total))
    phase(f"{'finished' if finished else 'running'} generator: {name}",
          completed=completed, total=total, unit="generators",
          message="Validated generator cache hit" if cached else None)


def symbol_scope(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def wrapped(self: Any, reference: Any, processed: Any) -> Any:
        token = _symbol.set(reference.name)
        try:
            phase("preparing feature context")
            outcome = method(self, reference, processed)
            if outcome.error is not None:
                phase("feature generation failed", status=ProgressStatus.FAILED)
            else:
                phase("features computed; awaiting publication", status=ProgressStatus.COMPLETED)
            return outcome
        except BaseException as exc:
            phase("feature generation stopped", status=ProgressStatus.CANCELLED
                  if isinstance(exc, KeyboardInterrupt) else ProgressStatus.FAILED)
            raise
        finally:
            _symbol.reset(token)
    return wrapped


def reported_run(stage: str) -> Callable[..., Any]:
    def decorate(method: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(method)
        def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            run = FeatureProgress(self.progress, stage)
            token = _run.set(run)
            try:
                run.overall(ProgressStatus.STARTED)
                result = method(self, *args, **kwargs)
                success = getattr(getattr(result, "report", None), "success", True)
                phase("stage finished", status=ProgressStatus.COMPLETED if success else ProgressStatus.FAILED)
                run.overall(ProgressStatus.COMPLETED if success else ProgressStatus.FAILED)
                return result
            except BaseException as exc:
                status = ProgressStatus.CANCELLED if isinstance(exc, KeyboardInterrupt) else ProgressStatus.FAILED
                phase(f"stage stopped: {type(exc).__name__}", status=status)
                run.overall(status)
                raise
            finally:
                _run.reset(token)
        return wrapped
    return decorate
