"""Run-local progress plumbing; never included in selection configuration identity.

Context is copied explicitly into target-fit worker threads. Counters and output
are serialized so concurrent completions cannot lose updates or regress counts.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import logging
from threading import RLock
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from src.utils.progress import ProgressEvent, ProgressReporter, ProgressStatus


@dataclass
class _Run:
    reporter: ProgressReporter
    run_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=monotonic)
    total: int | None = None
    completed: int = 0
    lock: Any = field(default_factory=RLock)

    def emit(self, task: str, status: ProgressStatus, **kwargs: Any) -> None:
        with self.lock:
            event = ProgressEvent(self.run_id, "feature_selection", task, status,
                                  elapsed_seconds=monotonic()-self.started, **kwargs)
            try:
                self.reporter.report(event)
            except Exception:
                logging.getLogger(__name__).warning("Selection progress callback failed", exc_info=True)

    def overall(self, status: ProgressStatus = ProgressStatus.RUNNING) -> None:
        with self.lock:
            self.emit("schemas", status, completed=self.completed, total=self.total,
                      unit="supervised schemas", operation="published schemas")


_run: ContextVar[_Run | None] = ContextVar("selection_progress_run", default=None)
_task: ContextVar[tuple[str, dict[str, Any]]] = ContextVar(
    "selection_progress_task", default=("inputs", {}))


def operation(name: str, *, completed: int = 0, total: int | None = None,
              unit: str = "operations", update: bool = False) -> None:
    """Announce an operation before entering an opaque, potentially long call."""
    run = _run.get()
    if run is not None:
        task, detail = _task.get()
        run.emit(task, ProgressStatus.RUNNING if update else ProgressStatus.STARTED,
                 parent_task_id="schemas", operation=name, completed=completed,
                 total=total, unit=unit, **detail)


def set_total(total: int) -> None:
    run = _run.get()
    if run is not None:
        run.total = total
        run.overall(ProgressStatus.STARTED)


def reported_run(method: Callable[..., Any]) -> Callable[..., Any]:
    """Give each coordinator execution isolated reporting state."""
    @wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        run = _Run(self.progress)
        token = _run.set(run)
        try:
            run.overall(ProgressStatus.STARTED)
            result = method(self, *args, **kwargs)
            run.emit("inputs", ProgressStatus.COMPLETED, operation="preparation finished")
            run.overall(ProgressStatus.COMPLETED)
            return result
        except BaseException as exc:
            run.emit("inputs", ProgressStatus.CANCELLED if isinstance(exc, KeyboardInterrupt)
                     else ProgressStatus.FAILED)
            run.overall(ProgressStatus.CANCELLED if isinstance(exc, KeyboardInterrupt)
                        else ProgressStatus.FAILED)
            raise
        finally:
            _run.reset(token)
    return wrapper


def reported_schema(kind: str) -> Callable[..., Any]:
    """Count a supervised schema only after its writer and report return."""
    def decorate(method: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            run = _run.get()
            if run is None:
                return method(self, *args, **kwargs)
            if kind == "supervised":
                prepared = args[0] if args else kwargs["prepared"]
                fold = prepared.fold
                detail = dict(target=kwargs["target_name"], horizon=fold.horizon, fold=fold.fold_id)
                task = f"supervised:{fold.horizon}:{fold.fold_id}:{kwargs['target_name']}"
            else:
                detail = {}
                task = f"unsupervised:{kwargs.get('training_id') or 'training-window'}"
            token = _task.set((task, detail))
            try:
                operation("preparing training observations")
                result = method(self, *args, **kwargs)
                run.emit(task, ProgressStatus.COMPLETED, parent_task_id="schemas",
                         operation="schema published", **detail)
                if kind == "supervised":
                    with run.lock:
                        run.completed += 1
                        run.overall()
                return result
            except BaseException as exc:
                run.emit(task, ProgressStatus.CANCELLED if isinstance(exc, KeyboardInterrupt)
                         else ProgressStatus.FAILED, parent_task_id="schemas", **detail)
                raise
            finally:
                _task.reset(token)
        return wrapper
    return decorate
