"""Optional run-local training progress; excluded from model and data identity."""
from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import logging
from threading import RLock
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from src.utils.progress import ProgressEvent, ProgressStatus

_run: ContextVar[TrainingProgress | None] = ContextVar("model_training_progress", default=None)
_key: ContextVar[Any] = ContextVar("model_training_progress_key", default=None)


class TrainingProgress:
    def __init__(self, reporter: Any) -> None:
        self.reporter = reporter
        self.run_id, self.started = uuid4().hex, monotonic()
        self.total: int | None = None
        self.completed = 0
        self.lock = RLock()
        self.warned = False

    def emit(self, task: str, status: ProgressStatus, **kwargs: Any) -> None:
        with self.lock:
            event = ProgressEvent(self.run_id, "model_training", task, status,
                                  elapsed_seconds=monotonic()-self.started, **kwargs)
            try:
                self.reporter.report(event)
            except Exception:
                if not self.warned:
                    self.warned = True
                    try:
                        logging.getLogger(__name__).warning("Training progress output failed", exc_info=True)
                    except Exception:
                        pass

    def overall(self, status: ProgressStatus = ProgressStatus.RUNNING) -> None:
        self.emit("models", status, completed=self.completed, total=self.total,
                  unit="published model/prediction pairs")


def phase(operation: str, *, status: ProgressStatus = ProgressStatus.STARTED,
          completed: int = 0, total: int | None = None, unit: str = "operations") -> None:
    run = _run.get()
    if run is not None:
        key = _key.get()
        detail = {} if key is None else dict(target=key.target_name, horizon=key.horizon, fold=key.fold_id,
                                            message=f"family={key.family.value}")
        run.emit("preparation" if key is None else f"model:{key.name}", status,
                 parent_task_id="models", operation=operation, completed=completed,
                 total=total, unit=unit, **detail)


def plan_total(total: int) -> None:
    run = _run.get()
    if run is not None:
        run.total = total
        run.overall(ProgressStatus.STARTED)


def reported_run(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        run = TrainingProgress(self.progress)
        token = _run.set(run)
        try:
            run.overall(ProgressStatus.STARTED)
            phase("validating complete model-training plan")
            result = method(self, *args, **kwargs)
            phase("complete model and prediction coverage verified", status=ProgressStatus.COMPLETED)
            run.overall(ProgressStatus.COMPLETED)
            return result
        except BaseException as exc:
            status = ProgressStatus.CANCELLED if isinstance(exc, KeyboardInterrupt) else ProgressStatus.FAILED
            phase(f"training stopped: {type(exc).__name__}", status=status)
            run.overall(status)
            raise
        finally:
            _run.reset(token)
    return wrapped


def reported_model(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def wrapped(self: Any, specification: Any, **kwargs: Any) -> Any:
        token = _key.set(specification.key)
        try:
            result = method(self, specification, **kwargs)
            phase("model and predictions published; lineage verified", status=ProgressStatus.COMPLETED)
            run = _run.get()
            if run is not None:
                with run.lock:
                    run.completed += 1
                    run.overall()
            return result
        except BaseException as exc:
            phase(f"model stopped: {type(exc).__name__}", status=ProgressStatus.CANCELLED
                  if isinstance(exc, KeyboardInterrupt) else ProgressStatus.FAILED)
            raise
        finally:
            _key.reset(token)
    return wrapped
