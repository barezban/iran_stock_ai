"""Optional run-local evaluation progress, independent of persisted identities."""
from contextvars import ContextVar
from functools import wraps
import logging
from time import monotonic
from uuid import uuid4
from collections.abc import Callable, Iterator, Sequence
from typing import Any, TypeVar

from src.utils.progress import ProgressEvent, ProgressStatus

_active: ContextVar[Any] = ContextVar("evaluation_progress", default=None)
T = TypeVar("T")


def phase(operation: str, *, completed: int = 0, total: int | None = None,
          status: ProgressStatus = ProgressStatus.STARTED, message: str | None = None) -> None:
    """Emit real operation counts; unknown-duration phases have no percentage."""
    state = _active.get()
    if state is None:
        return
    reporter, run_id, started = state
    try:
        reporter.report(ProgressEvent(
            run_id, "model_evaluation", operation, status,
            completed=completed, total=total, operation=operation, message=message,
            elapsed_seconds=monotonic() - started,
        ))
    except Exception:
        logging.getLogger(__name__).debug("Evaluation reporter failed", exc_info=True)


def tracked(values: Sequence[T], operation: str) -> Iterator[T]:
    """Advance only after the caller finishes processing each item."""
    total = len(values)
    phase(operation, total=total)
    for index, value in enumerate(values):
        key = getattr(value, "key", None)
        phase(operation, completed=index, total=total,
              status=ProgressStatus.RUNNING, message=getattr(key, "name", None))
        yield value
        phase(operation, completed=index + 1, total=total,
              status=ProgressStatus.RUNNING)
    phase(operation, completed=total, total=total, status=ProgressStatus.COMPLETED)


def reported_run(method: Callable[..., Any]) -> Callable[..., Any]:
    """Isolate each execution and preserve exceptions, including interruption."""
    @wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        token = _active.set((self.progress, uuid4().hex, monotonic()))
        try:
            phase("evaluation run")
            result = method(self, *args, **kwargs)
            phase("evaluation run", status=ProgressStatus.COMPLETED)
            return result
        except BaseException as error:
            phase("evaluation run", status=(ProgressStatus.CANCELLED
                  if isinstance(error, KeyboardInterrupt) else ProgressStatus.FAILED),
                  message=f"{type(error).__name__}: {error}")
            raise
        finally:
            _active.reset(token)
    return wrapped
