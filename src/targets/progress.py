"""Run-local target progress, separate from target/cache/artifact identities."""
from __future__ import annotations

import logging
from contextvars import ContextVar
from functools import wraps
from threading import RLock
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from src.utils.progress import ProgressEvent, ProgressStatus

_run: ContextVar[TargetProgress | None] = ContextVar("target_progress", default=None)
_symbol: ContextVar[str | None] = ContextVar("target_progress_symbol", default=None)


class TargetProgress:
    """Serialize worker updates; count validated symbol/horizon sets, not labels."""

    def __init__(self, reporter: Any, horizons: tuple[int, ...]) -> None:
        self.reporter, self.horizons = reporter, horizons
        self.run_id, self.started = uuid4().hex, monotonic()
        self.lock = RLock()
        self.total: int | None = None
        self.completed = 0
        self.cache_hits = 0
        self.published = 0
        self.warned = False

    def emit(self, task: str, status: ProgressStatus, **kwargs: Any) -> None:
        with self.lock:
            event = ProgressEvent(self.run_id, "target_generation", task, status,
                                  elapsed_seconds=monotonic()-self.started, **kwargs)
            try:
                self.reporter.report(event)
            except Exception:
                if not self.warned:
                    self.warned = True
                    try:
                        logging.getLogger(__name__).warning("Target progress output failed", exc_info=True)
                    except Exception:
                        pass

    def publication(self, status: ProgressStatus) -> None:
        self.emit("publication", status, completed=self.published, total=1,
                  unit="market datasets")

    def generation(self, status: ProgressStatus = ProgressStatus.RUNNING) -> None:
        self.emit("generation", status, completed=self.completed, total=self.total,
                  unit="validated symbol/horizon sets", message=f"Cached stocks: {self.cache_hits}")


def current_progress() -> TargetProgress | None:
    return _run.get()


def phase(operation: str, *, task: str | None = None, symbol: str | None = None,
          horizon: int | None = None, completed: int = 0, total: int | None = None,
          unit: str = "operations", status: ProgressStatus = ProgressStatus.STARTED) -> None:
    run = _run.get()
    if run is not None:
        symbol = symbol if symbol is not None else _symbol.get()
        run.emit(task or (f"stock:{symbol}" if symbol is not None else "market"), status,
                 parent_task_id="publication", operation=operation, symbol=symbol,
                 horizon=horizon, completed=completed, total=total, unit=unit)


def reported_run(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        run = TargetProgress(self.progress, self.target_config.horizons)
        token = _run.set(run)
        try:
            run.publication(ProgressStatus.STARTED)
            result = method(self, *args, **kwargs)
            run.published = 1
            phase("market dataset published", status=ProgressStatus.REUSED
                  if result.write_result.reused else ProgressStatus.COMPLETED)
            run.publication(ProgressStatus.COMPLETED if result.generation_report.success
                            else ProgressStatus.FAILED)
            return result
        except BaseException as exc:
            status = ProgressStatus.CANCELLED if isinstance(exc, KeyboardInterrupt) else ProgressStatus.FAILED
            phase(f"target stage stopped: {type(exc).__name__}", status=status)
            run.publication(status)
            raise
        finally:
            _run.reset(token)
    return wrapped


def symbol_scope(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def wrapped(self: Any, symbol: str, value: Any) -> Any:
        token = _symbol.set(symbol)
        try:
            phase("preparing stock targets")
            outcome = method(self, symbol, value)
            run = _run.get()
            if outcome.error is not None:
                phase("stock targets failed", status=ProgressStatus.FAILED)
            elif run is not None:
                cached = outcome.report.cache_status == "hit"
                phase("validated stock targets ready", completed=len(run.horizons),
                      total=len(run.horizons), unit="horizons",
                      status=ProgressStatus.REUSED if cached else ProgressStatus.COMPLETED)
                with run.lock:
                    run.completed += len(run.horizons)
                    run.cache_hits += int(cached)
                    run.generation()
            return outcome
        except BaseException as exc:
            phase("stock targets stopped", status=ProgressStatus.CANCELLED
                  if isinstance(exc, KeyboardInterrupt) else ProgressStatus.FAILED)
            raise
        finally:
            _symbol.reset(token)
    return wrapped
