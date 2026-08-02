"""Reusable exception boundary for public loader operations."""

from __future__ import annotations

from functools import wraps
from typing import Any, Callable, ParamSpec, TypeVar

from src.core.exceptions import DataValidationError

from .exceptions import LoaderError, LoaderExecutionError


Parameters = ParamSpec("Parameters")
ReturnT = TypeVar("ReturnT")


def loader_error_boundary(
    method: Callable[Parameters, ReturnT],
) -> Callable[Parameters, ReturnT]:
    """Preserve domain failures and contextualize unexpected exceptions.

    Only :class:`Exception` is caught, so ``KeyboardInterrupt``, ``SystemExit``,
    and other process-control signals always propagate unchanged.
    """

    @wraps(method)
    def guarded(*args: Parameters.args, **kwargs: Parameters.kwargs) -> ReturnT:
        instance = args[0] if args else None
        source = _source_argument(args, kwargs)
        try:
            return method(*args, **kwargs)
        except (LoaderError, DataValidationError):
            raise
        except Exception as error:
            loader_name = type(instance).__name__ if instance is not None else "Loader"
            raise LoaderExecutionError(
                loader_name=loader_name,
                operation=method.__name__,
                source=source,
                cause=error,
            ) from error

    return guarded


def _source_argument(args: tuple[Any, ...], kwargs: dict[str, Any]) -> object:
    if "source" in kwargs:
        return kwargs["source"]
    if len(args) > 1:
        return args[1]
    return None
