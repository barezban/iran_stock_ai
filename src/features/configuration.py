"""Shared validation helpers for immutable feature configuration objects."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any, TypeVar

import numpy as np


SUPPORTED_FLOAT_DTYPES = frozenset({"float32", "float64"})
ConfigT = TypeVar("ConfigT")


def resolve_feature_config(
    value: ConfigT | None,
    expected_type: type[ConfigT],
) -> ConfigT:
    """Return a default config or reject an object of the wrong config type."""
    if value is None:
        return expected_type()
    if not isinstance(value, expected_type):
        raise TypeError(f"config must be {expected_type.__name__}.")
    return value


def validate_common_config(config: object) -> None:
    """Validate common ``enabled/copy/fillna/dtype`` configuration fields."""
    if not is_dataclass(config) or isinstance(config, type):
        raise TypeError("Feature configuration must be a dataclass instance.")
    names = {item.name for item in fields(config)}
    for name in ("enabled", "copy", "fillna"):
        if name in names and not isinstance(getattr(config, name), bool):
            raise TypeError(f"{name} must be boolean.")
    if "dtype" in names:
        try:
            dtype = np.dtype(getattr(config, "dtype")).name
        except TypeError as cause:
            raise TypeError("dtype must identify a NumPy floating dtype.") from cause
        if dtype not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"dtype must be one of: {choices}.")
        object.__setattr__(config, "dtype", dtype)


def validate_windows(
    name: str,
    values: tuple[int, ...],
    *,
    minimum_count: int = 1,
) -> tuple[int, ...]:
    """Return a validated, strictly increasing tuple of positive windows."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a tuple of integers.")
    normalized = tuple(values)
    if len(normalized) < minimum_count:
        raise ValueError(f"{name} must contain at least {minimum_count} values.")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in normalized):
        raise TypeError(f"{name} must contain integers.")
    if any(value <= 0 for value in normalized):
        raise ValueError(f"{name} must contain positive values.")
    if tuple(sorted(set(normalized))) != normalized:
        raise ValueError(f"{name} must be unique and strictly increasing.")
    return normalized


def validate_positive_integer(name: str, value: Any) -> int:
    """Return a validated positive integer."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def validate_non_negative_float(name: str, value: Any) -> float:
    """Return a finite non-negative floating-point value."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not np.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return normalized


def validate_positive_float(name: str, value: Any) -> float:
    """Return a finite strictly positive floating-point value."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not np.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return normalized


def validate_non_blank(name: str, value: Any) -> str:
    """Return a stripped, non-blank string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank.")
    return normalized
