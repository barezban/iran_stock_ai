"""Reusable causal transforms and research-time leakage validation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd


PivotMode = Literal["high", "low"]


class TemporalLeakageError(ValueError):
    """Raised when historical feature output changes after future rows arrive."""


def confirmed_pivot(
    series: pd.Series,
    window: int,
    mode: PivotMode,
) -> pd.Series:
    """Emit a symmetric pivot only on the row where it becomes observable.

    At row ``t`` the candidate is the value at ``t - window``. Its left and
    right neighborhoods contain only values already observed by ``t``.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    if window <= 0:
        raise ValueError("window must be positive.")
    if mode not in ("high", "low"):
        raise ValueError("mode must be 'high' or 'low'.")

    candidate = series.shift(window)
    left = series.shift(window + 1).rolling(window, min_periods=window)
    right = series.rolling(window, min_periods=window)
    if mode == "high":
        result = (candidate > left.max()) & (candidate >= right.max())
    else:
        result = (candidate < left.min()) & (candidate <= right.min())
    return result.fillna(False).astype(np.int8)


def decayed_event_strength(
    events: pd.Series,
    decay: float,
    lookback: int | None = None,
) -> pd.Series:
    """Return causal exponentially decayed event strength in ``[0, 1]``.

    The scale uses the infinite-history theoretical maximum rather than a
    maximum observed later in the sample, so appending rows cannot revise past
    values.
    """
    if not isinstance(events, pd.Series):
        raise TypeError("events must be a pandas Series.")
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must be in the interval [0, 1).")
    if lookback is not None and lookback <= 0:
        raise ValueError("lookback must be positive when provided.")

    values = events.fillna(False).astype(bool).to_numpy(dtype=np.float32)
    strength: np.ndarray = np.zeros(len(values), dtype=np.float32)
    running = 0.0
    maximum = (
        (1.0 - decay ** lookback) / (1.0 - decay)
        if lookback is not None
        else 1.0 / (1.0 - decay)
    )
    for index, event in enumerate(values):
        running = running * decay + float(event)
        if lookback is not None and index >= lookback:
            running -= float(values[index - lookback]) * decay ** lookback
        strength[index] = running / maximum
    return pd.Series(strength, index=events.index, dtype=np.float32)


def assert_prefix_invariant(
    transform: Callable[[pd.DataFrame], pd.DataFrame],
    frame: pd.DataFrame,
    prefix_rows: int,
) -> None:
    """Assert that future rows cannot alter any output in a historical prefix."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if not 0 < prefix_rows < len(frame):
        raise ValueError("prefix_rows must be between zero and the frame length.")

    prefix = transform(frame.iloc[:prefix_rows].copy(deep=True))
    full = transform(frame.copy(deep=True))
    if not isinstance(prefix, pd.DataFrame) or not isinstance(full, pd.DataFrame):
        raise TypeError("transform must return a pandas DataFrame.")
    historical = full.iloc[:prefix_rows]
    try:
        pd.testing.assert_frame_equal(
            prefix,
            historical,
            check_exact=True,
            check_dtype=True,
            check_names=True,
        )
    except AssertionError as cause:
        raise TemporalLeakageError(
            "Feature output for the historical prefix changed after future "
            "rows were appended."
        ) from cause
