# src/features/shared_cache.py

"""
Shared in-memory feature cache for one feature-pipeline run.

The cache stores reusable OHLCV primitives and common derived series so feature
generators do not repeatedly recompute the same values.

This cache is intentionally runtime-only. It lives inside ``FeatureContext.cache``
and is separate from persistent disk caching managed by ``CacheManager``.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing import Final

import numpy as np
import pandas as pd

from config.constants import OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME
from src.features.base import FeatureContext

EPS = 1e-12
SHARED_FEATURE_CACHE_KEY: Final[str] = "features.shared_ohlcv_cache"

@dataclass(frozen=True, slots=True)
class SharedFeatureCache:
    """Reusable source and derived market series for feature generators."""

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series
    volume: pd.Series

    safe_close: pd.Series

    previous_open: pd.Series
    previous_high: pd.Series
    previous_low: pd.Series
    previous_close: pd.Series

    returns: pd.Series
    log_returns: pd.Series

    true_range: pd.Series

    typical_price: pd.Series

@dataclass(frozen=True, slots=True)
class SharedFeatureCacheEntry:
    """Validated identity wrapper for a shared feature cache."""

    rows: int
    index_fingerprint: int
    source_fingerprint: int
    source_columns: tuple[str, ...]
    cache: SharedFeatureCache

    def matches(
        self,
        df: pd.DataFrame,
        source_columns: tuple[str, ...],
    ) -> bool:
        """Return whether this cache entry is valid for ``df``."""
        return (
            self.rows == len(df)
            and self.source_columns == source_columns
            and self.index_fingerprint == _fingerprint_index(df.index)
            and self.source_fingerprint == _fingerprint_source_frame(
                df,
                source_columns,
            )
        )

def get_shared_feature_cache(df: pd.DataFrame, context) -> SharedFeatureCache:
    """
    Return the shared OHLCV cache for ``df``, rebuilding it if needed.

    Parameters
    ----------
    df:
        Current feature pipeline DataFrame. It may already contain generated
        feature columns, but the shared cache only depends on raw market source
        columns.

    context:
        Pipeline runtime context. The cache is stored in ``context.cache``.
        If ``None`` is provided, a temporary context is used, so callers outside
        the pipeline still work but do not share cache across generators.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    runtime_context = context if context is not None else FeatureContext()
    source_columns = _available_source_columns(df)

    # finding the existing cache entry in context.cache
    entry = runtime_context.cache.get(SHARED_FEATURE_CACHE_KEY)

    # validating whether it still matches the current DataFrame
    if isinstance(entry, SharedFeatureCacheEntry) and entry.matches(
        df,
        source_columns,
    ):
        return entry.cache

    # rebuilding it if missing or stale
    cache = _build_shared_feature_cache(df)

    runtime_context.cache[SHARED_FEATURE_CACHE_KEY] = SharedFeatureCacheEntry(
        rows=len(df),
        index_fingerprint=_fingerprint_index(df.index),
        source_fingerprint=_fingerprint_source_frame(df, source_columns),
        source_columns=source_columns,
        cache=cache,
    )

    return cache

def clear_shared_feature_cache(context: FeatureContext) -> None:
    """Remove the shared feature cache from a runtime context."""
    if not isinstance(context, FeatureContext):
        raise TypeError("context must be FeatureContext.")

    context.cache.pop(SHARED_FEATURE_CACHE_KEY, None)

def _build_shared_feature_cache(df: pd.DataFrame) -> SharedFeatureCache:
    """Build reusable source and derived OHLCV series."""

    open_ = df[OPEN].astype(np.float64, copy=False)
    high = df[HIGH].astype(np.float64, copy=False)
    low = df[LOW].astype(np.float64, copy=False)
    close = df[CLOSE].astype(np.float64, copy=False)
    volume = df[VOLUME].astype(np.float64, copy=False)

    safe_close = close.replace(0, np.nan)

    previous_open = open_.shift(1)
    previous_high = high.shift(1)
    previous_low = low.shift(1)
    previous_close = close.shift(1)

    returns = close.pct_change()

    log_returns = pd.Series(
        np.log(close.pct_change()),
        index=df.index
    )

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    typical_price = (high + low + close) / 3.0

    return SharedFeatureCache(
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        safe_close=safe_close,
        previous_open=previous_open,
        previous_high=previous_high,
        previous_low=previous_low,
        previous_close=previous_close,
        returns=returns,
        log_returns=log_returns,
        true_range=true_range,
        typical_price=typical_price,
    )

def _available_source_columns(df: pd.DataFrame) -> tuple[str, ...]:
    """Return raw market columns available in ``df`` in canonical order."""
    columns = (OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME)
    return tuple(column for column in columns if column in df.columns)

def _validate_required_columns(df: pd.DataFrame) -> None:
    """Validate required OHLC source columns."""
    missing = [column for column in (OPEN, HIGH, LOW, CLOSE) if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required source columns: {missing}.")

def _fingerprint_index(index: pd.Index) -> int:
    """Return a stable fingerprint for a DataFrame index."""
    hashes = pd.util.hash_pandas_object(
        index,
        index=False,
    )
    return int(hashes.sum())

def _fingerprint_source_frame(
    df: pd.DataFrame,
    source_columns: tuple[str, ...],
) -> int:
    """Return a stable fingerprint for raw source columns only."""
    if not source_columns:
        return 0

    hashes = pd.util.hash_pandas_object(
        df.loc[:, list(source_columns)],
        index=True,
    )

    return int(hashes.sum())