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
from hashlib import blake2b

from typing import Final

import numpy as np
import pandas as pd
from pandas.core.arrays import period

from config.constants import OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME, VALUE

from src.core.ohlc_validation import (
    VALIDATED_OHLC_FRAME_CACHE_KEY,
    ValidatedOHLCFrameEntry,
    validate_ohlc_frame,
)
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
    final: pd.Series
    volume: pd.Series | None
    value: pd.Series

    previous_open: pd.Series
    previous_high: pd.Series
    previous_low: pd.Series
    previous_close: pd.Series

    body: pd.Series
    abs_body: pd.Series
    candle_range: pd.Series
    upper_shadow: pd.Series
    lower_shadow: pd.Series

    close_returns: pd.Series
    final_returns: pd.Series
    log_returns: pd.Series

    true_range: pd.Series
    atr: pd.Series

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

def get_shared_feature_cache(
    df: pd.DataFrame,
    context: FeatureContext | None = None,
) -> SharedFeatureCache:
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
    _ensure_validated_ohlc_frame(df, runtime_context)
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

    open_ = df[OPEN].astype(np.float32, copy=False)
    high = df[HIGH].astype(np.float32, copy=False)
    low = df[LOW].astype(np.float32, copy=False)
    close = df[CLOSE].astype(np.float32, copy=False)
    final = (
        df[FINAL].astype(np.float32, copy=False)
        if FINAL in df.columns
        else close
    )
    volume = (
        df[VOLUME].astype(np.float32, copy=False)
        if VOLUME in df.columns
        else None
    )
    if VALUE in df.columns:
        value = df[VALUE].astype(np.float32, copy=False)
    elif volume is not None:
        value = close * volume
    else:
        value = pd.Series(np.nan, index=df.index, dtype=np.float32)

    previous_open = open_.shift(1)
    previous_high = high.shift(1)
    previous_low = low.shift(1)
    previous_close = close.shift(1)

    body = close - open_
    abs_body = body.abs()
    candle_range = high - low
    upper_shadow = high - df[[OPEN, CLOSE]].max(axis=1)
    lower_shadow = df[[OPEN, CLOSE]].min(axis=1) - low

    close_returns = close.pct_change()
    final_returns = final.pct_change()

    log_returns = pd.Series(np.log1p(close_returns), index=close.index)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_period = 14

    atr = true_range.ewm(
        alpha=1/atr_period,
        adjust=False,
        min_periods=atr_period,
    ).mean()

    return SharedFeatureCache(
        open=open_,
        high=high,
        low=low,
        close=close,
        final=final,
        volume=volume,
        value=value,
        previous_open=previous_open,
        previous_high=previous_high,
        previous_low=previous_low,
        previous_close=previous_close,
        body=body,
        abs_body=abs_body,
        candle_range=candle_range,
        upper_shadow=upper_shadow,
        lower_shadow=lower_shadow,
        close_returns=close_returns,
        final_returns=final_returns,
        log_returns=log_returns,
        true_range=true_range,
        atr=atr,
    )

def _available_source_columns(df: pd.DataFrame) -> tuple[str, ...]:
    """Return raw market columns available in ``df`` in canonical order."""
    columns = (OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME, VALUE)
    return tuple(column for column in columns if column in df.columns)

def _ensure_validated_ohlc_frame(
    df: pd.DataFrame,
    context: FeatureContext,
) -> ValidatedOHLCFrameEntry:
    """Reuse pipeline validation or validate a standalone generator input."""

    entry = context.cache.get(VALIDATED_OHLC_FRAME_CACHE_KEY)
    if context._pipeline_validated_ohlc:
        if not isinstance(entry, ValidatedOHLCFrameEntry):
            raise RuntimeError(
                "FeaturePipeline marked OHLC input as validated without a "
                "ValidatedOHLCFrameEntry."
            )
        return entry

    if isinstance(entry, ValidatedOHLCFrameEntry) and entry.matches(df):
        return entry

    validated = validate_ohlc_frame(df)
    context.cache[VALIDATED_OHLC_FRAME_CACHE_KEY] = validated
    return validated

def _fingerprint_index(index: pd.Index) -> int:
    """Return a stable, order-sensitive fingerprint for a DataFrame index."""
    hashes = pd.util.hash_pandas_object(
        index,
        index=False,
    )
    return _ordered_hash_fingerprint(hashes)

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

    return _ordered_hash_fingerprint(hashes)


def _ordered_hash_fingerprint(hashes: pd.Series) -> int:
    """Condense pandas row hashes without discarding their sequence order."""
    values = hashes.to_numpy(dtype=np.uint64, copy=False).astype("<u8", copy=False)
    digest = blake2b(values.tobytes(), digest_size=16).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)
