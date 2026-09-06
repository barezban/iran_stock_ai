"""Regression tests for the runtime cache shared by feature generators."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, FINAL, HIGH, LOW, OPEN, VOLUME
from src.features.base import FeatureContext
from src.features.shared_cache import get_shared_feature_cache


def _market_frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=4, name="Date")
    return pd.DataFrame(
        {
            OPEN: [10.0, 11.0, 10.0, 12.0],
            HIGH: [11.0, 12.0, 11.0, 13.0],
            LOW: [9.0, 10.0, 9.0, 11.0],
            CLOSE: [10.0, 11.0, 10.0, 12.0],
            VOLUME: [100.0, 110.0, 120.0, 130.0],
        },
        index=index,
    )


def test_log_returns_are_log_price_relatives() -> None:
    frame = _market_frame()

    cache = get_shared_feature_cache(frame, FeatureContext())

    expected = np.log(frame[CLOSE] / frame[CLOSE].shift(1))
    pd.testing.assert_series_equal(cache.log_returns, expected)
    assert np.isfinite(cache.log_returns.iloc[2])


def test_close_and_final_return_bases_are_explicit() -> None:
    frame = _market_frame()
    frame[FINAL] = [20.0, 18.0, 21.0, 19.0]

    cache = get_shared_feature_cache(frame, FeatureContext())

    expected_close = frame[CLOSE].pct_change()
    expected_final = frame[FINAL].pct_change()
    pd.testing.assert_series_equal(cache.close_returns, expected_close)
    pd.testing.assert_series_equal(cache.final_returns, expected_final)
    pd.testing.assert_series_equal(cache.close_returns, expected_close)


def test_cache_preserves_required_open_series() -> None:
    frame = _market_frame()

    cache = get_shared_feature_cache(frame, FeatureContext())

    pd.testing.assert_series_equal(cache.open, frame[OPEN])


def test_reordering_rows_is_rejected_by_the_ohlc_contract() -> None:
    frame = _market_frame()
    context = FeatureContext()
    get_shared_feature_cache(frame, context)
    reordered_frame = frame.iloc[::-1]

    with pytest.raises(ValueError, match="chronologically sorted"):
        get_shared_feature_cache(reordered_frame, context)


@pytest.mark.parametrize("missing_column", [OPEN, HIGH, LOW, CLOSE])
def test_required_ohlc_columns_are_validated(missing_column: str) -> None:
    frame = _market_frame().drop(columns=missing_column)

    with pytest.raises(ValueError, match="Missing required OHLC columns"):
        get_shared_feature_cache(frame, FeatureContext())
