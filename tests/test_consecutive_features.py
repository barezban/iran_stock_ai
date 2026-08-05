"""Focused tests for the consecutive feature generator."""

from __future__ import annotations

import pandas as pd

from src.features.consecutive import ConsecutiveConfig, ConsecutiveFeatures


def _feature_with_suffix(frame: pd.DataFrame, suffix: str) -> pd.Series:
    matches = [column for column in frame if column.endswith(suffix)]
    assert len(matches) == 1
    return frame[matches[0]]


def test_consecutive_features_derive_candle_conditions_from_ohlc() -> None:
    index = pd.date_range("2024-01-01", periods=5, name="Date")
    frame = pd.DataFrame(
        {
            "Open": [10.0, 11.0, 10.0, 10.0, 11.5],
            "High": [12.0, 13.0, 12.0, 12.0, 12.0],
            "Low": [10.0, 11.0, 10.0, 10.0, 10.0],
            "Close": [12.0, 13.0, 10.5, 10.5, 12.0],
        },
        index=index,
    )

    result = ConsecutiveFeatures().transform(frame)

    assert _feature_with_suffix(result, "MarubozuStreak").tolist() == [1, 2, 0, 0, 0]
    assert _feature_with_suffix(result, "LongUpperShadowStreak").tolist() == [0, 0, 1, 2, 0]
    assert _feature_with_suffix(result, "LongLowerShadowStreak").tolist() == [0, 0, 0, 0, 1]
    pd.testing.assert_index_equal(result.index, frame.index)


def test_consecutive_feature_prefix_has_one_separator() -> None:
    index = pd.date_range("2024-01-01", periods=25, name="Date")
    close = pd.Series(range(100, 125), index=index, dtype="float64")
    frame = pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = ConsecutiveFeatures(
        ConsecutiveConfig(feature_prefix="Sequence")
    ).transform(frame)
    generated = result.columns.difference(frame.columns)

    assert "Sequence_HigherCloseStreak" in generated
    assert all(column.startswith("Sequence_") for column in generated)
    assert not any("Sequence__" in column for column in generated)
