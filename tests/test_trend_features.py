"""Focused tests for the trend feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.pipeline import FeaturePipeline
from src.features.trend import TrendConfig, TrendFeatures


def _dated_ohlc_frame(rows: int = 12) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, freq="D", name="Date")
    close = pd.Series(100.0 + np.arange(rows), index=index)
    return pd.DataFrame(
        {
            "Open": close - 0.25,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )


def test_trend_features_preserve_datetime_index() -> None:
    frame = _dated_ohlc_frame()

    result = TrendFeatures(TrendConfig(regression_windows=(5,))).transform(frame)

    pd.testing.assert_index_equal(result.index, frame.index)
    assert result["T_Slope_5"].notna().sum() == len(frame) - 4


def test_trend_features_run_through_pipeline_with_datetime_index() -> None:
    frame = _dated_ohlc_frame()
    pipeline = FeaturePipeline()
    pipeline.add(TrendFeatures(TrendConfig(regression_windows=(5,))))

    result = pipeline.transform(frame)

    pd.testing.assert_index_equal(result.dataframe.index, frame.index)
    assert "T_Slope_5" in result.feature_groups["trend"]
