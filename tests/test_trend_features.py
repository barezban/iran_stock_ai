"""Focused tests for the trend feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


@pytest.mark.parametrize("window", [1, 2])
def test_trend_config_rejects_windows_too_short_for_quadratic_regression(
    window: int,
) -> None:
    with pytest.raises(ValueError, match="at least 3"):
        TrendConfig(regression_windows=(window,))


def test_trend_config_accepts_minimum_quadratic_window() -> None:
    assert TrendConfig(regression_windows=(3,)).regression_windows == (3,)


def test_cross_horizon_aggregates_preserve_warmup_missingness() -> None:
    frame = _dated_ohlc_frame(rows=30)
    windows = (5, 10, 20)

    result = TrendFeatures(TrendConfig(regression_windows=windows)).transform(frame)

    aggregate_columns = [
        "TRN_TrendAgreement",
        "TRN_BullishTrendHorizonFraction",
        "TRN_MeanTrendR2",
        "TRN_TrendSlopeDispersion",
        "TRN_PotentialBullishTrendReversal",
        "TRN_PotentialBearishTrendReversal",
        "TRN_BullishTrendReversalStrength",
        "TRN_BearishTrendReversalStrength",
    ]
    warmup = result.loc[:, aggregate_columns].iloc[: max(windows) - 1]

    assert warmup.isna().all().all()
    assert result.loc[:, aggregate_columns].iloc[max(windows) - 1 :].notna().all().all()


def test_trend_features_preserve_datetime_index() -> None:
    frame = _dated_ohlc_frame()

    result = TrendFeatures(TrendConfig(regression_windows=(5,))).transform(frame)

    pd.testing.assert_index_equal(result.index, frame.index)
    assert result["TRN_Slope5"].notna().sum() == len(frame) - 4


def test_trend_features_run_through_pipeline_with_datetime_index() -> None:
    frame = _dated_ohlc_frame()
    pipeline = FeaturePipeline()
    pipeline.add(TrendFeatures(TrendConfig(regression_windows=(5,))))

    result = pipeline.transform(frame)

    pd.testing.assert_index_equal(result.dataframe.index, frame.index)
    assert "TRN_Slope5" in result.feature_groups["trend"]


def test_trend_features_are_stable_when_future_rows_are_appended() -> None:
    """Historical rolling features must not depend on total frame length."""
    full_frame = _dated_ohlc_frame(rows=40)
    historical_frame = full_frame.iloc[:25]
    config = TrendConfig(regression_windows=(5, 10))

    historical = TrendFeatures(config).transform(historical_frame)
    extended = TrendFeatures(config).transform(full_frame).loc[historical_frame.index]

    pd.testing.assert_frame_equal(historical, extended)


def test_quadratic_regression_recovers_exact_log_price_curve() -> None:
    """An exact quadratic log-price path must have a perfect quadratic fit."""
    rows = 30
    window = 10
    index = pd.date_range("2024-01-01", periods=rows, freq="D", name="Date")
    x = np.arange(rows, dtype=np.float64)
    close = pd.Series(
        np.exp(4.5 + 0.01 * x + 0.0005 * x**2),
        index=index,
    )
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
        },
        index=index,
    )

    result = TrendFeatures(
        TrendConfig(
            regression_windows=(window,),
            strict_range_validation=True,
        )
    ).transform(frame)

    assert np.isclose(result[f"TRN_QuadraticR2{window}"].iloc[-1], 1.0)
    assert np.isclose(
        result[f"TRN_QuadraticResidualStd{window}"].iloc[-1],
        0.0,
        atol=1e-10,
    )


def test_normalized_trend_features_respect_declared_ranges() -> None:
    frame = _dated_ohlc_frame(rows=40)
    result = TrendFeatures(
        TrendConfig(
            regression_windows=(5, 10, 20),
            strict_range_validation=True,
        )
    ).transform(frame)

    bounded_ranges = {
        "TRN_R25": (0.0, 1.0),
        "TRN_QuadraticR25": (0.0, 1.0),
        "TRN_Angle5": (-90.0, 90.0),
        "TRN_SlopeRatio_5_20": (-1.0, 1.0),
        "TRN_BullishTrendHorizonFraction": (0.0, 1.0),
        "TRN_MeanTrendR2": (0.0, 1.0),
    }
    for column, (minimum, maximum) in bounded_ranges.items():
        values = result[column].dropna()
        assert values.between(minimum, maximum).all()
