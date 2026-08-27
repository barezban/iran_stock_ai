"""Focused correctness and causality contracts for Jalali time features."""

from __future__ import annotations

import jdatetime
import pandas as pd
import pytest

from config.constants import JALALI_DATE_COLUMN
from src.features.pipeline import FeaturePipeline
from src.features.time_features import TimeFeatures, TimeFeaturesConfig


def _dated_frame(rows: int = 180) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=rows, name="Date")
    jalali_dates = [
        jdatetime.date.fromgregorian(date=value.date()).isoformat()
        for value in index
    ]
    return pd.DataFrame(
        {
            JALALI_DATE_COLUMN: jalali_dates,
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.5,
        },
        index=index,
    )


def test_time_features_generate_complete_unique_aligned_output() -> None:
    frame = _dated_frame()
    result = TimeFeatures().transform(frame)
    generated = [column for column in result if column not in frame]

    assert len(generated) == 23
    assert len(set(generated)) == len(generated)
    assert result.columns.is_unique
    assert result[generated].isna().sum().sum() == 0
    assert result["Time_JalaliMonth"].between(1, 12).all()
    assert result["Time_YearCycleProgress"].between(0.0, 1.0).all()


def test_pipeline_honors_custom_time_configuration() -> None:
    config = TimeFeaturesConfig(
        feature_prefix="CustomTime",
        trading_days_per_year=250,
        boundary_window=2,
    )
    result = FeaturePipeline().add_stage(TimeFeatures(config)).fit_transform(
        _dated_frame()
    )

    assert len(result.feature_columns) == 23
    assert result.dataframe.columns.is_unique
    assert all(column.startswith("CustomTime_") for column in result.feature_columns)


def test_appending_future_dates_does_not_change_historical_features() -> None:
    history = _dated_frame(100)
    extended = _dated_frame(140)

    historical_result = TimeFeatures().transform(history)
    extended_history = TimeFeatures().transform(extended).iloc[: len(history)]

    pd.testing.assert_frame_equal(historical_result, extended_history)


@pytest.mark.parametrize("value", ["1399/01/01", "1399-13-01", None])
def test_invalid_jalali_dates_are_rejected(value: object) -> None:
    frame = _dated_frame(3)
    frame.loc[frame.index[1], JALALI_DATE_COLUMN] = value

    with pytest.raises(ValueError, match="Invalid Jalali"):
        TimeFeatures().transform(frame)


def test_leap_year_progress_uses_actual_jalali_year_length() -> None:
    frame = pd.DataFrame(
        {JALALI_DATE_COLUMN: ["1399-12-30"]},
        index=pd.DatetimeIndex(["2021-03-20"], name="Date"),
    )

    result = TimeFeatures().transform(frame)

    assert result["Time_YearCycleProgress"].iloc[0] == pytest.approx(1.0)
