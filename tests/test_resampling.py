"""Focused tests for financially correct OHLCV resampling."""

from __future__ import annotations

import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from src.preprocessing.exceptions import ResamplingError
from src.preprocessing.resampling import (
    RESAMPLING_REPORT_ATTR,
    OHLCVResampler,
    OHLCVResamplerConfig,
)


def _daily() -> pd.DataFrame:
    dates = pd.to_datetime(
        ["2025-01-04", "2025-01-05", "2025-01-08", "2025-01-11"]
    )
    return pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: ["1403-10-15", "1403-10-16", "1403-10-19", "1403-10-22"],
            WEEKDAY_COLUMN: ["Saturday", "Sunday", "Wednesday", "Saturday"],
            VALUE: [100.0, 200.0, 300.0, 400.0],
            VOLUME: [10.0, 20.0, 30.0, 40.0],
            OPEN: [10.0, 11.0, 12.0, 20.0],
            HIGH: [13.0, 15.0, 16.0, 22.0],
            LOW: [9.0, 8.0, 10.0, 19.0],
            CLOSE: [12.0, 14.0, 15.0, 21.0],
            FINAL: [11.5, 13.5, 14.5, 20.5],
            "Optional": ["a", "b", "c", "d"],
        }
    )


def test_default_week_matches_iran_market_and_aggregates_all_financial_fields() -> None:
    frame = _daily()
    result = OHLCVResampler().transform(frame)
    first = result.iloc[0]

    assert len(result) == 2
    assert first[DATE_COLUMN] == pd.Timestamp("2025-01-08")
    assert first[OPEN] == 10.0
    assert first[HIGH] == 16.0
    assert first[LOW] == 8.0
    assert first[CLOSE] == 15.0
    assert first[FINAL] == 14.5
    assert first[VOLUME] == 60.0
    assert first[VALUE] == 600.0
    assert first[JALALI_DATE_COLUMN] == "1403-10-19"
    assert first[WEEKDAY_COLUMN] == "Wednesday"
    assert first["Optional"] == "c"


def test_resampling_preserves_input_and_attaches_audit_report() -> None:
    frame = _daily()
    frame.attrs["source"] = "fixture"
    original = frame.copy(deep=True)

    result = OHLCVResampler().transform(frame)
    report = result.attrs[RESAMPLING_REPORT_ATTR]

    pd.testing.assert_frame_equal(frame, original)
    assert result.attrs["source"] == "fixture"
    assert report.frequency == "W-WED"
    assert report.input_rows == 4
    assert report.output_rows == 2
    assert report.observations_per_bar == (3, 1)


def test_period_end_label_is_explicit_and_does_not_change_calendar_labels() -> None:
    result = OHLCVResampler(
        config=OHLCVResamplerConfig(bar_date="period_end")
    ).transform(_daily())

    assert result.iloc[1][DATE_COLUMN] == pd.Timestamp("2025-01-15")
    assert result.iloc[1][WEEKDAY_COLUMN] == "Saturday"


def test_partial_final_period_and_small_bars_have_explicit_policies() -> None:
    result = OHLCVResampler(
        config=OHLCVResamplerConfig(include_partial_final_period=False)
    ).transform(_daily())
    assert len(result) == 1
    assert result.attrs[RESAMPLING_REPORT_ATTR].partial_final_period_dropped

    minimum = OHLCVResampler(
        config=OHLCVResamplerConfig(min_observations=2)
    ).transform(_daily())
    assert len(minimum) == 1
    assert minimum.attrs[RESAMPLING_REPORT_ATTR].periods_below_minimum == 1


def test_optional_column_policy_is_explicit() -> None:
    dropped = OHLCVResampler(
        config=OHLCVResamplerConfig(optional_columns="drop")
    ).transform(_daily())
    assert "Optional" not in dropped

    with pytest.raises(ResamplingError, match="Optional columns"):
        OHLCVResampler(
            config=OHLCVResamplerConfig(optional_columns="error")
        ).transform(_daily())


def test_invalid_or_ambiguous_input_is_rejected() -> None:
    duplicate = pd.concat([_daily(), _daily().iloc[[0]]], ignore_index=True)
    with pytest.raises(ResamplingError, match="unique"):
        OHLCVResampler().transform(duplicate)

    missing_final = _daily().drop(columns=FINAL)
    with pytest.raises(ResamplingError, match="requires columns"):
        OHLCVResampler().transform(missing_final)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frequency": "D"},
        {"frequency": "not-a-frequency"},
        {"min_observations": 0},
        {"optional_columns": "guess"},
    ],
)
def test_resampling_configuration_is_validated(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        OHLCVResamplerConfig(**kwargs)  # type: ignore[arg-type]
