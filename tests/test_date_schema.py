"""Tests for the canonical Gregorian and Jalali date schema."""

from __future__ import annotations

import pandas as pd

from config.constants import (
    DATE_COLUMN,
    JALALI_DATE_COLUMN,
    VALUE,
    WEEKDAY_COLUMN,
)
from src.features.time_features import TimeFeaturesConfig
from src.loaders import DataValidator
from src.preprocessing.duplicate_handler import DuplicateHandler
from src.core.duplicates import DuplicateResolutionConfig


def test_date_constants_have_distinct_roles() -> None:
    assert DATE_COLUMN == "Date"
    assert JALALI_DATE_COLUMN == "J-Date"
    assert WEEKDAY_COLUMN == "Weekday"
    assert DATE_COLUMN != JALALI_DATE_COLUMN


def test_time_features_default_to_jalali_date() -> None:
    assert TimeFeaturesConfig().date_column == JALALI_DATE_COLUMN


def test_validator_requires_gregorian_date() -> None:
    frame = pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01"],
            JALALI_DATE_COLUMN: ["1403-10-12"],
            WEEKDAY_COLUMN: ["Wednesday"],
            VALUE: [105_000],
            "Open": [100],
            "High": [110],
            "Low": [95],
            "Close": [105],
            "Final": [104],
            "Volume": [1_000],
        }
    )

    assert DataValidator.validate(frame)


def test_duplicate_handler_uses_gregorian_date() -> None:
    frame = pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01", "2025-01-01"],
            JALALI_DATE_COLUMN: ["1403-10-12", "1403-10-12"],
            "Close": [100, 101],
        }
    )

    result = DuplicateHandler(
        DuplicateResolutionConfig(policy="keep_last")
    ).transform_frame(frame)

    assert len(result) == 1
    assert result.iloc[0]["Close"] == 101
