"""Focused tests for the swing-structure feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.swing_structure import SwingStructureConfig, SwingStructureFeatures


@pytest.mark.parametrize(
    "kwargs",
    [
        {"float_dtype": "bad"},
        {"float_dtype": "float16"},
        {"strict_range_validation": 1},
        {"int_dtype": "int8"},
        {"range_pattern_windows": ()},
        {"range_pattern_windows": (7, 4)},
        {"double_pattern_tolerance": -0.01},
        {"double_pattern_tolerance": 1.01},
    ],
)
def test_swing_structure_config_rejects_invalid_or_removed_fields(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        SwingStructureConfig(**kwargs)


def test_swing_structure_prefix_has_one_separator() -> None:
    index = pd.date_range("2024-01-01", periods=30, name="Date")
    close = pd.Series(100.0 + np.sin(np.arange(30)), index=index)
    frame = pd.DataFrame(
        {
            "Open": close - 0.25,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = SwingStructureFeatures(
        SwingStructureConfig(swing_windows=(2,), feature_prefix="Structure")
    ).transform(frame)
    generated = result.columns.difference(frame.columns)

    assert "Structure_InsideBar" in generated
    assert "Structure_PivotHigh2" in generated
    assert all(column.startswith("Structure_") for column in generated)
    assert not any("Structure__" in column for column in generated)


def test_structure_state_classifies_mutually_exclusive_candle_structures() -> None:
    index = pd.date_range("2024-01-01", periods=6, name="Date")
    frame = pd.DataFrame(
        {
            "Open": [7.0, 8.0, 8.0, 8.0, 8.0, 8.0],
            "High": [10.0, 11.0, 12.0, 13.0, 13.0, 12.0],
            "Low": [5.0, 6.0, 6.0, 5.0, 4.0, 3.0],
            "Close": [8.0, 9.0, 9.0, 9.0, 9.0, 8.0],
        },
        index=index,
    )

    result = SwingStructureFeatures(
        SwingStructureConfig(swing_windows=(2,))
    ).transform(frame)

    assert np.isnan(result["SS_StructureState"].iloc[0])
    assert result["SS_StructureState"].iloc[1:].tolist() == [2, 1, 0, -1, -2]
    assert result.loc[index[3], "SS_OutsideBar"] == 1


def test_confirmed_pivots_drive_swing_levels_on_confirmation_rows() -> None:
    index = pd.date_range("2024-01-01", periods=8, name="Date")
    high = pd.Series([2.0, 3.0, 8.0, 4.0, 2.0, 3.0, 7.0, 4.0], index=index)
    low = pd.Series([1.0, 1.5, 2.0, 1.5, 1.0, 1.5, 2.0, 1.5], index=index)
    close = (high + low) / 2.0
    frame = pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close},
        index=index,
    )

    result = SwingStructureFeatures(
        SwingStructureConfig(swing_windows=(2,))
    ).transform(frame)

    # The high at row 2 becomes observable as a confirmed pivot at row 4.
    assert result["SS_PivotHigh2"].iloc[:4].isna().all()
    assert result["SS_PivotHigh2"].iloc[4:].tolist() == [1, 0, 0, 0]
    assert "SS_TrailingHighBreakout2" in result
    assert "SS_SwingHigh2" not in result


def test_trailing_break_magnitudes_exist_only_on_actual_events() -> None:
    index = pd.date_range("2024-01-01", periods=6, name="Date")
    high = pd.Series([10.0, 9.0, 8.0, 11.0, 10.0, 9.0], index=index)
    low = pd.Series([5.0, 4.0, 3.0, 4.0, 2.0, 3.0], index=index)
    close = (high + low) / 2.0
    frame = pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close},
        index=index,
    )

    result = SwingStructureFeatures(
        SwingStructureConfig(
            swing_windows=(2,),
            strict_range_validation=True,
        )
    ).transform(frame)

    high_event = result["SS_TrailingHighBreakout2"].eq(1.0)
    high_magnitude = result["SS_TrailingHighBreakoutPct2"]
    low_event = result["SS_TrailingLowBreakdown2"].eq(1.0)
    low_magnitude = result["SS_TrailingLowBreakdownPct2"]

    assert high_magnitude.loc[high_event].gt(0.0).all()
    assert high_magnitude.loc[~high_event].isna().all()
    assert low_magnitude.loc[low_event].gt(0.0).all()
    assert low_magnitude.loc[~low_event].isna().all()


def test_rolling_and_structural_features_preserve_warmup_missingness() -> None:
    index = pd.date_range("2024-01-01", periods=20, name="Date")
    x = np.arange(len(index), dtype=np.float64)
    close = pd.Series(100.0 + np.sin(x), index=index)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = SwingStructureFeatures(
        SwingStructureConfig(swing_windows=(3,))
    ).transform(frame)

    assert result["SS_InsideBar"].iloc[:1].isna().all()
    assert result["SS_StructureState"].iloc[:1].isna().all()
    assert result["SS_TrailingHighBreakout3"].iloc[:3].isna().all()
    assert result["SS_TrailingLowBreakdown3"].iloc[:3].isna().all()
    assert result["SS_PivotHigh3"].iloc[:6].isna().all()
    assert result["SS_PivotLow3"].iloc[:6].isna().all()
    assert result["SS_NR7"].iloc[:6].isna().all()
    assert result["SS_WideRange7"].iloc[:6].isna().all()

    assert result["SS_TrailingHighBreakout3"].iloc[3:].notna().all()
    assert result["SS_PivotHigh3"].iloc[6:].notna().all()
    assert result["SS_NR7"].iloc[6:].notna().all()


def test_configured_float_dtype_applies_to_every_generated_feature() -> None:
    index = pd.date_range("2024-01-01", periods=20, name="Date")
    x = np.arange(len(index), dtype=np.float64)
    close = pd.Series(100.0 + np.sin(x), index=index)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )
    generator = SwingStructureFeatures(
        SwingStructureConfig(swing_windows=(3,), float_dtype="float64")
    )

    result = generator.transform(frame)

    assert generator.generated_features
    assert all(result[column].dtype == np.dtype("float64") for column in generator.generated_features)


def test_range_pattern_windows_are_configuration_driven() -> None:
    index = pd.date_range("2024-01-01", periods=20, name="Date")
    x = np.arange(len(index), dtype=np.float64)
    close = pd.Series(100.0 + np.sin(x), index=index)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = SwingStructureFeatures(
        SwingStructureConfig(
            swing_windows=(3,),
            range_pattern_windows=(3, 6),
        )
    ).transform(frame)

    assert {"SS_NR3", "SS_NR6", "SS_WideRange3", "SS_WideRange6"}.issubset(
        result.columns
    )
    assert {"SS_NR4", "SS_NR7", "SS_WideRange4", "SS_WideRange7"}.isdisjoint(
        result.columns
    )


def test_double_pattern_tolerance_controls_pattern_flags() -> None:
    index = pd.date_range("2024-01-01", periods=40, name="Date")
    x = np.arange(len(index), dtype=np.float64)
    close = pd.Series(100.0 + 5.0 * np.sin(x / 2.0), index=index)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    strict = SwingStructureFeatures(
        SwingStructureConfig(
            swing_windows=(2,),
            double_pattern_tolerance=0.0,
        )
    ).transform(frame)
    permissive = SwingStructureFeatures(
        SwingStructureConfig(
            swing_windows=(2,),
            double_pattern_tolerance=1.0,
        )
    ).transform(frame)

    strict_flags = strict["SS_PotentialDoubleTop"].dropna()
    permissive_flags = permissive.loc[
        strict_flags.index,
        "SS_PotentialDoubleTop",
    ]
    assert permissive_flags.ge(strict_flags).all()
    assert permissive_flags.gt(strict_flags).any()


def test_active_swing_range_rejects_incomplete_and_inverted_level_pairs() -> None:
    index = pd.date_range("2024-01-01", periods=4, name="Date")
    swing_high = pd.Series([np.nan, 110.0, 90.0, 105.0], index=index)
    swing_low = pd.Series([90.0, np.nan, 100.0, 95.0], index=index)

    result = SwingStructureFeatures._ordered_swing_range(swing_high, swing_low)

    expected = pd.Series([np.nan, np.nan, np.nan, 10.0], index=index)
    pd.testing.assert_series_equal(result, expected)
