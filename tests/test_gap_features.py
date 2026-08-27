"""Focused correctness tests for gap feature generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.features.gap import GapConfig, GapFeatures


def _direction_change_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            OPEN: [100.0, 110.0, 100.0],
            HIGH: [102.0, 112.0, 103.0],
            LOW: [99.0, 107.0, 98.0],
            CLOSE: [101.0, 109.0, 102.0],
        },
        index=pd.date_range("2024-01-01", periods=3),
    )


def test_previous_candle_states_preserve_first_row_missingness() -> None:
    result = GapFeatures().transform(_direction_change_frame())
    state_columns = [
        "GAP_GapUp",
        "GAP_GapDown",
        "GAP_FullGapUp",
        "GAP_FullGapDown",
        "GAP_GapUnfilled",
        "GAP_GapFullyFilled",
        "GAP_CloseGapContinuation",
        "GAP_GapRejection",
        "GAP_ConsecutiveSameDirectionGap",
        "GAP_GapDirectionReversal",
    ]

    assert result.loc[result.index[0], state_columns].isna().all()
    assert result.loc[result.index[1], state_columns[:8]].notna().all()


def test_direction_transition_requires_two_observable_gaps() -> None:
    result = GapFeatures().transform(_direction_change_frame())
    consecutive = result["GAP_ConsecutiveSameDirectionGap"]
    reversal = result["GAP_GapDirectionReversal"]

    assert consecutive.iloc[:2].isna().all()
    assert reversal.iloc[:2].isna().all()
    assert consecutive.iloc[2] == 0.0
    assert reversal.iloc[2] == 1.0


def test_gap_frequencies_exclude_unavailable_first_observation() -> None:
    result = GapFeatures().transform(_direction_change_frame())
    frequency_columns = [
        "GAP_GapFrequency5",
        "GAP_GapUpFrequency5",
        "GAP_GapDownFrequency5",
    ]

    assert result.loc[result.index[0], frequency_columns].isna().all()
    assert result.loc[result.index[1], frequency_columns].tolist() == [
        1.0,
        1.0,
        0.0,
    ]
    assert result.loc[result.index[2], frequency_columns].tolist() == [
        1.0,
        0.5,
        0.5,
    ]


def test_large_valid_gap_is_not_clipped_or_rejected_in_strict_mode() -> None:
    frame = pd.DataFrame(
        {
            OPEN: [10.0, 25.0],
            HIGH: [11.0, 26.0],
            LOW: [9.0, 24.0],
            CLOSE: [10.0, 25.0],
        },
        index=pd.date_range("2024-02-01", periods=2),
    )

    result = GapFeatures(
        GapConfig(strict_range_validation=True)
    ).transform(frame)

    assert result["GAP_OpenGapPct"].iloc[1] == 1.5
    assert result["GAP_AbsOpenGapPct"].iloc[1] == 1.5


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"enabled": 1}, TypeError, "enabled must be boolean"),
        (
            {"strict_range_validation": "yes"},
            TypeError,
            "strict_range_validation must be boolean",
        ),
        ({"float_dtype": "float16"}, ValueError, "float_dtype must be one of"),
        ({"float_dtype": "not-a-dtype"}, TypeError, "NumPy floating dtype"),
        ({"frequency_window": True}, TypeError, "frequency_window must be an integer"),
        (
            {"frequency_window": 3, "frequency_min_periods": 4},
            ValueError,
            "frequency_min_periods must be at most frequency_window",
        ),
        (
            {"short_mean_window": 20, "long_mean_window": 20},
            ValueError,
            "short_mean_window must be less than long_mean_window",
        ),
        ({"zscore_min_periods": 1}, ValueError, "must be at least 2"),
    ],
)
def test_gap_config_rejects_invalid_values(
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        GapConfig(**kwargs)  # type: ignore[arg-type]


def test_gap_config_rejects_removed_integer_dtype_option() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'int_dtype'"):
        GapConfig(int_dtype="int16")  # type: ignore[call-arg]


@pytest.mark.parametrize("alias", ["f4", np.dtype("float32")])
def test_gap_config_canonicalizes_supported_float_dtype(alias: object) -> None:
    config = GapConfig(float_dtype=alias)  # type: ignore[arg-type]
    result = GapFeatures(config).transform(_direction_change_frame())
    feature_columns = [column for column in result if column.startswith("GAP_")]

    assert config.float_dtype == "float32"
    assert all(result[column].dtype.name == "float32" for column in feature_columns)


def test_gap_generator_honors_float64_output_dtype() -> None:
    result = GapFeatures(GapConfig(float_dtype="f8")).transform(
        _direction_change_frame()
    )
    feature_columns = [column for column in result if column.startswith("GAP_")]

    assert all(result[column].dtype.name == "float64" for column in feature_columns)


def test_custom_rolling_windows_are_used_and_encoded_in_feature_names() -> None:
    config = GapConfig(
        frequency_window=2,
        frequency_min_periods=2,
        short_mean_window=2,
        short_mean_min_periods=2,
        long_mean_window=3,
        long_mean_min_periods=2,
        zscore_window=3,
        zscore_min_periods=2,
        abnormality_window=4,
        abnormality_min_periods=2,
    )
    result = GapFeatures(config).transform(_direction_change_frame())
    expected = {
        "GAP_GapFrequency2",
        "GAP_GapUpFrequency2",
        "GAP_GapDownFrequency2",
        "GAP_MeanAbsGapPct2",
        "GAP_MeanAbsGapPct3",
        "GAP_GapZScore3",
        "GAP_GapAbnormality4",
    }

    assert expected.issubset(result.columns)
    assert not {
        "GAP_GapFrequency5",
        "GAP_MeanAbsGapPct5",
        "GAP_MeanAbsGapPct20",
        "GAP_GapZScore20",
        "GAP_GapAbnormality20",
    }.intersection(result.columns)
    assert pd.isna(result["GAP_GapFrequency2"].iloc[1])
    assert result["GAP_GapFrequency2"].iloc[2] == 1.0


def test_disabled_gap_generator_honors_copy_policy() -> None:
    frame = _direction_change_frame()

    copied = GapFeatures(GapConfig(enabled=False, copy=True)).transform(frame)
    shared = GapFeatures(GapConfig(enabled=False, copy=False)).transform(frame)

    assert copied is not frame
    pd.testing.assert_frame_equal(copied, frame)
    assert shared is frame

    copied.iloc[0, copied.columns.get_loc(CLOSE)] = -1.0
    assert frame[CLOSE].iloc[0] == 101.0


def test_disabled_gap_generator_still_validates_frame_identity() -> None:
    frame = _direction_change_frame()
    frame.columns = [OPEN, OPEN, LOW, CLOSE]

    with pytest.raises(ValueError, match="columns must be unique"):
        GapFeatures(GapConfig(enabled=False)).transform(frame)
