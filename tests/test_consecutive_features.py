"""Focused tests for the consecutive feature generator."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.consecutive import ConsecutiveConfig, ConsecutiveFeatures


def test_consecutive_features_derive_directional_streaks_from_ohlc() -> None:
    index = pd.date_range("2024-01-01", periods=5, name="Date")
    frame = pd.DataFrame(
        {
            "Open": [10.0, 11.0, 11.0, 11.0, 11.0],
            "High": [12.0, 13.0, 12.0, 12.0, 12.0],
            "Low": [9.0, 10.0, 9.0, 9.0, 9.0],
            "Close": [12.0, 13.0, 10.0, 9.5, 11.0],
        },
        index=index,
    )

    result = ConsecutiveFeatures().transform(frame)

    assert result["CONS_BullishStreak"].tolist() == [1, 2, 0, 0, 0]
    assert result["CONS_BearishStreak"].tolist() == [0, 0, 1, 2, 0]
    assert result["CONS_SignedCandleStreak"].tolist() == [1, 2, -1, -2, 0]
    assert not any(
        column.startswith("CONS_")
        and any(
            pattern in column
            for pattern in ("Marubozu", "LongUpperShadow", "LongLowerShadow")
        )
        for column in result
    )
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


def test_return_streaks_use_decimal_close_returns_without_offset() -> None:
    index = pd.date_range("2024-02-01", periods=5, name="Date")
    close = pd.Series([100.0, 101.0, 102.0, 101.0, 100.0], index=index)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = ConsecutiveFeatures().transform(frame)

    assert pd.isna(result["CONS_PositiveReturnStreak"].iloc[0])
    assert result["CONS_PositiveReturnStreak"].iloc[1:].tolist() == [1, 2, 0, 0]
    assert pd.isna(result["CONS_NegativeReturnStreak"].iloc[0])
    assert result["CONS_NegativeReturnStreak"].iloc[1:].tolist() == [0, 0, 1, 2]
    assert result["CONS_ReturnDirectionPersistence"].iloc[:2].isna().all()
    assert result["CONS_ReturnDirectionPersistence"].iloc[2:].tolist() == [1, 0, 1]


def test_previous_dependent_features_preserve_unavailable_history() -> None:
    index = pd.date_range("2024-03-01", periods=6, name="Date")
    close = pd.Series(range(100, 106), index=index, dtype="float64")
    frame = pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = ConsecutiveFeatures().transform(frame)

    previous_dependent = [
        "HigherClose",
        "LowerClose",
        "EqualClose",
        "HigherCloseStreak",
        "HigherHighStreak",
        "HigherLowStreak",
        "HigherOpenStreak",
        "RisingStructure",
        "BullishPriceConfirmation",
        "PositiveReturnStreak",
        "SameCandleDirection",
        "RangeExpansionStreak",
        "BodyExpansionStreak",
        "CloseAbovePrevMidStreak",
        "StrongUpSequenceStreak",
        "HigherCloseFraction3",
    ]
    assert all(pd.isna(result[f"CONS_{name}"].iloc[0]) for name in previous_dependent)

    # Candle direction is observable on the current row and needs no prior candle.
    assert result["CONS_BullishStreak"].iloc[0] == 1
    assert result["CONS_BullishFraction3"].iloc[0] == 1



def test_monotonic_close_features_require_the_documented_candle_count() -> None:
    index = pd.date_range("2024-04-01", periods=8, name="Date")
    close = pd.Series(
        [100.0, 101.0, 102.0, 103.0, 104.0, 103.0, 102.0, 101.0],
        index=index,
    )
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = ConsecutiveFeatures().transform(frame)

    # N candles contain N - 1 close-to-close moves. The initial unavailable
    # move must not be counted as a real non-increasing observation.
    assert result["CONS_MonotonicUp3"].iloc[:2].isna().all()
    assert result["CONS_MonotonicUp3"].iloc[2:5].eq(1).all()
    assert result["CONS_MonotonicUp3"].iloc[5:].eq(0).all()

    assert result["CONS_MonotonicUp5"].iloc[:4].isna().all()
    assert result["CONS_MonotonicUp5"].iloc[4] == 1
    assert result["CONS_MonotonicUp5"].iloc[5:].eq(0).all()

    assert result["CONS_MonotonicDown3"].iloc[:2].isna().all()
    assert result["CONS_MonotonicDown3"].iloc[2:6].eq(0).all()
    assert result["CONS_MonotonicDown3"].iloc[6:].eq(1).all()


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"float_dtype": "float16"}, ValueError, "float_dtype"),
        ({"float_dtype": "not-a-dtype"}, TypeError, "float_dtype"),
        ({"int_dtype": "uint16"}, ValueError, "signed integer"),
        ({"int_dtype": "int8"}, ValueError, "at least int16"),
        ({"int_dtype": "not-a-dtype"}, TypeError, "int_dtype"),
        (
            {"directional_windows": (5, 3)},
            ValueError,
            "directional_windows",
        ),
        (
            {"persistence_windows": (1, 5)},
            ValueError,
            "persistence_windows values must be at least 2",
        ),
        (
            {"monotonic_windows": (1, 3)},
            ValueError,
            "monotonic_windows values must be at least 2",
        ),
        (
            {"strict_range_validation": 1},
            TypeError,
            "strict_range_validation",
        ),
    ],
)
def test_consecutive_config_rejects_unsupported_values(
    overrides: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        ConsecutiveConfig(**overrides)


def test_consecutive_configured_dtypes_are_honored() -> None:
    index = pd.date_range("2024-05-01", periods=4, name="Date")
    close = pd.Series(range(100, 104), index=index, dtype="float64")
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
        ConsecutiveConfig(float_dtype="float64", int_dtype="int32")
    ).transform(frame)

    assert result["CONS_HigherClose"].dtype == "float64"
    assert result["CONS_BullishStreak"].dtype == "int32"
    assert result["CONS_BearishStreak"].dtype == "int32"
    assert result["CONS_SignedCandleStreak"].dtype == "int32"


def test_consecutive_configured_windows_control_features_and_names() -> None:
    index = pd.date_range("2024-06-01", periods=8, name="Date")
    close = pd.Series(range(100, 108), index=index, dtype="float64")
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
        ConsecutiveConfig(
            directional_windows=(2, 4),
            persistence_windows=(3,),
            monotonic_windows=(4,),
        )
    ).transform(frame)

    for name in (
        "BullishFraction2",
        "LowerCloseFraction4",
        "DirectionalBalance2",
        "DirectionalBalance4",
        "ReturnDirectionPersistence3",
        "MonotonicUp4",
        "MonotonicDown4",
    ):
        assert f"CONS_{name}" in result

    for default_only_name in (
        "BullishFraction3",
        "DirectionalBalance5",
        "ReturnDirectionPersistence5",
        "MonotonicUp3",
    ):
        assert f"CONS_{default_only_name}" not in result

    assert result["CONS_MonotonicUp4"].iloc[:3].isna().all()
    assert result["CONS_MonotonicUp4"].iloc[3:].eq(1).all()


def test_bounded_consecutive_features_declare_normalized_metadata() -> None:
    class RecordingFeatures(ConsecutiveFeatures):
        def __init__(self) -> None:
            super().__init__()
            self.contracts: dict[str, tuple[bool, object]] = {}

        def _add_feature(self, df, name, values, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.contracts[name] = (
                kwargs.get("normalized", False),
                kwargs.get("valid_range"),
            )
            super()._add_feature(df, name, values, **kwargs)

    index = pd.date_range("2024-07-01", periods=12, name="Date")
    close = pd.Series(range(100, 112), index=index, dtype="float64")
    frame = pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )
    generator = RecordingFeatures()

    result = generator.transform(frame)

    binary_names = {
        "HigherClose",
        "LowerClose",
        "EqualClose",
        "HigherHigh",
        "LowerHigh",
        "HigherLow",
        "LowerLow",
        "RisingStructure",
        "FallingStructure",
        "BullishPriceConfirmation",
        "BearishPriceConfirmation",
        "ReturnDirectionPersistence",
        "SameCandleDirection",
        "MonotonicUp3",
        "MonotonicDown3",
        "MonotonicUp5",
        "MonotonicDown5",
    }
    assert all(
        generator.contracts[name] == (True, (0, 1))
        for name in binary_names
    )
    assert all(
        generator.contracts[f"DirectionalBalance{window}"]
        == (True, (-1.0, 1.0))
        for window in (3, 5, 10)
    )
    assert generator.contracts["SignedCandleStreak"] == (False, None)
    assert len(generator.generated_features) == 57
    assert len(result.columns.difference(frame.columns)) == 57
