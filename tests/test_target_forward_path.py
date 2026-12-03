"""Hand-calculated tests for bounded forward-path target alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, DATE_COLUMN, FINAL, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError
from src.core.stock_data import StockData
from src.targets import ForwardPathCalculator, TargetConfig


def _frame(*, with_date_column: bool = False) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=7, freq="D", name=DATE_COLUMN)
    frame = pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: [92.0, 102.0, 110.0, 108.0, 112.0, 111.0, 113.0],
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=dates,
    )
    if with_date_column:
        frame = frame.reset_index()
    return frame


def test_calculates_hand_checked_mr_dd_and_tp() -> None:
    result = ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(
        _frame(),
        symbol="کگل",
    )
    first = result.iloc[0]

    assert first["Date"] == pd.Timestamp("2024-01-01")
    assert first["EntryDate"] == pd.Timestamp("2024-01-02")
    assert first["EntryPrice"] == pytest.approx(100.0)
    assert first["LabelEndDate"] == pd.Timestamp("2024-01-04")
    assert bool(first["LabelAvailable"]) is True
    assert first["Target_MaxReturn"] == pytest.approx(0.10)
    assert first["Target_MaxDrawdown"] == pytest.approx(0.05)
    assert first["Target_TimeToPeak"] == pytest.approx(2.0)


def test_peak_ties_select_earliest_candle() -> None:
    frame = _frame()
    frame.loc[pd.Timestamp("2024-01-04"), HIGH] = 110.0

    result = ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(
        frame,
        symbol="TEST",
    )

    assert result.loc[0, "Target_TimeToPeak"] == pytest.approx(2.0)


def test_excluding_peak_candle_changes_pre_peak_drawdown() -> None:
    result = ForwardPathCalculator(
        TargetConfig(
            horizons=(3,),
            include_peak_candle_in_drawdown=False,
        )
    ).calculate(_frame(), symbol="TEST")

    assert result.loc[0, "Target_MaxDrawdown"] == pytest.approx(0.02)


def test_peak_on_first_candle_has_zero_exclusive_drawdown() -> None:
    frame = _frame()
    frame.loc[pd.Timestamp("2024-01-02"), HIGH] = 120.0

    result = ForwardPathCalculator(
        TargetConfig(
            horizons=(3,),
            include_peak_candle_in_drawdown=False,
        )
    ).calculate(frame, symbol="TEST")

    assert result.loc[0, "Target_TimeToPeak"] == pytest.approx(1.0)
    assert result.loc[0, "Target_MaxDrawdown"] == pytest.approx(0.0)


def test_incomplete_tail_paths_preserve_rows_and_missingness() -> None:
    result = ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(
        _frame(),
        symbol="TEST",
    )

    assert result["LabelAvailable"].tolist() == [True, True, True, True, False, False, False]
    tail = result.loc[~result["LabelAvailable"]]
    assert tail[["Target_MaxReturn", "Target_MaxDrawdown", "Target_TimeToPeak"]].isna().all().all()
    assert tail["LabelEndDate"].isna().all()
    assert pd.notna(result.loc[4, "EntryDate"])
    assert pd.isna(result.loc[6, "EntryDate"])


def test_multiple_horizons_use_long_date_horizon_order() -> None:
    result = ForwardPathCalculator(TargetConfig(horizons=(2, 3))).calculate(
        _frame(),
        symbol="TEST",
    )

    assert len(result) == 14
    assert result.loc[:3, "Horizon"].tolist() == [2, 3, 2, 3]
    assert result.columns.tolist() == list(
        ForwardPathCalculator(TargetConfig(horizons=(2, 3))).schema.forward_path_columns
    )


def test_mutation_beyond_label_end_does_not_change_earlier_label() -> None:
    calculator = ForwardPathCalculator(TargetConfig(horizons=(3,)))
    original = _frame()
    mutated = original.copy()
    mutation_date = pd.Timestamp("2024-01-05")
    mutated.loc[mutation_date, [OPEN, HIGH, LOW, CLOSE]] *= 2.0

    before = calculator.calculate(original, symbol="TEST").iloc[0]
    after = calculator.calculate(mutated, symbol="TEST").iloc[0]

    pdt.assert_series_equal(before, after)


def test_source_frame_is_not_mutated() -> None:
    frame = _frame()
    expected = frame.copy(deep=True)

    ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(
        frame,
        symbol="TEST",
    )

    pdt.assert_frame_equal(frame, expected)


def test_accepts_normalized_datetime_date_column() -> None:
    result = ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(
        _frame(with_date_column=True),
        symbol="TEST",
    )

    assert result["Date"].iloc[0] == pd.Timestamp("2024-01-01")


@pytest.mark.parametrize("bad_dates", ["strings", "intraday", "reverse"])
def test_rejects_invalid_date_contract(bad_dates: str) -> None:
    frame = _frame(with_date_column=True)
    if bad_dates == "strings":
        frame[DATE_COLUMN] = frame[DATE_COLUMN].dt.strftime("%Y-%m-%d")
    elif bad_dates == "intraday":
        frame[DATE_COLUMN] += pd.Timedelta(hours=12)
    else:
        frame = frame.iloc[::-1].reset_index(drop=True)

    with pytest.raises(DataValidationError):
        ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(
            frame,
            symbol="TEST",
        )


def test_reuses_stock_data_symbol() -> None:
    frame = _frame(with_date_column=True)
    frame["J-Date"] = "1402-01-01"
    frame["Weekday"] = "Monday"
    frame["Value"] = 1_000.0
    frame["Volume"] = 100.0
    frame[FINAL] = frame[CLOSE]
    stock = StockData(symbol=" کگل ", data=frame)

    result = ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(stock)

    assert result["Symbol"].unique().tolist() == ["کگل"]


def test_requires_symbol_for_dataframe_input() -> None:
    with pytest.raises(ValueError, match="symbol is required"):
        ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(_frame())


def test_rejects_invalid_ohlc_input_through_core_validator() -> None:
    frame = _frame()
    frame.loc[pd.Timestamp("2024-01-03"), HIGH] = 90.0

    with pytest.raises(DataValidationError, match="High must be at least"):
        ForwardPathCalculator(TargetConfig(horizons=(3,))).calculate(
            frame,
            symbol="TEST",
        )


def test_output_uses_configured_float_dtype() -> None:
    result = ForwardPathCalculator(
        TargetConfig(horizons=(3,), float_dtype="float64")
    ).calculate(_frame(), symbol="TEST")

    for column in (
        "EntryPrice",
        "Target_MaxReturn",
        "Target_MaxDrawdown",
        "Target_TimeToPeak",
    ):
        assert result[column].dtype == np.dtype("float64")


def test_schema_v2_calculates_both_downside_arrays_from_one_forward_path() -> None:
    frame = _frame()
    result = ForwardPathCalculator(
        TargetConfig(horizons=(3,), schema_version="2")
    ).calculate(frame, symbol="TEST")
    first = result.iloc[0]

    assert result.columns.tolist() == [
        "Date",
        "Symbol",
        "Horizon",
        "EntryDate",
        "EntryPrice",
        "LabelEndDate",
        "LabelAvailable",
        "Target_MaxReturn",
        "Target_PrePeakDrawdown",
        "Target_MaxAdverseExcursion",
        "Target_TimeToPeak",
    ]
    assert first["Target_PrePeakDrawdown"] == pytest.approx(0.05)
    assert first["Target_MaxAdverseExcursion"] == pytest.approx(0.05)


def test_schema_v2_post_peak_low_changes_mae_without_changing_pre_peak() -> None:
    frame = _frame()
    frame.loc[pd.Timestamp("2024-01-04"), LOW] = 70.0
    result = ForwardPathCalculator(
        TargetConfig(horizons=(3,), schema_version="2")
    ).calculate(frame, symbol="TEST")
    first = result.iloc[0]

    assert first["Target_TimeToPeak"] == pytest.approx(2.0)
    assert first["Target_PrePeakDrawdown"] == pytest.approx(0.05)
    assert first["Target_MaxAdverseExcursion"] == pytest.approx(0.30)


def test_schema_v2_peak_policy_does_not_change_mae() -> None:
    frame = _frame()
    frame.loc[pd.Timestamp("2024-01-02"), HIGH] = 120.0
    included = ForwardPathCalculator(
        TargetConfig(horizons=(3,), schema_version="2")
    ).calculate(frame, symbol="TEST")
    excluded = ForwardPathCalculator(
        TargetConfig(
            horizons=(3,),
            include_peak_candle_in_drawdown=False,
            schema_version="2",
        )
    ).calculate(frame, symbol="TEST")

    assert included.loc[0, "Target_PrePeakDrawdown"] == pytest.approx(0.02)
    assert excluded.loc[0, "Target_PrePeakDrawdown"] == pytest.approx(0.0)
    assert included.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.05)
    assert excluded.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.05)


def test_schema_v2_incomplete_tail_has_both_downside_targets_missing() -> None:
    result = ForwardPathCalculator(
        TargetConfig(horizons=(3,), schema_version="2")
    ).calculate(_frame(), symbol="TEST")
    tail = result.loc[~result["LabelAvailable"]]

    assert tail[
        ["Target_PrePeakDrawdown", "Target_MaxAdverseExcursion"]
    ].isna().all().all()


def test_schema_v2_downside_targets_use_configured_float_dtype() -> None:
    result = ForwardPathCalculator(
        TargetConfig(horizons=(3,), schema_version="2", float_dtype="float64")
    ).calculate(_frame(), symbol="TEST")

    assert result["Target_PrePeakDrawdown"].dtype == np.dtype("float64")
    assert result["Target_MaxAdverseExcursion"].dtype == np.dtype("float64")
