"""Characterize schema-v1 downside semantics before the schema-v2 migration.

These tests deliberately exercise the currently active names and behavior while
also calculating the frozen schema-v2 expectations independently. Later target
implementation steps must update the explicit v1-boundary assertions; they must
not make the semantic comparisons disappear.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    HIGH,
    LOW,
    OPEN,
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_PRE_PEAK_DRAWDOWN,
)
from src.targets import ForwardPathCalculator, TargetConfig, TargetGenerator


CURRENT_PRE_PEAK_COLUMN = TARGET_MAX_DRAWDOWN
FUTURE_PRE_PEAK_COLUMN = TARGET_PRE_PEAK_DRAWDOWN
FUTURE_MAE_COLUMN = TARGET_MAX_ADVERSE_EXCURSION


def test_schema_v2_downside_constants_are_canonical_and_unambiguous() -> None:
    assert TARGET_PRE_PEAK_DRAWDOWN == "Target_PrePeakDrawdown"
    assert TARGET_MAX_ADVERSE_EXCURSION == "Target_MaxAdverseExcursion"
    assert TARGET_MAX_DRAWDOWN == "Target_MaxDrawdown"
    assert len(
        {
            TARGET_PRE_PEAK_DRAWDOWN,
            TARGET_MAX_ADVERSE_EXCURSION,
            TARGET_MAX_DRAWDOWN,
        }
    ) == 3


def _frame(
    *,
    highs: tuple[float, float, float] = (110.0, 106.0, 95.0),
    lows: tuple[float, float, float] = (98.0, 94.0, 70.0),
) -> pd.DataFrame:
    """Return one decision candle followed by a three-candle target path."""
    if len(highs) != 3 or len(lows) != 3:
        raise ValueError("The characterization path must contain three candles.")
    if any(low > high for low, high in zip(lows, highs, strict=True)):
        raise ValueError("Every path low must be at most its corresponding high.")

    path_opens = [100.0]
    path_opens.extend(
        (low + high) / 2.0
        for low, high in zip(lows[1:], highs[1:], strict=True)
    )
    path_closes = [
        (low + high) / 2.0
        for low, high in zip(lows, highs, strict=True)
    ]
    dates = pd.date_range("2024-01-01", periods=4, freq="D", name="Date")
    return pd.DataFrame(
        {
            OPEN: [90.0, *path_opens],
            HIGH: [92.0, *highs],
            LOW: [88.0, *lows],
            CLOSE: [91.0, *path_closes],
        },
        index=dates,
    )


def _full_horizon_mae(
    frame: pd.DataFrame,
    *,
    entry_lag: int = 1,
    horizon: int = 3,
) -> float:
    """Calculate the frozen v2 MAE formula without production implementation."""
    entry_price = float(frame[OPEN].iloc[entry_lag])
    horizon_lows = frame[LOW].iloc[entry_lag : entry_lag + horizon]
    return max(1.0 - float(horizon_lows.min()) / entry_price, 0.0)


def _forward(
    frame: pd.DataFrame,
    *,
    include_peak_candle: bool = True,
) -> pd.DataFrame:
    config = TargetConfig(
        horizons=(3,),
        include_peak_candle_in_drawdown=include_peak_candle,
    )
    return ForwardPathCalculator(config).calculate(frame, symbol="TEST")


def _forward_v2(
    frame: pd.DataFrame,
    *,
    include_peak_candle: bool = True,
) -> pd.DataFrame:
    config = TargetConfig(
        horizons=(3,),
        include_peak_candle_in_drawdown=include_peak_candle,
        schema_version="2",
    )
    return ForwardPathCalculator(config).calculate(frame, symbol="TEST")


def test_v1_drawdown_is_pre_peak_not_full_horizon_mae() -> None:
    frame = _frame()
    first = _forward(frame).iloc[0]

    assert first["EntryPrice"] == pytest.approx(100.0)
    assert first["Target_MaxReturn"] == pytest.approx(0.10)
    assert first["Target_TimeToPeak"] == pytest.approx(1.0)
    assert first[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.02)
    assert _full_horizon_mae(frame) == pytest.approx(0.30)
    assert FUTURE_PRE_PEAK_COLUMN not in first.index
    assert FUTURE_MAE_COLUMN not in first.index


def test_v1_peak_on_last_candle_makes_pre_peak_equal_full_horizon_mae() -> None:
    frame = _frame(
        highs=(102.0, 106.0, 110.0),
        lows=(98.0, 94.0, 70.0),
    )
    first = _forward(frame).iloc[0]

    assert first["Target_TimeToPeak"] == pytest.approx(3.0)
    assert first[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.30)
    assert _full_horizon_mae(frame) == pytest.approx(0.30)


def test_v1_tied_maximum_high_uses_earliest_peak_as_drawdown_boundary() -> None:
    frame = _frame(
        highs=(110.0, 110.0, 95.0),
        lows=(98.0, 80.0, 70.0),
    )
    first = _forward(frame).iloc[0]

    assert first["Target_TimeToPeak"] == pytest.approx(1.0)
    assert first[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.02)
    assert _full_horizon_mae(frame) == pytest.approx(0.30)


def test_peak_candle_policy_changes_pre_peak_but_not_full_horizon_mae() -> None:
    frame = _frame()
    included = _forward(frame, include_peak_candle=True).iloc[0]
    excluded = _forward(frame, include_peak_candle=False).iloc[0]

    assert included[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.02)
    assert excluded[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.0)
    assert _full_horizon_mae(frame) == pytest.approx(0.30)


def test_no_low_below_entry_produces_zero_for_both_downside_definitions() -> None:
    frame = _frame(
        highs=(110.0, 108.0, 106.0),
        lows=(100.0, 101.0, 102.0),
    )
    first = _forward(frame).iloc[0]

    assert first[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.0)
    assert _full_horizon_mae(frame) == pytest.approx(0.0)


def test_v1_safety_classifier_uses_pre_peak_drawdown() -> None:
    frame = _frame()
    generated = TargetGenerator(TargetConfig(horizons=(3,))).generate(
        frame,
        symbol="TEST",
    ).dataframe
    first = generated.iloc[0]

    assert first[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.02)
    assert _full_horizon_mae(frame) == pytest.approx(0.30)
    assert first["Target_DrawdownAtMost5Pct"] == 1


def test_relevance_is_insensitive_to_lows_after_the_earliest_peak() -> None:
    highs = (110.0, 106.0, 105.0)
    shallow_post_peak = _frame(highs=highs, lows=(98.0, 97.0, 96.0))
    deep_post_peak = _frame(highs=highs, lows=(98.0, 80.0, 70.0))
    config = TargetConfig(horizons=(3,))

    shallow = TargetGenerator(config).generate(
        shallow_post_peak,
        symbol="TEST",
    ).dataframe.iloc[0]
    deep = TargetGenerator(config).generate(
        deep_post_peak,
        symbol="TEST",
    ).dataframe.iloc[0]

    assert shallow[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.02)
    assert deep[CURRENT_PRE_PEAK_COLUMN] == pytest.approx(0.02)
    assert _full_horizon_mae(shallow_post_peak) == pytest.approx(0.04)
    assert _full_horizon_mae(deep_post_peak) == pytest.approx(0.30)
    assert shallow["Target_Relevance"] == deep["Target_Relevance"]


def test_incomplete_tail_keeps_all_v1_forward_targets_unavailable() -> None:
    result = _forward(_frame())
    unavailable = result.loc[~result["LabelAvailable"]]

    assert result["LabelAvailable"].tolist() == [True, False, False, False]
    assert unavailable["LabelEndDate"].isna().all()
    assert unavailable[
        ["Target_MaxReturn", CURRENT_PRE_PEAK_COLUMN, "Target_TimeToPeak"]
    ].isna().all().all()
    assert pd.notna(result.loc[1, "EntryDate"])
    assert pd.isna(result.loc[3, "EntryDate"])


def test_frozen_v2_downside_invariant_on_characterization_paths() -> None:
    paths = (
        _frame(),
        _frame(highs=(102.0, 106.0, 110.0), lows=(98.0, 94.0, 70.0)),
        _frame(highs=(110.0, 110.0, 95.0), lows=(98.0, 80.0, 70.0)),
        _frame(highs=(110.0, 108.0, 106.0), lows=(100.0, 101.0, 102.0)),
    )

    for frame in paths:
        pre_peak = float(_forward(frame).iloc[0][CURRENT_PRE_PEAK_COLUMN])
        maximum_adverse_excursion = _full_horizon_mae(frame)
        assert np.isfinite(pre_peak)
        storage_tolerance = float(np.finfo(np.float32).eps)
        assert 0.0 <= pre_peak <= 1.0
        assert 0.0 <= maximum_adverse_excursion <= 1.0
        assert pre_peak <= maximum_adverse_excursion + storage_tolerance


def test_schema_v2_matches_v1_pre_peak_and_independent_mae_expectations() -> None:
    paths = (
        _frame(),
        _frame(highs=(102.0, 106.0, 110.0), lows=(98.0, 94.0, 70.0)),
        _frame(highs=(110.0, 110.0, 95.0), lows=(98.0, 80.0, 70.0)),
        _frame(highs=(110.0, 108.0, 106.0), lows=(100.0, 101.0, 102.0)),
    )

    for frame in paths:
        v1 = _forward(frame).iloc[0]
        v2 = _forward_v2(frame).iloc[0]
        assert v2[FUTURE_PRE_PEAK_COLUMN] == v1[CURRENT_PRE_PEAK_COLUMN]
        assert v2[FUTURE_MAE_COLUMN] == pytest.approx(_full_horizon_mae(frame))
