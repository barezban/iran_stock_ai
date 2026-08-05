"""Focused structural and causality tests for Ichimoku features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW
from src.features.base import BaseFeatureGenerator
from src.features.ichimoku import IchimokuConfig, IchimokuFeatures


def _frame(rows: int = 180) -> pd.DataFrame:
    index = np.arange(rows, dtype=np.float64)
    close = pd.Series(100.0 + 0.12 * index + np.sin(index / 7.0))
    spread = 1.5 + 0.1 * np.cos(index / 5.0)
    return pd.DataFrame(
        {
            HIGH: close + spread,
            LOW: close - spread,
            CLOSE: close,
        }
    )


def test_ichimoku_module_constructs_and_generates_all_groups() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    generator = IchimokuFeatures()

    result = generator.transform(frame)

    assert isinstance(generator, BaseFeatureGenerator)
    assert generator.name == "IchimokuFeatures"
    assert generator.category == "ichimoku"
    assert len(result.columns.difference(frame.columns)) == 38
    assert {
        "TenkanDistance",
        "CloudThicknessNormalized",
        "TKCrossStrength",
        "BullTrendScore",
        "TrendConfidence",
        "BarsSinceTKCross",
        "IchimokuCompositeStrength",
        "BullProbability",
        "BearProbability",
        "SignalQuality",
    }.issubset(result.columns)
    pd.testing.assert_frame_equal(frame, original)


def test_unprojected_lines_match_causal_rolling_definitions() -> None:
    frame = _frame(80)
    config = IchimokuConfig(tenkan=9, kijun=26, senkou=52)
    cache = IchimokuFeatures(config)._build_cache(frame)

    expected_tenkan = (
        frame[HIGH].iloc[:9].max() + frame[LOW].iloc[:9].min()
    ) / 2.0
    expected_kijun = (
        frame[HIGH].iloc[:26].max() + frame[LOW].iloc[:26].min()
    ) / 2.0

    assert cache.tenkan.iloc[8] == pytest.approx(expected_tenkan)
    assert cache.kijun.iloc[25] == pytest.approx(expected_kijun)
    assert cache.senkou_a.iloc[25] == pytest.approx(
        (cache.tenkan.iloc[25] + cache.kijun.iloc[25]) / 2.0
    )
    assert cache.chikou.iloc[26] == pytest.approx(frame[CLOSE].iloc[0])


def test_future_rows_cannot_change_historical_ichimoku_features() -> None:
    history = _frame(140)
    extended = _frame(180)
    # Make future observations extreme so any backward leakage is obvious.
    extended.loc[140:, [HIGH, LOW, CLOSE]] *= 10.0

    historical_result = IchimokuFeatures().transform(history)
    extended_result = IchimokuFeatures().transform(extended).iloc[: len(history)]

    pd.testing.assert_frame_equal(historical_result, extended_result)


def test_chikou_strength_compares_current_close_with_historical_close() -> None:
    frame = _frame(80)
    result = IchimokuFeatures().transform(frame)
    position = 40
    expected_raw = (
        frame[CLOSE].iloc[position] - frame[CLOSE].iloc[position - 26]
    ) / frame[CLOSE].iloc[position]

    assert result["ChikouStrength"].iloc[position] == pytest.approx(
        np.tanh(expected_raw / 0.05),
        rel=1e-5,
    )


def test_ichimoku_rejects_missing_market_columns() -> None:
    with pytest.raises(KeyError, match="High"):
        IchimokuFeatures().transform(_frame().drop(columns=HIGH))
