"""Focused structural and causality tests for Ichimoku features."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.features.base import BaseFeatureGenerator
from src.features.ichimoku import IchimokuConfig, IchimokuFeatures


def _frame(rows: int = 180) -> pd.DataFrame:
    index = np.arange(rows, dtype=np.float64)
    close = pd.Series(100.0 + 0.12 * index + np.sin(index / 7.0))
    spread = 1.5 + 0.1 * np.cos(index / 5.0)
    return pd.DataFrame(
        {
            OPEN: close,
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
    assert len(result.columns.difference(frame.columns)) == 130
    assert {
        "ICH_TenkanDistance",
        "ICH_VisibleCloudThickness",
        "ICH_TKCrossStrength",
        "ICH_BullishRegimeScore",
        "ICH_TrendConfidence",
        "ICH_BarsSinceTKCross",
        "ICH_IchimokuTrendStrength",
        "ICH_IchimokuSignalQuality",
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


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_internal_cache_honors_configured_floating_dtype(dtype: str) -> None:
    cache = IchimokuFeatures(IchimokuConfig(float_dtype=dtype))._build_cache(
        _frame(120)
    )

    cache_series = [getattr(cache, item.name) for item in fields(cache)]
    assert cache_series
    assert all(series.dtype.name == dtype for series in cache_series)


def test_future_rows_cannot_change_historical_ichimoku_features() -> None:
    history = _frame(140)
    extended = _frame(180)
    # Make future observations extreme so any backward leakage is obvious.
    extended.loc[140:, [OPEN, HIGH, LOW, CLOSE]] *= 10.0

    historical_result = IchimokuFeatures().transform(history)
    extended_result = IchimokuFeatures().transform(extended).iloc[: len(history)]

    pd.testing.assert_frame_equal(historical_result, extended_result)


def test_chikou_strength_compares_current_close_with_historical_close() -> None:
    frame = _frame(80)
    result = IchimokuFeatures().transform(frame)
    position = 40
    expected_raw = (
        frame[CLOSE].iloc[position] - frame[CLOSE].iloc[position - 26]
    ) / frame[CLOSE].iloc[position - 26]

    assert result["ICH_ChikouPriceDistance"].iloc[position] == pytest.approx(
        np.tanh(expected_raw / 0.05),
        rel=1e-5,
    )


def test_warmup_states_and_persistence_remain_missing_until_available() -> None:
    result = IchimokuFeatures().transform(_frame())

    tk_columns = [
        "ICH_TenkanAboveKijun",
        "ICH_BarsTKBearish",
        "ICH_TKBearishMaturity",
    ]
    assert result.loc[:24, tk_columns].isna().all().all()
    assert result.loc[25, tk_columns].notna().all()

    visible_cloud_columns = [
        "ICH_VisibleCloudEdgeDistance",
        "ICH_PriceAboveVisibleCloud",
        "ICH_PriceBelowVisibleCloud",
        "ICH_PriceInsideVisibleCloud",
        "ICH_CloudRegimeAgreement",
        "ICH_BarsAboveVisibleCloud",
    ]
    assert result.loc[:76, visible_cloud_columns].isna().all().all()
    assert result.loc[77, visible_cloud_columns].notna().all()

    # A transition cannot be classified until both current and previous cloud
    # states are available.
    assert pd.isna(result.loc[77, "ICH_KumoBullishBreakout"])
    assert pd.notna(result.loc[78, "ICH_KumoBullishBreakout"])


def test_ichimoku_rejects_missing_market_columns() -> None:
    with pytest.raises(ValueError, match="High"):
        IchimokuFeatures().transform(_frame().drop(columns=HIGH))


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"slope_window": 1}, ValueError, "slope_window must be at least 2"),
        ({"slope_window": True}, TypeError, "slope_window must be an integer"),
        ({"distance_scale": 0.0}, ValueError, "finite and positive"),
        ({"distance_scale": np.nan}, ValueError, "finite and positive"),
        ({"cloud_distance_scale": -1.0}, ValueError, "finite and positive"),
        ({"cloud_thickness_scale": np.inf}, ValueError, "finite and positive"),
        ({"cloud_slope_scale": True}, TypeError, "must be numeric"),
        ({"int_dtype": "float64"}, ValueError, "signed integer dtype"),
        ({"int_dtype": "not-a-dtype"}, TypeError, "NumPy integer dtype"),
        ({"strict_range_validation": "yes"}, TypeError, "must be boolean"),
    ],
)
def test_ichimoku_config_rejects_invalid_runtime_parameters(
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        IchimokuConfig(**kwargs)  # type: ignore[arg-type]


def test_ichimoku_config_canonicalizes_supported_dtypes_and_scales() -> None:
    config = IchimokuConfig(
        dtype="f8",
        int_dtype="i2",
        distance_scale=1,
        cloud_distance_scale=2,
        cloud_thickness_scale=3,
        cloud_slope_scale=4,
    )

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int16"
    assert (
        config.distance_scale,
        config.cloud_distance_scale,
        config.cloud_thickness_scale,
        config.cloud_slope_scale,
    ) == (1.0, 2.0, 3.0, 4.0)
