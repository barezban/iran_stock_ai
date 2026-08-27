"""Focused runtime contracts for moving-average aggregate features."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, FINAL, HIGH, LOW, OPEN, VALUE, VOLUME
from src.features.cross_sectional import CrossSectionalConfig
from src.features.moving_average import (
    MovingAverageConfig,
    MovingAverageFeatures,
    _sma_seeded_ema,
)


def _market_frame(rows: int = 220) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    offset = np.arange(rows, dtype=np.float64)
    close = pd.Series(
        100.0 + 0.05 * offset + 2.0 * np.sin(offset / 8.0),
        index=index,
    )
    volume = pd.Series(1_000_000.0 + 1_000.0 * offset, index=index)
    return pd.DataFrame(
        {
            OPEN: close - 0.2,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
            FINAL: close,
            VOLUME: volume,
            VALUE: close * volume,
        },
        index=index,
    )


def test_aggregate_features_are_bounded_and_cross_sectional_sources_exist() -> None:
    generator = MovingAverageFeatures()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = generator.transform(_market_frame())

    assert result["MA_PriceAboveMAStack"].dropna().between(0.0, 1.0).all()
    assert result["MA_MASlopeComposite"].dropna().between(-1.0, 1.0).all()
    assert set(CrossSectionalConfig().moving_average_feature_columns).issubset(
        generator.generated_features
    )


def test_aggregate_features_preserve_missing_warmup_rows() -> None:
    result = MovingAverageFeatures().transform(_market_frame())

    assert pd.isna(result["MA_PriceAboveMAStack"].iloc[0])
    assert pd.isna(result["MA_MASlopeComposite"].iloc[0])
    assert result["MA_PriceAboveMAStack"].notna().any()
    assert result["MA_MASlopeComposite"].notna().any()


def test_sma_seeded_ema_has_causal_warmup_and_recursive_values() -> None:
    """The local EMA preserves the former SMA-seeded indicator convention."""
    series = pd.Series(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        index=pd.date_range("2024-01-01", periods=5),
    )

    result = _sma_seeded_ema(series, period=3)

    expected = pd.Series(
        [np.nan, np.nan, 2.0, 3.0, 4.0],
        index=series.index,
    )
    pd.testing.assert_series_equal(result, expected)


def test_short_input_returns_missing_ema_without_external_indicator_runtime() -> None:
    """A period longer than history produces aligned missing EMA features."""
    frame = _market_frame(rows=5)
    generator = MovingAverageFeatures(
        MovingAverageConfig(ema_periods=(10, 20))
    )

    result = generator.transform(frame)

    assert result.filter(like="MA_PricePositionEMA").isna().all().all()


def test_binary_ema_features_preserve_warmup_missingness() -> None:
    """Unavailable EMA comparisons must not masquerade as valid zero events."""
    frame = _market_frame(rows=12)
    generator = MovingAverageFeatures(
        MovingAverageConfig(ema_periods=(3, 5), slope_window=2)
    )

    result = generator.transform(frame)

    assert result["MA_PriceAboveEMA3"].iloc[:2].isna().all()
    assert result["MA_PriceAboveEMA3"].iloc[2:].notna().all()
    assert result["MA_PriceAboveEMA5"].iloc[:4].isna().all()
    assert result["MA_PriceAboveEMA5"].iloc[4:].notna().all()

    crossover_columns = ["MA_EMACrossAbove3_5", "MA_EMACrossBelow3_5"]
    assert result.loc[result.index[:5], crossover_columns].isna().all().all()
    assert result.loc[result.index[5]:, crossover_columns].notna().all().all()
    assert set(
        result[crossover_columns].stack().unique()
    ).issubset({0.0, 1.0})


def test_equal_emas_produce_neutral_alignment_not_missingness() -> None:
    """A valid flat EMA hierarchy is neutral rather than unavailable."""
    index = pd.date_range("2024-01-01", periods=20, name="Date")
    close = pd.Series(100.0, index=index)
    frame = pd.DataFrame(
        {
            OPEN: close,
            HIGH: close,
            LOW: close,
            CLOSE: close,
        }
    )
    generator = MovingAverageFeatures(
        MovingAverageConfig(ema_periods=(3, 5), slope_window=2)
    )

    result = generator.transform(frame)

    alignment = result["MA_EMAAlignmentScore"]
    assert alignment.iloc[:4].isna().all()
    assert (alignment.iloc[4:] == 0.0).all()
    assert (result["MA_TrendCompression"].iloc[4:] == 1.0).all()
    assert result["MA_TrendConfidence"].iloc[5:].notna().all()
    assert result["MA_MovingAverageCompositeScore"].iloc[5:].notna().all()


@pytest.mark.parametrize(
    ("keyword", "value", "error_type"),
    [
        ("strict_range_validation", 1, TypeError),
        ("float_dtype", "float16", ValueError),
        ("float_dtype", "not-a-dtype", TypeError),
        ("int_dtype", "float64", ValueError),
        ("int_dtype", "uint8", ValueError),
        ("int_dtype", "not-a-dtype", TypeError),
        ("slope_window", 1, ValueError),
        ("slope_window", True, ValueError),
        ("position_scale", 0.0, ValueError),
        ("slope_scale", -1.0, ValueError),
        ("distance_scale", np.nan, ValueError),
        ("compression_scale", np.inf, ValueError),
        ("crossover_distance_scale", False, TypeError),
        ("distance_delta_scale", "10", TypeError),
        ("distance_acceleration_scale", -np.inf, ValueError),
        ("geometry_spread_scale", 0, ValueError),
    ],
)
def test_config_rejects_invalid_output_and_scaling_policy(
    keyword: str,
    value: object,
    error_type: type[Exception],
) -> None:
    """Invalid policies fail when constructing configuration, not at runtime."""
    with pytest.raises(error_type):
        MovingAverageConfig(**{keyword: value})  # type: ignore[arg-type]


def test_config_normalizes_supported_dtypes_and_scales() -> None:
    """Accepted aliases are normalized for stable cache identities."""
    config = MovingAverageConfig(
        float_dtype=np.dtype("float64"),  # type: ignore[arg-type]
        int_dtype=np.dtype("int16"),  # type: ignore[arg-type]
        position_scale=5,
    )

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int16"
    assert config.position_scale == 5.0


def test_hierarchy_features_wait_for_every_configured_horizon() -> None:
    """Aggregate feature meaning must not change with partial EMA availability."""
    frame = _market_frame(rows=12)
    generator = MovingAverageFeatures(
        MovingAverageConfig(ema_periods=(3, 5), slope_window=2)
    )

    result = generator.transform(frame)

    ema_hierarchy_columns = [
        "MA_EMAAlignmentScore",
        "MA_TrendCompression",
        "MA_EMASpacingUniformity",
        "MA_EMAHierarchySpread",
        "MA_PriceAboveMAStack",
    ]
    assert result.loc[result.index[:4], ema_hierarchy_columns].isna().all().all()
    assert result.loc[result.index[4]:, ema_hierarchy_columns].notna().all().all()

    regression_hierarchy_columns = [
        "MA_MASlopeComposite",
        "MA_TrendConfidence",
        "MA_MovingAverageCompositeScore",
    ]
    assert result.loc[
        result.index[:5], regression_hierarchy_columns
    ].isna().all().all()
    assert result.loc[
        result.index[5]:, regression_hierarchy_columns
    ].notna().all().all()


def test_ema_slope_names_include_regression_window() -> None:
    """Directly windowed slope columns must fully describe their calculation."""
    frame = _market_frame(rows=20)
    generator = MovingAverageFeatures(
        MovingAverageConfig(ema_periods=(3, 5), slope_window=4)
    )

    result = generator.transform(frame)

    assert "MA_EMASlope3_Window4" in result
    assert "MA_EMASlope5_Window4" in result
    assert "MA_EMASlope3" not in result
    assert "MA_EMASlope5" not in result
    assert result.columns.is_unique
