"""Focused regression tests for price-action feature semantics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.price_action import PriceActionConfig, PriceActionFeatures


@pytest.mark.parametrize("strict_range_validation", [False, True])
def test_body_pct_close_preserves_bearish_signed_values(
    strict_range_validation: bool,
) -> None:
    """A bearish candle's signed body return must remain negative."""
    frame = pd.DataFrame(
        {
            "Open": [100.0, 105.0],
            "High": [102.0, 106.0],
            "Low": [94.0, 99.0],
            "Close": [95.0, 100.0],
        },
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    generator = PriceActionFeatures(
        PriceActionConfig(strict_range_validation=strict_range_validation)
    )

    result = generator.transform(frame)

    expected = (frame["Close"] - frame["Open"]) / frame["Close"]
    pd.testing.assert_series_equal(
        result["PA_BodyPctClose"].astype("float64"),
        expected,
        check_names=False,
    )
    assert (result["PA_BodyPctClose"] < 0.0).all()


def test_zero_range_candle_is_doji_and_preserves_undefined_geometry() -> None:
    """A locked candle must not receive artificial range-based locations."""
    frame = pd.DataFrame(
        {
            "Open": [100.0],
            "High": [100.0],
            "Low": [100.0],
            "Close": [100.0],
        },
        index=pd.DatetimeIndex(["2024-01-01"]),
    )

    result = PriceActionFeatures(
        PriceActionConfig(strict_range_validation=True)
    ).transform(frame)

    assert result.loc[frame.index[0], "PA_DojiLike"] == 1
    undefined_geometry = [
        "PA_AbsBodyRatio",
        "PA_BodyRatio",
        "PA_UpperShadowRatio",
        "PA_LowerShadowRatio",
        "PA_ShadowRatio",
        "PA_CloseLocation",
        "PA_OpenLocation",
        "PA_BodyCenterLocation",
        "PA_MarubozuScore",
        "PA_ShadowSymmetry",
        "PA_WickBalance",
    ]
    assert result.loc[frame.index[0], undefined_geometry].isna().all()


@pytest.mark.parametrize(
    ("keyword", "value", "error_type"),
    [
        ("float_dtype", "float16", ValueError),
        ("float_dtype", "not-a-dtype", TypeError),
        ("int_dtype", "float64", ValueError),
        ("int_dtype", "uint8", ValueError),
        ("int_dtype", "not-a-dtype", TypeError),
        ("strict_range_validation", 1, TypeError),
    ],
)
def test_config_rejects_invalid_output_policy(
    keyword: str,
    value: object,
    error_type: type[Exception],
) -> None:
    """Invalid output policies must fail during config construction."""
    with pytest.raises(error_type):
        PriceActionConfig(**{keyword: value})  # type: ignore[arg-type]


def test_config_normalizes_supported_numpy_dtypes() -> None:
    """Supported dtype aliases are stored with stable NumPy names."""
    config = PriceActionConfig(
        float_dtype=np.dtype("float64"),  # type: ignore[arg-type]
        int_dtype=np.dtype("int16"),  # type: ignore[arg-type]
    )

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int16"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"compression_window": 0},
        {"compression_window": True},
        {"compression_min_periods": 0},
        {"compression_min_periods": 6, "compression_window": 5},
    ],
)
def test_config_rejects_invalid_compression_policy(kwargs: dict[str, object]) -> None:
    """Compression windows must be positive and internally consistent."""
    with pytest.raises((TypeError, ValueError)):
        PriceActionConfig(**kwargs)  # type: ignore[arg-type]


def test_compression_features_honor_configured_window_and_warmup() -> None:
    """Compression calculations and names must describe their configuration."""
    index = pd.date_range("2024-01-01", periods=6, freq="D")
    close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0], index=index)
    frame = pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        }
    )
    generator = PriceActionFeatures(
        PriceActionConfig(compression_window=3, compression_min_periods=2)
    )

    result = generator.transform(frame)

    compression_columns = [
        "PA_RangeVsMean3",
        "PA_BodyVsMean3",
        "PA_ShadowVsMean3",
    ]
    assert all(column in result for column in compression_columns)
    assert all("Mean20" not in column for column in result.columns)
    assert result.loc[index[0], compression_columns].isna().all()
    assert result.loc[index[1], compression_columns].notna().all()


def test_standardized_config_and_midpoint_names() -> None:
    """Public configuration and emitted columns follow standard naming."""
    frame = pd.DataFrame(
        {
            "Open": [99.0],
            "High": [102.0],
            "Low": [98.0],
            "Close": [101.0],
        },
        index=pd.DatetimeIndex(["2024-01-01"]),
    )
    config = PriceActionConfig(doji_like_body_to_range_ratio=0.2)

    result = PriceActionFeatures(config).transform(frame)

    assert config.doji_like_body_to_range_ratio == 0.2
    assert "PA_Midpoint" in result
    assert "PA_MidPoint" not in result
