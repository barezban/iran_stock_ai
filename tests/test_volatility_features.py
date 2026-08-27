"""Focused contracts for the volatility feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.features.volatility import VolatilityConfig, VolatilityFeatures


def _market_frame(rows: int = 100, *, constant: bool = False) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    offset = np.arange(rows, dtype=np.float64)
    if constant:
        close = pd.Series(100.0, index=index)
    else:
        close = pd.Series(
            100.0 + 0.05 * offset + 2.0 * np.sin(offset / 4.0),
            index=index,
        )
    return pd.DataFrame(
        {
            OPEN: close,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
        },
        index=index,
    )


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"atr_length": 0}, ValueError, "atr_length must be positive"),
        ({"atr_length": True}, TypeError, "atr_length must be an integer"),
        ({"realized_window": 1}, ValueError, "realized_window must be at least 2"),
        ({"short_window": 1}, ValueError, "short_window must be at least 2"),
        ({"medium_window": 0}, ValueError, "medium_window must be positive"),
        ({"long_window": -1}, ValueError, "long_window must be positive"),
        ({"periods_per_year": 0}, ValueError, "periods_per_year must be positive"),
        ({"periods_per_year": 252.0}, TypeError, "periods_per_year must be an integer"),
        ({"annualize": 1}, TypeError, "annualize must be boolean"),
        (
            {"strict_range_validation": 1},
            TypeError,
            "strict_range_validation must be boolean",
        ),
        (
            {"short_window": 20, "medium_window": 20},
            ValueError,
            "short_window < medium_window <= long_window",
        ),
        (
            {"medium_window": 61, "long_window": 60},
            ValueError,
            "short_window < medium_window <= long_window",
        ),
        ({"float_dtype": "int32"}, ValueError, "float_dtype must be either"),
        ({"float_dtype": "invalid"}, TypeError, "float_dtype must identify"),
        ({"int_dtype": "float32"}, ValueError, "int_dtype must be a signed integer"),
        ({"int_dtype": "invalid"}, TypeError, "int_dtype must identify"),
    ],
)
def test_config_rejects_invalid_values(
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        VolatilityConfig(**kwargs)  # type: ignore[arg-type]


def test_config_normalizes_supported_dtype_names() -> None:
    config = VolatilityConfig(float_dtype="f8", int_dtype="i4")

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int32"


def test_config_accepts_equal_medium_and_long_windows() -> None:
    config = VolatilityConfig(short_window=5, medium_window=20, long_window=20)

    assert config.medium_window == config.long_window == 20


@pytest.mark.parametrize("constant", [False, True])
def test_volatility_persistence_preserves_complete_warmup(
    constant: bool,
) -> None:
    result = VolatilityFeatures().transform(_market_frame(constant=constant))
    persistence = result["VOLA_VolatilityPersistence20_20"]

    # RealizedVol20 starts at row 20, its first change at row 21, and the
    # persistence calculation requires 20 valid changes (rows 21 through 40).
    assert persistence.iloc[:40].isna().all()
    assert pd.notna(persistence.iloc[40])

    if constant:
        assert persistence.iloc[40:].eq(0.0).all()


def test_valid_extreme_volatility_ratios_are_not_clipped() -> None:
    frame = _market_frame(rows=100, constant=True)
    crash_date = frame.index[50]
    frame.loc[crash_date:, [OPEN, CLOSE]] = 1.0
    frame.loc[crash_date:, HIGH] = 1.1
    frame.loc[crash_date:, LOW] = 0.9

    result = VolatilityFeatures(
        VolatilityConfig(strict_range_validation=True)
    ).transform(frame)

    assert result.loc[crash_date, "VOLA_TrueRangeRatio"] > 1.0
    assert result.loc[crash_date, "VOLA_ATRRatio14"] > 1.0


def test_directly_windowed_feature_names_include_every_used_horizon() -> None:
    result = VolatilityFeatures().transform(_market_frame())

    expected = {
        "VOLA_RelativeATR14_20",
        "VOLA_VolatilityZScore20_20",
        "VOLA_VolatilityPercentile20_60",
        "VOLA_VolatilityExpansion5_20",
        "VOLA_VolatilityCompression5_20",
        "VOLA_EstimatorConsensus20_20",
        "VOLA_EstimatorDispersion20_20",
        "VOLA_RealizedVolSlope20_5_20",
        "VOLA_RealizedVolAcceleration20_5_20",
        "VOLA_VolatilityOfVolatility20_20",
        "VOLA_VolatilityPersistence20_20",
    }

    assert expected.issubset(result.columns)
