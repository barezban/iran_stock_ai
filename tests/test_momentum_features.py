"""Focused runtime contracts for the momentum feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN, VOLUME
from src.features.cross_sectional import CrossSectionalConfig
from src.features.momentum import MomentumConfig, MomentumFeatures
from src.features.pipeline import FeaturePipeline


def _market_frame(rows: int = 160) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    offset = np.arange(rows, dtype=np.float64)
    close = pd.Series(
        100.0 + 0.04 * offset + 3.0 * np.sin(offset / 9.0),
        index=index,
    )
    return pd.DataFrame(
        {
            OPEN: close - 0.3,
            HIGH: close + 1.2,
            LOW: close - 1.1,
            CLOSE: close,
            VOLUME: 1_000_000.0 + offset,
        },
        index=index,
    )


def test_direction_features_preserve_warmup_missingness() -> None:
    result = MomentumFeatures().transform(_market_frame())
    direction_columns = [
        column for column in result.columns if column.endswith("_Direction")
    ]

    assert direction_columns
    assert result[direction_columns].isna().sum().sum() > 0
    assert all(
        set(result[column].dropna().unique()).issubset({-1.0, 0.0, 1.0})
        for column in direction_columns
    )
    assert all(
        result[column].dtype == np.dtype("float32") for column in direction_columns
    )


def test_pipeline_generates_unique_configured_momentum_columns() -> None:
    prefix = "CustomMomentum"
    generator = MomentumFeatures(MomentumConfig(feature_prefix=prefix))
    result = FeaturePipeline().add_stage(generator).fit_transform(_market_frame())

    assert len(result.feature_columns) == 333
    assert len(set(result.feature_columns)) == len(result.feature_columns)
    assert result.dataframe.columns.is_unique
    assert all(column.startswith(f"{prefix}_") for column in result.feature_columns)


@pytest.mark.parametrize("strict_range_validation", [False, True])
def test_return_preserves_signed_close_returns(
    strict_range_validation: bool,
) -> None:
    """Declining candles must retain negative close returns."""
    frame = _market_frame(rows=160)
    offset = np.arange(len(frame), dtype=np.float64)
    alternating_close = pd.Series(
        100.0 + 0.02 * offset + 2.0 * np.sin(offset * np.pi / 2.0),
        index=frame.index,
    )
    frame[CLOSE] = alternating_close
    frame[OPEN] = alternating_close - 0.3
    frame[HIGH] = alternating_close + 1.2
    frame[LOW] = alternating_close - 1.1
    frame.loc[frame.index[80], CLOSE] = frame.loc[frame.index[79], CLOSE] * 0.90
    frame.loc[frame.index[80], OPEN] = frame.loc[frame.index[80], CLOSE] - 0.3
    frame.loc[frame.index[80], HIGH] = frame.loc[frame.index[80], CLOSE] + 1.2
    frame.loc[frame.index[80], LOW] = frame.loc[frame.index[80], CLOSE] - 1.1
    generator = MomentumFeatures(
        MomentumConfig(strict_range_validation=strict_range_validation)
    )

    result = generator.transform(frame)

    expected = frame[CLOSE].pct_change()
    pd.testing.assert_series_equal(
        result["MOM_Return"].astype("float64"),
        expected,
        check_names=False,
        rtol=1e-6,
        atol=1e-7,
    )
    assert result.loc[frame.index[80], "MOM_Return"] < 0.0


def test_all_momentum_stages_honor_configured_indicator_periods() -> None:
    """Downstream intelligence must not request hard-coded default horizons."""
    config = MomentumConfig(
        rsi_lengths=(4, 8),
        roc_lengths=(2, 6),
        momentum_lengths=(4, 9),
    )

    result = MomentumFeatures(config).transform(_market_frame())

    expected = {
        "MOM_RSI4",
        "MOM_RSI8",
        "MOM_ROC2",
        "MOM_ROC6",
        "MOM_MOMReturn4",
        "MOM_MOMReturn9",
        "MOM_RSI4_8_Spread",
        "MOM_RSI4_Above_RSI8",
        "MOM_RSI4PriceDivergence",
        "MOM_RSI8PriceDivergence",
        "MOM_ROC2PriceDivergence",
        "MOM_ROC6PriceDivergence",
        "MOM_MOMReturn4PriceDivergence",
        "MOM_MOMReturn9PriceDivergence",
        "MOM_MomentumCompositeScore",
    }
    assert expected.issubset(result.columns)
    assert "MOM_RSI5" not in result
    assert "MOM_ROC3" not in result
    assert "MOM_MOMReturn10" not in result
    assert result.columns.is_unique


@pytest.mark.parametrize(
    ("keyword", "value", "error_type"),
    [
        ("strict_range_validation", 1, TypeError),
        ("float_dtype", "float16", ValueError),
        ("float_dtype", "not-a-dtype", TypeError),
        ("int_dtype", "float64", ValueError),
        ("int_dtype", "uint8", ValueError),
        ("rsi_lengths", (), ValueError),
        ("rsi_lengths", (5,), ValueError),
        ("roc_lengths", (5, 3), ValueError),
        ("momentum_lengths", (5, 5), ValueError),
        ("dynamic_windows", (0,), ValueError),
        ("ema_windows", (5, 5), ValueError),
        ("stochastic_k", 0, ValueError),
        ("stochastic_d", True, ValueError),
        ("slope_window", 1, ValueError),
        ("divergence_window", 0, ValueError),
        ("divergence_normalization_window", 1, ValueError),
        ("regime_window", 1, ValueError),
        ("intelligence_window", 0, ValueError),
        ("rsi_oversold", np.nan, ValueError),
        ("rsi_overbought", np.inf, ValueError),
        ("oscillator_baseline", "50", TypeError),
    ],
)
def test_config_rejects_invalid_runtime_policy(
    keyword: str,
    value: object,
    error_type: type[Exception],
) -> None:
    """Invalid configuration must fail before feature generation starts."""
    with pytest.raises(error_type):
        MomentumConfig(**{keyword: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rsi_oversold": 75.0, "rsi_overbought": 70.0},
        {"rsi_extreme_low": 35.0, "rsi_oversold": 30.0},
        {"rsi_extreme_high": 65.0, "rsi_overbought": 70.0},
        {"stochastic_oversold": 60.0, "stochastic_overbought": 40.0},
    ],
)
def test_config_rejects_inverted_thresholds(kwargs: dict[str, object]) -> None:
    """Oscillator regimes require strictly ordered thresholds."""
    with pytest.raises(ValueError):
        MomentumConfig(**kwargs)  # type: ignore[arg-type]


def test_config_normalizes_supported_dtype_and_threshold_aliases() -> None:
    """Accepted aliases are normalized for stable cache identity."""
    config = MomentumConfig(
        float_dtype=np.dtype("float64"),  # type: ignore[arg-type]
        int_dtype=np.dtype("int16"),  # type: ignore[arg-type]
        rsi_oversold=30,
    )

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int16"
    assert config.rsi_oversold == 30.0


def test_stochastic_names_encode_all_parameters_and_match_downstream_source() -> None:
    """Stochastic schemas must be unambiguous and consumable downstream."""
    config = MomentumConfig(
        stochastic_k=12,
        stochastic_smooth_k=4,
        stochastic_d=2,
    )

    result = MomentumFeatures(config).transform(_market_frame())

    assert "MOM_STOCH_K12_Smooth4" in result
    assert "MOM_STOCH_D12_Smooth4_D2" in result
    assert "MOM_STOCH_K" not in result
    assert "MOM_STOCH_D" not in result
    assert "MOM_STOCH_K14_Smooth3" in (
        CrossSectionalConfig().momentum_feature_columns
    )


def test_binary_oscillator_features_preserve_unavailable_warmup() -> None:
    """Missing oscillators must not masquerade as valid zero states or events."""
    result = MomentumFeatures().transform(_market_frame())
    binary_columns = [
        "MOM_RSI5_Overbought",
        "MOM_RSI5_CrossUp50",
        "MOM_RSI5_Above_RSI7",
        "MOM_STOCH_Overbought",
        "MOM_STOCH_BullCross",
        "MOM_STOCH_KAboveD",
    ]

    assert result.loc[result.index[0], binary_columns].isna().all()
    assert result.loc[result.index[-1], binary_columns].notna().all()
    for column in binary_columns:
        assert set(result[column].dropna().unique()).issubset({0.0, 1.0})


def test_short_history_returns_aligned_warmup_features_without_failure() -> None:
    """Newly listed stocks must produce a valid, mostly-missing feature frame."""
    frame = _market_frame(rows=5)

    result = MomentumFeatures().transform(frame)

    assert result.index.equals(frame.index)
    assert result.columns.is_unique
    assert len(result) == len(frame)
    assert result["MOM_STOCH_K14_Smooth3"].isna().all()
    assert result["MOM_STOCH_D14_Smooth3_D3"].isna().all()
    numeric = result.filter(like="MOM_").select_dtypes(include="number")
    assert not np.isinf(numeric.to_numpy()).any()


def test_aggregate_features_wait_for_complete_indicator_inputs() -> None:
    """Composite semantics must not change with partial indicator availability."""
    result = MomentumFeatures().transform(_market_frame())

    aggregate_columns = [
        "MOM_OscillatorBullishAgreement",
        "MOM_OscillatorExtremeAgreement",
        "MOM_BullishDivergenceAgreement",
        "MOM_BearishDivergenceAgreement",
        "MOM_DivergenceConsensus",
        "MOM_DivergenceMagnitude",
        "MOM_MomentumDirection",
        "MOM_MomentumStrength",
        "MOM_MomentumAgreement",
        "MOM_MomentumConflict",
        "MOM_MomentumDispersion",
        "MOM_MomentumCompositeScore",
    ]
    assert result.loc[result.index[0], aggregate_columns].isna().all()
    assert result.loc[result.index[-1], aggregate_columns].notna().all()

    divergence_sources = [
        column
        for column in result.columns
        if column.startswith("MOM_") and column.endswith("PriceDivergence")
    ]
    complete_divergence = result[divergence_sources].notna().all(axis=1)
    assert result.loc[~complete_divergence, "MOM_DivergenceConsensus"].isna().all()
    assert result.loc[~complete_divergence, "MOM_DivergenceMagnitude"].isna().all()


def test_momentum_return_family_is_invariant_to_nominal_price_scale() -> None:
    """MOMReturn and its dynamics must be comparable across price magnitudes."""
    frame = _market_frame()
    scaled = frame.copy()
    scaled[[OPEN, HIGH, LOW, CLOSE]] *= 100.0

    original_result = MomentumFeatures().transform(frame)
    scaled_result = MomentumFeatures().transform(scaled)

    momentum_return_columns = [
        column
        for column in original_result.columns
        if column.startswith("MOM_MOMReturn")
    ]
    assert momentum_return_columns
    pd.testing.assert_frame_equal(
        original_result[momentum_return_columns].astype("float64"),
        scaled_result[momentum_return_columns].astype("float64"),
        rtol=1e-5,
        atol=1e-7,
    )
