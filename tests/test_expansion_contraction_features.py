"""Focused tests for expansion/contraction lifecycle contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.features.causality import assert_prefix_invariant
from src.features.expansion_contraction import (
    ExpansionContractionConfig,
    ExpansionContractionFeatures,
)
from src.features.shared_cache import get_shared_feature_cache


def _frame(rows: int = 80) -> pd.DataFrame:
    position = np.arange(rows, dtype=np.float64)
    close = 100.0 + 0.15 * position + np.sin(position / 4.0)
    open_ = close - 0.2 * np.cos(position / 3.0)
    spread = 1.0 + 0.15 * np.sin(position / 5.0)
    return pd.DataFrame(
        {
            OPEN: open_,
            HIGH: np.maximum(open_, close) + spread,
            LOW: np.minimum(open_, close) - spread,
            CLOSE: close,
        },
        index=pd.date_range("2020-01-01", periods=rows),
    )


def test_one_bar_states_preserve_first_row_missingness() -> None:
    result = ExpansionContractionFeatures().transform(_frame())
    states = [
        "EXP_RangeExpanded",
        "EXP_RangeContracted",
        "EXP_BodyExpanded",
        "EXP_BodyContracted",
    ]

    assert result[states].iloc[0].isna().all()
    assert result[states].iloc[1].notna().all()


def test_rolling_states_durations_and_transitions_preserve_warmup() -> None:
    config = ExpansionContractionConfig(expansion_windows=(3, 5))
    result = ExpansionContractionFeatures(config).transform(_frame(30))

    range_ready = [
        "EXP_CompressionDuration3_5",
        "EXP_DeepCompression3_5",
        "EXP_BullishRangeExpansion5",
        "EXP_BearishRangeExpansion5",
        "EXP_BodyRangeExpansionConfirmation5",
        "EXP_StrongBodyExpansion5",
        "EXP_WickDrivenExpansion5",
        "EXP_ExpansionDuration5",
        "EXP_ExpansionFraction3",
    ]
    assert result[range_ready].iloc[:4].isna().all().all()
    assert result[range_ready].iloc[4].notna().all()

    transition_ready = [
        "EXP_Squeeze3_5",
        "EXP_ExpansionAfterCompression3_5",
        "EXP_VolatilityExpansion3_5",
        "EXP_VolatilityContraction3_5",
        "EXP_CompressionBreakoutDirection3_5",
        "EXP_BullishEnergyRelease3_5",
        "EXP_BearishEnergyRelease3_5",
    ]
    assert result[transition_ready].iloc[:5].isna().all().all()
    assert result[transition_ready].iloc[5].notna().all()


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"strict_range_validation": "yes"},
            TypeError,
            "strict_range_validation must be boolean",
        ),
        ({"float_dtype": "float16"}, ValueError, "float_dtype must be one of"),
        ({"float_dtype": "bad"}, TypeError, "NumPy floating dtype"),
        (
            {"expansion_windows": (5,)},
            ValueError,
            "at least 2 values",
        ),
        (
            {"deep_compression_ratio_threshold": 0.75},
            ValueError,
            "deep < squeeze < compression < 1",
        ),
        (
            {"expansion_persistence_ratio_threshold": 1.30},
            ValueError,
            "1 < persistence < directional < release",
        ),
        (
            {"volatility_expansion_ratio_threshold": 0.90},
            ValueError,
            "contraction < 1 < expansion",
        ),
        (
            {"wick_body_fraction_threshold": 0.70},
            ValueError,
            "0 < wick < strong < 1",
        ),
    ],
)
def test_configuration_rejects_invalid_runtime_contracts(
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        ExpansionContractionConfig(**kwargs)  # type: ignore[arg-type]


def test_removed_integer_dtype_option_is_rejected() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'int_dtype'"):
        ExpansionContractionConfig(int_dtype="int16")  # type: ignore[call-arg]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_all_outputs_honor_configured_floating_dtype(dtype: str) -> None:
    result = ExpansionContractionFeatures(
        ExpansionContractionConfig(float_dtype=dtype)
    ).transform(_frame())
    columns = [column for column in result if column.startswith("EXP_")]

    assert columns
    assert all(result[column].dtype.name == dtype for column in columns)


def test_window_dependent_composites_encode_configured_windows() -> None:
    result = ExpansionContractionFeatures(
        ExpansionContractionConfig(expansion_windows=(4, 8))
    ).transform(_frame())
    expected = {
        "EXP_Squeeze4_8",
        "EXP_SqueezeIntensity4_8",
        "EXP_CompressionDuration4_8",
        "EXP_DeepCompression4_8",
        "EXP_ExpansionAfterCompression4_8",
        "EXP_EnergyReleaseScore4_8",
        "EXP_BullishRangeExpansion8",
        "EXP_BearishRangeExpansion8",
        "EXP_DirectionalExpansionStrength8",
        "EXP_BodyRangeExpansionConfirmation8",
        "EXP_StrongBodyExpansion8",
        "EXP_WickDrivenExpansion8",
        "EXP_ExpansionDuration8",
        "EXP_VolatilityRegimeChange4_8",
        "EXP_VolatilityExpansion4_8",
        "EXP_VolatilityContraction4_8",
        "EXP_ExpansionAcceleration4_8",
        "EXP_BodyExpansionAcceleration4_8",
        "EXP_TrueRangeExpansionAcceleration4_8",
        "EXP_ExpansionEfficiency8",
        "EXP_SignedExpansionEfficiency8",
        "EXP_CompressionBreakoutDirection4_8",
        "EXP_BullishEnergyRelease4_8",
        "EXP_BearishEnergyRelease4_8",
        "EXP_CompressionExpansionTransition4_8",
    }

    assert expected.issubset(result.columns)
    assert "EXP_Squeeze" not in result.columns
    assert "EXP_ExpansionDuration" not in result.columns
    assert "EXP_CompressionExpansionTransition" not in result.columns


def test_configured_thresholds_drive_regime_features() -> None:
    config = ExpansionContractionConfig(
        expansion_windows=(3, 5),
        deep_compression_ratio_threshold=0.70,
        squeeze_ratio_threshold=0.85,
        compression_ratio_threshold=0.95,
        expansion_persistence_ratio_threshold=1.05,
        directional_expansion_ratio_threshold=1.10,
        expansion_release_ratio_threshold=1.20,
        volatility_contraction_ratio_threshold=0.80,
        volatility_expansion_ratio_threshold=1.15,
        wick_body_fraction_threshold=0.25,
        strong_body_fraction_threshold=0.75,
    )
    result = ExpansionContractionFeatures(config).transform(_frame(40))
    range_compression = result["EXP_RangeCompression3_5"]
    volatility_compression = result["EXP_VolatilityCompression3_5"]
    expected_squeeze = (
        (range_compression < config.squeeze_ratio_threshold)
        & (volatility_compression < config.squeeze_ratio_threshold)
    ).astype(np.float64).where(
        range_compression.notna() & volatility_compression.notna()
    )

    pd.testing.assert_series_equal(
        result["EXP_Squeeze3_5"].astype(np.float64),
        expected_squeeze,
        check_names=False,
    )
    assert all(
        isinstance(getattr(config, name), float)
        for name in (
            "squeeze_ratio_threshold",
            "compression_ratio_threshold",
            "expansion_release_ratio_threshold",
            "strong_body_fraction_threshold",
        )
    )


def test_volatility_compression_reuses_shared_log_returns() -> None:
    frame = _frame(40)
    cache = get_shared_feature_cache(frame)
    result = ExpansionContractionFeatures(
        ExpansionContractionConfig(expansion_windows=(3, 5))
    ).transform(frame)
    expected = cache.log_returns.rolling(3, min_periods=3).std(
        ddof=0
    ) / cache.log_returns.rolling(5, min_periods=5).std(ddof=0).replace(0, np.nan)

    pd.testing.assert_series_equal(
        result["EXP_VolatilityCompression3_5"].astype(np.float64),
        expected,
        check_names=False,
    )


def test_bounded_state_features_declare_normalized_metadata() -> None:
    class RecordingFeatures(ExpansionContractionFeatures):
        def __init__(self) -> None:
            super().__init__()
            self.contracts: dict[str, tuple[bool, object]] = {}

        def _add_feature(self, df, name, values, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.contracts[name] = (
                kwargs.get("normalized", False),
                kwargs.get("valid_range"),
            )
            super()._add_feature(df, name, values, **kwargs)

    generator = RecordingFeatures()
    generator.transform(_frame())
    binary_names = {
        "RangeExpanded",
        "RangeContracted",
        "BodyExpanded",
        "BodyContracted",
        "Squeeze5_20",
        "DeepCompression5_20",
        "ExpansionAfterCompression5_20",
        "BullishRangeExpansion20",
        "BearishRangeExpansion20",
        "BodyRangeExpansionConfirmation20",
        "StrongBodyExpansion20",
        "WickDrivenExpansion20",
        "VolatilityExpansion5_20",
        "VolatilityContraction5_20",
    }

    assert all(generator.contracts[name] == (True, (0, 1)) for name in binary_names)
    assert generator.contracts["SqueezeIntensity5_20"] == (True, (0.0, 1.0))
    assert generator.contracts["CompressionBreakoutDirection5_20"] == (
        True,
        (-1, 1),
    )


def test_outputs_are_prefix_causal() -> None:
    assert_prefix_invariant(
        lambda frame: ExpansionContractionFeatures().transform(frame),
        _frame(80),
        prefix_rows=55,
    )
