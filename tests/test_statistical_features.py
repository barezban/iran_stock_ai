"""Focused contracts for the statistical feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN, VOLUME
from src.features.pipeline import FeaturePipeline
from src.features.statistical import StatisticalConfig, StatisticalFeatures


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


def test_directional_concentration_reads_matching_entropy_window() -> None:
    result = StatisticalFeatures().transform(_market_frame())

    for window in (5, 10, 20):
        expected = 1.0 - result[f"STAT_SignEntropy{window}"]
        pd.testing.assert_series_equal(
            result[f"STAT_DirectionalConcentration{window}"],
            expected,
            check_names=False,
        )


def test_pipeline_honors_configured_windows_prefix_and_unique_names() -> None:
    config = StatisticalConfig(
        statistical_windows=(4, 8, 16),
        feature_prefix="CustomStat",
    )
    generator = StatisticalFeatures(config)

    result = FeaturePipeline().add_stage(generator).fit_transform(_market_frame())

    assert len(result.feature_columns) == 85
    assert len(set(result.feature_columns)) == len(result.feature_columns)
    assert result.dataframe.columns.is_unique
    assert "CustomStat_SignEntropy4" in result.feature_columns
    assert "CustomStat_HurstProxy16" in result.feature_columns
    assert "CustomStat_EfficiencyDiff_4_16" in result.feature_columns
    assert all(
        column.startswith("CustomStat_") for column in result.feature_columns
    )


def test_windowed_statistical_names_use_the_standard_suffix_convention() -> None:
    generator = StatisticalFeatures(StatisticalConfig(statistical_windows=(5,)))

    result = generator.transform(_market_frame())

    assert {
        "STAT_ReturnAutocorr15",
        "STAT_AbsReturnAutocorr15",
        "STAT_VarianceRatio25",
    }.issubset(result.columns)
    assert {
        "STAT_ReturnAutocorr1_5",
        "STAT_AbsReturnAutocorr1_5",
        "STAT_VarianceRatio2_5",
    }.isdisjoint(result.columns)


def test_statistical_config_requires_at_least_one_horizon() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        StatisticalConfig(statistical_windows=())


@pytest.mark.parametrize("window", (1, 2))
def test_statistical_config_rejects_unsupported_small_windows(window: int) -> None:
    with pytest.raises(ValueError, match="greater than or equal to 3"):
        StatisticalConfig(statistical_windows=(window,))


def test_statistical_config_normalizes_supported_dtypes() -> None:
    config = StatisticalConfig(float_dtype=np.float64, int_dtype=np.int16)

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int16"


@pytest.mark.parametrize("value", (1, "true", None))
def test_statistical_config_requires_boolean_strict_validation(value: object) -> None:
    with pytest.raises(TypeError, match="strict_range_validation must be boolean"):
        StatisticalConfig(strict_range_validation=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ("bad", "int32", "float16"))
def test_statistical_config_rejects_unsupported_float_dtype(value: str) -> None:
    expected_error = TypeError if value == "bad" else ValueError
    with pytest.raises(expected_error, match="float_dtype"):
        StatisticalConfig(float_dtype=value)


@pytest.mark.parametrize("value", ("bad", "float64", "uint8"))
def test_statistical_config_rejects_invalid_integer_dtype(value: str) -> None:
    expected_error = TypeError if value == "bad" else ValueError
    with pytest.raises(expected_error, match="int_dtype"):
        StatisticalConfig(int_dtype=value)


def test_path_smoothness_uses_the_same_endpoint_span_as_net_movement() -> None:
    frame = _market_frame(40)
    frame.loc[:, CLOSE] = 110.0
    frame.loc[:, OPEN] = 110.0
    frame.loc[:, HIGH] = 111.0
    frame.loc[:, LOW] = 109.0
    frame.iloc[0, frame.columns.get_loc(CLOSE)] = 100.0
    frame.iloc[0, frame.columns.get_loc(OPEN)] = 100.0
    frame.iloc[0, frame.columns.get_loc(HIGH)] = 101.0
    frame.iloc[0, frame.columns.get_loc(LOW)] = 99.0
    config = StatisticalConfig(
        statistical_windows=(3,),
        strict_range_validation=True,
    )

    result = StatisticalFeatures(config).transform(frame)

    feature = result["STAT_PathSmoothness3"]
    assert feature.iloc[:3].isna().all()
    assert feature.iloc[3] == pytest.approx(10.0 / 12.0)
    assert feature.dropna().between(0.0, 1.0).all()


def test_aggregate_state_flags_preserve_required_horizon_warmup() -> None:
    result = StatisticalFeatures().transform(_market_frame())

    trend_noise_available = result[
        ["STAT_TrendToNoise5", "STAT_TrendToNoise10", "STAT_TrendToNoise20"]
    ].notna().all(axis=1)
    short_state_available = result[
        [
            "STAT_DirectionalPersistenceScore5",
            "STAT_NoiseRatio5",
            "STAT_TrendToNoise5",
        ]
    ].notna().all(axis=1)
    transition_available = result[
        [
            "STAT_DirectionalPersistenceScore5",
            "STAT_DirectionalPersistenceScore20",
            "STAT_EfficiencyRatio5",
            "STAT_EfficiencyRatio20",
        ]
    ].notna().all(axis=1)

    availability_by_feature = {
        "STAT_TrendNoiseAgreement": trend_noise_available,
        "STAT_BullishStatisticalState": short_state_available,
        "STAT_BearishStatisticalState": short_state_available,
        "STAT_StatisticalBullishTransition": transition_available,
        "STAT_StatisticalBearishTransition": transition_available,
    }
    for feature_name, availability in availability_by_feature.items():
        feature = result[feature_name]
        pd.testing.assert_series_equal(
            feature.notna(),
            availability,
            check_names=False,
        )
        assert set(feature.dropna().unique()).issubset({0.0, 1.0})


def test_sign_entropy_preserves_warmup_and_distinguishes_flat_returns() -> None:
    frame = _market_frame(12)
    close = np.array(
        [100.0, 101.0, 101.0, 100.0, 101.0, 101.0, 100.0, 101.0, 101.0, 100.0, 101.0, 101.0]
    )
    frame.loc[:, CLOSE] = close
    frame.loc[:, OPEN] = close
    frame.loc[:, HIGH] = close + 1.0
    frame.loc[:, LOW] = close - 1.0

    result = StatisticalFeatures(
        StatisticalConfig(statistical_windows=(3,))
    ).transform(frame)

    entropy = result["STAT_SignEntropy3"]
    concentration = result["STAT_DirectionalConcentration3"]
    assert entropy.iloc[:3].isna().all()
    assert entropy.iloc[3] == pytest.approx(1.0)
    assert concentration.iloc[3] == pytest.approx(0.0)
    assert entropy.dropna().between(0.0, 1.0).all()


@pytest.mark.parametrize(
    ("returns", "window", "minimum"),
    [
        ([0.01, -0.02, 0.03], 3, 1),
        ([0.01, -0.02, 0.03, -0.06], 4, 2),
        ([0.01, -0.02, 0.03, -0.06, 0.0], 5, 2),
        ([0.01, -0.02, 0.03, -0.06, 0.0] * 2, 10, 3),
        ([0.01, -0.02, 0.03, -0.06, 0.0] * 4, 20, 6),
    ],
)
def test_directional_volatility_matches_observed_sign_dispersion(
    returns: list[float], window: int, minimum: int,
) -> None:
    frame = _market_frame(len(returns) + 1)
    close = 100.0 * np.exp(np.r_[0.0, np.cumsum(returns)])
    for column in (OPEN, CLOSE):
        frame[column] = close
    frame[HIGH] = close + 1.0
    frame[LOW] = close - 1.0
    generator = StatisticalFeatures(StatisticalConfig(statistical_windows=(window,)))
    result = generator.transform(frame)
    for row in range(len(frame)):
        observed = np.asarray(returns[max(0, row - window):row])
        positive = observed[observed > 0]
        negative = observed[observed < 0]
        upside = np.std(positive, ddof=0) if len(positive) >= minimum else np.nan
        downside = np.std(negative, ddof=0) if len(negative) >= minimum else np.nan
        for name, expected in (
            ("UpsideVolatility", upside),
            ("DownsideVolatility", downside),
            ("VolatilityAsymmetry", upside - downside),
        ):
            actual = result[f"STAT_{name}{window}"].iloc[row]
            if np.isnan(expected):
                assert np.isnan(actual)
            else:
                assert actual == pytest.approx(expected, abs=1e-7)
    assert pd.notna(result[f"STAT_VolatilityAsymmetry{window}"].iloc[-1])


@pytest.mark.parametrize("direction", (-1.0, 0.0, 1.0))
def test_asymmetry_preserves_missing_when_a_direction_is_unavailable(direction: float) -> None:
    frame = _market_frame(15)
    close = 100.0 * np.exp(direction * np.arange(15) * 0.01)
    frame[OPEN] = frame[CLOSE] = close
    frame[HIGH] = close + 1.0
    frame[LOW] = close - 1.0
    result = StatisticalFeatures(StatisticalConfig(statistical_windows=(5,))).transform(frame)
    assert result["STAT_VolatilityAsymmetry5"].isna().all()
