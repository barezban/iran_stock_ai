"""Focused contracts for the unified risk feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, FINAL, HIGH, LOW, OPEN, VALUE, VOLUME
from src.features.causality import assert_prefix_invariant
from src.features.cross_sectional import CrossSectionalConfig
from src.features.pipeline import FeaturePipeline
from src.features.risk import RiskConfig, RiskFeatures
from src.features.volatility import VolatilityFeatures


def _market_frame(rows: int = 180) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    offset = np.arange(rows, dtype=np.float64)
    close = pd.Series(
        100.0 + 0.08 * offset + 3.0 * np.sin(offset / 6.0),
        index=index,
    )
    volume = pd.Series(1_000_000.0 + 2_000.0 * offset, index=index)
    return pd.DataFrame(
        {
            OPEN: close - 0.2,
            HIGH: close + 1.0,
            LOW: close - 1.1,
            CLOSE: close,
            FINAL: close + 0.05 * np.cos(offset / 4.0),
            VOLUME: volume,
            VALUE: close * volume,
        },
        index=index,
    )


EXPECTED_DEFAULT_FEATURES = {
    "RISK_VaR95_20",
    "RISK_CVaR95_20",
    "RISK_MaxDrawdown20",
    "RISK_UlcerIndex20",
    "RISK_EfficiencyRatio20",
    "RISK_Sharpe20",
    "RISK_Sortino20",
    "RISK_Calmar20",
    "RISK_ReturnToVolatility20",
}


def test_default_transform_generates_one_cohesive_risk_family() -> None:
    frame = _market_frame()
    generator = RiskFeatures()

    result = generator.transform(frame)

    assert set(generator.generated_features) == EXPECTED_DEFAULT_FEATURES
    assert result.columns.is_unique
    assert all(result[name].dtype == np.dtype("float32") for name in EXPECTED_DEFAULT_FEATURES)
    assert result["RISK_VaR95_20"].dropna().ge(0.0).all()
    assert result["RISK_CVaR95_20"].dropna().ge(0.0).all()
    assert result["RISK_MaxDrawdown20"].dropna().between(0.0, 1.0).all()
    assert result["RISK_UlcerIndex20"].dropna().between(0.0, 1.0).all()
    assert result["RISK_EfficiencyRatio20"].dropna().between(0.0, 1.0).all()


def test_pipeline_honors_custom_prefix_and_windows() -> None:
    generator = RiskFeatures(
        RiskConfig(feature_prefix="CustomRisk", windows=(10, 20))
    )

    result = FeaturePipeline().add_stage(generator).fit_transform(_market_frame())

    assert len(result.feature_columns) == 18
    assert "CustomRisk_VaR95_10" in result.feature_columns
    assert "CustomRisk_CVaR95_20" in result.feature_columns
    assert "CustomRisk_Sortino10" in result.feature_columns
    assert "CustomRisk_Calmar20" in result.feature_columns
    assert all(name.startswith("CustomRisk_") for name in result.feature_columns)


def test_risk_features_are_prefix_invariant() -> None:
    assert_prefix_invariant(
        lambda frame: RiskFeatures().transform(frame),
        _market_frame(),
        prefix_rows=120,
    )


def test_risk_features_use_final_returns_when_final_is_available() -> None:
    frame = _market_frame()
    frame[FINAL] = 100.0

    result = RiskFeatures().transform(frame)

    assert result["RISK_VaR95_20"].dropna().eq(0.0).all()
    assert result["RISK_CVaR95_20"].dropna().eq(0.0).all()
    assert result["RISK_MaxDrawdown20"].dropna().eq(0.0).all()


def test_drawdown_paths_include_the_window_starting_capital() -> None:
    returns = np.array([-0.10, 0.0, 0.0], dtype=np.float64)

    max_drawdown = RiskFeatures._maximum_drawdown(returns)
    ulcer_index = RiskFeatures._ulcer_index(returns)

    assert max_drawdown == pytest.approx(0.10)
    assert ulcer_index == pytest.approx(np.sqrt(0.03 / 4.0))


@pytest.mark.parametrize("annualize", (False, True))
def test_return_to_volatility_uses_matching_return_and_volatility_horizons(
    annualize: bool,
) -> None:
    frame = _market_frame()
    window = 20
    config = RiskConfig(windows=(window,), annualize=annualize, copy=True)

    result = RiskFeatures(config).transform(frame)

    returns = frame[FINAL].pct_change()
    volatility = returns.rolling(window, min_periods=window).std(ddof=1)
    total_return = frame[FINAL] / frame[FINAL].shift(window) - 1.0
    if annualize:
        total_return = np.expm1(
            np.log1p(total_return) * config.periods_per_year / window
        )
    horizon = np.sqrt(config.periods_per_year if annualize else window)
    expected = total_return / (volatility * horizon).replace(0.0, np.nan)

    pd.testing.assert_series_equal(
        result[f"RISK_ReturnToVolatility{window}"].astype("float64"),
        expected,
        check_names=False,
        check_exact=False,
        rtol=1e-6,
        atol=1e-7,
    )


def test_cross_sectional_risk_sources_match_generator_outputs() -> None:
    frame = _market_frame()
    volatility = VolatilityFeatures().transform(frame)
    result = RiskFeatures().transform(volatility)
    config = CrossSectionalConfig()

    configured = set(
        config.volatility_feature_columns
        + config.downside_risk_feature_columns
        + config.risk_adjusted_feature_columns
    )

    assert configured.issubset(result.columns)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"windows": ()}, ValueError),
        ({"windows": (20, 10)}, ValueError),
        ({"confidence_level": 0.5}, ValueError),
        ({"confidence_level": 1.0}, ValueError),
        ({"confidence_level": "0.95"}, TypeError),
        ({"periods_per_year": 0}, ValueError),
        ({"annualize": 1}, TypeError),
        ({"windows": (1,)}, ValueError),
        ({"strict_range_validation": 1}, TypeError),
        ({"float_dtype": "bad"}, TypeError),
        ({"float_dtype": "float16"}, ValueError),
        ({"int_dtype": "bad"}, TypeError),
        ({"int_dtype": "float64"}, ValueError),
        ({"int_dtype": "uint8"}, ValueError),
    ],
)
def test_config_rejects_invalid_values(
    kwargs: dict[str, object],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        RiskConfig(**kwargs)  # type: ignore[arg-type]


def test_config_normalizes_supported_dtypes() -> None:
    config = RiskConfig(float_dtype=np.float64, int_dtype=np.int16)

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int16"


def test_efficiency_ratio_distinguishes_flat_windows_from_warmup() -> None:
    frame = _market_frame(60)
    frame.loc[:, FINAL] = 100.0
    window = 20

    result = RiskFeatures(
        RiskConfig(windows=(window,), copy=True)
    ).transform(frame)

    efficiency = result[f"RISK_EfficiencyRatio{window}"]
    assert efficiency.iloc[:window].isna().all()
    assert efficiency.iloc[window:].eq(0.0).all()
