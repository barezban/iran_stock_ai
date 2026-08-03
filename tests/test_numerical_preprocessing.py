"""Safety tests for normalization, outlier, and liquidity stages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, VALUE, VOLUME
from src.core.exceptions import DataValidationError
from src.preprocessing.filtering import LiquidityFilter, LiquidityFilterConfig
from src.preprocessing.normalization import (
    PriceNormalizationConfig,
    PriceNormalizer,
)
from src.preprocessing.outliers import OutlierDetectionConfig, OutlierDetector


def test_price_normalization_is_finite_and_non_destructive() -> None:
    frame = pd.DataFrame({CLOSE: [100.0, 200.0]})
    original = frame.copy(deep=True)

    result = PriceNormalizer().transform_frame(frame)

    np.testing.assert_allclose(result["LogClose"], np.log(frame[CLOSE]))
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("invalid", [0.0, -1.0, float("inf")])
def test_price_normalization_rejects_invalid_log_domain(invalid: float) -> None:
    with pytest.raises(DataValidationError, match="non-positive or non-finite"):
        PriceNormalizer().transform_frame(pd.DataFrame({CLOSE: [invalid]}))


def test_price_normalization_rejects_accidental_output_overwrite() -> None:
    frame = pd.DataFrame({CLOSE: [100.0], "LogClose": [999.0]})

    with pytest.raises(DataValidationError, match="already exists"):
        PriceNormalizer().transform_frame(frame)

    configured = PriceNormalizer(
        PriceNormalizationConfig(allow_overwrite=True)
    ).transform_frame(frame)
    assert configured.loc[0, "LogClose"] == pytest.approx(np.log(100.0))


def test_outliers_are_flagged_without_removing_or_modifying_market_data() -> None:
    frame = pd.DataFrame(
        {
            CLOSE: [100.0, 101.0, 102.0, 250.0],
            VOLUME: [100.0, 100.0, 100.0, 2_000.0],
        }
    )
    original = frame.copy(deep=True)
    detector = OutlierDetector(
        OutlierDetectionConfig(
            max_absolute_return=0.5,
            volume_multiple=5.0,
            volume_window=3,
            min_history=2,
        )
    )

    result = detector.transform_frame(frame)

    assert len(result) == len(frame)
    assert bool(result.iloc[-1]["IsReturnOutlier"])
    assert bool(result.iloc[-1]["IsVolumeOutlier"])
    assert bool(result.iloc[-1]["IsOutlier"])
    pd.testing.assert_frame_equal(frame, original)


def test_outlier_volume_baseline_uses_only_prior_observations() -> None:
    config = OutlierDetectionConfig(
        volume_multiple=3.0,
        volume_window=2,
        min_history=2,
    )
    prefix = pd.DataFrame({CLOSE: [100.0, 100.0, 100.0], VOLUME: [10.0] * 3})
    extended = pd.concat(
        [prefix, pd.DataFrame({CLOSE: [100.0], VOLUME: [10_000.0]})],
        ignore_index=True,
    )

    prefix_result = OutlierDetector(config).transform_frame(prefix)
    extended_result = OutlierDetector(config).transform_frame(extended)

    pd.testing.assert_series_equal(
        prefix_result["IsVolumeOutlier"],
        extended_result.loc[:2, "IsVolumeOutlier"],
    )


def test_liquidity_default_flags_rows_and_preserves_history() -> None:
    frame = pd.DataFrame({VOLUME: [100.0, 1_000.0], VALUE: [10.0, 100.0]})
    result = LiquidityFilter(
        config=LiquidityFilterConfig(
            min_average_volume=500.0,
            window=1,
        )
    ).transform_frame(frame)

    assert len(result) == 2
    assert result["IsLiquid"].tolist() == [False, True]


def test_liquidity_drop_is_explicit_and_cannot_empty_a_stock() -> None:
    frame = pd.DataFrame({VOLUME: [100.0, 1_000.0], VALUE: [10.0, 100.0]})
    result = LiquidityFilter(
        config=LiquidityFilterConfig(
            min_average_volume=500.0,
            window=1,
            action="drop",
        )
    ).transform_frame(frame)
    assert result[VOLUME].tolist() == [1_000.0]

    with pytest.raises(DataValidationError, match="every observation"):
        LiquidityFilter(
            config=LiquidityFilterConfig(
                min_average_volume=2_000.0,
                action="drop",
            )
        ).transform_frame(frame)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PriceNormalizationConfig(output_column=""),
        lambda: OutlierDetectionConfig(volume_multiple=1.0),
        lambda: LiquidityFilterConfig(window=0),
        lambda: LiquidityFilterConfig(window=2, min_periods=3),
    ],
)
def test_numerical_stage_configuration_is_validated(factory: object) -> None:
    with pytest.raises(ValueError):
        factory()  # type: ignore[operator]
