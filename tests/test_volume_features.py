"""Focused runtime contracts for the volume feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, FINAL, HIGH, LOW, OPEN, VOLUME
from src.features.pipeline import FeaturePipeline
from src.features.volume import VolumeConfig, VolumeFeatures


def _market_frame(rows: int = 240) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    offset = np.arange(rows, dtype=np.float64)
    close = pd.Series(
        100.0 + 0.04 * offset + 3.0 * np.sin(offset / 9.0),
        index=index,
    )
    volume = pd.Series(
        1_000_000.0 + 1_000.0 * offset + 100_000.0 * np.sin(offset / 7.0),
        index=index,
    )
    return pd.DataFrame(
        {
            OPEN: close - 0.3,
            HIGH: close + 1.2,
            LOW: close - 1.1,
            CLOSE: close,
            VOLUME: volume,
        },
        index=index,
    )


def _custom_config() -> VolumeConfig:
    return VolumeConfig(
        feature_prefix="CustomVOL",
        volume_z_window=(4, 8, 16),
        relative_volume_windows=(4, 8, 16),
        volume_percentile_windows=(16,),
        volume_slope_windows=(4,),
        volume_momentum_windows=(3, 7),
        money_flow_windows=(8, 16),
        volume_ema_windows=(4,),
        spike_width=8,
        price_volume_window=16,
        up_volume_window=12,
        normalize_relative_volume=16,
        normalize_trend_volume=4,
        mfi_length=10,
        cmf_length=16,
    )


def test_default_transform_preserves_alignment_and_unique_names() -> None:
    frame = _market_frame()
    result = VolumeFeatures().transform(frame)
    generated = [column for column in result if column not in frame]

    assert len(generated) == 93
    assert len(set(generated)) == len(generated)
    assert result.columns.is_unique
    assert result["VOL_MoneyFlowDirection"].isna().any()
    assert result["VOL_MoneyFlowDirection"].dtype == np.dtype("float32")
    assert np.isfinite(result["VOL_MoneyFlowStrength"].dropna()).all()


def test_pipeline_honors_configured_windows_and_prefix() -> None:
    result = FeaturePipeline().add_stage(
        VolumeFeatures(_custom_config())
    ).fit_transform(_market_frame())

    assert len(result.feature_columns) == 93
    assert len(set(result.feature_columns)) == len(result.feature_columns)
    assert result.dataframe.columns.is_unique
    assert "CustomVOL_VolumeZScore4" in result.feature_columns
    assert "CustomVOL_VolumeMomentum3" in result.feature_columns
    assert "CustomVOL_VolumeMomentum7" in result.feature_columns
    assert "CustomVOL_VolumeEMA4_Ratio" in result.feature_columns
    assert "CustomVOL_VolumeEMA16_Ratio" in result.feature_columns
    assert "CustomVOL_PriceVolumeCorrelation16" in result.feature_columns
    assert "CustomVOL_UpVolumeRatio12" in result.feature_columns
    assert "CustomVOL_VolumeSlope4" in result.feature_columns
    assert "CustomVOL_VolumeTrendConsistency4" in result.feature_columns
    assert "CustomVOL_OBVZScore16" in result.feature_columns
    assert "CustomVOL_OBVSlope8" in result.feature_columns
    assert "CustomVOL_MoneyFlowTrendConsistency8" in result.feature_columns
    assert all(
        column.startswith("CustomVOL_") for column in result.feature_columns
    )


def test_rolling_states_preserve_unavailable_warmup_values() -> None:
    result = VolumeFeatures().transform(_market_frame())

    expected_first_valid = {
        "VOL_VolumeSpike": 19,
        "VOL_LowVolume": 19,
        "VOL_UpVolumeRatio20": 20,
        "VOL_DownVolumeRatio20": 20,
        "VOL_VolumeTrendConsistency5": 5,
        "VOL_VolumeExpansionPersistence5": 23,
        "VOL_VolumeCompressionPersistence5": 23,
    }
    for name, first_valid in expected_first_valid.items():
        assert result[name].iloc[:first_valid].isna().all()
        assert pd.notna(result[name].iloc[first_valid])

    for name in (
        "VOL_MoneyFlowDirection",
        "VOL_MoneyFlowPersistence",
        "VOL_MoneyFlowTrendConsistency10",
    ):
        assert pd.isna(result[name].iloc[0])
        assert result[name].notna().any()


def test_price_volume_features_use_close_returns_not_final_returns() -> None:
    frame = _market_frame()
    frame[FINAL] = 500.0

    result = VolumeFeatures().transform(frame)

    expected = frame[CLOSE].pct_change() * result["VOL_RelativeVolume20"]
    pd.testing.assert_series_equal(
        result["VOL_ReturnVolumeInteraction"].astype(np.float64),
        expected,
        check_names=False,
    )


def test_config_requires_dependencies_for_derived_horizons() -> None:
    with pytest.raises(ValueError, match="spike_width must be included"):
        VolumeConfig(spike_width=7)

    with pytest.raises(ValueError, match="longest relative_volume_windows"):
        VolumeConfig(volume_percentile_windows=(5, 10))


@pytest.mark.parametrize(
    ("mutation", "error", "message"),
    [
        (lambda frame: frame.drop(columns=[VOLUME]), ValueError, "Missing required"),
        (
            lambda frame: frame.assign(**{VOLUME: "invalid"}),
            TypeError,
            "must be numeric",
        ),
        (
            lambda frame: frame.assign(**{VOLUME: -frame[VOLUME]}),
            ValueError,
            "non-negative",
        ),
    ],
)
def test_input_validation_rejects_invalid_volume(
    mutation: object,
    error: type[Exception],
    message: str,
) -> None:
    invalid = mutation(_market_frame())  # type: ignore[operator]
    with pytest.raises(error, match=message):
        VolumeFeatures().transform(invalid)


@pytest.mark.parametrize(
    ("column", "ascending"),
    [
        ("VOL_ConsecutiveHigherVolume", True),
        ("VOL_ConsecutiveLowerVolume", False),
    ],
)
def test_consecutive_volume_counts_do_not_overflow_int8(
    column: str,
    ascending: bool,
) -> None:
    frame = _market_frame()
    ordered_volume = np.arange(1.0, len(frame) + 1.0)
    if not ascending:
        ordered_volume = ordered_volume[::-1].copy()
    frame[VOLUME] = ordered_volume

    result = VolumeFeatures().transform(frame)

    assert result[column].dtype == np.dtype("int32")
    assert result[column].iloc[-1] == len(frame) - 1
    assert result[column].ge(0).all()
