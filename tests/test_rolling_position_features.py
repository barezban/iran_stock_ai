"""Focused contracts for rolling-position feature generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.features.causality import assert_prefix_invariant
from src.features.pipeline import FeaturePipeline
from src.features.rolling_position import (
    RollingPositionConfig,
    RollingPositionFeatures,
)


def _market_frame(rows: int = 140) -> pd.DataFrame:
    index = pd.date_range("2023-01-01", periods=rows, name="Date")
    offset = np.arange(rows, dtype=np.float64)
    close = 100.0 + 0.04 * offset + 2.0 * np.sin(offset / 8.0)
    return pd.DataFrame(
        {
            OPEN: close - 0.2,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
        },
        index=index,
    )


def test_rolling_position_outputs_are_prefix_invariant() -> None:
    frame = _market_frame()
    frame.loc[
        frame.index[100] :,
        [OPEN, HIGH, LOW, CLOSE],
    ] *= 10.0
    config = RollingPositionConfig(
        position_windows=(5, 10, 20, 50),
        copy=True,
    )

    assert_prefix_invariant(
        lambda value: RollingPositionFeatures(config).transform(value),
        frame,
        prefix_rows=100,
    )


def test_high_low_ranks_are_local_rolling_percentiles() -> None:
    frame = _market_frame(50)
    window = 5
    result = RollingPositionFeatures(
        RollingPositionConfig(position_windows=(window,), copy=True)
    ).transform(frame)

    prior_high = frame[HIGH].rolling(window).max().shift(1)
    prior_low = frame[LOW].rolling(window).min().shift(1)
    expected_high_rank = prior_high.rolling(
        window,
        min_periods=window,
    ).rank(pct=True)
    expected_low_rank = prior_low.rolling(
        window,
        min_periods=window,
    ).rank(pct=True)

    pd.testing.assert_series_equal(
        result["ROL_HighRank5"].astype("float64"),
        expected_high_rank,
        check_names=False,
    )
    pd.testing.assert_series_equal(
        result["ROL_LowRank5"].astype("float64"),
        expected_low_rank,
        check_names=False,
    )


def test_breakout_state_features_preserve_prior_level_warmup() -> None:
    frame = _market_frame(40)
    windows = (5, 10)
    result = RollingPositionFeatures(
        RollingPositionConfig(position_windows=windows, copy=True)
    ).transform(frame)

    feature_stems = (
        "Breakout",
        "Breakdown",
        "HighBreak",
        "LowBreak",
        "FailedBreakout",
        "FailedBreakdown",
    )
    for window in windows:
        for stem in feature_stems:
            feature = result[f"ROL_{stem}{window}"]
            assert feature.iloc[:window].isna().all()
            assert feature.iloc[window:].notna().all()
            assert set(feature.dropna().unique()).issubset({0.0, 1.0})


def test_range_position_dispersion_requires_every_configured_horizon() -> None:
    frame = _market_frame(40)
    windows = (5, 10, 20)
    result = RollingPositionFeatures(
        RollingPositionConfig(position_windows=windows, copy=True)
    ).transform(frame)

    positions = result[
        [f"ROL_RangePosition{window}" for window in windows]
    ]
    expected_availability = positions.notna().all(axis=1)
    dispersion = result["ROL_RangePositionDispersion"]

    pd.testing.assert_series_equal(
        dispersion.notna(),
        expected_availability,
        check_names=False,
    )
    assert dispersion.iloc[: max(windows) - 1].isna().all()


def test_config_rejects_unsupported_single_observation_window() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 2"):
        RollingPositionConfig(position_windows=(1,))


def test_config_normalizes_supported_dtypes() -> None:
    config = RollingPositionConfig(float_dtype=np.float64, int_dtype=np.int16)

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int16"


@pytest.mark.parametrize("value", (1, "true", None))
def test_config_requires_boolean_strict_validation(value: object) -> None:
    with pytest.raises(TypeError, match="strict_range_validation must be boolean"):
        RollingPositionConfig(strict_range_validation=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ("bad", "int32", "float16"))
def test_config_rejects_unsupported_float_dtype(value: str) -> None:
    expected_error = TypeError if value == "bad" else ValueError
    with pytest.raises(expected_error, match="float_dtype"):
        RollingPositionConfig(float_dtype=value)


@pytest.mark.parametrize("value", ("bad", "float64", "uint8"))
def test_config_rejects_invalid_integer_dtype(value: str) -> None:
    expected_error = TypeError if value == "bad" else ValueError
    with pytest.raises(expected_error, match="int_dtype"):
        RollingPositionConfig(int_dtype=value)


def test_generator_assembles_all_features_in_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _market_frame(80)
    config = RollingPositionConfig(position_windows=(5, 10, 20), copy=False)
    generator = RollingPositionFeatures(config)
    working = frame.copy(deep=True)
    generator.begin_feature_batch(working)
    flush_calls = 0
    original_flush = generator.flush_feature_batch

    def tracked_flush(
        value: pd.DataFrame,
        *,
        continue_batch: bool = False,
    ) -> pd.DataFrame:
        nonlocal flush_calls
        flush_calls += 1
        return original_flush(value, continue_batch=continue_batch)

    monkeypatch.setattr(generator, "flush_feature_batch", tracked_flush)

    batched = generator.transform(working)
    direct_generator = RollingPositionFeatures(config)
    direct_generator.batch_feature_assembly = False
    direct = direct_generator.transform(frame.copy(deep=True))

    assert flush_calls == 1
    pd.testing.assert_frame_equal(batched, direct)


def test_prior_and_inclusive_range_positions_have_unambiguous_names() -> None:
    result = RollingPositionFeatures(
        RollingPositionConfig(position_windows=(5,), copy=True)
    ).transform(_market_frame(30))

    assert "ROL_PriorRangePosition5" in result.columns
    assert "ROL_RangePosition5" in result.columns
    assert "ROL_Position5" not in result.columns


def test_direct_and_pipeline_execution_preserve_the_source_frame() -> None:
    frame = _market_frame(80)
    original = frame.copy(deep=True)
    config = RollingPositionConfig(position_windows=(5, 10, 20), copy=True)

    direct = RollingPositionFeatures(config).transform(frame)
    pipeline_result = FeaturePipeline().add_stage(
        RollingPositionFeatures(config)
    ).fit_transform(frame)

    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(
        direct,
        pipeline_result.dataframe,
    )


def test_reusing_generator_does_not_carry_state_between_frames() -> None:
    config = RollingPositionConfig(position_windows=(5, 10), copy=True)
    generator = RollingPositionFeatures(config)
    generator.transform(_market_frame(60))
    second = _market_frame(60) * 2.0

    reused = generator.transform(second)
    fresh = RollingPositionFeatures(config).transform(second)

    pd.testing.assert_frame_equal(reused, fresh)


def test_existing_public_feature_name_is_rejected() -> None:
    frame = _market_frame(40)
    frame["ROL_RangePosition5"] = 999.0

    with pytest.raises(ValueError, match="already exists"):
        RollingPositionFeatures(
            RollingPositionConfig(position_windows=(5,), copy=True)
        ).transform(frame)


def test_generated_names_are_unique_and_metadata_matches_output() -> None:
    config = RollingPositionConfig(
        position_windows=(5, 10, 20),
        feature_prefix="CustomRoll",
        copy=True,
    )
    generator = RollingPositionFeatures(config)
    result = generator.transform(_market_frame(80))

    assert len(generator.generated_features) == 92
    assert len(set(generator.generated_features)) == 92
    assert generator.feature_names == generator.generated_features
    assert all(name.startswith("CustomRoll_") for name in generator.feature_names)
    assert result.columns.is_unique


def test_strict_validation_handles_flat_close_path_without_infinities() -> None:
    frame = _market_frame(80)
    frame.loc[:, CLOSE] = 100.0
    frame.loc[:, OPEN] = 100.0
    frame.loc[:, HIGH] = 101.0
    frame.loc[:, LOW] = 99.0
    generator = RollingPositionFeatures(
        RollingPositionConfig(
            position_windows=(5, 10, 20),
            strict_range_validation=True,
            copy=True,
        )
    )

    result = generator.transform(frame)
    features = result.loc[:, generator.generated_features]

    assert not np.isinf(features.to_numpy()).any()


def test_configured_float_dtype_applies_to_every_generated_feature() -> None:
    generator = RollingPositionFeatures(
        RollingPositionConfig(
            position_windows=(5, 10),
            float_dtype="float64",
            copy=True,
        )
    )

    result = generator.transform(_market_frame(60))

    assert all(
        result[name].dtype == np.dtype("float64")
        for name in generator.generated_features
    )
