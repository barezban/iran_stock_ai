"""Focused contract and causality tests for support/resistance features."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.features.causality import assert_prefix_invariant
from src.features.support_resistance import (
    SupportResistanceConfig,
    SupportResistanceFeatures,
)


def _frame(rows: int = 100) -> pd.DataFrame:
    position: np.ndarray = np.arange(rows, dtype=np.float64)
    close = 100.0 + 0.08 * position + 1.5 * np.sin(position / 5.0)
    return pd.DataFrame(
        {
            OPEN: close - 0.2,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
        },
        index=pd.date_range("2022-01-01", periods=rows, freq="D"),
    )


def _config(**overrides: object) -> SupportResistanceConfig:
    values: dict[str, object] = {
        "sr_windows": (5, 10),
        "require_volume_confirmation": False,
        "minimum_touches": 1,
        "touch_lookback": 20,
    }
    values.update(overrides)
    return SupportResistanceConfig(**values)  # type: ignore[arg-type]


def test_generator_runs_end_to_end_and_preserves_source_frame() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    generator = SupportResistanceFeatures(_config())

    result = generator.transform(frame)
    generated = result.columns.difference(frame.columns)

    assert len(generated) == 27
    assert tuple(generator.generated_features) == generator._expected_feature_names()
    assert {
        "DistanceToSupport5",
        "ResistanceBreakStrength10",
        "RangePosition5",
        "SupportStrength10",
        "SRCompositeScore",
    }.issubset(result.columns)
    assert all(result[column].dtype in (np.dtype("float32"), np.dtype("int8")) for column in generated)
    assert not np.isinf(result.loc[:, generated].to_numpy()).any()
    pd.testing.assert_frame_equal(frame, original)


def test_levels_and_atr_are_strictly_lagged() -> None:
    frame = pd.DataFrame(
        {
            OPEN: [10.0, 10.0, 10.0, 50.0, 10.0],
            HIGH: [11.0, 12.0, 13.0, 100.0, 11.0],
            LOW: [9.0, 8.0, 7.0, 1.0, 9.0],
            CLOSE: [10.0, 10.0, 10.0, 50.0, 10.0],
        }
    )
    generator = SupportResistanceFeatures(
        _config(sr_windows=(3,), touch_lookback=3)
    )

    cache = generator._build_cache(frame)

    assert cache.support[3].iloc[3] == pytest.approx(7.0)
    assert cache.resistance[3].iloc[3] == pytest.approx(13.0)
    assert cache.resistance[3].iloc[3] != frame[HIGH].iloc[3]
    expected_atr = generator._compute_atr(
        frame[HIGH], frame[LOW], frame[CLOSE], 3
    ).iloc[2]
    assert cache.atr[3].iloc[3] == pytest.approx(expected_atr)


def test_breakouts_use_prior_levels_and_required_volume_confirmation() -> None:
    frame = pd.DataFrame(
        {
            OPEN: [10.0, 10.0, 10.0, 12.8, 12.9],
            HIGH: [11.0, 11.0, 11.0, 13.5, 13.2],
            LOW: [9.0, 9.0, 9.0, 12.5, 12.6],
            CLOSE: [10.0, 10.0, 10.0, 13.0, 13.0],
            "RelativeVolume20": [1.0, 1.0, 1.0, 1.1, 1.5],
        }
    )
    generator = SupportResistanceFeatures(
        _config(
            sr_windows=(3,),
            touch_lookback=3,
            require_volume_confirmation=True,
            breakout_volume_multiplier=1.2,
        )
    )

    unconfirmed = generator.transform(frame)
    frame.loc[3, "RelativeVolume20"] = 1.5
    confirmed = generator.transform(frame)

    assert unconfirmed["ResistanceBreakStrength3"].iloc[3] == 0.0
    assert unconfirmed["BreakAboveResistance3"].iloc[3] == 0
    assert confirmed["ResistanceBreakStrength3"].iloc[3] > 0.0
    assert confirmed["BreakAboveResistance3"].iloc[3] == 1
    assert generator.dependencies == ("VolumeFeatures",)


def test_missing_required_volume_feature_has_actionable_error() -> None:
    generator = SupportResistanceFeatures(
        _config(sr_windows=(5,), require_volume_confirmation=True)
    )

    with pytest.raises(RuntimeError, match="Run VolumeFeatures before"):
        generator.transform(_frame())


def test_support_resistance_outputs_are_prefix_invariant() -> None:
    frame = _frame(100)
    frame.loc[frame.index[75]:, [OPEN, HIGH, LOW, CLOSE]] *= 20.0
    config = _config()

    assert_prefix_invariant(
        lambda value: SupportResistanceFeatures(config).transform(value),
        frame,
        prefix_rows=75,
    )


def test_reusing_generator_cannot_carry_levels_between_frames() -> None:
    generator = SupportResistanceFeatures(_config())
    first = generator.transform(_frame())
    second_input = _frame() * 2.0

    reused = generator.transform(second_input)
    fresh = SupportResistanceFeatures(_config()).transform(second_input)

    pd.testing.assert_frame_equal(reused, fresh)
    assert len(generator.generated_features) == 27
    assert not first.equals(reused)


def test_configuration_is_immutable_and_rejects_incoherent_thresholds() -> None:
    config = _config()
    with pytest.raises(FrozenInstanceError):
        config.touch_tolerance = 0.1  # type: ignore[misc]
    with pytest.raises(ValueError, match="greater than zero"):
        _config(breakout_volume_multiplier=0.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        _config(minimum_touches=21, touch_lookback=20)


def test_feature_name_collision_is_rejected_instead_of_overwritten() -> None:
    frame = _frame()
    frame["RangePosition5"] = 999.0

    with pytest.raises(ValueError, match="already exist"):
        SupportResistanceFeatures(_config()).transform(frame)
