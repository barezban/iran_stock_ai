"""Focused public-contract tests for support/resistance features."""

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
    position = np.arange(rows, dtype=np.float64)
    close = 100.0 + 0.08 * position + 1.5 * np.sin(position / 5.0)
    return pd.DataFrame(
        {
            OPEN: close - 0.2,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
        },
        index=pd.date_range("2022-01-01", periods=rows, freq="D", name="Date"),
    )


def _config(**overrides: object) -> SupportResistanceConfig:
    values: dict[str, object] = {
        "sr_windows": (5, 10),
        "atr_windows": (5, 10),
        "require_volume_confirmation": False,
    }
    values.update(overrides)
    return SupportResistanceConfig(**values)  # type: ignore[arg-type]


def test_generator_preserves_source_and_exposes_current_public_contract() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    generator = SupportResistanceFeatures(_config())

    result = generator.transform(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert len(generator.generated_features) == 79
    assert generator.feature_names == generator.generated_features
    assert all(column.startswith("SR_") for column in generator.generated_features)
    assert {
        "SR_DistanceToSupport5",
        "SR_ResistanceBreakStrength10",
        "SR_RangePosition5",
        "SR_SupportQuality10",
        "SR_CompositeScore",
    }.issubset(result.columns)
    assert {
        "SR_ATR5",
        "SR_Support5",
        "SR_Resistance5",
    }.isdisjoint(result.columns)
    assert not np.isinf(
        result.loc[:, generator.generated_features].to_numpy()
    ).any()


def test_reusing_generator_cannot_carry_state_between_frames() -> None:
    generator = SupportResistanceFeatures(_config())
    first = generator.transform(_frame())
    second_input = _frame() * 2.0

    reused = generator.transform(second_input)
    fresh = SupportResistanceFeatures(_config()).transform(second_input)

    pd.testing.assert_frame_equal(reused, fresh)
    assert not first.equals(reused)


def test_configuration_is_immutable_and_rejects_invalid_thresholds() -> None:
    config = _config()
    with pytest.raises(FrozenInstanceError):
        config.touch_price_tolerance = 0.1  # type: ignore[misc]
    with pytest.raises(ValueError, match="finite and positive"):
        _config(breakout_volume_multiplier=0.0)
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        _config(touch_decay=0.0)


def test_public_feature_name_collision_is_rejected() -> None:
    frame = _frame()
    frame["SR_RangePosition5"] = 999.0

    with pytest.raises(ValueError, match="already exists"):
        SupportResistanceFeatures(_config()).transform(frame)


def test_support_resistance_outputs_are_prefix_invariant() -> None:
    frame = _frame(100)
    frame.loc[frame.index[75] :, [OPEN, HIGH, LOW, CLOSE]] *= 20.0
    config = _config()

    assert_prefix_invariant(
        lambda value: SupportResistanceFeatures(config).transform(value),
        frame,
        prefix_rows=75,
    )
