"""Focused multi-generator integration contracts."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import numpy as np
import pandas as pd

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.features.ichimoku import IchimokuFeatures
from src.features.moving_average import MovingAverageFeatures
from src.features.pipeline import FeaturePipeline


def test_moving_average_and_ichimoku_confidence_names_do_not_collide() -> None:
    rows = 120
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    close = pd.Series(100.0 + np.arange(rows) * 0.1, index=index)
    frame = pd.DataFrame(
        {
            OPEN: close - 0.2,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
        },
        index=index,
    )
    pipeline = FeaturePipeline()
    pipeline.add(MovingAverageFeatures())
    pipeline.add(IchimokuFeatures())

    result = pipeline.fit_transform(frame)

    assert "MovingAverageTrendConfidence" in result.feature_groups["moving_average"]
    assert "TrendConfidence" in result.feature_groups["ichimoku"]
    assert result.dataframe.columns.is_unique
