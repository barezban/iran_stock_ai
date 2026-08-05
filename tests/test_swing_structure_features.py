"""Focused tests for the swing-structure feature generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.swing_structure import SwingStructureConfig, SwingStructureFeatures


def test_swing_structure_prefix_has_one_separator() -> None:
    index = pd.date_range("2024-01-01", periods=30, name="Date")
    close = pd.Series(100.0 + np.sin(np.arange(30)), index=index)
    frame = pd.DataFrame(
        {
            "Open": close - 0.25,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    result = SwingStructureFeatures(
        SwingStructureConfig(swing_windows=(2,), feature_prefix="Structure")
    ).transform(frame)
    generated = result.columns.difference(frame.columns)

    assert "Structure_InsideBar" in generated
    assert "Structure_PivotHigh_W2" in generated
    assert all(column.startswith("Structure_") for column in generated)
    assert not any("Structure__" in column for column in generated)
