"""Regression tests preventing future information from entering features."""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE
from src.features.candlestick import CandleCache
from src.features.causality import (
    TemporalLeakageError,
    assert_prefix_invariant,
    confirmed_pivot,
    decayed_event_strength,
)
from src.features.swing_structure import SwingStructureFeatures


FEATURE_ROOT = Path(__file__).resolve().parents[1] / "src" / "features"


def _is_negative_integer(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    )


def test_feature_sources_forbid_obvious_future_window_operations() -> None:
    """Catch negative shifts, centered windows, and backward filling by AST."""
    violations: list[str] = []
    for path in sorted(FEATURE_ROOT.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            operation = node.func.attr
            if operation in ("bfill", "backfill"):
                violations.append(f"{path.name}:{node.lineno}:{operation}")
            if operation == "shift":
                periods = node.args[0] if node.args else next(
                    (
                        keyword.value
                        for keyword in node.keywords
                        if keyword.arg == "periods"
                    ),
                    None,
                )
                if periods is not None and _is_negative_integer(periods):
                    violations.append(f"{path.name}:{node.lineno}:negative shift")
            if operation == "rolling" and any(
                keyword.arg == "center"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in node.keywords
            ):
                violations.append(f"{path.name}:{node.lineno}:centered rolling")

    assert violations == []


def test_candlestick_cache_has_no_next_candle_state() -> None:
    names = {field.name for field in fields(CandleCache)}

    assert not any(name.startswith("next_") for name in names)


def test_confirmed_pivot_is_emitted_only_on_confirmation_row() -> None:
    values = pd.Series([1.0, 2.0, 5.0, 2.0, 1.0, 2.0])

    high = confirmed_pivot(values, window=2, mode="high")

    assert high.tolist() == [0, 0, 0, 0, 1, 0]
    pd.testing.assert_series_equal(
        SwingStructureFeatures._pivot(values, 2, "high"),
        high,
    )


def test_confirmed_pivot_is_prefix_invariant() -> None:
    prefix = pd.Series([1.0, 3.0, 8.0, 4.0, 2.0, 3.0])
    full = pd.concat(
        [prefix, pd.Series([1000.0, -1000.0], index=[6, 7])]
    )

    expected = confirmed_pivot(prefix, 2, "high")
    observed = confirmed_pivot(full, 2, "high").iloc[: len(prefix)]

    pd.testing.assert_series_equal(expected, observed)


def test_decayed_event_strength_is_bounded_and_prefix_invariant() -> None:
    prefix = pd.Series([False, True, False, True, True, False])
    full = pd.concat([prefix, pd.Series([True, True, True], index=[6, 7, 8])])

    expected = decayed_event_strength(prefix, decay=0.9)
    observed = decayed_event_strength(full, decay=0.9).iloc[: len(prefix)]

    pd.testing.assert_series_equal(expected, observed)
    assert expected.between(0.0, 1.0).all()
    assert expected.iloc[1] == pytest.approx(0.1)


def test_prefix_validator_accepts_causal_and_rejects_leaking_transforms() -> None:
    frame = pd.DataFrame({CLOSE: np.arange(1.0, 11.0)})

    assert_prefix_invariant(
        lambda value: value.assign(
            RollingMean=value[CLOSE].rolling(3, min_periods=3).mean()
        ),
        frame,
        prefix_rows=7,
    )

    with pytest.raises(TemporalLeakageError):
        assert_prefix_invariant(
            lambda value: value.assign(FullSampleMean=value[CLOSE].mean()),
            frame,
            prefix_rows=7,
        )
