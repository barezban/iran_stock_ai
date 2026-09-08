"""Contracts for deterministic, task-aware feature-selection sampling."""

from __future__ import annotations

import pandas as pd
import pytest

from src.feature_selection import (
    DeterministicTrainingSampler,
    SelectionSamplingConfig,
)


def _frame(*, dates: int = 40, symbols: int = 4) -> pd.DataFrame:
    trading_dates = pd.date_range("2020-01-01", periods=dates, freq="D")
    rows = [
        {
            "Date": date,
            "Symbol": f"S{symbol:02d}",
            "RegressionTarget": float(date_index * symbols + symbol),
            "ClassTarget": int((date_index * symbols + symbol) % 17 == 0),
            "RankingTarget": float(symbol),
            "Feature": float(date_index + symbol),
        }
        for date_index, date in enumerate(trading_dates)
        for symbol in range(symbols)
    ]
    return pd.DataFrame(rows)


def test_regression_sampling_is_deterministic_and_date_balanced() -> None:
    frame = _frame()
    sampler = DeterministicTrainingSampler(
        SelectionSamplingConfig(maximum_rows=40, random_state=7, time_bins=8)
    )

    first = sampler.sample(
        frame,
        task="regression",
        date_column="Date",
        symbol_column="Symbol",
        target_column="RegressionTarget",
    )
    second = sampler.sample(
        frame,
        task="regression",
        date_column="Date",
        symbol_column="Symbol",
        target_column="RegressionTarget",
    )

    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert first.sample_fingerprint == second.sample_fingerprint
    assert first.strategy == "date_balanced"
    assert first.input_rows == 160
    assert first.sampled_rows == 40
    assert first.frame["Date"].min() < frame["Date"].iloc[20]
    assert first.frame["Date"].max() > frame["Date"].iloc[-20]


def test_classification_sampling_preserves_classes_and_time_strata() -> None:
    frame = _frame()
    sampled = DeterministicTrainingSampler(
        SelectionSamplingConfig(maximum_rows=30, random_state=11, time_bins=5)
    ).sample(
        frame,
        task="classification",
        date_column="Date",
        symbol_column="Symbol",
        target_column="ClassTarget",
    )

    assert sampled.strategy == "class_and_date_balanced"
    assert sampled.sampled_rows == 30
    assert set(sampled.frame["ClassTarget"]) == {0, 1}
    assert set(sampled.class_counts) == {"0", "1"}
    assert sampled.sampled_dates > 5


def test_ranking_sampling_keeps_complete_daily_groups() -> None:
    frame = _frame(dates=20, symbols=4)
    sampler = DeterministicTrainingSampler(
        SelectionSamplingConfig(maximum_rows=18, random_state=3)
    )

    sampled = sampler.sample(
        frame,
        task="ranking",
        date_column="Date",
        symbol_column="Symbol",
        target_column="RankingTarget",
    )
    repeated = sampler.sample(
        frame,
        task="ranking",
        date_column="Date",
        symbol_column="Symbol",
        target_column="RankingTarget",
    )

    original_sizes = frame.groupby("Date").size()
    sampled_sizes = sampled.frame.groupby("Date").size()
    assert sampled.strategy == "complete_date_groups"
    assert sampled.sampled_rows <= 18
    assert sampled_sizes.equals(original_sizes.loc[sampled_sizes.index])
    assert sampled.frame["Date"].min() == frame["Date"].min()
    assert sampled.frame["Date"].max() == frame["Date"].max()
    pd.testing.assert_frame_equal(sampled.frame, repeated.frame)


def test_sampling_can_be_disabled_and_rejects_invalid_capacity() -> None:
    frame = _frame(dates=3, symbols=2)
    result = DeterministicTrainingSampler(
        SelectionSamplingConfig(maximum_rows=None)
    ).sample(
        frame,
        task="regression",
        date_column="Date",
        symbol_column="Symbol",
        target_column="RegressionTarget",
    )

    assert result.strategy == "all_rows"
    assert result.sampled is False
    pd.testing.assert_frame_equal(result.frame, frame)
    with pytest.raises(ValueError, match="at least three"):
        SelectionSamplingConfig(maximum_rows=2)
