"""Focused tests for risk- and time-adjusted relevance generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError
from src.targets import (
    BinaryOutcomeGenerator,
    ForwardPathCalculator,
    RelevanceScoreGenerator,
    TargetConfig,
)


def _prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            HIGH: [95.0, 102.0, 110.0, 106.0, 105.0, 104.0],
            LOW: [85.0, 98.0, 95.0, 97.0, 96.0, 95.0],
            CLOSE: [92.0, 101.0, 105.0, 103.0, 102.0, 101.0],
        },
        index=pd.date_range("2024-01-01", periods=6, freq="D", name="Date"),
    )


def _binary(config: TargetConfig | None = None) -> pd.DataFrame:
    selected = config or TargetConfig(horizons=(3,))
    forward = ForwardPathCalculator(selected).calculate(_prices(), symbol="TEST")
    return BinaryOutcomeGenerator(selected).generate(forward)


def test_calculates_configured_relevance_formula() -> None:
    config = TargetConfig(horizons=(3,))
    result = RelevanceScoreGenerator(config).generate(_binary(config))
    expected = 0.10**1.5 * np.exp(-0.05 * 2.0) / (1.0 + 0.05)

    assert result.loc[0, "Target_Relevance"] == pytest.approx(expected)


def test_formula_parameters_are_configuration_driven() -> None:
    config = TargetConfig(
        horizons=(3,),
        relevance_return_power=2.0,
        relevance_time_decay=0.10,
        relevance_drawdown_weight=2.0,
    )
    result = RelevanceScoreGenerator(config).generate(_binary(config))
    expected = 0.10**2.0 * np.exp(-0.10 * 2.0) / (1.0 + 2.0 * 0.05)

    assert result.loc[0, "Target_Relevance"] == pytest.approx(expected)


def test_negative_maximum_return_receives_zero_relevance() -> None:
    config = TargetConfig(horizons=(3,))
    forward = ForwardPathCalculator(config).calculate(_prices(), symbol="TEST")
    forward.loc[0, "Target_MaxReturn"] = -0.02
    binary = BinaryOutcomeGenerator(config).generate(forward)

    result = RelevanceScoreGenerator(config).generate(binary)

    assert result.loc[0, "Target_Relevance"] == pytest.approx(0.0)


def test_higher_return_faster_peak_and_lower_drawdown_rank_higher() -> None:
    config = TargetConfig(horizons=(3,))
    forward = ForwardPathCalculator(config).calculate(_prices(), symbol="TEST")
    available_rows = forward.index[forward["LabelAvailable"]]
    first, second = available_rows[:2]
    forward.loc[first, ["Target_MaxReturn", "Target_MaxDrawdown", "Target_TimeToPeak"]] = [
        0.20,
        0.02,
        1.0,
    ]
    forward.loc[second, ["Target_MaxReturn", "Target_MaxDrawdown", "Target_TimeToPeak"]] = [
        0.10,
        0.10,
        3.0,
    ]
    binary = BinaryOutcomeGenerator(config).generate(forward)

    result = RelevanceScoreGenerator(config).generate(binary)

    assert result.loc[first, "Target_Relevance"] > result.loc[
        second,
        "Target_Relevance",
    ]


def test_unavailable_paths_preserve_relevance_missingness() -> None:
    result = RelevanceScoreGenerator(
        TargetConfig(horizons=(3,))
    ).generate(_binary())

    assert result.loc[~result["LabelAvailable"], "Target_Relevance"].isna().all()


def test_complete_output_matches_dataset_schema() -> None:
    config = TargetConfig(horizons=(2, 3))
    result = RelevanceScoreGenerator(config).transform(_binary(config))

    assert result.columns.tolist() == list(
        RelevanceScoreGenerator(config).schema.dataset_columns
    )
    assert set(result["Horizon"]) == {2, 3}


def test_source_frame_is_not_mutated() -> None:
    source = _binary()
    expected = source.copy(deep=True)

    RelevanceScoreGenerator(TargetConfig(horizons=(3,))).generate(source)

    pdt.assert_frame_equal(source, expected)


def test_existing_relevance_column_is_rejected() -> None:
    source = _binary()
    source["Target_Relevance"] = 0.0

    with pytest.raises(DataValidationError, match="already exists"):
        RelevanceScoreGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_missing_binary_stage_columns_are_rejected() -> None:
    source = _binary().drop(columns=["Target_ReturnAtLeast10Pct"])

    with pytest.raises(DataValidationError, match="Missing required"):
        RelevanceScoreGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_inconsistent_binary_outcome_is_rejected() -> None:
    source = _binary()
    source.loc[0, "Target_ReturnAtLeast10Pct"] = 0

    with pytest.raises(DataValidationError, match="inconsistent"):
        RelevanceScoreGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_non_numeric_binary_outcome_is_rejected() -> None:
    source = _binary()
    source["Target_ReturnAtLeast10Pct"] = source[
        "Target_ReturnAtLeast10Pct"
    ].astype("string")

    with pytest.raises(DataValidationError, match="must be numeric"):
        RelevanceScoreGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_invalid_continuous_inputs_are_rejected() -> None:
    source = _binary()
    source.loc[0, "Target_MaxDrawdown"] = -0.1

    with pytest.raises(DataValidationError, match="Maximum drawdown"):
        RelevanceScoreGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_output_uses_configured_float_dtype() -> None:
    config = TargetConfig(horizons=(3,), float_dtype="float64")
    result = RelevanceScoreGenerator(config).generate(_binary(config))

    assert result["Target_Relevance"].dtype == np.dtype("float64")


def test_unrepresentable_float32_score_is_rejected() -> None:
    config = TargetConfig(
        horizons=(3,),
        relevance_return_power=2.0,
        float_dtype="float32",
    )
    source = _binary(config)
    source.loc[0, "Target_MaxReturn"] = np.float32(1e20)
    source.loc[0, "Target_ReturnAtLeast10Pct"] = 1

    with pytest.raises(DataValidationError, match="not representable"):
        RelevanceScoreGenerator(config).generate(source)
