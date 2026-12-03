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
    LEGACY_RELEVANCE_FORMULA_VERSION,
    RelevanceScoreGenerator,
    TargetConfig,
    TargetGenerator,
    TargetSetValidator,
    UniverseTargetAssembler,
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


def _binary_v2(*, post_peak_low: float = 97.0) -> tuple[pd.DataFrame, TargetConfig]:
    config = TargetConfig(horizons=(3,), schema_version="2")
    prices = _prices()
    prices.loc[pd.Timestamp("2024-01-04"), LOW] = post_peak_low
    forward = ForwardPathCalculator(config).calculate(prices, symbol="TEST")
    return BinaryOutcomeGenerator(config).generate(forward), config


def test_calculates_configured_relevance_formula() -> None:
    config = TargetConfig(horizons=(3,))
    result = RelevanceScoreGenerator(config).generate(_binary(config))
    expected = 10.0**1.5 * np.exp(-0.001 * 2.0) / (1.0 + 0.2 * 5.0)

    assert result.loc[0, "Target_Relevance"] == pytest.approx(expected)


def test_formula_parameters_are_configuration_driven() -> None:
    config = TargetConfig(
        horizons=(3,),
        relevance_return_power=2.0,
        relevance_time_decay=0.10,
        relevance_drawdown_weight=2.0,
    )
    result = RelevanceScoreGenerator(config).generate(_binary(config))
    expected = 10.0**2.0 * np.exp(-0.10 * 2.0) / (1.0 + 2.0 * 5.0)

    assert result.loc[0, "Target_Relevance"] == pytest.approx(expected)


def test_negative_maximum_return_receives_zero_relevance() -> None:
    config = TargetConfig(horizons=(3,))
    forward = ForwardPathCalculator(config).calculate(_prices(), symbol="TEST")
    forward.loc[0, "Target_MaxReturn"] = -0.02
    binary = BinaryOutcomeGenerator(config).generate(forward)

    result = RelevanceScoreGenerator(config).generate(binary)

    assert result.loc[0, "Target_Relevance"] == pytest.approx(0.0)


def test_legacy_formula_version_remains_ratio_based() -> None:
    config = TargetConfig(
        horizons=(3,),
        relevance_formula_version=LEGACY_RELEVANCE_FORMULA_VERSION,
    )
    result = RelevanceScoreGenerator(config).generate(_binary(config))
    expected = 0.10**1.5 * np.exp(-0.001 * 2.0) / (1.0 + 0.2 * 0.05)

    assert config.relevance_input_scale == pytest.approx(1.0)
    assert result.loc[0, "Target_Relevance"] == pytest.approx(expected)


def test_v3_relevance_uses_percentage_points_and_mae_only() -> None:
    config = TargetConfig(
        horizons=(3,),
        schema_version="3",
        relevance_formula_version="3",
    )
    validator = TargetSetValidator(config)

    score = validator.calculate_relevance(
        np.asarray([0.10]),
        np.asarray([0.30]),
        None,
    )
    expected = 10.0**1.5 / (1.0 + 0.2 * 30.0)

    assert score[0] == pytest.approx(expected)

    with pytest.raises(DataValidationError, match="does not accept time-to-peak"):
        validator.calculate_relevance(
            np.asarray([0.10]),
            np.asarray([0.30]),
            np.asarray([1.0]),
        )


def test_v3_relevance_is_monotonic_in_return_and_mae() -> None:
    config = TargetConfig(
        horizons=(3,),
        schema_version="3",
        relevance_formula_version="3",
    )
    validator = TargetSetValidator(config)

    higher_return = validator.calculate_relevance(
        np.asarray([0.10, 0.20]),
        np.asarray([0.10, 0.10]),
        None,
    )
    higher_mae = validator.calculate_relevance(
        np.asarray([0.10, 0.10]),
        np.asarray([0.10, 0.20]),
        None,
    )

    assert higher_return[1] > higher_return[0]
    assert higher_mae[1] < higher_mae[0]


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


def test_schema_v2_uses_percentage_point_relevance_formula() -> None:
    binary, config = _binary_v2(post_peak_low=70.0)

    result = RelevanceScoreGenerator(config).generate(binary)
    expected = 10.0**1.5 * np.exp(-0.001 * 2.0) / (1.0 + 0.2 * 5.0)

    assert result.loc[0, "Target_PrePeakDrawdown"] == pytest.approx(0.05)
    assert result.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.30)
    assert result.loc[0, "Target_Relevance"] == pytest.approx(expected)


def test_schema_v2_relevance_ignores_post_peak_mae_changes() -> None:
    shallow_binary, config = _binary_v2(post_peak_low=97.0)
    deep_binary, _ = _binary_v2(post_peak_low=70.0)

    shallow = RelevanceScoreGenerator(config).generate(shallow_binary)
    deep = RelevanceScoreGenerator(config).generate(deep_binary)

    assert shallow.loc[0, "Target_PrePeakDrawdown"] == deep.loc[
        0,
        "Target_PrePeakDrawdown",
    ]
    assert shallow.loc[0, "Target_MaxAdverseExcursion"] < deep.loc[
        0,
        "Target_MaxAdverseExcursion",
    ]
    assert shallow.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] == 1
    assert deep.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] == 0
    assert shallow.loc[0, "Target_Relevance"] == deep.loc[0, "Target_Relevance"]


def test_schema_v2_relevance_changes_when_pre_peak_drawdown_changes() -> None:
    binary, config = _binary_v2(post_peak_low=70.0)
    lower_pre_peak = binary.copy(deep=True)
    lower_pre_peak.loc[0, "Target_PrePeakDrawdown"] = np.float32(0.02)

    baseline = RelevanceScoreGenerator(config).generate(binary)
    changed = RelevanceScoreGenerator(config).generate(lower_pre_peak)

    assert baseline.loc[0, "Target_MaxAdverseExcursion"] == changed.loc[
        0,
        "Target_MaxAdverseExcursion",
    ]
    assert baseline.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] == changed.loc[
        0,
        "Target_MaxAdverseExcursionAtMost5Pct",
    ]
    assert changed.loc[0, "Target_Relevance"] > baseline.loc[0, "Target_Relevance"]


def test_schema_v1_and_v2_relevance_are_identical_for_same_forward_path() -> None:
    v1_config = TargetConfig(horizons=(3,))
    v1 = RelevanceScoreGenerator(v1_config).generate(_binary(v1_config))
    v2_binary, v2_config = _binary_v2()
    v2 = RelevanceScoreGenerator(v2_config).generate(v2_binary)

    assert v1.loc[0, "Target_MaxDrawdown"] == v2.loc[
        0,
        "Target_PrePeakDrawdown",
    ]
    assert v1.loc[0, "Target_Relevance"] == v2.loc[0, "Target_Relevance"]


def test_schema_v1_and_v2_universe_relevance_grades_are_identical() -> None:
    first = _prices()
    second = _prices()
    second.loc[pd.Timestamp("2024-01-03"), HIGH] = 120.0
    inputs = {"A": first, "B": second}
    v1_config = TargetConfig(horizons=(3,))
    v2_config = TargetConfig(horizons=(3,), schema_version="2")
    v1_targets = {
        symbol: TargetGenerator(v1_config).generate(frame, symbol=symbol)
        for symbol, frame in inputs.items()
    }
    v2_targets = {
        symbol: TargetGenerator(v2_config).generate(frame, symbol=symbol)
        for symbol, frame in inputs.items()
    }

    v1 = UniverseTargetAssembler(v1_config).assemble(v1_targets).dataframe
    v2 = UniverseTargetAssembler(v2_config).assemble(v2_targets).dataframe
    keys = ["Date", "Symbol", "Horizon"]
    v1_values = v1.sort_values(keys, kind="stable").reset_index(drop=True)
    v2_values = v2.sort_values(keys, kind="stable").reset_index(drop=True)

    pdt.assert_series_equal(
        v1_values["Target_Relevance"],
        v2_values["Target_Relevance"],
        check_names=False,
    )
    pdt.assert_series_equal(
        v1_values["Target_RelevanceGrade"],
        v2_values["Target_RelevanceGrade"],
        check_names=False,
    )
