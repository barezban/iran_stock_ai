"""Focused tests for nullable realized binary target generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError
from src.targets import BinaryOutcomeGenerator, ForwardPathCalculator, TargetConfig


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


def _forward(config: TargetConfig | None = None) -> pd.DataFrame:
    selected = config or TargetConfig(horizons=(3,))
    return ForwardPathCalculator(selected).calculate(_prices(), symbol="TEST")


def _set_available_target(
    frame: pd.DataFrame,
    column: str,
    value: float,
) -> pd.DataFrame:
    result = frame.copy()
    result.loc[result["LabelAvailable"], column] = value
    return result


def test_generates_two_inclusive_binary_outcomes() -> None:
    config = TargetConfig(horizons=(3,))
    result = BinaryOutcomeGenerator(config).generate(_forward(config))

    assert result.loc[0, "Target_MaxReturn"] == pytest.approx(0.10)
    assert result.loc[0, "Target_MaxDrawdown"] == pytest.approx(0.05)
    assert result.loc[0, "Target_ReturnAtLeast10Pct"] == 1
    assert result.loc[0, "Target_DrawdownAtMost5Pct"] == 1


def test_thresholds_are_configuration_driven_and_named_in_schema() -> None:
    config = TargetConfig(
        horizons=(3,),
        return_threshold=0.075,
        maximum_drawdown_threshold=0.025,
    )
    result = BinaryOutcomeGenerator(config).generate(_forward(config))

    assert "Target_ReturnAtLeast7p5Pct" in result
    assert "Target_DrawdownAtMost2p5Pct" in result
    assert result.loc[0, "Target_ReturnAtLeast7p5Pct"] == 1
    assert result.loc[0, "Target_DrawdownAtMost2p5Pct"] == 0


def test_incomplete_paths_are_nullable_not_negative_class() -> None:
    result = BinaryOutcomeGenerator(
        TargetConfig(horizons=(3,))
    ).generate(_forward())
    tail = result.loc[~result["LabelAvailable"]]

    assert str(result["Target_ReturnAtLeast10Pct"].dtype) == "Int8"
    assert str(result["Target_DrawdownAtMost5Pct"].dtype) == "Int8"
    assert tail["Target_ReturnAtLeast10Pct"].isna().all()
    assert tail["Target_DrawdownAtMost5Pct"].isna().all()


def test_multiple_horizons_reuse_long_format_binary_names() -> None:
    config = TargetConfig(horizons=(2, 3))
    forward = _forward(config)

    result = BinaryOutcomeGenerator(config).transform(forward)

    assert len(result) == len(forward)
    assert result.columns.tolist() == list(
        BinaryOutcomeGenerator(config).schema.binary_outcome_columns
    )
    assert set(result["Horizon"]) == {2, 3}


def test_source_frame_is_not_mutated() -> None:
    source = _forward()
    expected = source.copy(deep=True)

    BinaryOutcomeGenerator(TargetConfig(horizons=(3,))).generate(source)

    pdt.assert_frame_equal(source, expected)


def test_existing_output_columns_are_rejected() -> None:
    source = _forward()
    source["Target_ReturnAtLeast10Pct"] = 0

    with pytest.raises(DataValidationError, match="already exist"):
        BinaryOutcomeGenerator(TargetConfig(horizons=(3,))).generate(source)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: frame.drop(columns=["Target_MaxReturn"]), "Missing required"),
        (
            lambda frame: frame.assign(LabelAvailable=1),
            "LabelAvailable",
        ),
        (
            lambda frame: frame.assign(Horizon=7),
            "must belong",
        ),
        (
            lambda frame: _set_available_target(
                frame,
                "Target_MaxDrawdown",
                -0.1,
            ),
            "Maximum drawdown",
        ),
        (
            lambda frame: _set_available_target(
                frame,
                "Target_TimeToPeak",
                4.0,
            ),
            "Time to peak",
        ),
    ],
)
def test_rejects_malformed_forward_path_contract(
    mutation,
    message: str,
) -> None:
    source = mutation(_forward())

    with pytest.raises(DataValidationError, match=message):
        BinaryOutcomeGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_rejects_non_missing_targets_on_unavailable_rows() -> None:
    source = _forward()
    source.loc[~source["LabelAvailable"], "Target_MaxReturn"] = 0.0

    with pytest.raises(DataValidationError, match="Unavailable forward paths"):
        BinaryOutcomeGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_rejects_duplicate_target_identity() -> None:
    source = _forward()
    source.loc[1, ["Date", "Symbol", "Horizon"]] = source.loc[
        0,
        ["Date", "Symbol", "Horizon"],
    ].to_numpy()

    with pytest.raises(DataValidationError, match="unique by Date"):
        BinaryOutcomeGenerator(TargetConfig(horizons=(3,))).generate(source)


def test_values_just_across_thresholds_receive_negative_safe_labels() -> None:
    source = _forward()
    source.loc[0, "Target_MaxReturn"] = np.float32(0.099)
    source.loc[0, "Target_MaxDrawdown"] = np.float32(0.051)

    result = BinaryOutcomeGenerator(TargetConfig(horizons=(3,))).generate(source)

    assert result.loc[0, "Target_ReturnAtLeast10Pct"] == 0
    assert result.loc[0, "Target_DrawdownAtMost5Pct"] == 0


def test_schema_v2_safety_outcome_uses_full_horizon_mae() -> None:
    prices = _prices()
    prices.loc[pd.Timestamp("2024-01-04"), LOW] = 70.0
    config = TargetConfig(horizons=(3,), schema_version="2")
    forward = ForwardPathCalculator(config).calculate(prices, symbol="TEST")

    result = BinaryOutcomeGenerator(config).generate(forward)

    assert result.loc[0, "Target_PrePeakDrawdown"] == pytest.approx(0.05)
    assert result.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.30)
    assert result.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] == 0
    assert "Target_DrawdownAtMost5Pct" not in result


def test_schema_v2_mae_threshold_is_inclusive() -> None:
    config = TargetConfig(horizons=(3,), schema_version="2")
    forward = ForwardPathCalculator(config).calculate(_prices(), symbol="TEST")

    result = BinaryOutcomeGenerator(config).generate(forward)

    assert result.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.05)
    assert result.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] == 1


def test_schema_v2_threshold_name_remains_configuration_driven() -> None:
    config = TargetConfig(
        horizons=(3,),
        maximum_drawdown_threshold=0.025,
        schema_version="2",
    )
    forward = ForwardPathCalculator(config).calculate(_prices(), symbol="TEST")

    result = BinaryOutcomeGenerator(config).generate(forward)

    assert "Target_MaxAdverseExcursionAtMost2p5Pct" in result
    assert result.loc[0, "Target_MaxAdverseExcursionAtMost2p5Pct"] == 0


def test_schema_v2_incomplete_mae_outcomes_are_nullable() -> None:
    config = TargetConfig(horizons=(3,), schema_version="2")
    forward = ForwardPathCalculator(config).calculate(_prices(), symbol="TEST")

    result = BinaryOutcomeGenerator(config).generate(forward)
    tail = result.loc[~result["LabelAvailable"]]

    assert str(result["Target_MaxAdverseExcursionAtMost5Pct"].dtype) == "Int8"
    assert tail["Target_MaxAdverseExcursionAtMost5Pct"].isna().all()
