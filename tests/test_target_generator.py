"""End-to-end tests for unified per-symbol target generation."""

from __future__ import annotations

import logging

import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, DATE_COLUMN, FINAL, HIGH, LOW, OPEN
from src.core.stock_data import StockData
from src.targets import (
    BinaryOutcomeGenerator,
    ForwardPathCalculator,
    RelevanceScoreGenerator,
    TargetConfig,
    TargetGenerator,
    TargetSet,
)


def _frame(*, with_date_column: bool = False) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: [92.0, 102.0, 110.0, 108.0, 112.0, 111.0, 113.0],
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=pd.date_range("2024-01-01", periods=7, freq="D", name=DATE_COLUMN),
    )
    return frame.reset_index() if with_date_column else frame


def _stock() -> StockData:
    frame = _frame(with_date_column=True)
    frame["J-Date"] = "1402-01-01"
    frame["Weekday"] = "Monday"
    frame["Value"] = 1_000.0
    frame["Volume"] = 100.0
    frame[FINAL] = frame[CLOSE]
    return StockData(symbol=" کگل ", data=frame)


def test_unified_generator_matches_manual_stage_composition() -> None:
    config = TargetConfig(horizons=(2, 3))
    forward = ForwardPathCalculator(config).calculate(_frame(), symbol="TEST")
    binary = BinaryOutcomeGenerator(config).generate(forward)
    relevance = RelevanceScoreGenerator(config).generate(binary)
    expected = TargetSet(relevance, config)

    actual = TargetGenerator(config).generate(_frame(), symbol="TEST")

    pdt.assert_frame_equal(actual.dataframe, expected.dataframe)
    assert actual.data_fingerprint == expected.data_fingerprint


def test_generate_with_report_describes_every_stage() -> None:
    config = TargetConfig(horizons=(2, 3))
    generator = TargetGenerator(config)

    result = generator.generate_with_report(_frame(), symbol="TEST")
    report = result.report

    assert report.success is True
    assert report.symbol == "TEST"
    assert report.input_rows == 7
    assert report.output_rows == 14
    assert report.horizons == (2, 3)
    assert report.available_rows == 9
    assert report.unavailable_rows == 5
    assert report.failed_stage is None
    assert report.error_type == ""
    assert report.message == ""
    assert report.data_fingerprint == result.target_set.data_fingerprint
    assert report.duration_seconds >= 0.0
    assert [stage.name for stage in report.stages] == [
        "forward_path",
        "binary_outcomes",
        "relevance_score",
        "target_set_validation",
    ]
    assert report.stages[1].columns_added == (
        "Target_ReturnAtLeast10Pct",
        "Target_DrawdownAtMost5Pct",
    )
    assert report.stages[2].columns_added == ("Target_Relevance",)
    assert all(stage.duration_seconds >= 0.0 for stage in report.stages)
    assert generator.last_report == report


def test_accepts_preprocessed_stock_data_and_reuses_symbol() -> None:
    target_set = TargetGenerator(TargetConfig(horizons=(3,))).run(_stock())

    assert target_set.symbols == ("کگل",)
    assert target_set.horizons == (3,)


def test_transform_alias_accepts_dataframe_symbol() -> None:
    target_set = TargetGenerator(TargetConfig(horizons=(3,))).transform(
        _frame(),
        symbol="TEST",
    )

    assert isinstance(target_set, TargetSet)
    assert len(target_set) == 7


def test_configuration_controls_threshold_names_and_formula() -> None:
    config = TargetConfig(
        horizons=(3,),
        return_threshold=0.075,
        maximum_drawdown_threshold=0.025,
        relevance_return_power=2.0,
    )

    target_set = TargetGenerator(config).generate(_frame(), symbol="TEST")

    assert "Target_ReturnAtLeast7p5Pct" in target_set.dataframe
    assert "Target_DrawdownAtMost2p5Pct" in target_set.dataframe
    assert "Target_Relevance" in target_set.dataframe


def test_schema_v2_generator_uses_mae_for_the_downside_classifier() -> None:
    frame = _frame()
    frame.loc[pd.Timestamp("2024-01-04"), LOW] = 70.0
    config = TargetConfig(horizons=(3,), schema_version="2")
    generator = TargetGenerator(config)

    result = generator.generate_with_report(frame, symbol="TEST")
    target_set = result.target_set
    first = target_set.dataframe.iloc[0]

    assert target_set.schema.dataset_columns == tuple(target_set.dataframe.columns)
    assert first["Target_PrePeakDrawdown"] == pytest.approx(0.05)
    assert first["Target_MaxAdverseExcursion"] == pytest.approx(0.30)
    assert first["Target_MaxAdverseExcursionAtMost5Pct"] == 0
    assert "Target_MaxDrawdown" not in target_set.dataframe
    assert "Target_DrawdownAtMost5Pct" not in target_set.dataframe
    assert result.report.schema_version == "2"
    assert result.report.stages[1].columns_added == (
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
    )


def test_generation_is_deterministic() -> None:
    generator = TargetGenerator(TargetConfig(horizons=(2, 3)))

    first = generator.generate(_frame(), symbol="TEST")
    second = generator.generate(_frame(), symbol="TEST")

    pdt.assert_frame_equal(first.dataframe, second.dataframe)
    assert first.data_fingerprint == second.data_fingerprint


def test_source_dataframe_and_stock_data_are_not_mutated() -> None:
    frame = _frame()
    expected_frame = frame.copy(deep=True)
    stock = _stock()
    expected_stock = stock.data.copy(deep=True)

    TargetGenerator(TargetConfig(horizons=(3,))).generate(frame, symbol="TEST")
    TargetGenerator(TargetConfig(horizons=(3,))).generate(stock)

    pdt.assert_frame_equal(frame, expected_frame)
    pdt.assert_frame_equal(stock.data, expected_stock)


def test_failure_is_reported_without_hiding_validation_error() -> None:
    generator = TargetGenerator(TargetConfig(horizons=(3,)))

    with pytest.raises(ValueError, match="symbol is required"):
        generator.generate(_frame())

    report = generator.last_report
    assert report is not None
    assert report.success is False
    assert report.symbol is None
    assert report.input_rows == 7
    assert report.output_rows is None
    assert report.failed_stage == "forward_path"
    assert report.error_type == "ValueError"
    assert report.stages == ()
    assert report.data_fingerprint == ""


def test_stock_symbol_mismatch_is_reported() -> None:
    generator = TargetGenerator(TargetConfig(horizons=(3,)))

    with pytest.raises(ValueError, match="must match"):
        generator.generate(_stock(), symbol="OTHER")

    assert generator.last_report is not None
    assert generator.last_report.failed_stage == "forward_path"
    assert generator.last_report.symbol == "کگل"


def test_constructor_rejects_invalid_dependencies() -> None:
    with pytest.raises(TypeError, match="TargetConfig"):
        TargetGenerator(0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="logging.Logger"):
        TargetGenerator(logger="logger")  # type: ignore[arg-type]


def test_success_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("tests.target_generator")
    caplog.set_level(logging.INFO, logger=logger.name)

    TargetGenerator(TargetConfig(horizons=(3,)), logger=logger).generate(
        _frame(),
        symbol="TEST",
    )

    assert "Generated 7 target rows" in caplog.text
