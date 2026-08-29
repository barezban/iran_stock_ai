"""Tests for whole-universe target assembly and relevance grading."""

from __future__ import annotations

import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN
from config.paths import Paths
from src.core.exceptions import DataValidationError, TargetGenerationError
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetGenerator,
    UniverseAssemblyConfig,
    UniverseTargetConfig,
    UniverseTargetAssembler,
    UniverseTargetPipeline,
    UniverseTargetSet,
)


def _frame(*, boosted: bool = False) -> pd.DataFrame:
    high = [92.0, 102.0, 110.0, 108.0, 112.0, 111.0, 113.0]
    if boosted:
        high = [92.0, 102.0, 130.0, 128.0, 132.0, 131.0, 133.0]
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: high,
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=pd.date_range("2024-01-01", periods=7, freq="D", name=DATE_COLUMN),
    )


def _target_sets(config: TargetConfig):
    return {
        "A": TargetGenerator(config).generate(_frame(), symbol="A"),
        "B": TargetGenerator(config).generate(_frame(boosted=True), symbol="B"),
    }


def test_assembles_validated_targets_in_cross_sectional_group_order() -> None:
    config = TargetConfig(horizons=(2, 3), relevance_grade_count=8)

    result = UniverseTargetAssembler(config).assemble_with_report(
        _target_sets(config)
    )
    frame = result.target_set.dataframe

    assert tuple(frame.columns)[-1] == TARGET_RELEVANCE_GRADE
    assert str(frame[TARGET_RELEVANCE_GRADE].dtype) == "Int8"
    assert result.target_set.symbols == ("A", "B")
    assert result.target_set.horizons == (2, 3)
    assert len(result.target_set) == 28
    assert result.report.available_rows == 18
    assert result.report.unavailable_rows == 10
    assert result.report.ranking_groups == 9
    assert frame[["Date", "Horizon", "Symbol"]].equals(
        frame[["Date", "Horizon", "Symbol"]].sort_values(
            ["Date", "Horizon", "Symbol"], ignore_index=True
        )
    )


def test_relevance_grades_rank_each_date_and_horizon_across_symbols() -> None:
    config = TargetConfig(horizons=(2,), relevance_grade_count=8)
    frame = UniverseTargetAssembler(config).assemble(_target_sets(config)).dataframe
    first_group = frame.loc[
        (frame["Date"] == pd.Timestamp("2024-01-01"))
        & (frame["Horizon"] == 2)
    ].set_index("Symbol")

    assert first_group.loc["B", "Target_Relevance"] > first_group.loc[
        "A", "Target_Relevance"
    ]
    assert first_group.loc["A", TARGET_RELEVANCE_GRADE] == 0
    assert first_group.loc["B", TARGET_RELEVANCE_GRADE] == 7


def test_ties_are_order_invariant_and_receive_identical_grades() -> None:
    config = TargetConfig(horizons=(2,), relevance_grade_count=8)
    identical = TargetGenerator(config).generate(_frame(), symbol="A")
    second_frame = identical.dataframe.copy()
    second_frame["Symbol"] = "B"
    second = type(identical)(second_frame, config)
    assembler = UniverseTargetAssembler(config)

    first = assembler.assemble({"A": identical, "B": second}).dataframe
    reversed_result = assembler.assemble({"B": second, "A": identical}).dataframe

    pdt.assert_frame_equal(first, reversed_result)
    known = first.loc[first["LabelAvailable"], TARGET_RELEVANCE_GRADE]
    assert known.nunique() == 1
    assert known.iloc[0] == 3
    assert assembler.last_report is not None
    assert assembler.last_report.constant_relevance_groups == 5


def test_unavailable_tail_rows_preserve_missing_grade() -> None:
    config = TargetConfig(horizons=(2, 3))
    target_set = UniverseTargetAssembler(config).assemble(_target_sets(config))
    frame = target_set.dataframe

    assert frame.loc[frame["LabelAvailable"], TARGET_RELEVANCE_GRADE].notna().all()
    assert frame.loc[~frame["LabelAvailable"], TARGET_RELEVANCE_GRADE].isna().all()


def test_single_symbol_groups_receive_neutral_midpoint_grade() -> None:
    config = TargetConfig(horizons=(2,), relevance_grade_count=8)
    only = TargetGenerator(config).generate(_frame(), symbol="A")

    result = UniverseTargetAssembler(config).assemble_with_report({"A": only})

    known = result.target_set.available_frame()[TARGET_RELEVANCE_GRADE]
    assert (known == 3).all()
    assert result.report.singleton_groups == 5


def test_assembler_revalidates_mapping_identity_and_configuration() -> None:
    config = TargetConfig(horizons=(2,))
    targets = _target_sets(config)

    with pytest.raises(DataValidationError, match="does not match"):
        UniverseTargetAssembler(config).assemble({"OTHER": targets["A"]})
    with pytest.raises(DataValidationError, match="configuration"):
        UniverseTargetAssembler(TargetConfig(horizons=(3,))).assemble(targets)
    with pytest.raises(TypeError, match="TargetSet"):
        UniverseTargetAssembler(config).assemble({"A": object()})  # type: ignore[dict-item]
    with pytest.raises(DataValidationError, match="At least one"):
        UniverseTargetAssembler(config).assemble({})


def test_universe_target_set_rejects_invalid_grade_contract() -> None:
    config = TargetConfig(horizons=(2,), relevance_grade_count=8)
    valid = UniverseTargetAssembler(config).assemble(_target_sets(config))
    corrupted = valid.dataframe.copy()
    first = corrupted.index[corrupted["LabelAvailable"]][0]
    corrupted.loc[first, TARGET_RELEVANCE_GRADE] = 8

    with pytest.raises(DataValidationError, match="configured range"):
        UniverseTargetSet(corrupted, config)

    inconsistent = valid.dataframe.copy()
    known = inconsistent.index[inconsistent["LabelAvailable"]]
    inconsistent.loc[known[0], TARGET_RELEVANCE_GRADE] = 1
    with pytest.raises(DataValidationError, match="inconsistent"):
        UniverseTargetSet(inconsistent, config)


def test_assembly_config_is_validated() -> None:
    with pytest.raises(TypeError, match="boolean"):
        UniverseAssemblyConfig(allow_partial_universe=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TargetConfig"):
        UniverseTargetAssembler(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="UniverseAssemblyConfig"):
        UniverseTargetAssembler(config=object())  # type: ignore[arg-type]


def test_grade_dtype_scales_with_configured_grade_count() -> None:
    config = TargetConfig(horizons=(2,), relevance_grade_count=200)

    result = UniverseTargetAssembler(config).assemble(_target_sets(config))

    assert str(result.dataframe[TARGET_RELEVANCE_GRADE].dtype) == "Int16"


def test_assembler_integrates_with_universe_pipeline_and_partial_policy(
    tmp_path,
) -> None:
    config = TargetConfig(horizons=(2,))
    invalid = _frame()
    invalid.loc[invalid.index[2], HIGH] = 1.0
    pipeline = UniverseTargetPipeline(
        config,
        paths=Paths(project_root=tmp_path),
        config=UniverseTargetConfig(
            max_workers=2,
            error_policy="skip",
            cache_enabled=False,
        ),
    )
    generated = pipeline.generate_with_report({"A": _frame(), "BAD": invalid})

    with pytest.raises(TargetGenerationError, match="partial universe"):
        UniverseTargetAssembler(config).assemble(generated)

    assembled = UniverseTargetAssembler(
        config,
        config=UniverseAssemblyConfig(allow_partial_universe=True),
    ).assemble(generated)
    assert assembled.symbols == ("A",)
