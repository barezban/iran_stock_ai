"""Tests for daily XGBoost ranking-group construction."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError
from src.dataset_builder import (
    DatasetBuilderConfig,
    ExpandingWindowSplitter,
    FeatureTargetJoiner,
    JoinedObservationTable,
    LeakageGuard,
    LeakageSafeFold,
    RankingGroupBuilder,
    RankingGroupBuildResult,
    SplitRankingGroupSummary,
)
from src.features.base import FeatureSet
from src.targets import TargetConfig, TargetGenerator, UniverseTargetAssembler


@pytest.fixture(scope="module")
def observations() -> JoinedObservationTable:
    dates = pd.date_range("2017-01-02", "2026-12-31", freq="B", name=DATE_COLUMN)
    close = pd.Series(100.0 + np.linspace(0.0, 100.0, len(dates)), index=dates)
    prices = pd.DataFrame(
        {
            OPEN: close,
            HIGH: close * 1.02,
            LOW: close * 0.98,
            CLOSE: close,
        },
        index=dates,
    )
    target_config = TargetConfig(horizons=(5, 10), relevance_grade_count=8)
    generated = TargetGenerator(target_config).generate(prices, symbol="A")
    targets = UniverseTargetAssembler(target_config).assemble({"A": generated})
    feature_frame = pd.DataFrame(
        {
            DATE_COLUMN: dates,
            "Trend": np.linspace(-1.0, 1.0, len(dates)),
        }
    )
    feature_set = FeatureSet(feature_frame, metadata={"symbol": "A"})
    feature_set.add_feature_group("trend", ["Trend"], owner_name="Fixture")
    single = FeatureTargetJoiner(
        DatasetBuilderConfig(horizons=(5, 10))
    ).join({"A": feature_set}, targets)

    copies: list[pd.DataFrame] = []
    for offset, symbol in enumerate(("A", "B", "C")):
        frame = single.dataframe.copy(deep=True)
        frame["Symbol"] = symbol
        frame["Trend"] = frame["Trend"] + float(offset)
        copies.append(frame)
    panel = pd.concat(copies, ignore_index=True).sort_values(
        ["Date", "Symbol", "Horizon"],
        kind="stable",
        ignore_index=True,
    )
    return JoinedObservationTable(
        dataframe=panel,
        schema=single.schema,
        feature_fingerprint=single.feature_fingerprint,
        target_fingerprint=single.target_fingerprint,
    )


def _config(**overrides: Any) -> DatasetBuilderConfig:
    return DatasetBuilderConfig(
        horizons=(5, 10),
        initial_train_years=2,
        validation_years=1,
        test_years=1,
        step_years=1,
        minimum_ranking_group_size=2,
        **overrides,
    )


def _safe_fold(
    observations: JoinedObservationTable,
    *,
    horizon: int = 5,
) -> LeakageSafeFold:
    config = _config(max_folds=1)
    fold = ExpandingWindowSplitter(config).split(observations)[horizon].folds[0]
    return LeakageGuard(config).apply(observations, fold)


def _replace_splits(
    safe_fold: LeakageSafeFold,
    **replacements: pd.DataFrame,
) -> LeakageSafeFold:
    values = {
        split_name: replacements.get(split_name, getattr(safe_fold, split_name))
        for split_name in ("train", "validation", "test")
    }
    return LeakageSafeFold(
        fold=safe_fold.fold,
        schema=safe_fold.schema,
        train=values["train"],
        validation=values["validation"],
        test=values["test"],
        source_fingerprint=safe_fold.source_fingerprint,
    )


def test_builds_daily_date_horizon_queries_with_exact_row_alignment(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    builder = RankingGroupBuilder(_config(max_folds=1))

    result = builder.build_with_report(safe)

    assert isinstance(result, RankingGroupBuildResult)
    assert result.groups.horizon == safe.horizon
    assert result.report.fold_id == safe.fold_id
    assert result.report.source_fingerprint == safe.data_fingerprint
    assert result.report.result_fingerprint == result.groups.data_fingerprint
    assert builder.last_report == result.report
    for split_name in ("train", "validation", "test"):
        frame = getattr(safe, split_name)
        groups = getattr(result.groups, split_name)
        expected_dates = pd.DatetimeIndex(frame["Date"].unique())
        assert groups.group_keys["Date"].tolist() == expected_dates.tolist()
        assert groups.group_sizes.tolist() == [3] * len(expected_dates)
        assert groups.row_qid.index.equals(frame.index)
        assert groups.row_qid.tolist() == np.repeat(
            np.arange(len(expected_dates)),
            3,
        ).tolist()


def test_small_daily_groups_are_dropped_without_modifying_stage_a_rows(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    sparse_date = safe.train["Date"].iloc[len(safe.train) // 2]
    sparse_train = safe.train.loc[
        (safe.train["Date"] != sparse_date) | (safe.train["Symbol"] == "A")
    ].reset_index(drop=True)
    sparse = _replace_splits(safe, train=sparse_train)
    before = sparse.train.copy(deep=True)

    result = RankingGroupBuilder(_config(max_folds=1)).build_with_report(sparse)

    train_groups = result.groups.train
    assert sparse_date not in set(train_groups.group_keys["Date"])
    assert result.report.train.dropped_groups == 1
    assert result.report.train.dropped_rows == 1
    assert result.report.train.retained_rows == len(sparse_train) - 1
    assert sparse.train.equals(before)
    retained_indices = sparse_train.index[sparse_train["Date"] != sparse_date]
    assert train_groups.row_qid.index.equals(retained_indices)


def test_each_split_restarts_qids_and_offsets_at_zero(
    observations: JoinedObservationTable,
) -> None:
    groups = RankingGroupBuilder(_config(max_folds=1)).build(
        _safe_fold(observations, horizon=10)
    )

    for split_name in ("train", "validation", "test"):
        split_groups = getattr(groups, split_name)
        assert split_groups.groups[0].qid == 0
        assert split_groups.groups[0].start == 0
        assert split_groups.row_qid.iloc[0] == 0
        assert split_groups.groups[-1].stop == len(split_groups.row_qid)


def test_build_is_deterministic_and_transform_is_an_alias(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    builder = RankingGroupBuilder(_config(max_folds=1))

    first = builder.build(safe)
    second = builder.transform(safe)

    assert first.data_fingerprint == second.data_fingerprint
    assert first.train.row_qid.equals(second.train.row_qid)


def test_build_many_preserves_input_order_and_rejects_duplicates(
    observations: JoinedObservationTable,
) -> None:
    five = _safe_fold(observations, horizon=5)
    ten = _safe_fold(observations, horizon=10)
    builder = RankingGroupBuilder(_config(max_folds=1))

    results = builder.build_many((ten, five))

    assert tuple(value.horizon for value in results) == (10, 5)
    with pytest.raises(ValueError, match="duplicate"):
        builder.build_many((five, five))
    with pytest.raises(ValueError, match="cannot be empty"):
        builder.build_many(())
    with pytest.raises(TypeError, match="LeakageSafeFold"):
        builder.build_many((five, object()))  # type: ignore[arg-type]


def test_builder_rejects_a_split_without_an_eligible_query(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    singleton_test = safe.test.loc[safe.test["Symbol"] == "A"].reset_index(
        drop=True
    )
    sparse = _replace_splits(safe, test=singleton_test)

    with pytest.raises(DataValidationError, match="test.*no ranking group"):
        RankingGroupBuilder(_config(max_folds=1)).build(sparse)


def test_builder_detects_post_validation_fold_mutation(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    safe.train.loc[0, "Trend"] = 999.0

    with pytest.raises(DataValidationError, match="mutated after validation"):
        RankingGroupBuilder(_config(max_folds=1)).build(safe)


def test_builder_rejects_unconfigured_horizon_and_invalid_public_inputs(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations, horizon=10)

    with pytest.raises(DataValidationError, match="not configured"):
        RankingGroupBuilder(DatasetBuilderConfig(horizons=(5,))).build(safe)
    with pytest.raises(TypeError, match="DatasetBuilderConfig"):
        RankingGroupBuilder(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="LeakageSafeFold"):
        RankingGroupBuilder(_config()).build(pd.DataFrame())  # type: ignore[arg-type]


def test_summary_and_result_contracts_reject_inconsistent_identity(
    observations: JoinedObservationTable,
) -> None:
    result = RankingGroupBuilder(_config(max_folds=1)).build_with_report(
        _safe_fold(observations)
    )

    with pytest.raises(ValueError, match="row accounting"):
        replace(
            result.report.train,
            retained_rows=result.report.train.retained_rows + 1,
        )
    with pytest.raises(ValueError, match="identity"):
        RankingGroupBuildResult(
            result.groups,
            replace(result.report, result_fingerprint="0" * 64),
        )


def test_split_summary_requires_positive_retained_queries() -> None:
    with pytest.raises(ValueError, match="at least one ranking group"):
        SplitRankingGroupSummary(
            split_name="train",
            input_rows=1,
            input_groups=1,
            retained_rows=0,
            retained_groups=0,
            dropped_rows=1,
            dropped_groups=1,
            minimum_group_size=2,
            first_retained_date=pd.Timestamp("2020-01-01"),
            last_retained_date=pd.Timestamp("2020-01-01"),
        )
