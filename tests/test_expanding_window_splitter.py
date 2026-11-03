"""Tests for horizon-specific expanding-window planning."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError
from src.dataset_builder import (
    DatasetBuilderConfig,
    ExpandingWindowSplitResult,
    ExpandingWindowSplitter,
    FeatureTargetJoiner,
    JoinedObservationTable,
)
from src.features.base import FeatureSet
from src.targets import TargetConfig, TargetGenerator, UniverseTargetAssembler


@pytest.fixture(scope="module")
def observations() -> JoinedObservationTable:
    dates = pd.date_range("2017-01-02", "2026-12-31", freq="B", name=DATE_COLUMN)
    close = pd.Series(
        100.0 + np.linspace(0.0, 100.0, len(dates)),
        index=dates,
    )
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
    per_symbol = TargetGenerator(target_config).generate(prices, symbol="A")
    targets = UniverseTargetAssembler(target_config).assemble({"A": per_symbol})

    feature_frame = pd.DataFrame(
        {
            DATE_COLUMN: dates,
            "Trend": np.linspace(-1.0, 1.0, len(dates)),
        }
    )
    feature_set = FeatureSet(feature_frame, metadata={"symbol": "A"})
    feature_set.add_feature_group("trend", ["Trend"], owner_name="Fixture")
    return FeatureTargetJoiner(
        DatasetBuilderConfig(horizons=(5, 10))
    ).join({"A": feature_set}, targets)


def _config(**overrides) -> DatasetBuilderConfig:
    return DatasetBuilderConfig(
        horizons=(5, 10),
        initial_train_years=2,
        validation_years=1,
        test_years=1,
        step_years=1,
        **overrides,
    )


def test_projected_calendar_matches_full_join(observations):
    splitter = ExpandingWindowSplitter(_config())
    targets = observations.dataframe[["Date", "Symbol", "Horizon", "LabelAvailable"]]
    features = targets[["Date", "Symbol"]].drop_duplicates()
    expected = splitter.split_with_report(observations)
    actual = splitter.split_projected(features, targets.sample(frac=1, random_state=7))
    assert actual.report.plan_fingerprint == expected.report.plan_fingerprint
    assert actual.report.summaries == expected.report.summaries
    with pytest.raises(DataValidationError, match="coverage"):
        splitter.split_projected(features.iloc[1:], targets)


def test_builds_horizon_specific_expanding_plans_on_observed_sessions(
    observations: JoinedObservationTable,
) -> None:
    splitter = ExpandingWindowSplitter(_config())

    result = splitter.split_with_report(observations)

    assert isinstance(result.plans, MappingProxyType)
    assert tuple(result.plans) == (5, 10)
    assert result.report.horizons == (5, 10)
    assert result.report.total_folds == sum(
        len(plan.folds) for plan in result.plans.values()
    )
    assert result.report.data_fingerprint == observations.data_fingerprint
    assert len(result.report.plan_fingerprint) == 64
    assert splitter.last_report == result.report
    for horizon, plan in result.plans.items():
        assert plan.horizon == horizon
        assert len(plan.folds) >= 2
        assert plan.folds[0].train_dates[0] == pd.Timestamp("2017-01-02")
        for previous, current in zip(plan.folds, plan.folds[1:], strict=False):
            assert previous.train_dates.equals(
                current.train_dates[: len(previous.train_dates)]
            )
            assert previous.train_dates[-1] < current.train_dates[-1]


def test_fully_unavailable_horizon_tails_are_excluded(
    observations: JoinedObservationTable,
) -> None:
    result = ExpandingWindowSplitter(_config()).split_with_report(observations)
    summaries = {summary.horizon: summary for summary in result.report.summaries}

    assert summaries[5].excluded_unavailable_sessions == 5
    assert summaries[10].excluded_unavailable_sessions == 10
    assert summaries[5].eligible_sessions + 5 == summaries[5].observed_sessions
    assert summaries[10].eligible_sessions + 10 == summaries[10].observed_sessions
    for horizon, plan in result.plans.items():
        horizon_rows = observations.dataframe.loc[
            observations.dataframe["Horizon"] == horizon
        ]
        unavailable_dates = set(
            horizon_rows.loc[~horizon_rows["LabelAvailable"], "Date"]
        )
        assert all(
            not unavailable_dates.intersection(fold.test_dates)
            for fold in plan.folds
        )


def test_embargo_omits_exact_observed_sessions_between_windows(
    observations: JoinedObservationTable,
) -> None:
    embargo = 3
    plan = ExpandingWindowSplitter(
        _config(embargo_sessions=embargo, max_folds=1)
    ).split(observations)[5]
    fold = plan.folds[0]
    available_dates = pd.DatetimeIndex(
        observations.dataframe.loc[
            (observations.dataframe["Horizon"] == 5)
            & observations.dataframe["LabelAvailable"],
            "Date",
        ].unique()
    ).sort_values()
    train_stop = available_dates.get_loc(fold.train_dates[-1]) + 1
    validation_start = available_dates.get_loc(fold.validation_dates[0])
    validation_stop = available_dates.get_loc(fold.validation_dates[-1]) + 1
    test_start = available_dates.get_loc(fold.test_dates[0])

    assert validation_start - train_stop == embargo
    assert test_start - validation_stop == embargo
    assert fold.embargo_sessions == embargo


def test_max_folds_bounds_generation_deterministically(
    observations: JoinedObservationTable,
) -> None:
    splitter = ExpandingWindowSplitter(_config(max_folds=2))

    first = splitter.split_with_report(observations)
    second = splitter.split_with_report(observations)

    assert all(len(plan.folds) == 2 for plan in first.plans.values())
    assert first.report.plan_fingerprint == second.report.plan_fingerprint
    assert {
        horizon: plan.data_fingerprint for horizon, plan in first.plans.items()
    } == {
        horizon: plan.data_fingerprint for horizon, plan in second.plans.items()
    }


def test_partial_final_test_policy_controls_last_incomplete_fold(
    observations: JoinedObservationTable,
) -> None:
    complete = ExpandingWindowSplitter(_config()).split(observations)
    partial = ExpandingWindowSplitter(
        _config(allow_partial_final_test=True)
    ).split(observations)

    assert all(
        len(partial[horizon].folds) == len(complete[horizon].folds) + 1
        for horizon in (5, 10)
    )
    for horizon in (5, 10):
        final = partial[horizon].folds[-1]
        summary_end = max(
            summary.end_date
            for summary in ExpandingWindowSplitter(
                _config(allow_partial_final_test=True)
            ).split_with_report(observations).report.summaries
            if summary.horizon == horizon
        )
        assert final.test_dates[-1] == summary_end


def test_can_build_only_a_selected_available_horizon(
    observations: JoinedObservationTable,
) -> None:
    config = DatasetBuilderConfig(
        horizons=(5,),
        initial_train_years=2,
        validation_years=1,
        test_years=1,
    )

    result = ExpandingWindowSplitter(config).split_with_report(observations)

    assert tuple(result.plans) == (5,)
    assert result.report.horizons == (5,)


def test_insufficient_history_fails_with_horizon_context(
    observations: JoinedObservationTable,
) -> None:
    config = DatasetBuilderConfig(
        horizons=(5,),
        initial_train_years=20,
        validation_years=1,
        test_years=1,
    )

    with pytest.raises(DataValidationError, match="Horizon 5.*enough history"):
        ExpandingWindowSplitter(config).split(observations)


def test_split_result_mapping_is_immutable(
    observations: JoinedObservationTable,
) -> None:
    result = ExpandingWindowSplitter(_config(max_folds=1)).split_with_report(
        observations
    )

    with pytest.raises(TypeError):
        result.plans[5] = result.plans[5]  # type: ignore[index]


def test_splitter_rejects_invalid_public_inputs(
    observations: JoinedObservationTable,
) -> None:
    with pytest.raises(TypeError, match="DatasetBuilderConfig"):
        ExpandingWindowSplitter(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="JoinedObservationTable"):
        ExpandingWindowSplitter(_config()).split(pd.DataFrame())  # type: ignore[arg-type]

    report = ExpandingWindowSplitter(_config(max_folds=1)).split_with_report(
        observations
    ).report
    with pytest.raises(TypeError, match="non-empty"):
        ExpandingWindowSplitResult({}, report)
