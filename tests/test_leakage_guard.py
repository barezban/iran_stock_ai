"""Tests for row-level forward-label leakage prevention."""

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
    LeakageAuditReport,
    LeakageGuard,
    LeakageGuardResult,
    LeakageSafeFold,
    SplitLeakageSummary,
    WalkForwardFold,
)
from src.features.base import FeatureSet
from src.targets import (
    TargetConfig,
    TargetGenerator,
    TargetNameSchema,
    UniverseTargetAssembler,
)


@pytest.fixture(scope="module")
def observations() -> JoinedObservationTable:
    """Create a long enough two-horizon observation table for fold tests."""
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
    return FeatureTargetJoiner(
        DatasetBuilderConfig(horizons=(5, 10))
    ).join({"A": feature_set}, targets)


def _config(**overrides: Any) -> DatasetBuilderConfig:
    return DatasetBuilderConfig(
        horizons=(5, 10),
        initial_train_years=2,
        validation_years=1,
        test_years=1,
        step_years=1,
        **overrides,
    )


def _first_fold(
    observations: JoinedObservationTable,
    *,
    horizon: int = 5,
) -> WalkForwardFold:
    plans = ExpandingWindowSplitter(_config(max_folds=1)).split(observations)
    return plans[horizon].folds[0]


def test_guard_purges_boundary_overlap_and_reports_exact_counts(
    observations: JoinedObservationTable,
) -> None:
    fold = _first_fold(observations)
    schema = TargetNameSchema(observations.schema.target_config)
    horizon_rows = observations.dataframe.loc[
        observations.dataframe["Horizon"] == fold.horizon
    ]
    expected_train = horizon_rows.loc[
        horizon_rows["Date"].isin(fold.train_dates)
        & horizon_rows[schema.label_available]
    ]
    expected_validation = horizon_rows.loc[
        horizon_rows["Date"].isin(fold.validation_dates)
        & horizon_rows[schema.label_available]
    ]
    train_overlap = expected_train[schema.label_end_date] >= fold.validation_dates[0]
    validation_overlap = (
        expected_validation[schema.label_end_date] >= fold.test_dates[0]
    )

    result = LeakageGuard(_config(max_folds=1)).apply_with_report(
        observations,
        fold,
    )

    assert isinstance(result, LeakageGuardResult)
    assert (result.safe_fold.train[schema.label_end_date] < fold.validation_dates[0]).all()
    assert (
        result.safe_fold.validation[schema.label_end_date] < fold.test_dates[0]
    ).all()
    assert result.safe_fold.test[schema.label_available].all()
    assert result.report.train.overlapping_rows_purged == int(train_overlap.sum())
    assert result.report.validation.overlapping_rows_purged == int(
        validation_overlap.sum()
    )
    assert result.report.test.overlapping_rows_purged == 0
    assert result.report.input_rows == result.report.output_rows + sum(
        (
            result.report.unavailable_rows_removed,
            result.report.overlapping_rows_purged,
        )
    )


def test_apply_is_deterministic_and_does_not_modify_observations(
    observations: JoinedObservationTable,
) -> None:
    fold = _first_fold(observations)
    before = observations.dataframe.copy(deep=True)
    guard = LeakageGuard(_config(max_folds=1))

    first = guard.apply(observations, fold)
    second = guard.transform(observations, fold)

    assert first.data_fingerprint == second.data_fingerprint
    assert observations.dataframe.equals(before)
    assert guard.last_report is not None
    assert guard.last_report.result_fingerprint == second.data_fingerprint


def test_apply_plan_preserves_fold_order(
    observations: JoinedObservationTable,
) -> None:
    plan = ExpandingWindowSplitter(_config(max_folds=2)).split(observations)[10]

    safe_folds = LeakageGuard(_config(max_folds=2)).apply_plan(observations, plan)

    assert tuple(item.fold_id for item in safe_folds) == (0, 1)
    assert all(item.horizon == 10 for item in safe_folds)
    assert safe_folds[0].source_fingerprint == observations.data_fingerprint


def test_guard_removes_symbol_level_unavailable_rows_from_test(
    observations: JoinedObservationTable,
) -> None:
    horizon = 10
    dates = pd.DatetimeIndex(
        observations.dataframe.loc[
            observations.dataframe["Horizon"] == horizon,
            "Date",
        ].unique()
    ).sort_values()
    fold = WalkForwardFold(
        fold_id=0,
        horizon=horizon,
        train_dates=dates[-80:-50],
        validation_dates=dates[-50:-20],
        test_dates=dates[-20:],
    )

    result = LeakageGuard(_config()).apply_with_report(observations, fold)

    assert result.report.test.input_rows == 20
    assert result.report.test.unavailable_rows_removed == horizon
    assert result.report.test.output_rows == 10
    assert result.safe_fold.test["LabelAvailable"].all()


def test_guard_rejects_a_split_fully_removed_by_purging(
    observations: JoinedObservationTable,
) -> None:
    dates = pd.DatetimeIndex(
        observations.dataframe.loc[
            observations.dataframe["Horizon"] == 10,
            "Date",
        ].unique()
    ).sort_values()
    fold = WalkForwardFold(
        fold_id=0,
        horizon=10,
        train_dates=dates[:2],
        validation_dates=dates[2:22],
        test_dates=dates[22:42],
    )

    with pytest.raises(
        DataValidationError,
        match="removed every train observation",
    ):
        LeakageGuard(_config()).apply(observations, fold)


def test_guard_detects_post_validation_observation_mutation(
    observations: JoinedObservationTable,
) -> None:
    mutable = JoinedObservationTable(
        dataframe=observations.dataframe,
        schema=observations.schema,
        feature_fingerprint=observations.feature_fingerprint,
        target_fingerprint=observations.target_fingerprint,
    )
    mutable.dataframe.loc[0, "Trend"] = 999.0

    with pytest.raises(DataValidationError, match="mutated after validation"):
        LeakageGuard(_config()).apply(mutable, _first_fold(observations))


def test_safe_fold_contract_rejects_reintroduced_label_overlap(
    observations: JoinedObservationTable,
) -> None:
    safe = LeakageGuard(_config(max_folds=1)).apply(
        observations,
        _first_fold(observations),
    )
    corrupted_train = safe.train.copy(deep=True)
    corrupted_train.loc[
        corrupted_train.index[-1],
        "LabelEndDate",
    ] = safe.fold.validation_dates[0]

    with pytest.raises(DataValidationError, match="labels must end"):
        LeakageSafeFold(
            fold=safe.fold,
            schema=safe.schema,
            train=corrupted_train,
            validation=safe.validation,
            test=safe.test,
            source_fingerprint=safe.source_fingerprint,
        )


def test_leakage_contracts_reject_inconsistent_accounting(
    observations: JoinedObservationTable,
) -> None:
    result = LeakageGuard(_config(max_folds=1)).apply_with_report(
        observations,
        _first_fold(observations),
    )

    with pytest.raises(ValueError, match="accounting"):
        replace(result.report.train, output_rows=result.report.train.output_rows + 1)
    with pytest.raises(ValueError, match="identity"):
        LeakageGuardResult(
            result.safe_fold,
            replace(result.report, result_fingerprint="0" * 64),
        )


def test_guard_rejects_unconfigured_horizon_and_invalid_inputs(
    observations: JoinedObservationTable,
) -> None:
    fold = _first_fold(observations, horizon=10)
    guard = LeakageGuard(DatasetBuilderConfig(horizons=(5,)))

    with pytest.raises(DataValidationError, match="not configured"):
        guard.apply(observations, fold)
    with pytest.raises(TypeError, match="DatasetBuilderConfig"):
        LeakageGuard(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="JoinedObservationTable"):
        LeakageGuard(_config()).apply(pd.DataFrame(), fold)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="WalkForwardFold"):
        LeakageGuard(_config()).apply(observations, object())  # type: ignore[arg-type]


def test_summary_and_report_contracts_are_typed_and_ordered() -> None:
    summary = SplitLeakageSummary(
        split_name="train",
        input_rows=10,
        unavailable_rows_removed=1,
        overlapping_rows_purged=2,
        output_rows=7,
        start_date=pd.Timestamp("2020-01-01"),
        end_date=pd.Timestamp("2020-01-10"),
    )
    validation = replace(
        summary,
        split_name="validation",
        start_date=pd.Timestamp("2020-02-01"),
        end_date=pd.Timestamp("2020-02-10"),
    )
    test = replace(
        summary,
        split_name="test",
        start_date=pd.Timestamp("2020-03-01"),
        end_date=pd.Timestamp("2020-03-10"),
    )

    with pytest.raises(ValueError, match="assigned incorrectly"):
        LeakageAuditReport(
            fold_id=0,
            horizon=5,
            train=validation,
            validation=summary,
            test=test,
            source_fingerprint="0" * 64,
            result_fingerprint="1" * 64,
        )
