"""Tests for Stage-A and Stage-B fold dataset materialization."""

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
    FoldDatasetMaterializationResult,
    FoldDatasetMaterializer,
    JoinedObservationTable,
    LeakageGuard,
    LeakageSafeFold,
    RankingGroupBuilder,
    SplitMaterializationSummary,
)
from src.features.base import FeatureSet
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetGenerator,
    TargetNameSchema,
    UniverseTargetAssembler,
)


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
            "SparseFeature": np.where(np.arange(len(dates)) < 20, np.nan, 1.0),
        }
    )
    feature_set = FeatureSet(feature_frame, metadata={"symbol": "A"})
    feature_set.add_feature_group(
        "fixture",
        ["Trend", "SparseFeature"],
        owner_name="Fixture",
    )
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
    values: dict[str, Any] = {
        "horizons": (5, 10),
        "initial_train_years": 2,
        "validation_years": 1,
        "test_years": 1,
        "step_years": 1,
        "minimum_ranking_group_size": 2,
        "recency_half_life_years": 3.0,
    }
    values.update(overrides)
    return DatasetBuilderConfig(**values)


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
    return LeakageSafeFold(
        fold=safe_fold.fold,
        schema=safe_fold.schema,
        train=replacements.get("train", safe_fold.train),
        validation=replacements.get("validation", safe_fold.validation),
        test=replacements.get("test", safe_fold.test),
        source_fingerprint=safe_fold.source_fingerprint,
    )


def test_materializes_five_stage_a_datasets_and_one_stage_b_dataset(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    materializer = FoldDatasetMaterializer(_config(max_folds=1))

    result = materializer.materialize_with_report(safe)
    bundle = result.dataset
    names = TargetNameSchema(safe.schema.target_config).for_horizon(safe.horizon)
    expected_stage_a = (*names.quantile_regression, *names.classification)

    assert isinstance(result, FoldDatasetMaterializationResult)
    assert tuple(bundle.stage_a) == expected_stage_a
    assert bundle.stage_b.schema.target_columns == (TARGET_RELEVANCE_GRADE,)
    assert bundle.stage_b.metadata.task == "ranking"
    assert bundle.stage_b.metadata.forecast_horizon == safe.horizon
    assert result.report.stage_a_targets == expected_stage_a
    assert result.report.source_fingerprint == safe.data_fingerprint
    assert result.report.result_fingerprint == bundle.data_fingerprint
    assert materializer.last_report == result.report
    for target_name, dataset in bundle.stage_a.items():
        assert dataset.schema.target_columns == (target_name,)
        assert dataset.schema.feature_columns == safe.schema.feature_columns
        assert dataset.metadata.task == "forecasting"
        assert len(dataset.train.X) == len(safe.train)
        assert dataset.train.ranking_group is None
        assert not dataset.train.y.isna().any()


def test_stage_a_reuses_feature_matrices_while_stage_b_is_group_aligned(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    bundle = FoldDatasetMaterializer(_config(max_folds=1)).materialize(safe)
    stage_a_values = tuple(bundle.stage_a.values())

    assert all(
        dataset.train.X is stage_a_values[0].train.X
        for dataset in stage_a_values[1:]
    )
    for split_name in ("train", "validation", "test"):
        ranking_split = getattr(bundle.stage_b, split_name)
        group_set = getattr(bundle.ranking_groups, split_name)
        assert ranking_split.X.index.equals(group_set.row_qid.index)
        assert ranking_split.ranking_group is not None
        assert ranking_split.ranking_group.equals(group_set.row_qid)
        assert ranking_split.dates.groupby(ranking_split.ranking_group).nunique().eq(1).all()


def test_training_weights_follow_configured_calendar_half_life(
    observations: JoinedObservationTable,
) -> None:
    bundle = FoldDatasetMaterializer(_config(max_folds=1)).materialize(
        _safe_fold(observations)
    )
    train = next(iter(bundle.stage_a.values())).train
    weights = train.sample_weight

    assert weights is not None
    assert weights.iloc[-1] == pytest.approx(1.0)
    assert weights.gt(0.0).all() and weights.le(1.0).all()
    expected = np.exp2(
        -(
            (train.dates.iloc[-1] - train.dates.iloc[0]).days
            / 365.2425
            / 3.0
        )
    )
    assert weights.iloc[0] == pytest.approx(expected)
    by_date = pd.DataFrame({"Date": train.dates, "Weight": weights}).groupby(
        "Date"
    )["Weight"]
    assert by_date.nunique().eq(1).all()
    assert by_date.first().is_monotonic_increasing
    for dataset in (*bundle.stage_a.values(), bundle.stage_b):
        assert dataset.train.sample_weight is not None
        assert dataset.validation.sample_weight is None
        assert dataset.test.sample_weight is None


def test_recency_weights_can_be_disabled(
    observations: JoinedObservationTable,
) -> None:
    config = _config(max_folds=1, recency_half_life_years=None)
    bundle = FoldDatasetMaterializer(config).materialize(_safe_fold(observations))

    for dataset in (*bundle.stage_a.values(), bundle.stage_b):
        assert dataset.train.sample_weight is None
        assert dataset.validation.sample_weight is None
        assert dataset.test.sample_weight is None


def test_small_groups_are_removed_only_from_stage_b(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    sparse_date = safe.train["Date"].iloc[len(safe.train) // 2]
    sparse_train = safe.train.loc[
        (safe.train["Date"] != sparse_date) | (safe.train["Symbol"] == "A")
    ].reset_index(drop=True)
    sparse = _replace_splits(safe, train=sparse_train)

    result = FoldDatasetMaterializer(_config(max_folds=1)).materialize_with_report(
        sparse
    )

    stage_a_train = next(iter(result.dataset.stage_a.values())).train
    stage_b_train = result.dataset.stage_b.train
    assert len(stage_a_train.X) == len(sparse_train)
    assert len(stage_b_train.X) == len(sparse_train) - 1
    assert sparse_date in set(stage_a_train.dates)
    assert sparse_date not in set(stage_b_train.dates)
    assert result.report.train.ranking_rows_dropped == 1


def test_exact_prebuilt_groups_are_accepted_but_mismatches_are_rejected(
    observations: JoinedObservationTable,
) -> None:
    safe_five = _safe_fold(observations, horizon=5)
    safe_ten = _safe_fold(observations, horizon=10)
    config = _config(max_folds=1)
    five_groups = RankingGroupBuilder(config).build(safe_five)
    ten_groups = RankingGroupBuilder(config).build(safe_ten)
    materializer = FoldDatasetMaterializer(config)

    accepted = materializer.materialize(safe_five, five_groups)

    assert accepted.ranking_groups.data_fingerprint == five_groups.data_fingerprint
    with pytest.raises(DataValidationError, match="do not exactly match"):
        materializer.materialize(safe_five, ten_groups)
    with pytest.raises(TypeError, match="FoldRankingGroups"):
        materializer.materialize(safe_five, object())  # type: ignore[arg-type]


def test_materialization_is_deterministic_and_transform_is_an_alias(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    materializer = FoldDatasetMaterializer(_config(max_folds=1))

    first = materializer.materialize(safe)
    second = materializer.transform(safe)

    assert first.data_fingerprint == second.data_fingerprint
    assert first.stage_b.dataset_fingerprint == second.stage_b.dataset_fingerprint


def test_materializer_detects_mutation_and_rejects_invalid_inputs(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations)
    safe.train.loc[0, "Trend"] = 999.0

    with pytest.raises(DataValidationError, match="mutated after validation"):
        FoldDatasetMaterializer(_config(max_folds=1)).materialize(safe)
    with pytest.raises(TypeError, match="DatasetBuilderConfig"):
        FoldDatasetMaterializer(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="LeakageSafeFold"):
        FoldDatasetMaterializer(_config()).materialize(pd.DataFrame())  # type: ignore[arg-type]


def test_materializer_rejects_unconfigured_horizon(
    observations: JoinedObservationTable,
) -> None:
    safe = _safe_fold(observations, horizon=10)

    with pytest.raises(DataValidationError, match="not configured"):
        FoldDatasetMaterializer(DatasetBuilderConfig(horizons=(5,))).materialize(
            safe
        )


def test_materialization_contracts_reject_inconsistent_accounting_or_identity(
    observations: JoinedObservationTable,
) -> None:
    result = FoldDatasetMaterializer(_config(max_folds=1)).materialize_with_report(
        _safe_fold(observations)
    )

    with pytest.raises(ValueError, match="row accounting"):
        replace(
            result.report.train,
            ranking_rows_dropped=result.report.train.ranking_rows_dropped + 1,
        )
    with pytest.raises(ValueError, match="identity"):
        FoldDatasetMaterializationResult(
            result.dataset,
            replace(result.report, result_fingerprint="0" * 64),
        )


def test_split_summary_requires_complete_weight_bounds() -> None:
    with pytest.raises(ValueError, match="forecasting weight bounds"):
        SplitMaterializationSummary(
            split_name="train",
            forecasting_rows=3,
            ranking_rows=3,
            ranking_groups=1,
            ranking_rows_dropped=0,
            forecasting_weight_min=0.5,
            forecasting_weight_max=None,
            ranking_weight_min=0.5,
            ranking_weight_max=1.0,
        )
