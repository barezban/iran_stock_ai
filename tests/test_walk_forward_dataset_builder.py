"""Tests for unified walk-forward dataset construction orchestration."""

from __future__ import annotations

import logging
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN
from config.paths import Paths
from src.core.exceptions import DataValidationError, DatasetBuildError
from src.dataset_builder import (
    DatasetBuilderConfig,
    FoldDatasetBuildReport,
    WalkForwardDatasetBuilder,
    WalkForwardDatasetBuildResult,
    FoldDatasetArtifactReader,
    PersistedWalkForwardDatasetBuildResult,
)
from src.features.base import FeatureSet
from src.targets import TargetConfig, TargetGenerator, UniverseTargetAssembler


@pytest.fixture(scope="module")
def universe_inputs() -> tuple[dict[str, FeatureSet], object]:
    dates = pd.date_range("2017-01-02", "2026-12-31", freq="B", name=DATE_COLUMN)
    target_config = TargetConfig(horizons=(5, 10), relevance_grade_count=8)
    target_sets = {}
    feature_sets: dict[str, FeatureSet] = {}
    progress = np.linspace(0.0, 1.0, len(dates))
    for offset, symbol in enumerate(("A", "B", "C")):
        close = pd.Series(
            100.0
            + (80.0 + 10.0 * offset) * progress
            + np.sin(np.arange(len(dates)) / (20.0 + offset)) * (offset + 1),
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
        target_sets[symbol] = TargetGenerator(target_config).generate(
            prices,
            symbol=symbol,
        )
        feature_frame = pd.DataFrame(
            {
                DATE_COLUMN: dates,
                "Trend": progress + float(offset),
                "Momentum": np.sin(np.arange(len(dates)) / 30.0 + offset),
            }
        )
        feature_set = FeatureSet(feature_frame, metadata={"symbol": symbol})
        feature_set.add_feature_group(
            "fixture",
            ["Trend", "Momentum"],
            owner_name="Fixture",
        )
        feature_sets[symbol] = feature_set
    targets = UniverseTargetAssembler(target_config).assemble(target_sets)
    return feature_sets, targets


def _config(**overrides: Any) -> DatasetBuilderConfig:
    values: dict[str, Any] = {
        "horizons": (5, 10),
        "initial_train_years": 2,
        "validation_years": 1,
        "test_years": 1,
        "step_years": 1,
        "minimum_ranking_group_size": 2,
        "recency_half_life_years": 3.0,
        "max_folds": 2,
    }
    values.update(overrides)
    return DatasetBuilderConfig(**values)


def test_coordinator_builds_every_horizon_and_fold_with_linked_audits(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    builder = WalkForwardDatasetBuilder(_config())

    result = builder.build_with_report(features, targets)  # type: ignore[arg-type]

    assert isinstance(result, WalkForwardDatasetBuildResult)
    assert isinstance(result.plans, MappingProxyType)
    assert isinstance(result.datasets, MappingProxyType)
    assert tuple(result.datasets) == (5, 10)
    assert result.report.horizons == (5, 10)
    assert result.report.total_folds == 4
    assert len(result.report.configuration_fingerprint) == 64
    assert result.data_fingerprint == result.report.result_fingerprint
    assert builder.last_report == result.report
    assert tuple(
        (report.horizon, report.fold_id) for report in result.report.folds
    ) == ((5, 0), (5, 1), (10, 0), (10, 1))
    for report in result.report.folds:
        assert report.leakage.result_fingerprint == report.ranking_groups.source_fingerprint
        assert report.leakage.result_fingerprint == report.materialization.source_fingerprint
        assert (
            report.ranking_groups.result_fingerprint
            == report.materialization.ranking_group_fingerprint
        )
        assert report.dataset_fingerprint == report.materialization.result_fingerprint


def test_persisted_coordinator_writes_and_releases_one_fold_at_a_time(
    universe_inputs: tuple[dict[str, FeatureSet], object],
    tmp_path,
) -> None:
    features, targets = universe_inputs
    builder = WalkForwardDatasetBuilder(
        _config(horizons=(5,), max_folds=1)
    )

    result = builder.build_and_persist_with_report(
        features,
        targets,  # type: ignore[arg-type]
        paths=Paths(project_root=tmp_path),
    )

    assert isinstance(result, PersistedWalkForwardDatasetBuildResult)
    assert tuple(result.artifacts) == (5,)
    assert len(result.artifacts[5]) == 1
    reference = result.artifacts[5][0]
    assert "datasets/walk_forward/horizon=5/fold=0" in reference.manifest_path
    loaded = FoldDatasetArtifactReader(Paths(project_root=tmp_path)).read(reference)
    assert loaded.data_fingerprint == result.report.folds[0].dataset_fingerprint
    assert loaded.fold.horizon == 5
    assert loaded.fold.fold_id == 0

    repeated = builder.build_and_persist_with_report(
        features,
        targets,  # type: ignore[arg-type]
        paths=Paths(project_root=tmp_path),
    )
    assert repeated.artifacts == result.artifacts


def test_materialized_datasets_match_plans_and_model_stage_contracts(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    result = WalkForwardDatasetBuilder(_config(max_folds=1)).build_with_report(
        features,
        targets,  # type: ignore[arg-type]
    )

    for horizon, datasets in result.datasets.items():
        assert len(datasets) == len(result.plans[horizon].folds) == 1
        dataset = datasets[0]
        assert dataset.fold.data_fingerprint == result.plans[horizon].folds[0].data_fingerprint
        assert len(dataset.stage_a) == 5
        assert dataset.stage_b.metadata.task == "ranking"
        assert dataset.ranking_groups.horizon == horizon
        assert all(
            value.metadata.task == "forecasting"
            for value in dataset.stage_a.values()
        )


def test_build_and_transform_return_immutable_horizon_mappings(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    builder = WalkForwardDatasetBuilder(_config(horizons=(5,), max_folds=1))

    built = builder.build(features, targets)  # type: ignore[arg-type]
    transformed = builder.transform(features, targets)  # type: ignore[arg-type]

    assert isinstance(built, MappingProxyType)
    assert tuple(built) == (5,)
    assert (
        built[5][0].data_fingerprint
        == transformed[5][0].data_fingerprint
    )
    with pytest.raises(TypeError):
        built[5] = ()  # type: ignore[index]


def test_result_horizon_accessor_is_typed_and_validated(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    result = WalkForwardDatasetBuilder(_config(max_folds=1)).build_with_report(
        features,
        targets,  # type: ignore[arg-type]
    )

    assert result.for_horizon(5) == result.datasets[5]
    with pytest.raises(ValueError, match="absent"):
        result.for_horizon(20)
    with pytest.raises(TypeError, match="integer"):
        result.for_horizon(True)  # type: ignore[arg-type]


def test_fold_failure_is_wrapped_with_stage_horizon_and_fold_context(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    builder = WalkForwardDatasetBuilder(
        _config(minimum_ranking_group_size=4, max_folds=1)
    )

    with pytest.raises(
        DatasetBuildError,
        match=r"ranking_groups.*horizon=5, fold=0",
    ) as captured:
        builder.build(features, targets)  # type: ignore[arg-type]

    assert isinstance(captured.value.__cause__, DataValidationError)
    assert builder.last_report is None


def test_pre_fold_join_validation_errors_remain_specific(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    incomplete = dict(features)
    incomplete.pop("C")

    with pytest.raises(DataValidationError, match="symbol universes"):
        WalkForwardDatasetBuilder(_config(max_folds=1)).build(
            incomplete,
            targets,  # type: ignore[arg-type]
        )


def test_report_contract_rejects_disconnected_component_lineage(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    result = WalkForwardDatasetBuilder(_config(max_folds=1)).build_with_report(
        features,
        targets,  # type: ignore[arg-type]
    )
    fold_report = result.report.folds[0]
    disconnected_ranking = replace(
        fold_report.ranking_groups,
        source_fingerprint="0" * 64,
    )

    with pytest.raises(ValueError, match="disconnected"):
        FoldDatasetBuildReport(
            fold_id=fold_report.fold_id,
            horizon=fold_report.horizon,
            leakage=fold_report.leakage,
            ranking_groups=disconnected_ranking,
            materialization=fold_report.materialization,
            dataset_fingerprint=fold_report.dataset_fingerprint,
        )


def test_result_contract_rejects_inconsistent_top_level_identity(
    universe_inputs: tuple[dict[str, FeatureSet], object],
) -> None:
    features, targets = universe_inputs
    result = WalkForwardDatasetBuilder(_config(max_folds=1)).build_with_report(
        features,
        targets,  # type: ignore[arg-type]
    )
    corrupted_report = replace(result.report, result_fingerprint="0" * 64)

    with pytest.raises(ValueError, match="fingerprint is inconsistent"):
        WalkForwardDatasetBuildResult(
            plans=result.plans,
            datasets=result.datasets,
            report=corrupted_report,
        )


def test_coordinator_rejects_invalid_constructor_inputs() -> None:
    with pytest.raises(TypeError, match="DatasetBuilderConfig"):
        WalkForwardDatasetBuilder(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="logging.Logger"):
        WalkForwardDatasetBuilder(_config(), logger=object())  # type: ignore[arg-type]

    logger = logging.getLogger("test.dataset_builder")
    assert WalkForwardDatasetBuilder(_config(), logger=logger).logger is logger
