"""Integration tests for persisted, fold-safe supervised feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    TARGET_RELEVANCE,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from config.paths import Paths
from src.core import StockData
from src.features.artifact_io import FeatureDataWriter
from src.features.base import FeatureSet
from src.features.cross_sectional_artifact import CrossSectionalArtifactWriter
from src.features.feature_selector import FeatureSelectorConfig
from src.features.supervised_selection import (
    SupervisedFeatureSelectionConfig,
    SupervisedFeatureSelectionCoordinator,
)
from src.features.selection import (
    SupervisedFeatureSelectionCoordinator as ExplicitSupervisedCoordinator,
    SupervisedFeatureSelectorConfig,
    SupervisedSelectionCoordinatorConfig,
    UnsupervisedFeatureSelectionConfig,
    UnsupervisedFeatureSelectionCoordinator,
    UnsupervisedSelectionCoordinatorConfig,
)
from src.dataset_builder.selected_feature_input import SelectedFeatureInputLoader
from src.preprocessing import ProcessedDataWriter
from src.targets import (
    PartitionedTargetDatasetWriter,
    PartitionedTargetWriterConfig,
    TargetConfig,
    TargetGenerator,
    TARGET_RELEVANCE_GRADE,
    UniverseTargetAssembler,
)
from src.validation import WalkForwardFold


def _stock_frame(dates: pd.DatetimeIndex, offset: float) -> pd.DataFrame:
    phase = np.linspace(0.0, 5.0, len(dates))
    close = 100.0 + offset + np.arange(len(dates)) * 0.25 + np.sin(phase) * 3.0
    open_ = close + np.cos(phase) * 0.4
    return pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: [f"1403/01/{index + 1:02d}" for index in range(len(dates))],
            WEEKDAY_COLUMN: dates.day_name(),
            VALUE: 1_000_000.0 + np.arange(len(dates)) * 100.0,
            VOLUME: 10_000.0 + np.arange(len(dates)) * (10.0 + offset),
            OPEN: open_,
            HIGH: np.maximum(open_, close) + 1.0 + offset * 0.01,
            LOW: np.minimum(open_, close) - 1.0,
            CLOSE: close,
            FINAL: close,
        }
    )


def _publish_inputs(paths: Paths, dates: pd.DatetimeIndex):
    target_config = TargetConfig(horizons=(2,), relevance_grade_count=8)
    processed_writer = ProcessedDataWriter(paths)
    feature_writer = FeatureDataWriter(paths)
    feature_references = []
    panel_frames = []
    target_sets = {}
    for offset, symbol in enumerate(("A", "B", "C")):
        frame = _stock_frame(dates, float(offset))
        stock = StockData(symbol, frame)
        processed = processed_writer.write(
            stock,
            configuration_fingerprint="a" * 64,
            code_version="preprocessing-test",
        ).reference
        feature_frame = frame.copy(deep=True)
        feature_frame["Signal"] = (
            feature_frame[CLOSE].pct_change().fillna(0.0) + offset * 0.001
        )
        feature_frame["Noise"] = np.cos(np.arange(len(frame)) + offset)
        per_symbol = FeatureSet(
            feature_frame,
            metadata={"source_columns": tuple(frame.columns)},
        )
        per_symbol.add_feature_group(
            "fixture", ["Signal", "Noise"], owner_name="Fixture"
        )
        feature_references.append(
            feature_writer.write(
                symbol,
                per_symbol,
                source_reference=processed,
                configuration_fingerprint="b" * 64,
                code_version="features-test",
            ).reference
        )
        panel = feature_frame.loc[:, [DATE_COLUMN, "Signal", "Noise"]].copy()
        panel.insert(1, "Symbol", symbol)
        panel_frames.append(panel)
        target_sets[symbol] = TargetGenerator(target_config).generate(
            frame.set_index(DATE_COLUMN), symbol=symbol
        )

    panel_set = FeatureSet(
        pd.concat(panel_frames, ignore_index=True).sort_values(
            [DATE_COLUMN, "Symbol"], kind="stable", ignore_index=True
        ),
        metadata={"source_columns": (DATE_COLUMN, "Symbol")},
    )
    panel_set.add_feature_group("fixture", ["Signal", "Noise"], owner_name="Fixture")
    cross = CrossSectionalArtifactWriter(paths).write(
        panel_set,
        source_references=tuple(feature_references),
        configuration_fingerprint="c" * 64,
        code_version="cross-test",
        date_column=DATE_COLUMN,
        symbol_column="Symbol",
    )
    targets = UniverseTargetAssembler(target_config).assemble(target_sets)
    target_written = PartitionedTargetDatasetWriter(
        paths,
        config=PartitionedTargetWriterConfig(
            dataset_name="selection_targets",
            partition_by=("Horizon",),
        ),
    ).write(targets)
    return cross, target_written


def test_coordinator_fits_only_available_purged_training_rows_and_persists_lineage(
    tmp_path,
) -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("shap")
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    cross, target_written = _publish_inputs(paths, dates)
    fold = WalkForwardFold(
        fold_id=0,
        horizon=2,
        train_dates=dates[:25],
        validation_dates=dates[25:30],
        test_dates=dates[30:35],
    )
    selector = FeatureSelectorConfig(
        selector_order=("mutual_information", "xgboost", "shap", "ensemble"),
        mutual_information_top_k=2,
        xgb_importance_top_k=2,
        shap_top_k=2,
        ensemble_top_k=1,
        ensemble_min_score=0.0,
        xgb_n_estimators=2,
        xgb_max_depth=1,
        xgb_n_jobs=1,
        shap_sample_size=50,
        verbose=False,
    )
    coordinator = SupervisedFeatureSelectionCoordinator(
        paths,
        config=SupervisedFeatureSelectionConfig(
            target_dataset_name="selection_targets",
            selector=selector,
            code_version="selection-test",
        ),
    )

    result = coordinator.run(fold=fold, target_name="Target_MaxReturn")

    provenance = result.selection.training_provenance
    assert provenance is not None
    assert provenance.partition == "train"
    assert provenance.metadata["target_name"] == "Target_MaxReturn"
    assert provenance.metadata["horizon"] == 2
    assert result.report.training_end < fold.validation_dates[0]
    assert result.report.feature_reference == cross.reference
    assert result.report.target_reference.dataset_id == target_written.manifest.dataset_id
    assert result.write_result.schema.target_reference == result.report.target_reference
    assert result.write_result.manifest.source_artifacts == (cross.reference,)
    assert result.write_result.schema.selection_name == "Target_MaxReturn_h2_fold0"
    assert result.selection.selection_history == [
        "MutualInformationSelector",
        "XGBoostImportanceSelector",
        "SHAPSelector",
        "EnsembleFeatureSelector",
    ]
    assert len(result.selection.selected_features) == 1


def test_explicit_stages_persist_candidate_and_target_specific_lineage(tmp_path) -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("shap")
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    cross, target_written = _publish_inputs(paths, dates)
    fold = WalkForwardFold(
        fold_id=0,
        horizon=2,
        train_dates=dates[:25],
        validation_dates=dates[25:30],
        test_dates=dates[30:35],
    )
    candidates = UnsupervisedFeatureSelectionCoordinator(
        paths,
        config=UnsupervisedSelectionCoordinatorConfig(
            selector=UnsupervisedFeatureSelectionConfig(
                selector_order=("missing", "constant", "correlation"),
                verbose=False,
            ),
            code_version="unsupervised-test",
        ),
    ).run(
        training_dates=fold.train_dates,
        feature_reference=cross.reference,
        training_id="shared-training-window",
    )
    selector = SupervisedFeatureSelectorConfig(
        mutual_information_top_k=2,
        xgb_importance_top_k=2,
        shap_top_k=2,
        ensemble_top_k=1,
        ensemble_min_score=0.0,
        xgb_n_estimators=2,
        xgb_max_depth=1,
        xgb_n_jobs=1,
        shap_sample_size=50,
        verbose=False,
    )
    final = ExplicitSupervisedCoordinator(
        paths,
        config=SupervisedSelectionCoordinatorConfig(
            target_dataset_name="selection_targets",
            selector=selector,
            code_version="supervised-test",
        ),
    ).run(
        fold=fold,
        target_name="Target_MaxReturn",
        candidate_reference=candidates.write_result.schema.reference,
    )

    candidate_schema = candidates.write_result.schema
    final_schema = final.write_result.schema
    assert candidate_schema.training_provenance.target_fingerprint == ""
    assert candidate_schema.source_feature_reference == cross.reference
    assert final_schema.candidate_reference == candidate_schema.reference
    assert final_schema.source_feature_reference == cross.reference
    assert final_schema.target_reference.dataset_id == target_written.manifest.dataset_id
    assert final.write_result.manifest.source_artifacts == (
        cross.reference,
        candidate_schema.reference,
    )
    projected = SelectedFeatureInputLoader(paths).load(final_schema.reference)
    assert projected.selection.reference == final_schema.reference
    assert all(
        value.feature_columns == list(final_schema.selected_features)
        for value in projected.features.values()
    )


def test_relevance_selection_uses_daily_ranker_groups_and_persists_contract(
    tmp_path,
) -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("shap")
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    cross, target_written = _publish_inputs(paths, dates)
    fold = WalkForwardFold(
        fold_id=0,
        horizon=2,
        train_dates=dates[:25],
        validation_dates=dates[25:30],
        test_dates=dates[30:35],
    )
    candidates = UnsupervisedFeatureSelectionCoordinator(
        paths,
        config=UnsupervisedSelectionCoordinatorConfig(
            selector=UnsupervisedFeatureSelectionConfig(
                selector_order=("missing", "constant"), verbose=False
            ),
            code_version="unsupervised-ranking-test",
        ),
    ).run(training_dates=fold.train_dates, feature_reference=cross.reference)
    selector = SupervisedFeatureSelectorConfig(
        mutual_information_top_k=2,
        xgb_importance_top_k=2,
        shap_top_k=2,
        ensemble_top_k=1,
        ensemble_min_score=0.0,
        xgb_n_estimators=2,
        xgb_max_depth=1,
        xgb_n_jobs=1,
        shap_sample_size=100,
        verbose=False,
    )

    result = ExplicitSupervisedCoordinator(
        paths,
        config=SupervisedSelectionCoordinatorConfig(
            target_dataset_name="selection_targets",
            selector=selector,
            code_version="supervised-ranking-test",
        ),
    ).run(
        fold=fold,
        target_name=TARGET_RELEVANCE,
        candidate_reference=candidates.write_result.schema.reference,
    )

    provenance = result.selection.training_provenance
    assert provenance is not None
    assert result.report.prediction_task == "ranking"
    assert result.write_result.schema.prediction_task == "ranking"
    assert result.write_result.schema.target_reference.dataset_id == (
        target_written.manifest.dataset_id
    )
    assert len(provenance.metadata["ranking_target_fingerprint"]) == 64
    assert len(provenance.metadata["ranking_group_fingerprint"]) == 64
    assert provenance.metadata["minimum_ranking_group_size"] == 2
    assert result.selection.statistics["MutualInformationSelector"]["task"] == (
        "regression"
    )
    assert result.selection.statistics["XGBoostImportanceSelector"]["task"] == (
        "ranking"
    )
    assert result.selection.statistics["SHAPSelector"]["task"] == "ranking"
    assert result.selection.statistics["XGBoostImportanceSelector"][
        "ranking_groups"
    ] > 0
    assert TARGET_RELEVANCE_GRADE not in result.selection.selected_features
