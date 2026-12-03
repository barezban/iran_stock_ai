"""Integration tests for persisted, fold-safe supervised feature selection."""

from __future__ import annotations

from threading import Barrier, Lock, get_ident
from types import SimpleNamespace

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
from src.core import ArtifactReference, ArtifactStage, StockData
from src.features.artifact_io import FeatureDataWriter
from src.features.base import FeatureSet
from src.features.cross_sectional_artifact import CrossSectionalArtifactWriter
from src.feature_selection import (
    SupervisedFeatureSelectionCoordinator as ExplicitSupervisedCoordinator,
    SupervisedFeatureSelectorConfig,
    SupervisedSelectionCoordinatorConfig,
    PreparedFoldSelectionData,
    SelectionSamplingConfig,
    TwoStageFeatureSelectionCoordinator,
    UnsupervisedFeatureSelectionConfig,
    UnsupervisedFeatureSelectionCoordinator,
    UnsupervisedSelectionCoordinatorConfig,
)
from src.preprocessing import ProcessedDataWriter
from src.targets import (
    PartitionedTargetDatasetWriter,
    PartitionedTargetWriterConfig,
    TargetConfig,
    TargetDatasetReference,
    TargetGenerator,
    TargetNameSchema,
    TARGET_RELEVANCE_GRADE,
    UniverseTargetAssembler,
)
from src.validation import FeatureTargetJoinReport, WalkForwardFold, WalkForwardPlan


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


def _prepared_stub() -> PreparedFoldSelectionData:
    """Build a valid, in-memory fold contract for scheduler-only tests."""
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    fold = WalkForwardFold(
        fold_id=0,
        horizon=2,
        train_dates=dates[:3],
        validation_dates=dates[3:5],
        test_dates=dates[5:],
    )
    schema = TargetNameSchema(TargetConfig(horizons=(2,)))
    training = pd.DataFrame(
        {
            schema.date: dates[:3],
            schema.symbol: ("A", "A", "A"),
            schema.horizon: (2, 2, 2),
            schema.entry_date: dates[:3],
            schema.entry_price: (100.0, 101.0, 102.0),
            schema.label_end_date: dates[:3],
            schema.label_available: (True, True, True),
            "Signal": (0.1, 0.2, 0.3),
            "Target_MaxReturn": (0.1, 0.2, 0.3),
            "Target_MaxDrawdown": (0.03, 0.02, 0.01),
            "Target_TimeToPeak": (1.0, 2.0, 1.0),
            "Target_ReturnAtLeast10Pct": (0, 1, 1),
            "Target_DrawdownAtMost5Pct": (1, 1, 0),
            "Target_Relevance": (0.2, 0.3, 0.4),
            TARGET_RELEVANCE_GRADE: (0, 1, 2),
        }
    )
    feature_reference = ArtifactReference(
        artifact_id="1" * 64,
        stage=ArtifactStage.FEATURES,
        name="features",
        manifest_path="features/manifest.json",
        manifest_sha256="2" * 64,
        schema_version="1",
    )
    candidate_reference = ArtifactReference(
        artifact_id="3" * 64,
        stage=ArtifactStage.FEATURES,
        name="candidates",
        manifest_path="feature_selection/manifest.json",
        manifest_sha256="4" * 64,
        schema_version="1",
    )
    target_reference = TargetDatasetReference(
        dataset_id="5" * 64,
        dataset_name="targets",
        manifest_path="targets/manifest.json",
        manifest_sha256="6" * 64,
        schema_version="1",
        data_fingerprint="7" * 64,
    )
    join_report = FeatureTargetJoinReport(
        feature_rows=3,
        target_rows=3,
        joined_rows=3,
        feature_count=1,
        symbols=("A",),
        horizons=(2,),
        unmatched_target_keys=0,
        unused_feature_keys=0,
        rows_with_missing_features=0,
        feature_fingerprint="8" * 64,
        target_fingerprint="9" * 64,
        data_fingerprint="a" * 64,
    )
    return PreparedFoldSelectionData(
        fold=fold,
        training=training,
        candidate_features=("Signal",),
        feature_reference=feature_reference,
        candidate_reference=candidate_reference,
        target_reference=target_reference,
        target_schema=schema,
        join_report=join_report,
        validation_start=dates[3],
        purged_overlapping_labels=0,
    )


@pytest.mark.parametrize(
    ("target_name", "expected_task"),
    [
        ("Target_MaxReturn", "regression"),
        ("Target_PrePeakDrawdown", "regression"),
        ("Target_MaxAdverseExcursion", "regression"),
        ("Target_TimeToPeak", "regression"),
        ("Target_ReturnAtLeast10Pct", "classification"),
        ("Target_MaxAdverseExcursionAtMost5Pct", "classification"),
        ("Target_Relevance", "ranking"),
    ],
)
def test_prediction_task_routes_every_schema_v2_target(
    target_name: str,
    expected_task: str,
) -> None:
    schema = TargetNameSchema(
        TargetConfig(horizons=(2,), schema_version="2")
    )

    assert (
        ExplicitSupervisedCoordinator._prediction_task(schema, 2, target_name)
        == expected_task
    )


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
            sampling=SelectionSamplingConfig(maximum_rows=15, time_bins=5),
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
    assert final.report.eligible_training_rows > final.report.training_rows
    assert final.report.training_rows == 15
    assert final.report.sampling_strategy == "date_balanced"
    assert len(final.report.sample_fingerprint) == 64
    assert final_schema.training_provenance.metadata[
        "selection_sampling_strategy"
    ] == "date_balanced"
    assert final_schema.training_provenance.metadata["selection_sampling_rows"] == 15
    assert final.write_result.manifest.source_artifacts == (
        cross.reference,
        candidate_schema.reference,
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
    assert result.selection.statistics["SHAPSelector"]["model_reused"] is True
    assert result.selection.statistics["XGBoostImportanceSelector"][
        "ranking_groups"
    ] > 0
    assert TARGET_RELEVANCE_GRADE not in result.selection.selected_features


def test_two_stage_coordinator_prepares_each_fold_once_for_all_targets(
    tmp_path, monkeypatch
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
    unsupervised = UnsupervisedFeatureSelectionCoordinator(
        paths,
        config=UnsupervisedSelectionCoordinatorConfig(
            selector=UnsupervisedFeatureSelectionConfig(
                selector_order=("missing", "constant"), verbose=False
            ),
            code_version="prepared-fold-unsupervised-test",
        ),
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
    supervised = ExplicitSupervisedCoordinator(
        paths,
        config=SupervisedSelectionCoordinatorConfig(
            target_dataset_name="selection_targets",
            selector=selector,
            code_version="prepared-fold-supervised-test",
        ),
    )
    target_reference = supervised.target_reader.reference(
        target_written.manifest_path
    )

    preparation_ids: list[int] = []
    worker_ids: set[int] = set()
    worker_barrier = Barrier(3)
    worker_lock = Lock()
    prepare_calls = 0
    feature_reads = 0
    target_reads = 0
    original_prepare = supervised.prepare
    original_fit_prepared = supervised._fit_prepared
    from src.features import VerifiedFeaturePanel
    original_feature_read = VerifiedFeaturePanel.read_feature_set
    original_target_read = supervised.target_reader.read_reference

    def tracked_prepare(*args, **kwargs):
        nonlocal prepare_calls
        prepare_calls += 1
        return original_prepare(*args, **kwargs)

    def tracked_fit_prepared(prepared, *args, **kwargs):
        with worker_lock:
            preparation_ids.append(id(prepared))
            worker_ids.add(get_ident())
        worker_barrier.wait(timeout=10)
        return original_fit_prepared(prepared, *args, **kwargs)

    def tracked_feature_read(panel, dates, columns=None):
        nonlocal feature_reads
        assert dates.equals(fold.train_dates)
        if columns is not None:
            feature_reads += 1
        return original_feature_read(panel, dates, columns)

    def tracked_target_read(*args, **kwargs):
        nonlocal target_reads
        target_reads += 1
        return original_target_read(*args, **kwargs)

    monkeypatch.setattr(supervised, "prepare", tracked_prepare)
    monkeypatch.setattr(supervised, "_fit_prepared", tracked_fit_prepared)
    monkeypatch.setattr(VerifiedFeaturePanel, "read_feature_set", tracked_feature_read)
    monkeypatch.setattr(supervised.target_reader, "read_reference", tracked_target_read)

    events = []
    progress = SimpleNamespace(report=events.append)
    result = TwoStageFeatureSelectionCoordinator(
        paths,
        progress=progress,
        unsupervised=unsupervised,
        supervised=supervised,
        target_reader=supervised.target_reader,
    ).run(
        plans=(WalkForwardPlan(horizon=2, folds=(fold,)),),
        target_names=(
            "Target_MaxReturn",
            "Target_MaxDrawdown",
            "Target_TimeToPeak",
        ),
        feature_reference=cross.reference,
        target_reference=target_reference,
    )

    assert result.run_reference is not None
    from src.core.run_manifest import RunManifestStore
    import json
    store = RunManifestStore(paths.data_dir, paths.feature_data_dir / "selected_features" / "runs")
    saved_run = store.read(result.run_reference)
    assert saved_run.workflow == "feature_selection"
    assert saved_run.stages[-1].outputs.keys() == {
        json.dumps(key, separators=(",", ":")) for key in result.supervised
    }
    assert {output.reference["artifact_id"] for output in saved_run.stages[-1].outputs.values()} == {
        value.write_result.schema.reference.artifact_id for value in result.supervised.values()
    }
    assert store.publish(saved_run) == result.run_reference
    from src.feature_selection import SupervisedSelectionArtifactReader
    from src.core.run_manifest import RunStage
    from dataclasses import replace
    schema_reader = SupervisedSelectionArtifactReader(paths)
    expected_refs = tuple(value.write_result.schema.reference for _, value in sorted(result.supervised.items()))
    assert schema_reader.completed_references() == expected_refs
    # A smaller new run must not inherit the other per-key latest schemas.
    only_key, only_output = next(iter(saved_run.stages[-1].outputs.items()))
    subset = replace(saved_run,
        stages=(*saved_run.stages[:-1], RunStage("supervised_selection", {only_key: only_output})),
        details={"schema_keys_json": json.dumps([json.loads(only_key)]), "schema_count": "1"})
    subset_ref = store.publish(subset)
    assert len(schema_reader.latest_all()) == 3
    assert len(schema_reader.completed_references()) == 1
    assert schema_reader.completed_references(result.run_reference) == expected_refs
    incomplete = replace(subset, details=dict(saved_run.details))
    incomplete_ref = store.publish(incomplete)
    from src.core.exceptions import ArtifactContractError
    with pytest.raises(ArtifactContractError, match="coverage"):
        schema_reader.completed_references(incomplete_ref)
    store.publish(saved_run)
    # A broken publication must not replace the completed collection pointer.
    pointer = store.root / "feature_selection" / "LATEST_COMPLETED.json"
    previous = pointer.read_bytes()
    def reject_outputs(manifest):
        raise RuntimeError("checksum verification failed")
    monkeypatch.setattr(store, "_verify_outputs", reject_outputs)
    with pytest.raises(RuntimeError, match="checksum verification"):
        store.publish(saved_run)
    assert pointer.read_bytes() == previous
    assert len(result.supervised) == 3
    assert tuple(key[0] for key in result.supervised) == (
        "Target_MaxReturn",
        "Target_MaxDrawdown",
        "Target_TimeToPeak",
    )
    assert prepare_calls == 1
    assert len(set(preparation_ids)) == 1
    assert len(worker_ids) == 3
    assert feature_reads == 1
    assert target_reads == 1
    from src.utils.progress import ProgressStatus
    overall = [event for event in events if event.task_id == "schemas"]
    assert overall[-1].status is ProgressStatus.COMPLETED
    assert overall[-1].completed == overall[-1].total == 3
    assert [e.completed for e in overall] == sorted(e.completed for e in overall)
    assert len({e.run_id for e in events}) == 1
    for target in result.supervised:
        target_events = [e for e in events if e.target == target[0]]
        operations = [e.operation for e in target_events]
        for method in ("mutual_information", "xgboost", "shap", "ensemble"):
            assert f"supervised: {method}" in operations
        assert operations.index("persisting supervised schema") < operations.index("schema published")
        assert target_events[-1].status is ProgressStatus.COMPLETED


def test_controlled_parallelism_defaults_to_three_targets_and_two_tree_threads(
    tmp_path,
) -> None:
    config = SupervisedSelectionCoordinatorConfig()

    assert config.max_parallel_target_fits == 3
    assert config.selector.xgb_n_jobs == 2

    coordinator = ExplicitSupervisedCoordinator(Paths(project_root=tmp_path), config=config)
    prepared = _prepared_stub()
    barrier = Barrier(3)
    lock = Lock()
    worker_ids: set[int] = set()
    prepared_ids: set[int] = set()

    def fake_fit(shared, *, target_name, selection_name=None):
        del selection_name
        with lock:
            worker_ids.add(get_ident())
            prepared_ids.add(id(shared))
        barrier.wait(timeout=5)
        return SimpleNamespace(report=target_name)

    coordinator._fit_prepared = fake_fit
    names = (
        "Target_TimeToPeak",
        "Target_MaxReturn",
        "Target_MaxDrawdown",
    )

    results = coordinator.run_prepared_many(prepared, target_names=names)

    assert tuple(results) == names
    assert tuple(result.report for result in results.values()) == names
    assert len(worker_ids) == 3
    assert prepared_ids == {id(prepared)}
    assert coordinator.last_report == names[-1]


def test_controlled_parallelism_can_be_disabled_for_serial_execution(tmp_path) -> None:
    config = SupervisedSelectionCoordinatorConfig(
        selector=SupervisedFeatureSelectorConfig(xgb_n_jobs=-1),
        max_parallel_target_fits=1,
    )
    coordinator = ExplicitSupervisedCoordinator(Paths(project_root=tmp_path), config=config)
    prepared = _prepared_stub()
    worker_ids: list[int] = []

    def fake_fit(shared, *, target_name, selection_name=None):
        del shared, selection_name
        worker_ids.append(get_ident())
        return SimpleNamespace(report=target_name)

    coordinator._fit_prepared = fake_fit
    names = ("Target_MaxReturn", "Target_MaxDrawdown")

    results = coordinator.run_prepared_many(prepared, target_names=names)

    assert tuple(results) == names
    assert worker_ids == [get_ident(), get_ident()]


def test_parallel_target_fits_reject_unbounded_tree_threads() -> None:
    with pytest.raises(ValueError, match="bounded selector xgb_n_jobs"):
        SupervisedSelectionCoordinatorConfig(
            selector=SupervisedFeatureSelectorConfig(xgb_n_jobs=-1),
            max_parallel_target_fits=2,
        )


@pytest.mark.parametrize("workers", (0, -1, True, 1.5))
def test_parallel_target_fit_count_must_be_a_positive_integer(workers) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        SupervisedSelectionCoordinatorConfig(max_parallel_target_fits=workers)


def test_parallel_target_fit_failure_propagates_and_skips_pending_work(tmp_path) -> None:
    coordinator = ExplicitSupervisedCoordinator(
        Paths(project_root=tmp_path),
        config=SupervisedSelectionCoordinatorConfig(max_parallel_target_fits=2),
    )
    prepared = _prepared_stub()
    started: list[str] = []
    lock = Lock()

    def fake_fit(shared, *, target_name, selection_name=None):
        del shared, selection_name
        with lock:
            started.append(target_name)
        if target_name == "Target_MaxReturn":
            raise RuntimeError("selection failed")
        return SimpleNamespace(report=target_name)

    coordinator._fit_prepared = fake_fit
    names = tuple(prepared.target_schema.all_target_columns)

    with pytest.raises(RuntimeError, match="selection failed"):
        coordinator.run_prepared_many(prepared, target_names=names)

    assert "Target_MaxReturn" in started
    assert len(started) < len(names)
