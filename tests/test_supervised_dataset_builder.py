"""End-to-end tests for target/horizon/fold-specific dataset construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from dataclasses import replace
from types import SimpleNamespace
from src.utils.progress import ProgressStatus, NullProgressReporter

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
from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint
from src.feature_selection.sampling import SelectionSamplingConfig, DeterministicTrainingSampler
from src.core.exceptions import DatasetBuildError
from src.dataset_builder import (
    DatasetBuilderConfig,
    LeakageGuard,
    ModelDatasetArtifactReader,
    ModelDatasetKey,
    SupervisedWalkForwardDatasetBuilder,
)
from src.features.artifact_io import FeatureDataWriter
from src.features.base import FeatureSet
from src.features.cross_sectional_artifact import CrossSectionalArtifactWriter, CrossSectionalArtifactWriterConfig
from src.feature_selection.feature_selector import (
    FeatureSelectionPipeline,
    SelectionFitContext,
    SelectionResult,
)
from src.feature_selection import (
    SupervisedFeatureSelectionPipeline,
    SupervisedFeatureSelectorConfig,
    SupervisedSelectionArtifactWriter,
    UnsupervisedFeatureSelectionConfig,
    UnsupervisedFeatureSelectionCoordinator,
    UnsupervisedSelectionCoordinatorConfig,
)
from src.models import (
    ModelDatasetInputLoader,
    ModelFamily,
    ModelTargetRouter,
)
from src.preprocessing import ProcessedDataWriter
from src.targets import (
    PartitionedTargetDatasetReader,
    PartitionedTargetDatasetWriter,
    PartitionedTargetWriterConfig,
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetGenerator,
    TargetNameSchema,
    UniverseTargetAssembler,
)
from src.validation import FeatureTargetJoiner, WalkForwardFold


def _stock_frame(dates: pd.DatetimeIndex, offset: float) -> pd.DataFrame:
    phase = np.linspace(0.0, 8.0, len(dates))
    close = 100.0 + offset + np.arange(len(dates)) * 0.2 + np.sin(phase + offset) * 3.0
    open_ = close + np.cos(phase + offset) * 0.3
    return pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: [f"1403/01/{index + 1:02d}" for index in range(len(dates))],
            WEEKDAY_COLUMN: dates.day_name(),
            VALUE: 1_000_000.0 + np.arange(len(dates)) * 100.0,
            VOLUME: 10_000.0 + np.arange(len(dates)) * (10.0 + offset),
            OPEN: open_,
            HIGH: np.maximum(open_, close) + 1.0,
            LOW: np.minimum(open_, close) - 1.0,
            CLOSE: close,
            FINAL: close,
        }
    )


def _publish_market(paths: Paths, dates: pd.DatetimeIndex, *, version="2"):
    target_config = TargetConfig(horizons=(2,), relevance_grade_count=8)
    processed_writer = ProcessedDataWriter(paths)
    feature_writer = FeatureDataWriter(paths)
    feature_references = []
    panel_frames = []
    target_sets = {}
    for offset, symbol in enumerate(("A", "B", "C")):
        frame = _stock_frame(dates, float(offset))
        processed = processed_writer.write(
            StockData(symbol, frame),
            configuration_fingerprint="a" * 64,
            code_version="processed-test",
        ).reference
        featured = frame.copy(deep=True)
        featured["Signal"] = featured[CLOSE].pct_change().fillna(0.0) + offset * 0.001
        featured["Noise"] = np.cos(np.arange(len(frame)) * 0.7 + offset)
        feature_set = FeatureSet(featured, metadata={"source_columns": tuple(frame.columns)})
        feature_set.add_feature_group("fixture", ["Signal", "Noise"], owner_name="Fixture")
        feature_references.append(
            feature_writer.write(
                symbol,
                feature_set,
                source_reference=processed,
                configuration_fingerprint="b" * 64,
                code_version="features-test",
            ).reference
        )
        panel = featured.loc[:, [DATE_COLUMN, "Signal", "Noise"]].copy()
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
    cross = CrossSectionalArtifactWriter(paths, config=CrossSectionalArtifactWriterConfig(
        format_version=version, row_group_size=10,
    )).write(
        panel_set,
        source_references=tuple(feature_references),
        configuration_fingerprint="c" * 64,
        code_version="cross-test",
        date_column=DATE_COLUMN,
        symbol_column="Symbol",
    )
    targets = UniverseTargetAssembler(target_config).assemble(target_sets)
    PartitionedTargetDatasetWriter(
        paths,
        config=PartitionedTargetWriterConfig(
            dataset_name="model_targets", partition_by=("Horizon",)
        ),
    ).write(targets)
    target_reference = PartitionedTargetDatasetReader(paths).latest_reference(
        "model_targets"
    )
    return cross, targets, target_reference


def _publish_all_selection_schemas(
    paths: Paths,
    dates: pd.DatetimeIndex,
    cross,
    targets,
    target_reference,
    sample=False,
):
    fold = WalkForwardFold(
        fold_id=0,
        horizon=2,
        train_dates=dates[:28],
        validation_dates=dates[28:35],
        test_dates=dates[35:42],
    )
    candidate_result = UnsupervisedFeatureSelectionCoordinator(
        paths,
        config=UnsupervisedSelectionCoordinatorConfig(
            selector=UnsupervisedFeatureSelectionConfig(
                selector_order=("missing", "constant"), verbose=False
            ),
            code_version="candidate-test",
        ),
    ).run(training_dates=fold.train_dates, feature_reference=cross.reference)
    candidate = candidate_result.write_result.schema
    candidate_config = DatasetBuilderConfig(
        horizons=(2,),
        feature_columns=candidate.selected_features,
        recency_half_life_years=None,
    )
    feature_set = candidate_result.write_result.schema.source_feature_reference
    from src.features.cross_sectional_artifact import CrossSectionalArtifactReader

    observations = FeatureTargetJoiner(candidate_config).join(
        CrossSectionalArtifactReader(paths).read(feature_set), targets
    )
    safe = LeakageGuard(candidate_config).apply(observations, fold)
    X = safe.train.loc[:, candidate.selected_features]
    writer = SupervisedSelectionArtifactWriter(paths)
    references = []
    schema = TargetNameSchema(targets.config)
    classification = set(schema.for_horizon(2).classification)
    for index, target_name in enumerate(schema.all_target_columns):
        task = (
            "ranking"
            if target_name == TARGET_RELEVANCE
            else "classification"
            if target_name in classification
            else "regression"
        )
        training = safe.train
        sample_metadata = {}
        relevance_grade = None
        qid = None
        if task == "ranking":
            sizes = training.groupby(DATE_COLUMN, sort=False)["Symbol"].transform(
                "size"
            )
            training = training.loc[sizes >= 2].reset_index(drop=True)
        if sample and task != "classification":
            policy = SelectionSamplingConfig(maximum_rows=15, random_state=18, time_bins=4)
            sampled = DeterministicTrainingSampler(policy).sample(
                training, task=task, date_column="Date", symbol_column="Symbol", target_column=target_name
            )
            training = sampled.frame
            sample_metadata = {
                "sampling_maximum_rows": 15, "sampling_random_state": 18, "sampling_time_bins": 4,
                "selection_sampling_configuration_fingerprint": configuration_fingerprint(policy),
                **{"selection_sampling_" + name: getattr(sampled, attr) for name, attr in (
                    ("strategy", "strategy"), ("input_rows", "input_rows"), ("rows", "sampled_rows"),
                    ("dates", "sampled_dates"), ("applied", "sampled"), ("fingerprint", "sample_fingerprint"),
                )},
                "selection_sampling_class_counts": dict(sampled.class_counts),
            }
        if task == "ranking":
            relevance_grade = training[TARGET_RELEVANCE_GRADE]
            qid = pd.Series(
                pd.factorize(training[DATE_COLUMN], sort=False)[0],
                index=training.index,
                dtype="int64",
                name="qid",
            )
        X = training.loc[:, candidate.selected_features]
        y = training[target_name]
        context = SelectionFitContext(
            fold_id="h2-fold0",
            metadata={
                "fold_fingerprint": fold.data_fingerprint,
                **sample_metadata,
                "target_name": target_name,
                "horizon": 2,
                "minimum_ranking_group_size": 2 if task == "ranking" else None,
                "ranking_target_fingerprint": (
                    fingerprint(relevance_grade)
                    if relevance_grade is not None
                    else None
                ),
                "ranking_group_fingerprint": (
                    fingerprint(qid) if qid is not None else None
                ),
            },
        )
        provenance = FeatureSelectionPipeline._provenance(X, y, context)
        selected = [candidate.selected_features[index % len(candidate.selected_features)]]
        result = SelectionResult(
            selected_features=selected,
            removed_features=[name for name in X if name not in selected],
            training_provenance=provenance,
        )
        pipeline = SupervisedFeatureSelectionPipeline(
            SupervisedFeatureSelectorConfig(
                prediction_task=task,
                verbose=False,
            )
        )
        pipeline._pipeline.result = result
        pipeline._pipeline._is_fitted = True
        pipeline._pipeline._training_columns = tuple(X.columns)
        written = writer.write_pipeline(
            pipeline,
            candidate_reference=candidate.reference,
            target_reference=target_reference,
            target_name=target_name,
            fold=fold,
            prediction_task=task,
            selection_name=f"{target_name}_h2_fold0",
            code_version="selection-test",
        )
        references.append(written.schema.reference)
    return fold, tuple(references)


@pytest.mark.parametrize("version", ("2", "3"))
def test_builder_generates_every_target_horizon_fold_specific_dataset(tmp_path, version) -> None:
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    if version == "3":
        pytest.importorskip("pyarrow.parquet", exc_type=ImportError)
    cross, targets, target_reference = _publish_market(paths, dates, version=version)
    fold, references = _publish_all_selection_schemas(
        paths, dates, cross, targets, target_reference, sample=(version == "3")
    )
    events = []
    builder = SupervisedWalkForwardDatasetBuilder(
        paths,
        progress=SimpleNamespace(report=events.append),
        config=DatasetBuilderConfig(
            horizons=(2,), recency_half_life_years=None
        ),
    )

    result = builder.build_all(references)

    expected_targets = TargetNameSchema(targets.config).all_target_columns
    expected_keys = {
        ModelDatasetKey(target_name, 2, 0) for target_name in expected_targets
    }
    assert set(result.artifacts) == expected_keys
    assert len(result.artifacts) == 6
    assert events[-1].status is ProgressStatus.COMPLETED
    assert events[-1].completed == events[-1].total == 6
    counts = [e.completed for e in events if e.task_id == "datasets"]
    assert counts == sorted(counts)
    for key in expected_keys:
        local = [e for e in events if e.target == key.target_name]
        operations = [e.operation for e in local]
        assert operations == [
            "validating selection training provenance",
            "reading selected features for train/validation/test",
            "joining selected features and targets",
            "checking leakage and purging overlapping labels",
            "materializing train/validation/test matrices and ranking groups",
            "publishing dataset artifact",
            "dataset published and verified",
        ]
        assert local[-1].status is ProgressStatus.COMPLETED
    reader = ModelDatasetArtifactReader(paths)
    selection_by_key = {
        ModelDatasetKey(value.target_name, value.horizon, value.fold_id): value
        for value in (
            builder.selection_reader.read(reference) for reference in references
        )
    }
    for key, reference in result.artifacts.items():
        value = reader.read(reference)
        selection = selection_by_key[key]
        assert value.key == key
        assert value.fold.data_fingerprint == fold.data_fingerprint
        assert value.selected_features == selection.selected_features
        assert value.dataset.schema.feature_columns == selection.selected_features
        assert f"target={key.target_name}/horizon=2/fold=0" in reference.manifest_path
        expected_y = TARGET_RELEVANCE_GRADE if key.target_name == TARGET_RELEVANCE else key.target_name
        assert value.model_target_name == expected_y
        # Compare to the full-panel path, including purged rows and daily rank queries.
        from src.dataset_builder.model_materializer import TargetFoldDatasetMaterializer
        full_config = replace(builder.config, horizons=(key.horizon,), feature_columns=selection.selected_features)
        full = FeatureTargetJoiner(full_config).join(builder.feature_reader.read(cross.reference), targets)
        safe = LeakageGuard(full_config).apply(full, fold)
        baseline = TargetFoldDatasetMaterializer(full_config).materialize_with_report(
            safe, target_name=key.target_name, selected_features=selection.selected_features,
            selection_reference=selection.reference,
        ).dataset
        for part in ("train", "validation", "test"):
            new, old = getattr(value.dataset, part), getattr(baseline.dataset, part)
            pd.testing.assert_frame_equal(new.X, old.X)
            assert new.y.equals(old.y) and new.dates.equals(old.dates) and new.symbols.equals(old.symbols)
            for attr in ("sample_weight", "ranking_group"):
                a, b = getattr(new, attr), getattr(old, attr)
                assert (a is None and b is None) or a.equals(b)
    first_run_id = events[-1].run_id
    events.clear()
    discovered = builder.build_all()
    assert discovered.artifacts == result.artifacts
    assert events[-1].run_id != first_run_id
    assert sum(e.status is ProgressStatus.REUSED for e in events) == 6
    assert '6' in events[-1].message
    builder.progress = NullProgressReporter()
    silent = builder.build_all(references)
    assert silent.result_fingerprint == result.result_fingerprint
    assert silent.artifacts == result.artifacts
    catalog = ModelDatasetInputLoader(paths).inspect_all(result.artifacts)
    training_plan = ModelTargetRouter().route(catalog)
    families = [spec.key.family for spec in training_plan.specifications]
    assert len(training_plan.specifications) == 6
    assert families.count(ModelFamily.QUANTILE) == 3
    assert families.count(ModelFamily.CLASSIFICATION) == 2
    assert families.count(ModelFamily.RANKING) == 1


def test_builder_rejects_incomplete_target_coverage(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    cross, targets, target_reference = _publish_market(paths, dates)
    _, references = _publish_all_selection_schemas(
        paths, dates, cross, targets, target_reference
    )
    builder = SupervisedWalkForwardDatasetBuilder(
        paths,
        config=DatasetBuilderConfig(horizons=(2,)),
    )

    with pytest.raises(DatasetBuildError, match="Incomplete supervised coverage"):
        builder.build_all(references[:-1])


def test_writer_failure_reports_active_dataset_without_completion(tmp_path, monkeypatch) -> None:
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    cross, targets, target_reference = _publish_market(paths, dates)
    _, references = _publish_all_selection_schemas(paths, dates, cross, targets, target_reference)
    events = []
    builder = SupervisedWalkForwardDatasetBuilder(
        paths, config=DatasetBuilderConfig(horizons=(2,)),
        progress=SimpleNamespace(report=events.append))

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(builder.writer, 'write', fail_write)
    with pytest.raises(OSError, match='disk full'):
        builder.build_all(references)
    assert events[-1].status is ProgressStatus.FAILED
    assert events[-1].completed == 0
    assert events[-2].target is not None
    assert events[-2].horizon == 2 and events[-2].fold == 0
    assert any(e.operation == 'publishing dataset artifact' for e in events)
    assert not any(e.operation == 'dataset published and verified' for e in events)
