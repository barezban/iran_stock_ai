"""Tests for the canonical full production execution coordinator."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from functools import partial
from run_manifest_helpers import publish_test_artifact
from types import SimpleNamespace

import pytest

from config.paths import Paths
from config.settings import Settings
from scripts import train_models as train_models_cli
from src.backtest import BacktestConfig, BacktestRunReference
from src.core.artifacts import ArtifactStage, sha256_file
from src.dataset_builder import ModelDatasetKey
from src.evaluation import (
    AcceptanceStatus,
    EvaluationConfig,
    EvaluationInputBundle,
    EvaluationRunReference,
)
from src.execution import (
    FOLD_MODEL_TRAINING_STAGE_ORDER,
    PRODUCTION_OPTIONAL_STAGE_ORDER,
    PRODUCTION_STAGE_ORDER,
    ProductionExecutionCoordinator,
    ProductionExecutionError,
)
from src.loaders import DirectoryLoadResult
from src.models import (
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.targets import TargetConfig, TargetDatasetReference
from src.validation import DatasetBuilderConfig


class _Dependency:
    def __init__(self, paths: Paths, calls: list[str]) -> None:
        self.paths = paths
        self.calls = calls


def _coordinator(
    tmp_path: Path,
    *,
    ingestion_failure: bool = False,
    model_failure: bool = False,
    evaluation_failure: bool = False,
    backtesting: bool = False,
):
    paths = Paths(project_root=tmp_path)
    _reference = partial(publish_test_artifact, Path(paths.data_dir))
    settings = Settings(
        forecast_horizons=(5,),
        train_years=1,
        validation_years=1,
        test_years=1,
        n_jobs=1,
        paths=paths,
    )
    config = DatasetBuilderConfig.from_settings(settings, max_folds=1)
    calls: list[str] = []
    processed = _reference(ArtifactStage.PROCESSED, "A", "1")
    symbol_features = _reference(ArtifactStage.FEATURES, "A", "2")
    cross = _reference(ArtifactStage.FEATURES, "market_cross_sectional", "3")
    selection = _reference(
        ArtifactStage.FEATURES,
        "supervised_selection:Target_MaxReturn:5:0",
        "4",
    )
    dataset = _reference(
        ArtifactStage.DATASETS,
        "model_dataset:Target_MaxReturn:h5:f0",
        "5",
    )
    target = TargetDatasetReference(
        dataset_id="6" * 64,
        dataset_name="market_targets",
        manifest_path="targets/universe/market_targets/manifest.json",
        manifest_sha256="7" * 64,
        schema_version="1",
        data_fingerprint="8" * 64,
    )

    target_path = target.resolve(Path(paths.data_dir))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_payload = target_path.parent / "part.joblib"
    target_payload.write_bytes(b"target-test-data")
    target_manifest = {key: value for key, value in target.to_dict().items()
                       if key not in {"manifest_path", "manifest_sha256"}}
    target_manifest["partitions"] = [{"relative_path": "part.joblib", "sha256": sha256_file(target_payload)}]
    target_path.write_text(json.dumps(target_manifest), encoding="utf-8")
    target = replace(target, manifest_sha256=sha256_file(target_path))

    loader = _Dependency(paths, calls)

    def load_with_report(_source=None):
        calls.append("ingestion")
        failures = (SimpleNamespace(message="bad source"),) if ingestion_failure else ()
        report = SimpleNamespace(failures=failures, loaded_symbols=("A",))
        return DirectoryLoadResult(stocks={"A": object()}, report=report)

    loader.load_with_report = load_with_report

    preprocessing = _Dependency(paths, calls)

    def preprocess(_stocks):
        calls.append("preprocessing")
        report = SimpleNamespace(
            success=True,
            failures=(),
            requested_symbols=("A",),
            eligible_symbols=("A",),
        )
        return SimpleNamespace(artifacts={"A": processed}, report=report)

    preprocessing.run = preprocess

    features = _Dependency(paths, calls)

    def generate_features(references):
        calls.append("per_symbol_features")
        assert tuple(references) == (processed,)
        report = SimpleNamespace(success=True, failures=())
        return SimpleNamespace(artifacts={"A": symbol_features}, report=report)

    features.run = generate_features

    cross_sectional = _Dependency(paths, calls)

    def generate_cross(references):
        calls.append("cross_sectional_features")
        assert tuple(references) == (symbol_features,)
        return SimpleNamespace(
            input_artifact_ids=(symbol_features.artifact_id,),
            output_reference=cross,
        )

    cross_sectional.run = generate_cross

    target_config = TargetConfig(horizons=(5,))
    targets = _Dependency(paths, calls)
    targets.target_config = target_config

    def generate_targets(references):
        calls.append("targets")
        assert tuple(references) == (processed,)
        generation_report = SimpleNamespace(success=True, failures=())
        return SimpleNamespace(
            source_references=(processed,),
            write_result=SimpleNamespace(manifest_path=tmp_path / "target.json"),
            generation_report=generation_report,
            assembly_report=SimpleNamespace(symbols=("A",)),
        )

    targets.run = generate_targets

    feature_reader = _Dependency(paths, calls)

    def read_features(reference):
        calls.append("read_cross_sectional")
        assert reference == cross
        return object()

    feature_reader.read = read_features

    target_reader = _Dependency(paths, calls)

    def target_reference(_manifest_path):
        calls.append("reference_targets")
        return target

    def read_targets(reference):
        calls.append("read_targets")
        assert reference == target
        return object()

    target_reader.reference = target_reference
    target_reader.read_reference = read_targets

    joiner = SimpleNamespace(config=config)

    def join(_features, _targets):
        calls.append("join_observations")
        return SimpleNamespace(
            observations=object(),
            report=SimpleNamespace(joined_rows=10),
        )

    joiner.join_with_report = join
    splitter = SimpleNamespace(config=config)

    def split(_observations):
        calls.append("split_walk_forward")
        return SimpleNamespace(
            plans={5: SimpleNamespace(horizon=5)},
            report=SimpleNamespace(total_folds=1, plan_fingerprint="a" * 64),
        )

    splitter.split_with_report = split

    selector = _Dependency(paths, calls)

    def select(*, plans, feature_reference, target_reference):
        calls.append("feature_selection")
        assert len(plans) == 1
        assert feature_reference == cross
        assert target_reference == target
        selected = SimpleNamespace(
            write_result=SimpleNamespace(schema=SimpleNamespace(reference=selection)),
            report=SimpleNamespace(target_name="Target_MaxReturn"),
        )
        return SimpleNamespace(unsupervised={"A": selected}, supervised={("Target_MaxReturn", 5, 0): selected})

    selector.run = select

    builder = _Dependency(paths, calls)
    builder.config = config

    def build(references):
        calls.append("dataset_building")
        assert tuple(references) == (selection,)
        key = ModelDatasetKey("Target_MaxReturn", 5, 0)
        return SimpleNamespace(
            artifacts={key: dataset},
            reports=(SimpleNamespace(key=key),),
        )

    builder.build_all = build

    model_config = ModelTrainingConfig.from_settings(settings)
    model_key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        "Target_MaxReturn",
        5,
        0,
        quantiles=model_config.quantile.quantiles,
    )
    model_reference = _reference(
        ArtifactStage.MODELS,
        f"trained_model:{model_key.name}",
        "9",
    )
    prediction_reference = _reference(
        ArtifactStage.PREDICTIONS,
        f"model_predictions:{model_key.name}",
        "a",
    )
    trained_reference = TrainedModelReference(
        key=model_key,
        model_reference=model_reference,
        prediction_reference=prediction_reference,
        dataset_reference=dataset,
        report_fingerprint="b" * 64,
        estimator_parameters_fingerprint="c" * 64,
    )
    training_run = UnifiedModelTrainingRun(
        references=(trained_reference,),
        plan_fingerprint="d" * 64,
        model_configuration_fingerprint="e" * 64,
        target_configuration_fingerprint="f" * 64,
    )
    evaluation_artifact = _reference(
        ArtifactStage.EVALUATION,
        "model_evaluation",
        "0",
    )
    evaluation_reference = EvaluationRunReference(
        reference=evaluation_artifact,
        evaluation_fingerprint="1" * 64,
        acceptance_status=AcceptanceStatus.PASS,
    )

    model_input = _Dependency(paths, calls)
    catalog = object()

    def inspect_model_inputs(references):
        calls.append("model_dataset_input")
        assert references == {ModelDatasetKey("Target_MaxReturn", 5, 0): dataset}
        return catalog

    model_input.inspect_all = inspect_model_inputs

    model_router = SimpleNamespace(config=model_config)
    plan = object()

    def route_models(value):
        calls.append("model_routing")
        assert value is catalog
        return plan

    model_router.route = route_models

    model_training = _Dependency(paths, calls)
    model_training.config = model_config
    model_training.target_config = target_config

    def train_models(value, *, code_version):
        calls.append("model_training")
        assert value is plan
        assert isinstance(code_version, str) and len(code_version) == 64
        if model_failure:
            raise RuntimeError("model fit failed")
        return training_run

    model_training.run = train_models

    evaluation_config = EvaluationConfig.from_settings(
        settings,
        model_config=model_config,
    )
    model_evaluation = _Dependency(paths, calls)
    model_evaluation.config = evaluation_config

    def evaluate_models(
        inputs,
        *,
        diagnostic_context_reference,
        code_version,
    ):
        calls.append("model_evaluation")
        assert isinstance(inputs, EvaluationInputBundle)
        assert inputs.training_run == training_run
        assert inputs.target_reference == target
        assert inputs.partitions == evaluation_config.partitions
        assert diagnostic_context_reference == cross
        assert isinstance(code_version, str) and len(code_version) == 64
        if evaluation_failure:
            raise RuntimeError("evaluation failed")
        return evaluation_reference

    model_evaluation.run = evaluate_models

    portfolio_backtesting = None
    backtest_config = None
    if backtesting:
        backtest_config = BacktestConfig.from_settings(settings)
        portfolio_backtesting = _Dependency(paths, calls)
        portfolio_backtesting.config = backtest_config

        def run_backtest(inputs, *, code_version):
            calls.append("portfolio_backtesting")
            assert inputs.evaluation_reference == evaluation_reference
            assert inputs.processed_market_references == {"A": processed}
            assert inputs.diagnostic_context_reference == cross
            assert inputs.key.horizon == 5
            assert inputs.key.fold_ids == (0,)
            assert isinstance(code_version, str) and code_version
            return BacktestRunReference(
                inputs.key,
                _reference(
                    ArtifactStage.BACKTEST,
                    inputs.key.artifact_name,
                    "2",
                ),
                "3" * 64,
            )

        portfolio_backtesting.run = run_backtest

    coordinator = ProductionExecutionCoordinator(
        paths=paths,
        settings=settings,
        dataset_config=config,
        loader=loader,
        preprocessing=preprocessing,
        feature_generation=features,
        cross_sectional=cross_sectional,
        target_generation=targets,
        selection=selector,
        dataset_builder=builder,
        feature_reader=feature_reader,
        target_reader=target_reader,
        joiner=joiner,
        splitter=splitter,
        model_config=model_config,
        model_input=model_input,
        model_router=model_router,
        model_training=model_training,
        evaluation_config=evaluation_config,
        model_evaluation=model_evaluation,
        backtest_config=backtest_config,
        portfolio_backtesting=portfolio_backtesting,
    )
    return (
        coordinator,
        calls,
        dataset,
        model_key,
        model_reference,
        prediction_reference,
        evaluation_reference,
    )


def test_production_coordinator_executes_canonical_stages_and_returns_references(
    tmp_path,
) -> None:
    (
        coordinator,
        calls,
        dataset,
        model_key,
        model_reference,
        prediction_reference,
        evaluation_reference,
    ) = _coordinator(tmp_path)

    result = coordinator.run()

    assert tuple(stage.name for stage in result.report.stages) == PRODUCTION_STAGE_ORDER
    assert calls == [
        "ingestion",
        "preprocessing",
        "per_symbol_features",
        "cross_sectional_features",
        "targets",
        "reference_targets",
        "read_cross_sectional",
        "read_targets",
        "join_observations",
        "split_walk_forward",
        "feature_selection",
        "dataset_building",
        "model_dataset_input",
        "model_routing",
        "model_training",
        "model_evaluation",
    ]
    key = ModelDatasetKey("Target_MaxReturn", 5, 0)
    assert result.dataset_artifacts[key] == dataset
    assert result.selection_artifacts.keys() == result.dataset_artifacts.keys()
    assert result.model_references == {model_key: model_reference}
    assert result.prediction_references == {model_key: prediction_reference}
    assert result.report.model_training is result.model_training
    assert result.evaluation_reference == evaluation_reference
    assert result.report.model_evaluation == result.evaluation_reference
    assert coordinator.last_result is result


def test_fold_training_entry_point_stops_before_evaluation_and_backtesting(
    tmp_path,
) -> None:
    coordinator, calls, dataset, model_key, model_reference, prediction_reference, _ = (
        _coordinator(tmp_path, backtesting=True)
    )

    result = coordinator.run_fold_training()

    assert tuple(stage.name for stage in result.report.stages) == (
        FOLD_MODEL_TRAINING_STAGE_ORDER
    )
    assert calls == [
        "ingestion",
        "preprocessing",
        "per_symbol_features",
        "cross_sectional_features",
        "targets",
        "reference_targets",
        "read_cross_sectional",
        "read_targets",
        "join_observations",
        "split_walk_forward",
        "feature_selection",
        "dataset_building",
        "model_dataset_input",
        "model_routing",
        "model_training",
    ]
    assert result.dataset_artifacts == {
        ModelDatasetKey("Target_MaxReturn", 5, 0): dataset
    }
    assert result.model_references == {model_key: model_reference}
    assert result.prediction_references == {model_key: prediction_reference}
    assert coordinator.last_training_result is result
    assert coordinator.last_result is None


def test_train_models_cli_emits_the_fold_training_summary(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    coordinator, calls, *_ = _coordinator(tmp_path)
    result = coordinator.run_fold_training()
    calls.clear()
    observed: dict[str, object] = {}

    def run_training(**kwargs):
        observed.update(kwargs)
        return result

    monkeypatch.setattr(train_models_cli, "train_models", run_training)
    raw_source = tmp_path / "raw-input"
    status = train_models_cli.main(
        [
            "--project-root",
            str(tmp_path),
            "--raw-source",
            str(raw_source),
            "--code-version",
            "release-1",
        ]
    )

    assert status == 0
    assert observed["raw_source"] == raw_source
    assert observed["code_version"] == "release-1"
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == result.run_id
    assert payload["model_count"] == 1
    assert payload["prediction_count"] == 1
    assert [stage["name"] for stage in payload["stages"]] == list(
        FOLD_MODEL_TRAINING_STAGE_ORDER
    )


def test_train_models_cli_returns_nonzero_on_failure(tmp_path, monkeypatch) -> None:
    def fail(**_kwargs):
        raise RuntimeError("training failed")

    monkeypatch.setattr(train_models_cli, "train_models", fail)

    assert train_models_cli.main(["--project-root", str(tmp_path)]) == 1


def test_production_coordinator_stops_at_first_failed_stage(tmp_path) -> None:
    coordinator, calls, *_references = _coordinator(
        tmp_path,
        ingestion_failure=True,
    )

    with pytest.raises(ProductionExecutionError) as captured:
        coordinator.run()

    assert captured.value.stage == "ingestion"
    assert captured.value.completed_stages == ()
    assert calls == ["ingestion"]
    assert coordinator.last_result is None


def test_production_coordinator_optionally_appends_portfolio_backtesting(
    tmp_path,
) -> None:
    coordinator, calls, *_references = _coordinator(tmp_path, backtesting=True)

    result = coordinator.run()

    assert tuple(value.name for value in result.report.stages) == (
        *PRODUCTION_STAGE_ORDER,
        *PRODUCTION_OPTIONAL_STAGE_ORDER,
    )
    assert calls[-2:] == ["model_evaluation", "portfolio_backtesting"]
    assert tuple(result.backtest_references) == (5,)
    assert result.report.portfolio_backtests == tuple(
        result.backtest_references.values()
    )


def test_production_coordinator_reports_model_training_failure(tmp_path) -> None:
    coordinator, _calls, *_references = _coordinator(
        tmp_path,
        model_failure=True,
    )

    with pytest.raises(ProductionExecutionError) as captured:
        coordinator.run()

    assert captured.value.stage == "model_training"
    assert (
        tuple(value.name for value in captured.value.completed_stages)
        == (PRODUCTION_STAGE_ORDER[:-2])
    )
    assert coordinator.last_result is None


def test_production_coordinator_reports_model_evaluation_failure(tmp_path) -> None:
    coordinator, _calls, *_references = _coordinator(
        tmp_path,
        evaluation_failure=True,
    )

    with pytest.raises(ProductionExecutionError) as captured:
        coordinator.run()

    assert captured.value.stage == "model_evaluation"
    assert (
        tuple(value.name for value in captured.value.completed_stages)
        == (PRODUCTION_STAGE_ORDER[:-1])
    )
    assert coordinator.last_result is None


def test_production_coordinator_requires_explicit_feature_factories(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    settings = Settings(paths=paths)

    with pytest.raises(ValueError, match="generator_factories are required"):
        ProductionExecutionCoordinator(paths=paths, settings=settings)


def test_complete_pipeline_manifest_records_exact_requested_scope(tmp_path) -> None:
    coordinator, *_ = _coordinator(tmp_path, backtesting=True)
    result = coordinator.run()
    assert result.run_reference is not None
    manifest = coordinator.run_store.read(result.run_reference)
    assert manifest.workflow == "offline_backtest"
    assert manifest.expected_stages == PRODUCTION_STAGE_ORDER + PRODUCTION_OPTIONAL_STAGE_ORDER
    assert manifest.symbols == ("A",)
    stages = {stage.name: stage for stage in manifest.stages}
    assert stages["targets"].outputs["universe"].reference == result.target_reference.to_dict()
    assert len(stages["model_training"].outputs) == 2 * len(result.model_references)
    assert stages["model_evaluation"].outputs["evaluation"].reference == result.evaluation_reference.reference.to_dict()
    assert set(stages["portfolio_backtesting"].outputs) == {"5"}
    assert coordinator.run_store.latest("offline_backtest") == result.run_reference
    assert coordinator.last_training_result.run_reference is not None


def test_evaluation_failure_does_not_replace_previous_completed_pipeline(tmp_path) -> None:
    coordinator, *_ = _coordinator(tmp_path)
    first = coordinator.run()

    def failed(*args, **kwargs):
        raise RuntimeError("evaluation unavailable")

    coordinator.model_evaluation.run = failed
    with pytest.raises(ProductionExecutionError, match="model_evaluation"):
        coordinator.run()
    assert coordinator.last_result is None
    assert coordinator.run_store.latest("offline_evaluation") == first.run_reference
    # Fold completion is a separate boundary and remains available for retry.
    assert coordinator.last_training_result.run_reference is not None
    assert coordinator.run_store.latest("fold_training") == coordinator.last_training_result.run_reference


def test_pipeline_manifest_publication_failure_preserves_previous_pointer(tmp_path, monkeypatch) -> None:
    coordinator, *_ = _coordinator(tmp_path)
    first = coordinator.run()
    activate = coordinator.run_store._activate

    def interrupted(root, reference):
        if reference.workflow == "offline_evaluation":
            raise OSError("cannot activate completed evaluation")
        activate(root, reference)

    monkeypatch.setattr(coordinator.run_store, "_activate", interrupted)
    with pytest.raises(ProductionExecutionError, match="run_publication"):
        coordinator.run()
    assert coordinator.last_result is None
    assert coordinator.run_store.latest("offline_evaluation") == first.run_reference


def test_missing_output_prevents_pipeline_completion(tmp_path) -> None:
    coordinator, _, _, _, model, *_ = _coordinator(tmp_path)
    model.resolve(Path(coordinator.paths.data_dir)).unlink()
    with pytest.raises(ProductionExecutionError, match="run_publication"):
        coordinator.run_fold_training()
    from src.core.exceptions import ArtifactContractError
    with pytest.raises(ArtifactContractError, match="No completed"):
        coordinator.run_store.latest("fold_training")
