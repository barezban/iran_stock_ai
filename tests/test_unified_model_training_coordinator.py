"""Focused tests for complete Stage A/Stage B model orchestration."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ModelTrainingError
from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint
from src.models import (
    HyperparameterSearchConfig,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    ModelTrainingPlan,
    ModelTrainingSpec,
    UnifiedModelTrainingCoordinator,
)
from src.targets import TARGET_RELEVANCE_GRADE, TargetConfig, TargetNameSchema


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(
    stage: ArtifactStage,
    name: str,
    marker: str,
) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _plan(
    config: ModelTrainingConfig,
    target_config: TargetConfig,
) -> ModelTrainingPlan:
    columns = TargetNameSchema(target_config).for_horizon(5)
    specifications: list[ModelTrainingSpec] = []
    for index, target_name in enumerate(columns.all):
        if target_name in columns.quantile_regression:
            family = ModelFamily.QUANTILE
            stage = ModelStage.STAGE_A
            family_config = config.quantile
            quantiles = config.quantile.quantiles
        elif target_name in columns.classification:
            family = ModelFamily.CLASSIFICATION
            stage = ModelStage.STAGE_A
            family_config = config.classifier
            quantiles = ()
        else:
            family = ModelFamily.RANKING
            stage = ModelStage.STAGE_B
            family_config = config.ranking
            quantiles = ()
        key = ModelKey(
            stage,
            family,
            target_name,
            5,
            0,
            quantiles=quantiles,
        )
        selection = _reference(
            ArtifactStage.FEATURES,
            f"supervised_selection:{target_name}:h5:f0",
            f"selection-{index}",
        )
        specifications.append(
            ModelTrainingSpec(
                key=key,
                dataset_reference=_reference(
                    ArtifactStage.DATASETS,
                    f"model_dataset:{target_name}:h5:f0",
                    f"dataset-{index}",
                ),
                selection_reference=selection,
                dataset_fingerprint=_digest(f"dataset-value-{index}"),
                configuration_fingerprint=configuration_fingerprint(family_config),
                feature_columns=("FeatureA", "FeatureB"),
                model_target_name=(
                    TARGET_RELEVANCE_GRADE
                    if family is ModelFamily.RANKING
                    else target_name
                ),
                training_cutoff="2024-12-30",
            )
        )
    return ModelTrainingPlan(tuple(specifications))


class _Reader:
    def __init__(self) -> None:
        self.references: list[ArtifactReference] = []

    def read(self, reference: ArtifactReference) -> object:
        self.references.append(reference)
        return SimpleNamespace(reference=reference)


class _Trainer:
    def __init__(self, family: ModelFamily, *, emit_predictions: bool = True) -> None:
        self.family = family
        self.emit_predictions = emit_predictions
        self.calls: list[
            tuple[ModelKey, object, dict[str, object], object | None]
        ] = []

    def train(
        self,
        specification: ModelTrainingSpec,
        *,
        code_version: str,
        dataset: object,
        estimator_parameters: dict[str, object],
        search_result: object | None = None,
    ) -> object:
        assert code_version == "test-v1"
        assert specification.key.family is self.family
        self.calls.append(
            (specification.key, dataset, estimator_parameters, search_result)
        )
        key = specification.key
        model = _reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            f"model-{key.name}",
        )
        prediction = (
            _reference(
                ArtifactStage.PREDICTIONS,
                f"model_predictions:{key.name}",
                f"prediction-{key.name}",
            )
            if self.emit_predictions
            else None
        )
        return SimpleNamespace(
            artifact=SimpleNamespace(
                reference=model,
                training_evidence=SimpleNamespace(
                    data_fingerprint=_digest(f"evidence-{key.name}"),
                    selected_parameters_fingerprint=fingerprint(
                        estimator_parameters
                    ),
                    search_result_fingerprint=(
                        getattr(search_result, "data_fingerprint", None)
                    ),
                ),
            ),
            report=SimpleNamespace(
                key=key,
                data_fingerprint=_digest(f"report-{key.name}"),
            ),
            prediction_reference=prediction,
        )


def _coordinator(
    tmp_path,
    config: ModelTrainingConfig,
    target_config: TargetConfig,
    reader: _Reader,
    trainers: tuple[_Trainer, _Trainer, _Trainer],
    *,
    searcher: object | None = None,
) -> UnifiedModelTrainingCoordinator:
    return UnifiedModelTrainingCoordinator(
        config,
        target_config,
        Paths(project_root=tmp_path),
        dataset_reader=reader,  # type: ignore[arg-type]
        quantile_trainer=trainers[0],  # type: ignore[arg-type]
        classifier_trainer=trainers[1],  # type: ignore[arg-type]
        ranking_trainer=trainers[2],  # type: ignore[arg-type]
        searcher=searcher,  # type: ignore[arg-type]
    )


def test_coordinator_trains_complete_plan_and_returns_only_references(tmp_path) -> None:
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,))
    plan = _plan(config, target_config)
    reader = _Reader()
    trainers = (
        _Trainer(ModelFamily.QUANTILE),
        _Trainer(ModelFamily.CLASSIFICATION),
        _Trainer(ModelFamily.RANKING),
    )

    run = _coordinator(
        tmp_path,
        config,
        target_config,
        reader,
        trainers,
    ).run(plan, code_version="test-v1")

    assert len(run.references) == 6
    assert len(run.stage_a) == 5
    assert len(run.stage_b) == 1
    assert len(reader.references) == 6
    assert [len(value.calls) for value in trainers] == [3, 2, 1]
    assert all(
        value.model_reference.stage is ArtifactStage.MODELS
        and value.prediction_reference.stage is ArtifactStage.PREDICTIONS
        and value.training_evidence_fingerprint is not None
        for value in run.references
    )
    assert tuple(reference.key for reference in run.references) == tuple(
        call[0] for trainer in trainers for call in trainer.calls
    )
    assert all(not hasattr(value, "dataset") for value in run.references)


def test_coordinator_trains_complete_schema_v2_route_set(tmp_path) -> None:
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,), schema_version="2")
    plan = _plan(config, target_config)
    reader = _Reader()
    trainers = (
        _Trainer(ModelFamily.QUANTILE),
        _Trainer(ModelFamily.CLASSIFICATION),
        _Trainer(ModelFamily.RANKING),
    )

    run = _coordinator(
        tmp_path,
        config,
        target_config,
        reader,
        trainers,
    ).run(plan, code_version="test-v1")

    assert len(run.references) == 7
    assert len(run.stage_a) == 6
    assert len(run.stage_b) == 1
    assert len(reader.references) == 7
    assert [len(value.calls) for value in trainers] == [4, 2, 1]


def test_coordinator_rejects_incomplete_plan_before_loading_data(tmp_path) -> None:
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,))
    complete = _plan(config, target_config)
    incomplete = ModelTrainingPlan(complete.specifications[:-1])
    reader = _Reader()
    trainers = (
        _Trainer(ModelFamily.QUANTILE),
        _Trainer(ModelFamily.CLASSIFICATION),
        _Trainer(ModelFamily.RANKING),
    )

    with pytest.raises(ModelTrainingError, match="Incomplete training-plan coverage"):
        _coordinator(
            tmp_path,
            config,
            target_config,
            reader,
            trainers,
        ).run(incomplete, code_version="test-v1")

    assert reader.references == []


def test_coordinator_rejects_missing_prediction_artifact(tmp_path) -> None:
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,))
    plan = _plan(config, target_config)
    reader = _Reader()
    trainers = (
        _Trainer(ModelFamily.QUANTILE, emit_predictions=False),
        _Trainer(ModelFamily.CLASSIFICATION),
        _Trainer(ModelFamily.RANKING),
    )

    with pytest.raises(ModelTrainingError, match="incomplete model/prediction lineage"):
        _coordinator(
            tmp_path,
            config,
            target_config,
            reader,
            trainers,
        ).run(plan, code_version="test-v1")


def test_coordinator_derives_and_enforces_target_relevance_grade_maximum(
    tmp_path,
) -> None:
    target_config = TargetConfig(horizons=(5,), relevance_grade_count=8)
    derived = UnifiedModelTrainingCoordinator(
        target_config=target_config,
        paths=Paths(project_root=tmp_path / "derived"),
    )

    assert derived.config.ranking.maximum_relevance_grade == 7
    with pytest.raises(ValueError, match=r"relevance-grade maximum \(7\)"):
        UnifiedModelTrainingCoordinator(
            ModelTrainingConfig(),
            target_config,
            Paths(project_root=tmp_path / "mismatch"),
        )


class _Searcher:
    def __init__(self) -> None:
        self.calls: list[ModelKey] = []

    def search(self, specification: ModelTrainingSpec, dataset: object) -> object:
        self.calls.append(specification.key)
        return SimpleNamespace(data_fingerprint=_digest(specification.key.name))

    def selected_estimator_parameters(
        self,
        specification: ModelTrainingSpec,
        result: object,
    ) -> dict[str, object]:
        return {"objective": "selected", "max_depth": 3}


def test_coordinator_applies_temporal_search_to_every_job(tmp_path) -> None:
    config = ModelTrainingConfig(
        hyperparameter_search=HyperparameterSearchConfig(enabled=True)
    )
    target_config = TargetConfig(horizons=(5,))
    plan = _plan(config, target_config)
    reader = _Reader()
    trainers = (
        _Trainer(ModelFamily.QUANTILE),
        _Trainer(ModelFamily.CLASSIFICATION),
        _Trainer(ModelFamily.RANKING),
    )
    searcher = _Searcher()

    run = _coordinator(
        tmp_path,
        config,
        target_config,
        reader,
        trainers,
        searcher=searcher,
    ).run(plan, code_version="test-v1")

    assert len(searcher.calls) == 6
    assert all(
        call[2] == {"objective": "selected", "max_depth": 3}
        for trainer in trainers
        for call in trainer.calls
    )
    assert all(value.search_result_fingerprint is not None for value in run.references)
    assert all(
        call[3] is not None for trainer in trainers for call in trainer.calls
    )


class _BarrierRankingTrainer(_Trainer):
    def __init__(self, stage_a_trainers: tuple[_Trainer, _Trainer]) -> None:
        super().__init__(ModelFamily.RANKING)
        self.stage_a_trainers = stage_a_trainers

    def train(self, *args: object, **kwargs: object) -> object:
        assert [len(value.calls) for value in self.stage_a_trainers] == [3, 2]
        return super().train(*args, **kwargs)  # type: ignore[arg-type]


def test_parallel_execution_preserves_stage_a_to_stage_b_barrier(tmp_path) -> None:
    from types import SimpleNamespace
    from src.utils.progress import ProgressStatus
    config = ModelTrainingConfig(max_workers=2)
    target_config = TargetConfig(horizons=(5,))
    plan = _plan(config, target_config)
    quantile = _Trainer(ModelFamily.QUANTILE)
    classifier = _Trainer(ModelFamily.CLASSIFICATION)
    ranking = _BarrierRankingTrainer((quantile, classifier))

    coordinator = _coordinator(
        tmp_path,
        config,
        target_config,
        _Reader(),
        (quantile, classifier, ranking),
    )
    events = []
    coordinator.progress = SimpleNamespace(report=events.append)
    run = coordinator.run(plan, code_version="test-v1")

    assert len(run.references) == 6
    assert len(ranking.calls) == 1
    assert events[-1].status is ProgressStatus.COMPLETED
    assert events[-1].completed == events[-1].total == 6
    counts = [event.completed for event in events if event.task_id == 'models']
    assert counts == sorted(counts)
    assert len({event.run_id for event in events}) == 1
    assert {event.target for event in events if event.target} == {s.key.target_name for s in plan.specifications}
    rank_start = next(i for i,event in enumerate(events) if event.operation == 'Stage B ranking')
    assert sum(event.operation == 'model and predictions published; lineage verified'
               for event in events[:rank_start]) == 5


def test_progress_does_not_change_run_identity(tmp_path) -> None:
    from src.utils.progress import ProgressStatus
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,))
    plan = _plan(config,target_config)
    trainers = tuple(_Trainer(f) for f in (ModelFamily.QUANTILE, ModelFamily.CLASSIFICATION, ModelFamily.RANKING))
    coordinator = _coordinator(tmp_path,config,target_config,_Reader(),trainers)
    silent = coordinator.run(plan,code_version='test-v1')
    events = []
    coordinator.progress = SimpleNamespace(report=events.append)
    observed = coordinator.run(plan,code_version='test-v1')
    assert observed == silent
    assert events[-1].status is ProgressStatus.COMPLETED
    assert events[-1].completed == events[-1].total == 6
    first = events[-1].run_id
    coordinator.run(plan,code_version='test-v1')
    assert events[-1].run_id != first


@pytest.mark.parametrize('cancel', [False,True])
def test_progress_failure_and_cancellation(tmp_path, monkeypatch, cancel):
    from src.utils.progress import ProgressStatus
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,))
    trainers = tuple(_Trainer(f) for f in (ModelFamily.QUANTILE, ModelFamily.CLASSIFICATION, ModelFamily.RANKING))
    reader = _Reader()
    events = []
    coordinator = _coordinator(tmp_path,config,target_config,reader,trainers)
    coordinator.progress = SimpleNamespace(report=events.append)
    def fail(*args):
        raise KeyboardInterrupt() if cancel else OSError('dataset unavailable')
    monkeypatch.setattr(reader,'read',fail)
    with pytest.raises(KeyboardInterrupt if cancel else ModelTrainingError):
        coordinator.run(_plan(config,target_config),code_version='test-v1')
    assert events[-1].completed == 0
    assert events[-1].status is (ProgressStatus.CANCELLED if cancel else ProgressStatus.FAILED)
    assert any(e.target and e.status in (ProgressStatus.CANCELLED,ProgressStatus.FAILED) for e in events)


def test_progress_missing_prediction_not_counted(tmp_path):
    from src.utils.progress import ProgressStatus
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,))
    trainers = (_Trainer(ModelFamily.QUANTILE,emit_predictions=False),
                _Trainer(ModelFamily.CLASSIFICATION),_Trainer(ModelFamily.RANKING))
    coordinator = _coordinator(tmp_path,config,target_config,_Reader(),trainers)
    events = []
    coordinator.progress = SimpleNamespace(report=events.append)
    with pytest.raises(ModelTrainingError):
        coordinator.run(_plan(config,target_config),code_version='test-v1')
    assert events[-1].completed == 0 and events[-1].status is ProgressStatus.FAILED


def test_coordinator_requires_complete_held_out_prediction_policy(tmp_path) -> None:
    config = ModelTrainingConfig(persist_test_predictions=False)

    with pytest.raises(ValueError, match="persist_test_predictions=True"):
        UnifiedModelTrainingCoordinator(
            config,
            TargetConfig(horizons=(5,)),
            Paths(project_root=tmp_path),
        )


def test_coordinator_rejects_wrong_family_even_when_target_names_are_complete(
    tmp_path,
) -> None:
    config = ModelTrainingConfig()
    target_config = TargetConfig(horizons=(5,))
    plan = _plan(config, target_config)
    quantile = next(
        value
        for value in plan.specifications
        if value.key.family is ModelFamily.QUANTILE
    )
    wrong_key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.CLASSIFICATION,
        quantile.key.target_name,
        5,
        0,
    )
    wrong_spec = replace(
        quantile,
        key=wrong_key,
        configuration_fingerprint=configuration_fingerprint(config.classifier),
    )
    replaced_plan = ModelTrainingPlan((wrong_spec, *plan.specifications[1:]))
    reader = _Reader()
    trainers = (
        _Trainer(ModelFamily.QUANTILE),
        _Trainer(ModelFamily.CLASSIFICATION),
        _Trainer(ModelFamily.RANKING),
    )

    with pytest.raises(ModelTrainingError, match="requires the quantile family"):
        _coordinator(
            tmp_path,
            config,
            target_config,
            reader,
            trainers,
        ).run(replaced_plan, code_version="test-v1")
