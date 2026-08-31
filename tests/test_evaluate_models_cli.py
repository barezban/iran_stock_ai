"""Tests for the standalone production model-evaluation command."""

from __future__ import annotations

import json

import pytest

from config.paths import Paths
from config.settings import Settings
from scripts import evaluate_models
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import (
    AcceptanceStatus,
    EvaluationConfig,
    EvaluationInputBundle,
    EvaluationRunReference,
    ModelEvaluationRequest,
)
from src.models import (
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.targets import TargetDatasetReference


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = marker * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{name}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _request(
    tmp_path,
) -> tuple[ModelEvaluationRequest, Paths, Settings, EvaluationConfig]:
    paths = Paths(project_root=tmp_path)
    settings = Settings(
        forecast_horizons=(5,),
        train_years=1,
        validation_years=1,
        test_years=1,
        n_jobs=1,
        paths=paths,
    )
    model_config = ModelTrainingConfig.from_settings(settings)
    evaluation_config = EvaluationConfig.from_settings(
        settings,
        model_config=model_config,
    )
    key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        "Target_MaxReturn",
        5,
        0,
        quantiles=model_config.quantile.quantiles,
    )
    dataset = _reference(
        ArtifactStage.DATASETS,
        "model_dataset:Target_MaxReturn:h5:f0",
        "1",
    )
    trained = TrainedModelReference(
        key=key,
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            "2",
        ),
        prediction_reference=_reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{key.name}",
            "3",
        ),
        dataset_reference=dataset,
        report_fingerprint="4" * 64,
        estimator_parameters_fingerprint="5" * 64,
    )
    training = UnifiedModelTrainingRun(
        references=(trained,),
        plan_fingerprint="6" * 64,
        model_configuration_fingerprint="7" * 64,
        target_configuration_fingerprint="8" * 64,
    )
    target = TargetDatasetReference(
        dataset_id="9" * 64,
        dataset_name="market_targets",
        manifest_path="targets/universe/market_targets/manifest.json",
        manifest_sha256="a" * 64,
        schema_version="1",
        data_fingerprint="b" * 64,
    )
    inputs = EvaluationInputBundle(
        training_run=training,
        target_reference=target,
        configuration_fingerprint=configuration_fingerprint(evaluation_config),
        partitions=evaluation_config.partitions,
    )
    request = ModelEvaluationRequest(
        inputs,
        _reference(
            ArtifactStage.FEATURES,
            "market_cross_sectional",
            "c",
        ),
    )
    return request, paths, settings, evaluation_config


def _evaluation_reference(status: AcceptanceStatus) -> EvaluationRunReference:
    return EvaluationRunReference(
        _reference(ArtifactStage.EVALUATION, "model_evaluation", "d"),
        "e" * 64,
        status,
    )


def test_evaluation_request_round_trip_and_tamper_detection(tmp_path) -> None:
    request, *_ = _request(tmp_path)

    restored = ModelEvaluationRequest.from_json(request.to_json())

    assert restored == request
    payload = request.to_dict()
    payload["data_fingerprint"] = "f" * 64
    with pytest.raises(ArtifactContractError, match="fingerprint"):
        ModelEvaluationRequest.from_dict(payload)


def test_evaluate_request_passes_explicit_lineage_and_code_version(tmp_path) -> None:
    request, paths, settings, evaluation_config = _request(tmp_path)
    expected = _evaluation_reference(AcceptanceStatus.PASS)
    observed: dict[str, object] = {}

    class _Coordinator:
        config = evaluation_config

        def run(
            self,
            inputs,
            *,
            diagnostic_context_reference,
            code_version,
        ):
            observed.update(
                inputs=inputs,
                context=diagnostic_context_reference,
                code_version=code_version,
            )
            return expected

    result = evaluate_models.evaluate_request(
        request,
        paths=paths,
        settings=settings,
        code_version="release-2026-08-31",
        coordinator=_Coordinator(),
    )

    assert result == expected
    assert observed == {
        "inputs": request.inputs,
        "context": request.diagnostic_context_reference,
        "code_version": "release-2026-08-31",
    }


def test_cli_emits_json_and_optionally_fails_on_rejection(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    request, *_ = _request(tmp_path)
    request_path = tmp_path / "evaluation-request.json"
    request_path.write_text(request.to_json(), encoding="utf-8")
    rejected = _evaluation_reference(AcceptanceStatus.FAIL)
    monkeypatch.setattr(
        evaluate_models,
        "evaluate_request",
        lambda *args, **kwargs: rejected,
    )

    exit_status = evaluate_models.main(
        [
            str(request_path),
            "--project-root",
            str(tmp_path),
            "--fail-on-rejection",
        ]
    )

    assert exit_status == 2
    assert json.loads(capsys.readouterr().out) == {
        "acceptance_status": "fail",
        "artifact_id": rejected.reference.artifact_id,
        "evaluation_fingerprint": rejected.evaluation_fingerprint,
        "manifest_path": rejected.reference.manifest_path,
    }
