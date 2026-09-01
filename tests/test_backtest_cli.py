"""Tests for the standalone accepted-model backtest command."""

from __future__ import annotations

import json

import pytest

from config.paths import Paths
from config.settings import Settings
from scripts import backtest_models
from src.backtest import (
    BacktestConfig,
    BacktestExecutionRequest,
    BacktestInputBundle,
    BacktestKey,
    BacktestRunReference,
    TradingSessionCalendar,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.models.predictions import PredictionPartition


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


def _request(tmp_path):
    paths = Paths(project_root=tmp_path)
    settings = Settings(forecast_horizons=(5,), n_jobs=1, paths=paths)
    config = BacktestConfig.from_settings(settings)
    key = BacktestKey(
        config.strategy_name,
        5,
        PredictionPartition.TEST,
        (0, 1),
    )
    evaluation = EvaluationRunReference(
        _reference(ArtifactStage.EVALUATION, "model_evaluation:run", "1"),
        "2" * 64,
        AcceptanceStatus.PASS,
    )
    inputs = BacktestInputBundle(
        key=key,
        evaluation_reference=evaluation,
        processed_market_references={
            "A": _reference(ArtifactStage.PROCESSED, "A", "3")
        },
        diagnostic_context_reference=_reference(
            ArtifactStage.FEATURES,
            "market_cross_sectional",
            "4",
        ),
        configuration_fingerprint=configuration_fingerprint(config),
    )
    request = BacktestExecutionRequest(
        inputs,
        TradingSessionCalendar(
            "TSE-production",
            ("2025-01-01", "2025-01-02", "2025-01-03"),
        ),
    )
    return request, paths, settings, config


def _backtest_reference(key: BacktestKey) -> BacktestRunReference:
    return BacktestRunReference(
        key,
        _reference(ArtifactStage.BACKTEST, key.artifact_name, "5"),
        "6" * 64,
    )


def test_backtest_request_round_trip_and_tamper_detection(tmp_path) -> None:
    request, *_ = _request(tmp_path)

    restored = BacktestExecutionRequest.from_json(request.to_json())

    assert restored == request
    payload = request.to_dict()
    payload["data_fingerprint"] = "f" * 64
    with pytest.raises(ArtifactContractError, match="fingerprint"):
        BacktestExecutionRequest.from_dict(payload)


def test_backtest_request_executes_explicit_calendar_and_lineage(tmp_path) -> None:
    request, paths, settings, config = _request(tmp_path)
    expected = _backtest_reference(request.inputs.key)
    observed: dict[str, object] = {}
    runtime_config = config

    class Coordinator:
        calendar = request.calendar
        config = runtime_config

        def run(self, inputs, *, code_version):
            observed.update(inputs=inputs, code_version=code_version)
            return expected

    result = backtest_models.backtest_request(
        request,
        paths=paths,
        settings=settings,
        code_version="release-2026-09-01",
        coordinator=Coordinator(),
    )

    assert result == expected
    assert observed == {
        "inputs": request.inputs,
        "code_version": "release-2026-09-01",
    }


def test_backtest_cli_emits_machine_readable_reference(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    request, *_ = _request(tmp_path)
    request_path = tmp_path / "backtest-request.json"
    request_path.write_text(request.to_json(), encoding="utf-8")
    expected = _backtest_reference(request.inputs.key)
    monkeypatch.setattr(
        backtest_models,
        "backtest_request",
        lambda *args, **kwargs: expected,
    )

    status = backtest_models.main(
        [str(request_path), "--project-root", str(tmp_path)]
    )

    assert status == 0
    assert json.loads(capsys.readouterr().out) == {
        "artifact_id": expected.reference.artifact_id,
        "backtest_fingerprint": expected.backtest_fingerprint,
        "fold_ids": [0, 1],
        "horizon": 5,
        "manifest_path": expected.reference.manifest_path,
        "partition": "test",
        "strategy_name": "stage_a_b_top3",
    }
