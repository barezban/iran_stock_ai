"""CLI contracts for production refit, promotion, inspection, and rollback."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from config.paths import Paths
from config.settings import Settings
from scripts import promote_model_bundle, refit_models, rollback_model_bundle, show_champion
from src.backtest import BacktestKey, BacktestRunReference
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.models import PredictionPartition
from src.execution.refit import ProductionRefitRequest
from src.execution.refit_request import ProductionRefitExecutionRequest
from src.refit import (
    ProductionRefitConfig,
    ProductionRefitKey,
)
from src.registry import (
    ChampionReference,
    ModelBundleKey,
    ProductionModelBundleReference,
    bundle_reference_to_dict,
    champion_reference_to_dict,
    read_bundle_reference,
    read_champion_reference,
)
from src.targets import TargetConfig, TargetDatasetReference


def _digest(marker: int) -> str:
    return f"{marker:064x}"


def _artifact(stage: ArtifactStage, name: str, marker: int) -> ArtifactReference:
    return ArtifactReference(
        artifact_id=_digest(marker),
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=_digest(marker + 1000),
        schema_version="1",
    )


def _request() -> ProductionRefitExecutionRequest:
    feature = _artifact(ArtifactStage.FEATURES, "market_cross_sectional", 1)
    target = TargetDatasetReference(
        dataset_id=_digest(2),
        dataset_name="market-targets",
        manifest_path=f"targets/market-targets/{_digest(2)}/manifest.json",
        manifest_sha256=_digest(3),
        schema_version="1",
        data_fingerprint=_digest(4),
    )
    evaluation = EvaluationRunReference(
        _artifact(ArtifactStage.EVALUATION, "model_evaluation", 5),
        _digest(6),
        AcceptanceStatus.PASS,
    )
    backtests = []
    for horizon, marker in ((5, 7), (10, 8)):
        key = BacktestKey("production", horizon, PredictionPartition.TEST, (0, 1))
        backtests.append(
            BacktestRunReference(
                key,
                _artifact(ArtifactStage.BACKTEST, key.artifact_name, marker),
                _digest(marker + 20),
            )
        )
    return ProductionRefitExecutionRequest(
        ProductionRefitRequest(
            "2026-09-01",
            feature,
            target,
            evaluation,
            tuple(backtests),
        )
    )


def _bundle_and_champion():
    config = ProductionRefitConfig.from_target_config(TargetConfig(horizons=(5, 10)))
    refit = ProductionRefitKey(
        "2026-09-01",
        _digest(1),
        _digest(2),
        configuration_fingerprint(config),
    )
    key = ModelBundleKey(refit, config.expected_model_keys())
    bundle = ProductionModelBundleReference(
        key,
        _artifact(ArtifactStage.MODELS, key.artifact_name, 30),
        _digest(31),
    )
    champion = ChampionReference(
        bundle,
        _artifact(ArtifactStage.MODELS, "registry_event:promotion:test", 32),
        3,
        datetime(2026, 9, 1, tzinfo=UTC),
    )
    return bundle, champion


def test_refit_execution_request_round_trip_and_rejects_tampering(tmp_path):
    request = _request()
    restored = ProductionRefitExecutionRequest.from_json(request.to_json())
    assert restored == request

    payload = request.to_dict()
    payload["data_fingerprint"] = _digest(999)
    with pytest.raises(ArtifactContractError, match="fingerprint"):
        ProductionRefitExecutionRequest.from_dict(payload)

    path = tmp_path / "refit.json"
    path.write_text(request.to_json(), encoding="utf-8")
    assert ProductionRefitExecutionRequest.read(path) == request


def test_runtime_refit_configuration_uses_two_horizons_and_never_promotes(tmp_path):
    paths = Paths(project_root=tmp_path)
    settings = Settings(forecast_horizons=(5, 10), n_jobs=2, paths=paths)
    config = refit_models.config_from_settings(settings)
    assert config.horizons == (5, 10)
    assert len(config.expected_model_keys()) == 12
    assert all(value.request.promotion is None for value in (_request(),))

    schema_v2 = refit_models.config_from_settings(
        settings,
        target_schema_version="2",
    )
    assert schema_v2.target.schema_version == "2"
    assert len(schema_v2.expected_model_keys()) == 14


def test_control_plane_reference_files_accept_cli_output_wrappers(tmp_path):
    bundle, champion = _bundle_and_champion()
    bundle_path = tmp_path / "candidate.json"
    bundle_path.write_text(
        json.dumps({"bundle_reference": bundle_reference_to_dict(bundle)}),
        encoding="utf-8",
    )
    champion_path = tmp_path / "champion.json"
    champion_path.write_text(
        json.dumps({"champion": champion_reference_to_dict(champion)}),
        encoding="utf-8",
    )
    assert read_bundle_reference(bundle_path) == bundle
    assert read_champion_reference(champion_path) == champion


def test_promote_and_rollback_helpers_preserve_explicit_compare_and_swap(tmp_path):
    paths = Paths(project_root=tmp_path)
    bundle, expected = _bundle_and_champion()
    promoted = SimpleNamespace(name="promoted")
    promotion_calls = []

    class Promoter:
        def promote(self, candidate, **kwargs):
            promotion_calls.append((candidate, kwargs))
            return promoted

    assert promote_model_bundle.promote_bundle(
        bundle,
        paths=paths,
        expected_champion=expected,
        operator="ops",
        reason="approved",
        code_version="release",
        promoter=Promoter(),
    ) is promoted
    assert promotion_calls[0][1]["expected_champion"] == expected

    rolled_back = SimpleNamespace(name="rolled-back")
    rollback_calls = []

    class Manager:
        def rollback(self, restored, **kwargs):
            rollback_calls.append((restored, kwargs))
            return rolled_back

    assert rollback_model_bundle.rollback_bundle(
        bundle,
        paths=paths,
        expected_champion=expected,
        operator="ops",
        reason="incident",
        code_version="release",
        manager=Manager(),
    ) is rolled_back
    assert rollback_calls[0][1]["expected_champion"] == expected


def test_show_champion_payload_reports_all_six_models_per_horizon():
    bundle_reference, champion = _bundle_and_champion()
    keys = bundle_reference.key.required_model_keys
    models = tuple(
        SimpleNamespace(key=key, reference=_artifact(ArtifactStage.MODELS, f"production_model:{key.name}", 100 + index))
        for index, key in enumerate(keys)
    )
    resolved = SimpleNamespace(
        champion=champion,
        bundle=SimpleNamespace(
            reference=bundle_reference,
            bundle=SimpleNamespace(key=bundle_reference.key, model_references=models),
        ),
        event=SimpleNamespace(reference=champion.event_reference),
    )
    payload = show_champion.result_payload(resolved)
    assert payload["horizons"] == [5, 10]
    assert len(payload["models"]) == 12
    assert {item["horizon"] for item in payload["models"]} == {5, 10}
