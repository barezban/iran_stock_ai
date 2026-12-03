"""Command-line contract for champion-pinned daily inference."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from config.paths import Paths
from config.settings import Settings
from scripts import predict_today
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.inference import DailyInferenceRequest, DailyInferenceResult


def _digest(marker: int) -> str:
    return f"{marker:064x}"


def _reference(stage: ArtifactStage, marker: int) -> ArtifactReference:
    return ArtifactReference(
        artifact_id=_digest(marker),
        stage=stage,
        name=f"daily-{stage.value}",
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=_digest(marker + 100),
        schema_version="1",
    )


def _result(request: DailyInferenceRequest) -> DailyInferenceResult:
    return DailyInferenceResult(
        inference_date="2026-09-04",
        prediction_reference=_reference(ArtifactStage.PREDICTIONS, 1),
        feature_reference=_reference(ArtifactStage.FEATURES, 2),
        champion_bundle_id=_digest(3),
        champion_generation=7,
        champion_event_id=_digest(4),
        horizons=(5, 10),
        symbol_count=2,
        row_count=4,
        configuration_fingerprint=_digest(5),
        request_fingerprint=request.data_fingerprint,
    )


def test_predict_today_runs_only_the_inference_coordinator(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    settings = Settings(paths=paths)
    request = DailyInferenceRequest(
        as_of_date="2026-09-04",
        feature_reference=_reference(ArtifactStage.FEATURES, 2),
        symbols=("B", "A"),
    )
    expected = _result(request)
    observed: dict[str, object] = {}
    runtime_config = predict_today.config_from_settings(settings)

    class Coordinator:
        config = runtime_config

        def run(self, value, *, code_version):
            observed.update(request=value, code_version=code_version)
            return expected

    result = predict_today.predict_today(
        request,
        paths=paths,
        settings=settings,
        code_version="release-2026-09-05",
        coordinator=Coordinator(),  # type: ignore[arg-type]
    )

    assert result == expected
    assert observed == {
        "request": request,
        "code_version": "release-2026-09-05",
    }
    assert request.symbols == ("A", "B")


def test_cli_reads_replay_bounds_and_emits_machine_readable_result(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    feature = _reference(ArtifactStage.FEATURES, 8)
    feature_path = tmp_path / "feature-reference.json"
    feature_path.write_text(feature.to_json(), encoding="utf-8")
    observed: dict[str, object] = {}

    def run(request, **kwargs):
        observed["request"] = request
        observed["paths"] = kwargs["paths"]
        return _result(request)

    monkeypatch.setattr(predict_today, "predict_today", run)

    status = predict_today.main(
        [
            "--project-root",
            str(tmp_path),
            "--as-of-date",
            "2026-09-04",
            "--feature-reference",
            str(feature_path),
            "--symbol",
            "B",
            "--symbol",
            "A",
        ]
    )

    assert status == 0
    request = observed["request"]
    assert isinstance(request, DailyInferenceRequest)
    assert request.as_of_date == pd.Timestamp("2026-09-04")
    assert request.feature_reference == feature
    assert request.symbols == ("A", "B")
    paths = observed["paths"]
    assert isinstance(paths, Paths)
    assert paths.feature_data_dir == tmp_path / "data/inference/features"
    assert paths.model_data_dir == tmp_path / "data/models"
    assert paths.prediction_data_dir == tmp_path / "data/predictions"
    payload = json.loads(capsys.readouterr().out)
    assert payload["inference_date"] == "2026-09-04"
    assert payload["champion_generation"] == 7
    assert payload["horizons"] == [5, 10]
    assert payload["prediction_artifact_id"] == _digest(1)
    assert payload["feature_artifact_id"] == _digest(2)
    assert payload["row_count"] == 4
    assert payload["symbol_count"] == 2


def test_cli_uses_explicit_feature_reference_and_reports_failures(
    tmp_path,
    monkeypatch,
) -> None:
    observed: dict[str, object] = {}

    def fail(request, **_kwargs):
        observed["request"] = request
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(predict_today, "predict_today", fail)
    feature = _reference(ArtifactStage.FEATURES, 8)
    feature_path = tmp_path / "feature-reference.json"
    feature_path.write_text(feature.to_json(), encoding="utf-8")

    assert (
        predict_today.main(
            [
                "--project-root",
                str(tmp_path),
                "--feature-reference",
                str(feature_path),
            ]
        )
        == 1
    )
    request = observed["request"]
    assert isinstance(request, DailyInferenceRequest)
    assert request.as_of_date is None
    assert request.feature_reference == feature
    assert request.symbols is None


def test_cli_requires_explicit_feature_reference() -> None:
    with pytest.raises(SystemExit) as captured:
        predict_today.build_parser().parse_args([])

    assert captured.value.code == 2


def test_cli_configuration_can_require_schema_v2_champion() -> None:
    settings = Settings()

    config = predict_today.config_from_settings(
        settings,
        target_schema_version="2",
    )

    assert config.target_schema_version == "2"
    assert config.expected_models_per_horizon == 7
    assert len(config.expected_model_keys()) == 14


def test_feature_reference_must_be_a_feature_artifact(tmp_path) -> None:
    path = tmp_path / "model-reference.json"
    path.write_text(_reference(ArtifactStage.MODELS, 9).to_json(), encoding="utf-8")

    with pytest.raises(ValueError, match="feature artifact"):
        DailyInferenceRequest(
            feature_reference=predict_today.read_feature_reference(path)
        )
