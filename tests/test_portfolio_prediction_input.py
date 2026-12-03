"""Tests for explicit, fail-closed portfolio prediction input validation."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from config.paths import Paths
from src.core.artifacts import (
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.inference import (
    DAILY_INFERENCE_FORMAT_VERSION,
    DAILY_PREDICTION_PAYLOAD,
    DailyInferenceConfig,
)
from src.portfolio import (
    HoldingsSnapshot,
    PortfolioConfig,
    PortfolioDecisionRequest,
    PortfolioPredictionInputValidator,
)


DATE = pd.Timestamp("2026-09-06")


def _digest(value: str) -> str:
    return fingerprint(value)


def _source(stage: ArtifactStage, label: str) -> ArtifactReference:
    artifact_id = _digest(label)
    return ArtifactReference(
        artifact_id=artifact_id,
        stage=stage,
        name=label,
        manifest_path=f"{stage.value}/{artifact_id}/manifest.json",
        manifest_sha256=_digest(f"manifest:{label}"),
        schema_version="1",
    )


def _lineage_columns(
    key,
    config: DailyInferenceConfig,
) -> tuple[str, str]:
    prefix = config.lineage_prefix(key)
    return f"{prefix}ModelArtifactId", f"{prefix}FeatureSchemaFingerprint"


def _artifact_columns(frame: pd.DataFrame) -> tuple[ArtifactColumn, ...]:
    identity = {"Date", "Symbol", "Horizon"}
    lineage = {
        name
        for name in frame.columns
        if name.endswith("ArtifactId")
        or name.endswith("Fingerprint")
        or name.startswith("Champion")
    }
    return tuple(
        ArtifactColumn(
            name,
            str(frame[name].dtype),
            bool(frame[name].isna().any()),
            "identity"
            if name in identity
            else "lineage"
            if name in lineage
            else "prediction",
        )
        for name in frame.columns
    )


def _prediction_frame(
    config: DailyInferenceConfig,
    *,
    horizons: tuple[int, ...] | None = None,
) -> tuple[pd.DataFrame, dict[str, object], tuple[ArtifactReference, ...]]:
    horizons = horizons or config.horizons
    rows = [
        {"Date": DATE, "Symbol": symbol, "Horizon": horizon}
        for horizon in horizons
        for symbol in ("AAA", "BBB")
    ]
    frame = pd.DataFrame(rows)
    for column in config.output.prediction_columns:
        if column.endswith("QuantileCrossingCorrected"):
            frame[column] = False
        elif column == "DailyRank":
            frame[column] = frame.groupby("Horizon").cumcount() + 1
        else:
            frame[column] = 0.1

    bundle = _source(ArtifactStage.MODELS, "champion-bundle")
    event = _source(ArtifactStage.MODELS, "champion-event")
    feature = _source(ArtifactStage.FEATURES, "daily-feature")
    common = {
        "ChampionBundleId": bundle.artifact_id,
        "ChampionGeneration": 3,
        "ChampionEventId": event.artifact_id,
        "FeatureArtifactId": feature.artifact_id,
        "FeatureDataFingerprint": _digest("feature-data"),
        "InferenceConfigurationFingerprint": config.configuration_fingerprint,
    }
    for name, value in common.items():
        frame[name] = value

    attributes: dict[str, object] = {
        "artifact_kind": "daily_champion_predictions",
        "champion_bundle_id": bundle.artifact_id,
        "champion_bundle_fingerprint": _digest("bundle-data"),
        "champion_event_id": event.artifact_id,
        "champion_generation": 3,
        "feature_artifact_id": feature.artifact_id,
        "feature_manifest_path": feature.manifest_path,
        "feature_manifest_sha256": feature.manifest_sha256,
        "feature_schema_version": feature.schema_version,
        "feature_data_fingerprint": _digest("feature-data"),
        "selected_trading_date": DATE.date().isoformat(),
        "inference_date": DATE.date().isoformat(),
        "output_schema_version": config.output.schema_version,
        "inference_configuration_fingerprint": config.configuration_fingerprint,
        "training_configuration_fingerprint": _digest("training-config"),
        "row_count": len(frame),
        "symbol_count": frame["Symbol"].nunique(),
        "horizon_count": frame["Horizon"].nunique(),
        "model_count": len(config.expected_model_keys()),
        "feature_schema_count": len(config.expected_model_keys()),
    }
    models: list[ArtifactReference] = []
    for key in config.expected_model_keys():
        model = _source(ArtifactStage.MODELS, f"model:{key.name}")
        schema_fingerprint = _digest(f"schema:{key.name}")
        model_column, schema_column = _lineage_columns(key, config)
        rows_for_horizon = frame["Horizon"] == key.horizon
        frame.loc[rows_for_horizon, model_column] = model.artifact_id
        frame.loc[rows_for_horizon, schema_column] = schema_fingerprint
        attributes[f"model_artifact_id:{key.name}"] = model.artifact_id
        attributes[f"feature_schema_fingerprint:{key.name}"] = schema_fingerprint
        models.append(model)

    frame = frame.loc[:, list(config.output.columns)]
    sources = tuple(sorted((bundle, event, feature, *models), key=lambda item: item.artifact_id))
    return frame, attributes, sources


def _publish(
    paths: Paths,
    frame: pd.DataFrame,
    attributes: dict[str, object],
    sources: tuple[ArtifactReference, ...],
    config: DailyInferenceConfig | None = None,
) -> ArtifactReference:
    staging = Path(paths.data_dir) / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    payload = staging / DAILY_PREDICTION_PAYLOAD
    joblib.dump(frame, payload)
    partition = ArtifactPartition(
        relative_path=DAILY_PREDICTION_PAYLOAD,
        sha256=sha256_file(payload),
        size_bytes=payload.stat().st_size,
        rows=len(frame),
    )
    inference = config or DailyInferenceConfig()
    assert inference.output is not None
    manifest = ArtifactManifest.create(
        stage=ArtifactStage.PREDICTIONS,
        name=f"daily_champion_predictions:{DATE.date().isoformat()}",
        schema_version=inference.output.schema_version,
        storage_format="joblib",
        format_version=DAILY_INFERENCE_FORMAT_VERSION,
        producer="test",
        configuration_fingerprint=inference.configuration_fingerprint,
        data_fingerprint=fingerprint(frame),
        code_version="test",
        source_artifacts=sources,
        columns=_artifact_columns(frame),
        partitions=(partition,),
        rows=len(frame),
        attributes=attributes,
    )
    generation = (
        Path(paths.prediction_data_dir)
        / "daily"
        / DATE.date().isoformat()
        / manifest.artifact_id
    )
    generation.mkdir(parents=True)
    payload.replace(generation / DAILY_PREDICTION_PAYLOAD)
    manifest_path = generation / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest.reference(
        manifest_path=manifest_path.relative_to(paths.data_dir).as_posix(),
        manifest_sha256=sha256_file(manifest_path),
    )


def _request(reference: ArtifactReference) -> PortfolioDecisionRequest:
    return PortfolioDecisionRequest(
        prediction_reference=reference,
        holdings=HoldingsSnapshot(
            snapshot_id=_digest("holdings"),
            as_of_date=DATE,
            cash=1_000_000.0,
        ),
        position_count=2,
    )


def _valid_artifact(
    paths: Paths,
) -> tuple[ArtifactReference, pd.DataFrame, dict[str, object], tuple[ArtifactReference, ...]]:
    frame, attributes, sources = _prediction_frame(DailyInferenceConfig())
    return _publish(paths, frame, attributes, sources), frame, attributes, sources


def test_reads_only_the_explicit_prediction_generation(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    reference, frame, _, _ = _valid_artifact(paths)
    latest = Path(paths.prediction_data_dir) / "daily" / "LATEST.json"
    latest.write_text('{"artifact_id":"not-the-requested-generation"}', encoding="utf-8")

    validated = PortfolioPredictionInputValidator(paths).read(_request(reference))

    assert validated.dataframe.equals(frame)
    assert validated.lineage.prediction_reference == reference
    assert validated.lineage.prediction_data_fingerprint == fingerprint(frame)
    assert validated.symbols == ("AAA", "BBB")
    assert validated.horizons == (5, 10)
    assert validated.trading_date == DATE


def test_rejects_corrupted_prediction_payload(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    reference, _, _, _ = _valid_artifact(paths)
    payload = reference.resolve(paths.data_dir).parent / DAILY_PREDICTION_PAYLOAD
    with payload.open("ab") as stream:
        stream.write(b"corruption")

    with pytest.raises(ArtifactContractError, match="partition"):
        PortfolioPredictionInputValidator(paths).read(_request(reference))


def test_rejects_validly_published_but_wrong_prediction_schema(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    frame, attributes, sources = _prediction_frame(DailyInferenceConfig())
    frame = frame.drop(columns=["RiskAdjustedForecastScore"])
    reference = _publish(paths, frame, attributes, sources)

    with pytest.raises(ArtifactContractError, match="exact daily inference schema"):
        PortfolioPredictionInputValidator(paths).read(_request(reference))


def test_rejects_partial_horizon_coverage(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    config = DailyInferenceConfig()
    frame, attributes, sources = _prediction_frame(config, horizons=(5,))
    reference = _publish(paths, frame, attributes, sources)

    with pytest.raises(ArtifactContractError, match="horizon coverage"):
        PortfolioPredictionInputValidator(paths).read(_request(reference))


def test_rejects_user_position_count_above_candidate_top_k(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    reference, _, _, _ = _valid_artifact(paths)
    request = PortfolioDecisionRequest(
        prediction_reference=reference,
        holdings=HoldingsSnapshot(
            snapshot_id=_digest("holdings"),
            as_of_date=DATE,
            cash=1_000_000.0,
        ),
        position_count=11,
    )

    with pytest.raises(ArtifactContractError, match="cannot exceed.*top_k"):
        PortfolioPredictionInputValidator(paths).read(request)


def test_rejects_champion_lineage_drift_between_manifest_and_rows(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    frame, attributes, sources = _prediction_frame(DailyInferenceConfig())
    frame["ChampionEventId"] = _digest("wrong-event")
    reference = _publish(paths, frame, attributes, sources)

    with pytest.raises(ArtifactContractError, match="ChampionEventId"):
        PortfolioPredictionInputValidator(paths).read(_request(reference))


def test_rejects_prediction_reference_outside_daily_store(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    reference, _, _, _ = _valid_artifact(paths)
    misplaced = ArtifactReference(
        artifact_id=reference.artifact_id,
        stage=reference.stage,
        name=reference.name,
        manifest_path=f"predictions/offline/{reference.artifact_id}/manifest.json",
        manifest_sha256=reference.manifest_sha256,
        schema_version=reference.schema_version,
    )

    with pytest.raises(ArtifactContractError, match="outside the daily prediction store"):
        PortfolioPredictionInputValidator(paths).read(_request(misplaced))


def test_validated_input_retains_exact_feature_champion_and_holdings_lineage(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    reference, _, attributes, sources = _valid_artifact(paths)
    request = _request(reference)

    lineage = PortfolioPredictionInputValidator(paths).read(request).lineage

    feature = next(value for value in sources if value.stage is ArtifactStage.FEATURES)
    assert lineage.feature_reference == feature
    assert lineage.feature_data_fingerprint == attributes["feature_data_fingerprint"]
    assert lineage.champion_bundle_id == attributes["champion_bundle_id"]
    assert lineage.champion_event_id == attributes["champion_event_id"]
    assert lineage.champion_generation == attributes["champion_generation"]
    assert lineage.holdings_snapshot_id == request.holdings.snapshot_id
    assert lineage.holdings_data_fingerprint == request.holdings.data_fingerprint


def test_schema_v2_accepts_complete_four_quantile_prediction_contract(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    portfolio = PortfolioConfig(target_schema_version="2")
    inference = DailyInferenceConfig.from_target_config(portfolio.target_config)
    frame, attributes, sources = _prediction_frame(inference)
    reference = _publish(paths, frame, attributes, sources, inference)

    validated = PortfolioPredictionInputValidator(
        paths,
        config=portfolio,
        inference_config=inference,
    ).read(_request(reference))

    assert validated.lineage.target_schema_version == "2"
    assert validated.lineage.prediction_reference == reference
    assert len(inference.expected_model_keys()) == 14
    assert "PrePeakDrawdownQ50" in validated.dataframe
    assert "MaximumAdverseExcursionQ50" in validated.dataframe
    assert (
        "MaxAdverseExcursionAtMost5PctCalibratedProbability"
        in validated.dataframe
    )


def test_prediction_validator_rejects_cross_schema_configuration(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)

    with pytest.raises(ValueError, match="identical target schema"):
        PortfolioPredictionInputValidator(
            paths,
            config=PortfolioConfig(target_schema_version="2"),
            inference_config=DailyInferenceConfig(),
        )
