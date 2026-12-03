"""Filesystem-backed daily-inference integration and fail-closed tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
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
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
    TARGET_TIME_TO_PEAK,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from config.paths import Paths
from src.backtest import BacktestKey, BacktestRunReference
from src.core import StockData
from src.core.artifacts import ArtifactColumn, ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.features.artifact_io import FeatureDataWriter
from src.features.base import FeatureSet
from src.features.cross_sectional_artifact import (
    CROSS_SECTIONAL_ARTIFACT_NAME,
    CrossSectionalArtifactReader,
    CrossSectionalArtifactWriter,
)
from src.inference import (
    ChampionModelBundleLoader,
    DailyInferenceConfig,
    DailyInferenceCoordinator,
    DailyInferenceRequest,
    DailyPredictionArtifactReader,
)
from src.models import ModelFamily, PredictionPartition
from src.models.quantile import quantile_label
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelReference,
    ProductionRefitConfig,
    ProductionRefitKey,
    SelectedParameterSet,
)
from src.registry import (
    CHAMPION_POINTER_NAME,
    CandidateGateResult,
    ChampionPointerReader,
    ChampionPromoter,
    ModelBundleKey,
    ProductionCandidateAcceptanceResult,
    ProductionModelBundle,
    ProductionModelBundleReader,
    ProductionModelBundleReference,
    ProductionModelBundleWriter,
    PromotionDecision,
    RegistryDecisionStatus,
    RegistryReader,
)
from src.preprocessing import ProcessedDataWriter
from src.targets import TargetConfig, TargetDatasetReference


def _digest(marker: int) -> str:
    return f"{marker:064x}"


def _artifact(stage: ArtifactStage, name: str, marker: int) -> ArtifactReference:
    return ArtifactReference(
        artifact_id=_digest(marker),
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/fixture/{marker}/manifest.json",
        manifest_sha256=_digest(marker + 10_000),
        schema_version="1",
    )


class _AcceptBundleSources:
    def validate(self, bundle: ProductionModelBundle) -> None:
        assert bundle.coverage.complete


class _ApproveCandidate:
    def evaluate(
        self,
        reference: ProductionModelBundleReference,
        *,
        operator: str,
    ) -> ProductionCandidateAcceptanceResult:
        assert operator == "integration-test"
        gate = CandidateGateResult(
            name="integration_fixture",
            passed=True,
            message="Synthetic candidate is approved for inference integration.",
            evidence_fingerprint=_digest(9_001),
        )
        decision = PromotionDecision(
            bundle_reference=reference,
            validation_fingerprint=_digest(9_002),
            status=RegistryDecisionStatus.APPROVED,
            gates=(gate.name,),
            failures=(),
            decided_at_utc=datetime.now(tz=UTC),
        )
        return ProductionCandidateAcceptanceResult(
            bundle_reference=reference,
            bundle_validation=None,
            gates=(gate,),
            decision=decision,
        )


def _bundle(
    *,
    horizons: tuple[int, ...],
    target_schema_version: str = "1",
) -> ProductionModelBundle:
    refit_config = ProductionRefitConfig.from_target_config(
        TargetConfig(horizons=horizons, schema_version=target_schema_version)
    )
    config_fingerprint = configuration_fingerprint(refit_config)
    training_features = _artifact(
        ArtifactStage.FEATURES,
        CROSS_SECTIONAL_ARTIFACT_NAME,
        10,
    )
    target = TargetDatasetReference(
        dataset_id=_digest(11),
        dataset_name="canonical-targets",
        manifest_path="targets/canonical-targets/fixture/manifest.json",
        manifest_sha256=_digest(12),
        schema_version=target_schema_version,
        data_fingerprint=_digest(13),
    )
    refit_key = ProductionRefitKey(
        as_of_date="2026-09-03",
        feature_artifact_id=training_features.artifact_id,
        target_dataset_id=target.dataset_id,
        configuration_fingerprint=config_fingerprint,
    )
    keys = refit_config.expected_model_keys()
    parameters: list[SelectedParameterSet] = []
    schemas: list[FrozenFeatureSchema] = []
    models: list[ProductionModelReference] = []
    for index, key in enumerate(keys, start=100):
        selected = SelectedParameterSet(
            key=key,
            parameters={
                "n_estimators": 2,
                "objective": (
                    "rank:ndcg"
                    if key.family is ModelFamily.RANKING
                    else (
                        "binary:logistic"
                        if key.family is ModelFamily.CLASSIFICATION
                        else "reg:quantileerror"
                    )
                ),
            },
            source_model_references=(
                _artifact(ArtifactStage.MODELS, "trained_model:fold-0", index),
            ),
            source_fold_ids=(0,),
            selection_metric="validation_metric",
            configuration_fingerprint=_digest(index + 500),
        )
        schema = FrozenFeatureSchema(
            key=key,
            feature_columns=("FeatureA", "FeatureB"),
            feature_dtypes=("float64", "float64"),
            source_selection_references=(
                _artifact(
                    ArtifactStage.FEATURES,
                    "supervised_selection:fold-0",
                    index + 1_000,
                ),
            ),
            source_fold_ids=(0,),
            configuration_fingerprint=_digest(index + 1_500),
        )
        model_artifact = _artifact(
            ArtifactStage.MODELS,
            f"production_model:{key.name}",
            index + 2_000,
        )
        model = ProductionModelReference(
            refit_key=refit_key,
            key=key,
            reference=model_artifact,
            training_spec_fingerprint=_digest(index + 2_500),
            parameter_fingerprint=selected.data_fingerprint,
            feature_schema_fingerprint=schema.data_fingerprint,
            training_cutoff="2026-09-03",
        )
        parameters.append(selected)
        schemas.append(schema)
        models.append(model)
    evaluation = EvaluationRunReference(
        reference=_artifact(ArtifactStage.EVALUATION, "model_evaluation", 4_000),
        evaluation_fingerprint=_digest(4_001),
        acceptance_status=AcceptanceStatus.PASS,
    )
    backtests = tuple(
        BacktestRunReference(
            key=BacktestKey(
                strategy_name="production-candidate",
                horizon=horizon,
                partition=PredictionPartition.TEST,
                fold_ids=(0, 1),
            ),
            reference=_artifact(
                ArtifactStage.BACKTEST,
                BacktestKey(
                    strategy_name="production-candidate",
                    horizon=horizon,
                    partition=PredictionPartition.TEST,
                    fold_ids=(0, 1),
                ).artifact_name,
                4_100 + horizon,
            ),
            backtest_fingerprint=_digest(4_200 + horizon),
        )
        for horizon in horizons
    )
    return ProductionModelBundle(
        key=ModelBundleKey(refit_key, keys),
        model_references=tuple(models),
        parameter_sets=tuple(parameters),
        feature_schemas=tuple(schemas),
        feature_reference=training_features,
        target_reference=target,
        evaluation_reference=evaluation,
        backtest_references=backtests,
        code_version="integration-models-v1",
        configuration_fingerprint=config_fingerprint,
    )


def _stock_frame(dates: pd.DatetimeIndex, offset: float) -> pd.DataFrame:
    close = 100.0 + offset + np.arange(len(dates), dtype=float)
    return pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: ["1405/06/13", "1405/06/14"],
            WEEKDAY_COLUMN: dates.day_name(),
            VALUE: 1_000_000.0 + offset,
            VOLUME: 10_000.0 + offset,
            OPEN: close - 0.5,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
            FINAL: close,
        }
    )


def _publish_features(paths: Paths):
    dates = pd.to_datetime(["2026-09-04", "2026-09-05"])
    feature_writer = FeatureDataWriter(paths)
    feature_references = []
    panels = []
    for offset, symbol in enumerate(("AAA", "BBB")):
        source = _stock_frame(dates, float(offset))
        processed = (
            ProcessedDataWriter(paths)
            .write(
                StockData(symbol, source),
                configuration_fingerprint=_digest(5_000),
                code_version="integration-processed-v1",
            )
            .reference
        )
        featured = source.copy(deep=True)
        featured["FeatureA"] = np.array([1.0, 2.0]) + offset
        featured["FeatureB"] = np.array([3.0, 4.0]) + offset
        feature_set = FeatureSet(
            featured,
            metadata={"source_columns": tuple(source.columns)},
        )
        feature_set.add_feature_group(
            "integration",
            ["FeatureA", "FeatureB"],
            owner_name="IntegrationFixture",
        )
        feature_references.append(
            feature_writer.write(
                symbol,
                feature_set,
                source_reference=processed,
                configuration_fingerprint=_digest(5_001),
                code_version="integration-features-v1",
            ).reference
        )
        panel = featured.loc[:, [DATE_COLUMN, "FeatureA", "FeatureB"]].copy()
        panel.insert(1, "Symbol", symbol)
        panels.append(panel)
    cross_section = FeatureSet(
        pd.concat(panels, ignore_index=True).sort_values(
            [DATE_COLUMN, "Symbol"], kind="stable", ignore_index=True
        ),
        metadata={"source_columns": (DATE_COLUMN, "Symbol")},
    )
    cross_section.add_feature_group(
        "integration",
        ["FeatureA", "FeatureB"],
        owner_name="IntegrationFixture",
    )
    return CrossSectionalArtifactWriter(paths).write(
        cross_section,
        source_references=tuple(feature_references),
        configuration_fingerprint=_digest(5_002),
        code_version="integration-cross-section-v1",
        date_column=DATE_COLUMN,
        symbol_column="Symbol",
    )


class _Adapter:
    def __init__(self, key, feature_columns):
        self.model_key = key
        self.feature_columns = feature_columns

    def predict_quantiles(self, X):
        values = {
            TARGET_MAX_RETURN: (0.30, 0.20, 0.40),
            TARGET_MAX_DRAWDOWN: (0.01, 0.02, 0.03),
            TARGET_PRE_PEAK_DRAWDOWN: (0.01, 0.02, 0.03),
            TARGET_MAX_ADVERSE_EXCURSION: (0.04, 0.07, 0.12),
            TARGET_TIME_TO_PEAK: (1.0, 2.0, 3.0),
        }[self.model_key.target_name]
        labels = tuple(quantile_label(value) for value in self.model_key.quantiles)
        raw = pd.DataFrame(
            np.tile(values, (len(X), 1)),
            columns=labels,
            index=X.index,
        )
        return SimpleNamespace(raw_values=raw, values=raw.copy(), projected=False)

    def predict_score(self, X):
        return np.full(len(X), 0.75)


class _Calibrator:
    def __init__(self, key, data_fingerprint):
        self.model_key_fingerprint = key.data_fingerprint
        self.data_fingerprint = data_fingerprint

    def predict(self, raw):
        return np.asarray(raw, dtype=float) + 0.1


class _Classifier:
    def __init__(self, adapter, calibrator, *, invalid_probability: bool):
        self.adapter = adapter
        self.calibrator = calibrator
        self.invalid_probability = invalid_probability

    def predict_raw_probability(self, X):
        result = np.full(len(X), 0.4)
        if self.invalid_probability:
            result[0] = np.nan
        return result


class _ModelReader:
    def __init__(self, bundle: ProductionModelBundle, *, invalid_probability=False):
        self.schemas = {value.key: value for value in bundle.feature_schemas}
        self.invalid_probability = invalid_probability
        self.calls = 0

    def read(self, reference):
        self.calls += 1
        key = reference.key
        schema = self.schemas[key]
        adapter = _Adapter(key, schema.feature_columns)
        calibrator_fingerprint = reference.reference.artifact_id
        calibrated = None
        if key.family is ModelFamily.CLASSIFICATION:
            calibrated = _Classifier(
                adapter,
                _Calibrator(key, calibrator_fingerprint),
                invalid_probability=self.invalid_probability,
            )
        return SimpleNamespace(
            reference=reference,
            adapter=adapter,
            calibrated_classifier=calibrated,
            manifest=SimpleNamespace(
                columns=tuple(
                    ArtifactColumn(name, dtype, True, "feature")
                    for name, dtype in zip(
                        schema.feature_columns,
                        schema.feature_dtypes,
                        strict=True,
                    )
                ),
                attributes={"feature_schema_fingerprint": schema.data_fingerprint},
            ),
            report=SimpleNamespace(
                key=key,
                feature_schema_fingerprint=schema.data_fingerprint,
                calibrator_fingerprint=(
                    calibrator_fingerprint
                    if key.family is ModelFamily.CLASSIFICATION
                    else None
                ),
            ),
        )


def _coordinator_environment(
    paths: Paths,
    *,
    invalid_probability: bool = False,
    target_schema_version: str = "1",
):
    config = DailyInferenceConfig(
        horizons=(5, 10),
        target_schema_version=target_schema_version,
    )
    bundle = _bundle(
        horizons=config.horizons,
        target_schema_version=target_schema_version,
    )
    source_validator = _AcceptBundleSources()
    bundle_reference = (
        ProductionModelBundleWriter(
            paths,
            source_validator=source_validator,
        )
        .write(bundle)
        .reference
    )
    bundle_reader = ProductionModelBundleReader(
        paths,
        source_validator=source_validator,
    )
    registry = RegistryReader(paths, bundle_reader=bundle_reader)
    champion = ChampionPromoter(
        paths,
        registry_reader=registry,
        bundle_reader=bundle_reader,
        acceptance_gate=_ApproveCandidate(),
    ).promote(
        bundle_reference,
        expected_champion=None,
        operator="integration-test",
        reason="exercise the complete daily inference pipeline",
        code_version="integration-registry-v1",
    )
    cross_section = _publish_features(paths)
    model_reader = _ModelReader(
        bundle,
        invalid_probability=invalid_probability,
    )
    bundle_loader = ChampionModelBundleLoader(
        paths,
        config=config,
        champion_reader=ChampionPointerReader(paths, registry_reader=registry),
        model_reader=model_reader,
    )
    coordinator = DailyInferenceCoordinator(
        paths,
        config=config,
        model_bundle_loader=bundle_loader,
    )
    return coordinator, config, bundle, champion, cross_section, model_reader


def _prediction_manifests(paths: Paths) -> list[Path]:
    return list(Path(paths.prediction_data_dir).glob("daily/*/*/manifest.json"))


def test_daily_inference_end_to_end_pins_scores_and_publishes_two_horizons(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator, config, bundle, champion, cross_section, model_reader = (
        _coordinator_environment(paths)
    )
    request = DailyInferenceRequest(
        feature_reference=cross_section.reference,
        symbols=("BBB", "AAA"),
    )

    first = coordinator.run(request, code_version="integration-inference-v1")
    second = coordinator.run(request, code_version="integration-inference-v1")
    loaded = DailyPredictionArtifactReader(paths).read(first.prediction_reference)
    frame = loaded.dataframe

    assert first.prediction_reference == second.prediction_reference
    assert first.inference_date == pd.Timestamp("2026-09-05")
    assert first.champion_bundle_id == champion.bundle_reference.reference.artifact_id
    assert first.champion_generation == champion.generation == 1
    assert first.feature_reference == cross_section.reference
    assert first.horizons == (5, 10)
    assert first.symbol_count == 2
    assert first.row_count == 4
    assert model_reader.calls == 2 * len(config.expected_model_keys())
    assert tuple(frame.columns) == config.output.columns
    assert len(frame) == 4
    assert set(frame["ChampionBundleId"]) == {first.champion_bundle_id}
    assert set(frame["ChampionEventId"]) == {first.champion_event_id}
    assert set(frame["FeatureArtifactId"]) == {cross_section.reference.artifact_id}
    assert set(frame["MaximumReturnRawQ10"]) == {0.30}
    assert set(frame["MaximumReturnRawQ50"]) == {0.20}
    assert set(frame["MaximumReturnQ10"]) == {0.25}
    assert set(frame["MaximumReturnQ50"]) == {0.25}
    assert frame["MaximumReturnQuantileCrossingCorrected"].all()
    assert set(frame["ReturnAtLeast10PctRawProbability"]) == {0.4}
    assert set(frame["ReturnAtLeast10PctCalibratedProbability"]) == {0.5}
    assert frame.set_index(["Horizon", "Symbol"])["DailyRank"].to_dict() == {
        (5, "AAA"): 1,
        (5, "BBB"): 2,
        (10, "AAA"): 1,
        (10, "BBB"): 2,
    }
    assert loaded.manifest.attributes["model_count"] == len(bundle.model_references)
    generation = first.prediction_reference.resolve(paths.data_dir).parent
    assert {path.name for path in generation.iterdir()} == {
        "manifest.json",
        "predictions.joblib",
    }
    assert len(_prediction_manifests(paths)) == 1


def test_schema_v2_daily_inference_publishes_complete_four_quantile_coverage(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator, config, bundle, _, cross_section, model_reader = (
        _coordinator_environment(paths, target_schema_version="2")
    )

    result = coordinator.run(
        DailyInferenceRequest(feature_reference=cross_section.reference),
        code_version="integration-inference-schema-v2",
    )
    loaded = DailyPredictionArtifactReader(paths).read(result.prediction_reference)
    frame = loaded.dataframe

    assert config.target_schema_version == "2"
    assert config.expected_models_per_horizon == 7
    assert len(bundle.model_references) == 14
    assert model_reader.calls == len(config.expected_model_keys())
    assert loaded.manifest.schema_version == "3"
    assert loaded.manifest.attributes["model_count"] == 14
    assert tuple(frame.columns) == config.output.columns
    assert set(frame["PrePeakDrawdownQ50"]) == {0.02}
    assert set(frame["MaximumAdverseExcursionQ50"]) == {0.07}
    assert set(frame["MaxAdverseExcursionAtMost5PctRawProbability"]) == {0.4}
    assert set(
        frame["MaxAdverseExcursionAtMost5PctCalibratedProbability"]
    ) == {0.5}
    assert "MaximumDrawdownQ50" not in frame
    assert "DrawdownAtMost5PctRawProbability" not in frame


def test_daily_inference_rejects_champion_from_different_target_schema_before_load(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator, _, _, _, _, model_reader = _coordinator_environment(
        paths,
        target_schema_version="2",
    )
    wrong_config = DailyInferenceConfig(horizons=(5, 10))
    loader = ChampionModelBundleLoader(
        paths,
        config=wrong_config,
        champion_reader=coordinator.model_bundle_loader.champion_reader,
        model_reader=model_reader,
    )

    with pytest.raises(ArtifactContractError, match="partial, duplicate, or unexpected"):
        loader.pin_champion()

    assert model_reader.calls == 0


def test_daily_inference_uses_isolated_features_and_shared_production_state(
    tmp_path,
) -> None:
    offline = Paths(project_root=tmp_path)
    daily = offline.for_daily_inference({})
    offline_latest = Path(offline.feature_data_dir) / "cross_sectional/LATEST.json"
    offline_latest.parent.mkdir(parents=True, exist_ok=True)
    offline_latest.write_text("offline-feature-pointer", encoding="utf-8")

    coordinator, config, bundle, champion, cross_section, _model_reader = (
        _coordinator_environment(daily)
    )
    result = coordinator.run(
        DailyInferenceRequest(
            feature_reference=cross_section.reference,
            symbols=("BBB", "AAA"),
        ),
        code_version="daily-isolation-inference-v1",
    )
    prediction = DailyPredictionArtifactReader(daily).read(
        result.prediction_reference
    )

    required_features = tuple(
        dict.fromkeys(
            name
            for schema in bundle.feature_schemas
            for name in schema.feature_columns
        )
    )
    feature_parts = tuple(
        CrossSectionalArtifactReader(daily).iter_partitions(
            cross_section.reference,
            columns=(DATE_COLUMN, "Symbol", *required_features),
        )
    )
    feature_frame = pd.concat(
        [part.dataframe for part in feature_parts],
        ignore_index=True,
    )
    selected = feature_frame.loc[
        feature_frame[DATE_COLUMN] == feature_frame[DATE_COLUMN].max(),
        [DATE_COLUMN, "Symbol", *required_features],
    ].sort_values("Symbol", kind="stable", ignore_index=True)

    assert cross_section.reference.manifest_path.startswith("inference/features/")
    assert offline_latest.read_text(encoding="utf-8") == "offline-feature-pointer"
    assert daily.model_data_dir == offline.model_data_dir
    assert daily.prediction_data_dir == offline.prediction_data_dir
    champion_path = (
        Path(offline.model_data_dir) / "registry" / CHAMPION_POINTER_NAME
    )
    assert champion_path.is_file()
    assert champion.bundle_reference.reference.resolve(offline.data_dir).is_file()

    frame = prediction.dataframe
    assert set(frame["FeatureArtifactId"]) == {
        cross_section.reference.artifact_id
    }
    assert set(frame["FeatureDataFingerprint"]) == {fingerprint(selected)}
    for schema in bundle.feature_schemas:
        model_input = selected.loc[:, list(schema.feature_columns)]
        assert tuple(model_input.columns) == schema.feature_columns
        assert tuple(str(model_input[name].dtype) for name in model_input) == (
            schema.feature_dtypes
        )
    assert prediction.manifest.attributes["feature_artifact_id"] == (
        cross_section.reference.artifact_id
    )
    assert prediction.manifest.attributes["feature_data_fingerprint"] == (
        fingerprint(selected)
    )


def test_daily_inference_fails_before_feature_access_without_a_champion(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)

    with pytest.raises(ArtifactContractError, match="No production champion"):
        DailyInferenceCoordinator(paths).run(
            DailyInferenceRequest(
                feature_reference=_artifact(
                    ArtifactStage.FEATURES,
                    CROSS_SECTIONAL_ARTIFACT_NAME,
                    999,
                )
            ),
            code_version="integration-inference-v1",
        )

    assert _prediction_manifests(paths) == []


def test_daily_inference_rejects_corrupt_feature_payload_without_publication(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator, _, _, _, cross_section, _ = _coordinator_environment(paths)
    payload = (
        cross_section.artifact_dir / cross_section.manifest.partitions[0].relative_path
    )
    payload.write_bytes(payload.read_bytes() + b"corrupt")

    with pytest.raises(ArtifactContractError, match="size mismatch|checksum mismatch"):
        coordinator.run(
            DailyInferenceRequest(feature_reference=cross_section.reference),
            code_version="integration-inference-v1",
        )

    assert _prediction_manifests(paths) == []


def test_daily_inference_rejects_corrupt_champion_pointer_without_publication(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator, _, _, _, cross_section, _ = _coordinator_environment(paths)
    pointer = Path(paths.model_data_dir) / "registry" / "CHAMPION.json"
    pointer.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ArtifactContractError, match="pointer is invalid JSON"):
        coordinator.run(
            DailyInferenceRequest(feature_reference=cross_section.reference),
            code_version="integration-inference-v1",
        )

    assert _prediction_manifests(paths) == []


def test_daily_inference_rejects_non_finite_model_output_without_publication(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    coordinator, _, _, _, cross_section, _ = _coordinator_environment(
        paths,
        invalid_probability=True,
    )

    with pytest.raises(ArtifactContractError, match=r"finite vector in \[0, 1\]"):
        coordinator.run(
            DailyInferenceRequest(feature_reference=cross_section.reference),
            code_version="integration-inference-v1",
        )

    assert _prediction_manifests(paths) == []
