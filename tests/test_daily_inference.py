from __future__ import annotations

import ast
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.inference import (
    ChampionModelBundleLoader,
    DailyDecisionArtifactWriter,
    DailyInferenceConfig,
    DailyInferenceCoordinator,
    DailyInferenceRequest,
    DailyPredictionArtifactReader,
    DailyPredictionArtifactWriter,
)
from src.models.contracts import ModelFamily
from src.models.quantile import quantile_label


SHA = "a" * 64
DATE = pd.Timestamp("2026-09-04")


def _reference(stage: ArtifactStage, value: str = "a") -> ArtifactReference:
    digest = (value * 64)[:64]
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=f"test-{stage.value}",
        manifest_path=f"test/{value}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


class Adapter:
    def __init__(self, key, columns, seen):
        self.model_key = key
        self.feature_columns = columns
        self.seen = seen

    def predict_quantiles(self, X):
        self.seen.append((self.model_key, tuple(X.columns)))
        labels = tuple(quantile_label(value) for value in self.model_key.quantiles)
        values = pd.DataFrame(
            np.tile([1.0, 2.0, 3.0], (len(X), 1)), columns=labels, index=X.index
        )
        return SimpleNamespace(values=values, raw_values=values.copy(), projected=True)

    def predict_score(self, X):
        self.seen.append((self.model_key, tuple(X.columns)))
        return np.arange(len(X), dtype=float)


class Calibrator:
    def __init__(self, key):
        self.model_key_fingerprint = key.data_fingerprint
        self.data_fingerprint = key.data_fingerprint

    def predict(self, raw):
        return np.full(len(raw), 0.5)


class Classifier:
    def __init__(self, key, adapter, seen):
        self.key = key
        self.adapter = adapter
        self.seen = seen
        self.calibrator = Calibrator(key)

    def predict_raw_probability(self, X):
        self.seen.append((self.key, tuple(X.columns)))
        return np.full(len(X), 0.4)


def _runtime(*, incomplete: bool = False):
    config = DailyInferenceConfig()
    keys = config.expected_model_keys()
    schemas = []
    references = []
    loaded = {}
    seen = []
    for index, key in enumerate(keys):
        columns = ("f2", "f1") if index % 2 else ("f1", "f2")
        schema_hash = f"{index + 1:064x}"
        schema = SimpleNamespace(
            key=key, feature_columns=columns, data_fingerprint=schema_hash
        )
        model_artifact = _reference(ArtifactStage.MODELS, f"{index + 20:x}"[-1])
        reference = SimpleNamespace(
            key=key,
            reference=model_artifact,
            feature_schema_fingerprint=schema_hash,
        )
        adapter = Adapter(key, columns, seen)
        classifier = (
            Classifier(key, adapter, seen)
            if key.family is ModelFamily.CLASSIFICATION
            else None
        )
        loaded[id(reference)] = SimpleNamespace(
            reference=reference,
            adapter=adapter,
            calibrated_classifier=classifier,
            report=SimpleNamespace(
                calibrator_fingerprint=(
                    key.data_fingerprint
                    if key.family is ModelFamily.CLASSIFICATION
                    else None
                )
            ),
        )
        schemas.append(schema)
        references.append(reference)
    if incomplete:
        references = references[:-1]
    bundle_artifact = _reference(ArtifactStage.MODELS, "2")
    bundle_key = SimpleNamespace(required_model_keys=keys)
    bundle_reference = SimpleNamespace(
        reference=bundle_artifact,
        bundle_fingerprint="c" * 64,
        key=bundle_key,
    )
    bundle = SimpleNamespace(
        key=bundle_key,
        feature_schemas=tuple(schemas),
        model_references=tuple(references),
        configuration_fingerprint="d" * 64,
    )
    champion = SimpleNamespace(
        champion=SimpleNamespace(
            generation=7,
            event_reference=_reference(ArtifactStage.MODELS, "3"),
        ),
        bundle=SimpleNamespace(
            bundle=bundle,
            reference=bundle_reference,
            validation=SimpleNamespace(
                valid=True, coverage=SimpleNamespace(complete=True)
            ),
        ),
    )
    return config, champion, loaded, seen


class ChampionReader:
    def __init__(self, champion):
        self.champion = champion
        self.calls = 0

    def pin(self):
        self.calls += 1
        return self.champion


class ModelReader:
    def __init__(self, loaded):
        self.loaded = loaded
        self.calls = 0

    def read(self, reference):
        self.calls += 1
        return self.loaded[id(reference)]


class ModelBundleLoader:
    def __init__(self, config, champion, loaded):
        bundle = champion.bundle.bundle
        schemas = {value.key: value for value in bundle.feature_schemas}
        references = {value.key: value for value in bundle.model_references}
        models = {
            key: loaded[id(references[key])] for key in config.expected_model_keys()
        }
        required_features = tuple(
            dict.fromkeys(
                feature
                for key in config.expected_model_keys()
                for feature in schemas[key].feature_columns
            )
        )
        self.runtime = SimpleNamespace(
            resolved_champion=champion,
            expected_keys=config.expected_model_keys(),
            schemas=schemas,
            models=models,
            required_features=required_features,
            pinned=SimpleNamespace(
                bundle_reference=champion.bundle.reference,
                champion=champion.champion,
                model_references=tuple(bundle.model_references),
                feature_schemas=tuple(bundle.feature_schemas),
                configuration_fingerprint=bundle.configuration_fingerprint,
                model_keys=config.expected_model_keys(),
                bundle_id=champion.bundle.reference.reference.artifact_id,
                generation=champion.champion.generation,
                event_id=champion.champion.event_reference.artifact_id,
                horizons=config.horizons,
            ),
        )
        self.calls = 0

    def pin_champion(self):
        self.calls += 1
        return self.runtime

    def load(self):
        raise AssertionError("Coordinator must use the explicit pin_champion boundary.")


class FeatureInputResolver:
    def __init__(self):
        self.calls = 0

    def resolve(self, request, _bundle):
        self.calls += 1
        frame = pd.DataFrame(
            {
                "Date": [DATE, DATE],
                "Symbol": ["AAA", "BBB"],
                "f1": [1.0, 2.0],
                "f2": [3.0, 4.0],
            }
        )
        return SimpleNamespace(
            dataframe=frame,
            snapshot=SimpleNamespace(
                feature_reference=request.feature_reference,
                trading_date=request.inference_date,
                symbols=("AAA", "BBB"),
                feature_data_fingerprint="9" * 64,
            ),
        )


class ValidatedInput:
    def __init__(self, feature_input, bundle):
        self.dataframe = feature_input.dataframe
        self.snapshot = feature_input.snapshot
        self.bundle = bundle
        self.lineage = SimpleNamespace(
            bundle=bundle.pinned,
            feature_snapshot=feature_input.snapshot,
        )

    def for_model(self, key):
        columns = self.bundle.schemas[key].feature_columns
        return self.dataframe.loc[:, list(columns)]


class SchemaValidator:
    def __init__(self):
        self.calls = 0

    def validate(self, feature_input, bundle):
        self.calls += 1
        return ValidatedInput(feature_input, bundle)


class Writer:
    def __init__(self):
        self.frame = None

    def publish(self, forecast, *, code_version):
        self.frame = forecast.dataframe.copy(deep=True)
        return _reference(ArtifactStage.PREDICTIONS, "e")


def _wide_predictions(config, champion, models, feature_reference):
    writer = Writer()
    DailyInferenceCoordinator(
        config=config,
        model_bundle_loader=ModelBundleLoader(config, champion, models),
        feature_input_resolver=FeatureInputResolver(),
        schema_validator=SchemaValidator(),
        prediction_writer=writer,
    ).run(
        DailyInferenceRequest(DATE, feature_reference),
        code_version="test",
    )
    return writer.frame


def test_daily_inference_pins_once_and_preserves_every_frozen_schema_order():
    config, champion, loaded, seen = _runtime()
    bundle_loader = ModelBundleLoader(config, champion, loaded)
    feature_input_resolver = FeatureInputResolver()
    schema_validator = SchemaValidator()
    writer = Writer()
    coordinator = DailyInferenceCoordinator(
        config=config,
        model_bundle_loader=bundle_loader,
        feature_input_resolver=feature_input_resolver,
        schema_validator=schema_validator,
        prediction_writer=writer,
    )

    result = coordinator.run(
        DailyInferenceRequest(DATE, _reference(ArtifactStage.FEATURES, "f")),
        code_version="test",
    )

    assert bundle_loader.calls == 1
    assert feature_input_resolver.calls == 1
    assert schema_validator.calls == 1
    assert {value for _, value in seen} == {("f1", "f2"), ("f2", "f1")}
    assert len(seen) == len(config.expected_model_keys())
    assert result.champion_bundle_id == "2" * 64
    assert result.champion_event_id == "3" * 64
    assert result.feature_reference == _reference(ArtifactStage.FEATURES, "f")
    assert result.horizons == (5, 10)
    assert result.symbol_count == 2
    assert (
        result.request_fingerprint
        == DailyInferenceRequest(
            DATE, _reference(ArtifactStage.FEATURES, "f")
        ).data_fingerprint
    )
    assert result.row_count == 2 * len(config.horizons)
    assert set(writer.frame["ChampionBundleId"]) == {"2" * 64}
    assert set(writer.frame["ChampionGeneration"]) == {7}
    assert tuple(writer.frame.columns) == config.output.columns
    assert "Rank" not in writer.frame.columns
    assert writer.frame.set_index(["Horizon", "Symbol"])["DailyRank"].to_dict() == {
        (5, "AAA"): 2,
        (5, "BBB"): 1,
        (10, "AAA"): 2,
        (10, "BBB"): 1,
    }
    assert set(writer.frame["FeatureArtifactId"]) == {"f" * 64}
    assert set(writer.frame["FeatureDataFingerprint"]) == {"9" * 64}


def test_daily_inference_executes_exact_scoring_graph_in_order() -> None:
    events: list[str] = []
    feature_reference = _reference(ArtifactStage.FEATURES, "f")
    prediction_reference = _reference(ArtifactStage.PREDICTIONS, "e")
    request = DailyInferenceRequest(DATE, feature_reference)
    pinned = SimpleNamespace(
        bundle_id="2" * 64,
        generation=7,
        event_id="3" * 64,
        horizons=(5, 10),
    )
    champion = SimpleNamespace(pinned=pinned)
    snapshot = SimpleNamespace(
        trading_date=DATE,
        feature_reference=feature_reference,
        symbols=("AAA", "BBB"),
    )
    prepared_features = object()
    lineage = SimpleNamespace(bundle=pinned, feature_snapshot=snapshot)
    validated = SimpleNamespace(lineage=lineage)
    quantiles = object()
    classifiers = object()
    ranking = object()
    forecast = SimpleNamespace(
        lineage=lineage,
        summary=SimpleNamespace(row_count=4),
    )

    class RecordingBundleLoader:
        def pin_champion(self):
            events.append("pin_champion")
            return champion

    class RecordingFeatureResolver:
        def resolve(self, received_request, received_champion):
            assert received_request is request
            assert received_champion is champion
            events.append("resolve_prepared_features")
            return prepared_features

    class RecordingSchemaValidator:
        def validate(self, received_features, received_champion):
            assert received_features is prepared_features
            assert received_champion is champion
            events.append("validate_frozen_schemas")
            return validated

    class RecordingPredictor:
        def __init__(self, name, output):
            self.name = name
            self.output = output

        def predict(self, received_features, received_champion):
            assert received_features is validated
            assert received_champion is champion
            events.append(self.name)
            return self.output

    class RecordingAssembler:
        def assemble(self, **kwargs):
            assert kwargs == {
                "quantiles": quantiles,
                "classifiers": classifiers,
                "ranking": ranking,
                "lineage": lineage,
            }
            events.append("assemble")
            return forecast

    class RecordingWriter:
        def publish(self, received_forecast, *, code_version):
            assert received_forecast is forecast
            assert code_version == "test-version"
            events.append("publish")
            return prediction_reference

    result = DailyInferenceCoordinator(
        config=DailyInferenceConfig(),
        model_bundle_loader=RecordingBundleLoader(),
        feature_input_resolver=RecordingFeatureResolver(),
        schema_validator=RecordingSchemaValidator(),
        quantile_predictor=RecordingPredictor("predict_quantiles", quantiles),
        classifier_predictor=RecordingPredictor(
            "predict_classifiers", classifiers
        ),
        ranking_predictor=RecordingPredictor("predict_ranking", ranking),
        forecast_assembler=RecordingAssembler(),
        prediction_writer=RecordingWriter(),
    ).run(request, code_version="test-version")

    assert events == [
        "pin_champion",
        "resolve_prepared_features",
        "validate_frozen_schemas",
        "predict_quantiles",
        "predict_classifiers",
        "predict_ranking",
        "assemble",
        "publish",
    ]
    assert result.prediction_reference == prediction_reference
    assert result.feature_reference == feature_reference
    assert result.champion_bundle_id == pinned.bundle_id


def test_daily_inference_coordinator_has_no_preparation_or_training_imports() -> None:
    source_path = Path(__file__).resolve().parents[1] / "src/inference/coordinator.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=source_path.name)
    forbidden_prefixes = (
        "src.backtest",
        "src.dataset_builder",
        "src.evaluation",
        "src.execution",
        "src.feature_selection",
        "src.loaders",
        "src.models",
        "src.portfolio",
        "src.preprocessing",
        "src.refit",
        "src.registry",
        "src.targets",
    )
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    violations = sorted(
        name
        for name in imported
        if any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in forbidden_prefixes
        )
    )
    assert not violations, f"Scoring coordinator boundary violations: {violations}"


def test_daily_inference_rejects_partial_coverage_before_loading_models():
    config, champion, loaded, _ = _runtime(incomplete=True)
    champion_reader = ChampionReader(champion)
    model_reader = ModelReader(loaded)
    loader = ChampionModelBundleLoader(
        config=config,
        champion_reader=champion_reader,
        model_reader=model_reader,
    )

    with pytest.raises(ArtifactContractError, match="partial"):
        loader.pin_champion()

    assert champion_reader.calls == 1
    assert model_reader.calls == 0


def test_daily_inference_validates_schema_before_any_prediction() -> None:
    config, champion, loaded, seen = _runtime()

    class RejectingSchemaValidator:
        def validate(self, _feature_input, _bundle):
            raise ArtifactContractError("schema validation failed")

    writer = Writer()
    coordinator = DailyInferenceCoordinator(
        config=config,
        model_bundle_loader=ModelBundleLoader(config, champion, loaded),
        feature_input_resolver=FeatureInputResolver(),
        schema_validator=RejectingSchemaValidator(),
        prediction_writer=writer,
    )

    with pytest.raises(ArtifactContractError, match="schema validation failed"):
        coordinator.run(
            DailyInferenceRequest(DATE, _reference(ArtifactStage.FEATURES, "f")),
            code_version="test",
        )

    assert seen == []
    assert writer.frame is None


def test_daily_inference_releases_run_local_frames_when_publication_fails() -> None:
    config, champion, loaded, _ = _runtime()
    retained = {}

    class FailingWriter:
        def publish(self, forecast, *, code_version):
            retained["dataframe"] = weakref.ref(forecast.dataframe)
            raise ArtifactContractError("publication failed")

    coordinator = DailyInferenceCoordinator(
        config=config,
        model_bundle_loader=ModelBundleLoader(config, champion, loaded),
        feature_input_resolver=FeatureInputResolver(),
        schema_validator=SchemaValidator(),
        prediction_writer=FailingWriter(),
    )
    with pytest.raises(ArtifactContractError, match="publication failed"):
        coordinator.run(
            DailyInferenceRequest(DATE, _reference(ArtifactStage.FEATURES, "f")),
            code_version="test",
        )

    gc.collect()
    assert retained["dataframe"]() is None


def test_request_has_no_model_or_champion_override():
    assert set(DailyInferenceRequest.__dataclass_fields__) == {
        "as_of_date",
        "feature_reference",
        "symbols",
        "data_fingerprint",
    }
    with pytest.raises(ValueError, match="feature_reference"):
        DailyInferenceRequest()


def test_prediction_and_decision_artifacts_preserve_champion_lineage(tmp_path):
    config, champion, models, _ = _runtime()
    paths = Paths(project_root=tmp_path)
    feature_reference = _reference(ArtifactStage.FEATURES, "ab")
    inference = DailyInferenceCoordinator(
        paths,
        config=config,
        model_bundle_loader=ModelBundleLoader(config, champion, models),
        feature_input_resolver=FeatureInputResolver(),
        schema_validator=SchemaValidator(),
    ).run(
        DailyInferenceRequest(DATE, feature_reference),
        code_version="test",
    )
    prediction_reference = inference.prediction_reference
    loaded = DailyPredictionArtifactReader(paths).read(prediction_reference)
    assert tuple(loaded.dataframe.columns) == config.output.columns
    assert len(loaded.dataframe) == 4
    assert loaded.manifest.attributes["champion_bundle_id"] == "2" * 64
    assert loaded.manifest.attributes["row_count"] == 4
    assert loaded.manifest.attributes["model_count"] == 12
    assert loaded.manifest.attributes["feature_schema_count"] == 12
    assert loaded.manifest.configuration_fingerprint == (
        config.configuration_fingerprint
    )
    assert prediction_reference.manifest_path.startswith(
        f"predictions/daily/{DATE.date().isoformat()}/"
    )

    decisions = pd.DataFrame(
        {
            "Date": [DATE],
            "Symbol": ["AAA"],
            "ChampionBundleId": ["2" * 64],
            "ChampionGeneration": [7],
            "Selected": [True],
        }
    )
    result = DailyDecisionArtifactWriter(paths).write(
        decisions,
        prediction_reference,
        champion,
        code_version="test",
    )
    reloaded = DailyPredictionArtifactReader(paths).read(result.decision_reference)
    assert reloaded.dataframe.equals(decisions)
    assert (
        reloaded.manifest.attributes["prediction_artifact_id"]
        == prediction_reference.artifact_id
    )

    invalid = decisions.assign(ChampionBundleId="0" * 64)
    with pytest.raises(ArtifactContractError, match="Every decision"):
        DailyDecisionArtifactWriter(paths).write(
            invalid,
            prediction_reference,
            champion,
            code_version="test",
        )

    champion.champion.event_reference = _reference(ArtifactStage.MODELS, "4")
    with pytest.raises(ArtifactContractError, match="Decision champion differs"):
        DailyDecisionArtifactWriter(paths).write(
            decisions, prediction_reference, champion, code_version="test"
        )


def test_daily_prediction_manifest_contains_complete_lineage(tmp_path):
    config, champion, models, _ = _runtime()
    paths = Paths(project_root=tmp_path)
    feature_reference = _reference(ArtifactStage.FEATURES, "ab")
    frame = _wide_predictions(config, champion, models, feature_reference)

    reference = DailyPredictionArtifactWriter(paths, config=config).write(
        frame,
        champion,
        feature_reference,
        code_version="test-v2",
    )
    loaded = DailyPredictionArtifactReader(paths).read(reference)

    manifest_path = reference.resolve(paths.data_dir)
    assert manifest_path.parts[-5:] == (
        "predictions",
        "daily",
        DATE.date().isoformat(),
        reference.artifact_id,
        "manifest.json",
    )
    assert {path.name for path in manifest_path.parent.iterdir()} == {
        "manifest.json",
        "predictions.joblib",
    }
    attributes = loaded.manifest.attributes
    assert attributes["champion_bundle_id"] == "2" * 64
    assert attributes["champion_event_id"] == "3" * 64
    assert attributes["champion_generation"] == 7
    assert attributes["feature_artifact_id"] == "ab" * 32
    assert attributes["feature_data_fingerprint"] == "9" * 64
    assert attributes["selected_trading_date"] == DATE.date().isoformat()
    assert attributes["row_count"] == 4
    assert attributes["symbol_count"] == 2
    assert attributes["horizon_count"] == 2
    assert loaded.manifest.code_version == "test-v2"
    assert loaded.manifest.configuration_fingerprint == (
        config.configuration_fingerprint
    )
    for key, model in zip(
        config.expected_model_keys(),
        champion.bundle.bundle.model_references,
        strict=True,
    ):
        assert attributes[f"model_artifact_id:{key.name}"] == (
            model.reference.artifact_id
        )
    for key, schema in zip(
        config.expected_model_keys(),
        champion.bundle.bundle.feature_schemas,
        strict=True,
    ):
        assert attributes[f"feature_schema_fingerprint:{key.name}"] == (
            schema.data_fingerprint
        )


def test_interrupted_daily_publication_exposes_no_partial_generation(
    tmp_path,
    monkeypatch,
):
    config, champion, models, _ = _runtime()
    paths = Paths(project_root=tmp_path)
    feature_reference = _reference(ArtifactStage.FEATURES, "ab")
    frame = _wide_predictions(config, champion, models, feature_reference)

    def interrupt(_source, _destination):
        raise OSError("simulated publication interruption")

    monkeypatch.setattr("src.inference.artifact_writer.os.replace", interrupt)
    with pytest.raises(OSError, match="simulated publication interruption"):
        DailyPredictionArtifactWriter(paths, config=config).write(
            frame,
            champion,
            feature_reference,
            code_version="test",
        )

    date_root = paths.prediction_data_dir / "daily" / DATE.date().isoformat()
    assert not date_root.exists() or not any(date_root.iterdir())
    staging_root = paths.prediction_data_dir / "daily" / ".staging"
    assert not any(staging_root.iterdir())


def test_daily_prediction_reader_detects_corrupted_payload(tmp_path):
    config, champion, models, _ = _runtime()
    paths = Paths(project_root=tmp_path)
    feature_reference = _reference(ArtifactStage.FEATURES, "ab")
    frame = _wide_predictions(config, champion, models, feature_reference)
    reference = DailyPredictionArtifactWriter(paths, config=config).write(
        frame,
        champion,
        feature_reference,
        code_version="test",
    )
    payload = reference.resolve(paths.data_dir).parent / "predictions.joblib"
    with payload.open("ab") as stream:
        stream.write(b"corruption")

    with pytest.raises(ArtifactContractError, match="partition"):
        DailyPredictionArtifactReader(paths).read(reference)
