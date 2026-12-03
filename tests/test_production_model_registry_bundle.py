"""Candidate bundle identity, codec, and immutable persistence tests."""

from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.constants import TARGET_RELEVANCE
from config.paths import Paths
from src.backtest import BacktestKey, BacktestRunReference
from src.core.artifacts import ArtifactColumn, ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.evaluation import AcceptancePhase
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.inference import (
    ChampionModelBundleLoader,
    DailyInferenceConfig,
    DailyInferenceCoordinator,
    DailyInferenceRequest,
    FeatureSnapshotReference,
    PinnedModelBundle,
    ResolvedInferenceInput,
)
from src.models import ModelFamily, ModelKey, ModelStage, PredictionPartition
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelReference,
    ProductionRefitConfig,
    ProductionRefitKey,
    SelectedParameterSet,
)
from src.registry import (
    BacktestAcceptanceConfig,
    BundleValidationReport,
    CandidateAcceptanceConfig,
    CandidateGateResult,
    CandidatePromotionRejectedError,
    ChampionReference,
    ChampionPointerReader,
    ChampionCompareAndSwapError,
    ChampionPromoter,
    ModelBundleKey,
    ProductionModelBundle,
    ProductionModelBundleReader,
    ProductionModelBundleReference,
    ProductionModelBundleWriter,
    ProductionCandidateAcceptanceGate,
    ProductionCandidateAcceptanceResult,
    PromotionDecision,
    PromotionEvent,
    RegistryDecisionStatus,
    RegistryEventWriter,
    RegistryReader,
    RollbackAlreadyCurrentBundleError,
    RollbackIncompatibleBundleError,
    RollbackManager,
    RollbackNotPreviouslyPromotedError,
    RollbackEvent,
)
from src.registry.reader import LoadedProductionModelBundle
from src.registry._codec import (
    decode_bundle,
    decode_registry_event,
    encode_bundle,
    encode_registry_event,
)
from src.targets import TargetConfig, TargetDatasetReference


def _digest(marker: int) -> str:
    return f"{marker:064x}"


def _artifact(
    stage: ArtifactStage,
    name: str,
    marker: int,
) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


class _AcceptSources:
    def __init__(self) -> None:
        self.calls = 0

    def validate(self, bundle: ProductionModelBundle) -> None:
        assert bundle.coverage.complete
        self.calls += 1


def _bundle(
    *,
    horizons: tuple[int, ...] = (5, 10),
    target_schema_version: str = "1",
) -> ProductionModelBundle:
    config = ProductionRefitConfig.from_target_config(
        TargetConfig(
            horizons=horizons,
            schema_version=target_schema_version,
            relevance_formula_version=(
                "3" if target_schema_version == "3" else "2"
            ),
        )
    )
    configuration = configuration_fingerprint(config)
    feature = _artifact(
        ArtifactStage.FEATURES,
        CROSS_SECTIONAL_ARTIFACT_NAME,
        10,
    )
    target_digest = _digest(11)
    target = TargetDatasetReference(
        dataset_id=target_digest,
        dataset_name="canonical-targets",
        manifest_path=f"targets/canonical-targets/{target_digest}/manifest.json",
        manifest_sha256=_digest(12),
        schema_version=target_schema_version,
        data_fingerprint=_digest(13),
    )
    refit = ProductionRefitKey(
        as_of_date="2026-08-31",
        feature_artifact_id=feature.artifact_id,
        target_dataset_id=target.dataset_id,
        configuration_fingerprint=configuration,
    )
    keys = config.expected_model_keys()
    parameter_sets = []
    schemas = []
    models = []
    for index, key in enumerate(keys, start=20):
        parameters = SelectedParameterSet(
            key=key,
            parameters={
                "n_estimators": 100,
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
            configuration_fingerprint=_digest(100 + index),
        )
        schema = FrozenFeatureSchema(
            key=key,
            feature_columns=("FeatureA", "FeatureB"),
            feature_dtypes=("float64", "float64"),
            source_selection_references=(
                _artifact(
                    ArtifactStage.FEATURES,
                    "supervised_selection:fold-0",
                    200 + index,
                ),
            ),
            source_fold_ids=(0,),
            configuration_fingerprint=_digest(300 + index),
        )
        model_artifact = _artifact(
            ArtifactStage.MODELS,
            f"production_model:{key.name}",
            400 + index,
        )
        model = ProductionModelReference(
            refit_key=refit,
            key=key,
            reference=model_artifact,
            training_spec_fingerprint=_digest(500 + index),
            parameter_fingerprint=parameters.data_fingerprint,
            feature_schema_fingerprint=schema.data_fingerprint,
            training_cutoff="2026-08-20",
        )
        parameter_sets.append(parameters)
        schemas.append(schema)
        models.append(model)
    evaluation = EvaluationRunReference(
        reference=_artifact(ArtifactStage.EVALUATION, "model_evaluation", 900),
        evaluation_fingerprint=_digest(901),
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
                910 + horizon,
            ),
            backtest_fingerprint=_digest(920 + horizon),
        )
        for horizon in horizons
    )
    return ProductionModelBundle(
        key=ModelBundleKey(refit, keys),
        model_references=tuple(reversed(models)),
        parameter_sets=tuple(reversed(parameter_sets)),
        feature_schemas=tuple(reversed(schemas)),
        feature_reference=feature,
        target_reference=target,
        evaluation_reference=evaluation,
        backtest_references=tuple(reversed(backtests)),
        code_version="test-v1",
        configuration_fingerprint=configuration,
    )


def test_bundle_requires_exact_six_model_coverage_per_horizon() -> None:
    bundle = _bundle()
    assert bundle.coverage.complete
    assert len(bundle.model_references) == 12
    assert bundle.key.horizons == (5, 10)
    assert all(
        sum(reference.key.horizon == horizon for reference in bundle.model_references)
        == 6
        for horizon in bundle.key.horizons
    )

    with pytest.raises(ValueError, match="Every bundle horizon"):
        ModelBundleKey(
            bundle.key.refit_key,
            bundle.key.required_model_keys[:-1],
        )


def test_schema_v2_bundle_requires_exact_seven_model_coverage_per_horizon() -> None:
    bundle = _bundle(target_schema_version="2")

    assert bundle.coverage.complete
    assert bundle.key.target_schema_version == "2"
    assert bundle.target_reference.schema_version == "2"
    assert len(bundle.model_references) == 14
    assert all(
        sum(reference.key.horizon == horizon for reference in bundle.model_references)
        == 7
        for horizon in bundle.key.horizons
    )
    with pytest.raises(ValueError, match="canonical target-schema coverage"):
        ModelBundleKey(
            bundle.key.refit_key,
            tuple(
                key
                for key in bundle.key.required_model_keys
                if "MaxAdverseExcursion" not in key.target_name
            ),
        )


def test_schema_v3_bundle_requires_exact_five_model_coverage_per_horizon() -> None:
    bundle = _bundle(target_schema_version="3")

    assert bundle.coverage.complete
    assert bundle.key.target_schema_version == "3"
    assert bundle.target_reference.schema_version == "3"
    assert len(bundle.model_references) == 10
    assert all(
        sum(reference.key.horizon == horizon for reference in bundle.model_references)
        == 5
        for horizon in bundle.key.horizons
    )
    assert not any(
        "PrePeakDrawdown" in reference.key.target_name
        or "TimeToPeak" in reference.key.target_name
        for reference in bundle.model_references
    )


def test_bundle_rejects_target_reference_schema_coverage_mismatch() -> None:
    bundle = _bundle(target_schema_version="2", horizons=(5,))

    with pytest.raises(ArtifactContractError, match="target-schema coverage"):
        replace(
            bundle,
            target_reference=replace(bundle.target_reference, schema_version="1"),
        )


def test_bundle_key_rejects_mixed_target_schema_horizons() -> None:
    legacy = _bundle(horizons=(5,))
    schema_v2 = _bundle(horizons=(10,), target_schema_version="2")

    with pytest.raises(ValueError, match="cannot mix target-schema versions"):
        ModelBundleKey(
            legacy.key.refit_key,
            (*legacy.key.required_model_keys, *schema_v2.key.required_model_keys),
        )


def test_bundle_rejects_parameter_or_model_coverage_mismatch() -> None:
    bundle = _bundle(horizons=(5,))
    with pytest.raises(ArtifactContractError, match="Frozen parameters"):
        ProductionModelBundle(
            key=bundle.key,
            model_references=bundle.model_references,
            parameter_sets=bundle.parameter_sets[:-1],
            feature_schemas=bundle.feature_schemas,
            feature_reference=bundle.feature_reference,
            target_reference=bundle.target_reference,
            evaluation_reference=bundle.evaluation_reference,
            backtest_references=bundle.backtest_references,
            code_version=bundle.code_version,
            configuration_fingerprint=bundle.configuration_fingerprint,
        )


def test_bundle_codec_round_trip_and_tamper_detection() -> None:
    bundle = _bundle(horizons=(5,))
    payload = encode_bundle(bundle)
    encoded_schema = payload["feature_schemas"][0]
    assert encoded_schema["feature_dtypes"] == ["float64", "float64"]
    restored = decode_bundle(payload)
    assert restored == bundle
    assert restored.data_fingerprint == bundle.data_fingerprint

    payload["data_fingerprint"] = _digest(9999)
    with pytest.raises(ArtifactContractError, match="bundle fingerprint"):
        decode_bundle(payload)

    missing_dtype_payload = encode_bundle(bundle)
    del missing_dtype_payload["feature_schemas"][0]["feature_dtypes"]
    with pytest.raises(ArtifactContractError, match="Frozen feature schema"):
        decode_bundle(missing_dtype_payload)


def test_atomic_bundle_persistence_is_immutable_explicit_and_reloadable(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    bundle = _bundle(horizons=(5,))
    validator = _AcceptSources()
    writer = ProductionModelBundleWriter(paths, source_validator=validator)
    first = writer.write(bundle)
    second = writer.write(bundle)

    assert not first.reused
    assert second.reused
    assert first.reference == second.reference
    assert validator.calls == 2
    assert not (paths.model_data_dir / "registry" / "bundles" / "LATEST.json").exists()

    loaded = ProductionModelBundleReader(
        paths,
        source_validator=validator,
    ).read(first.reference)
    assert loaded.bundle == bundle
    assert loaded.validation.valid
    assert loaded.validation.models_reloadable
    assert validator.calls == 3


def test_interrupted_candidate_publication_leaves_no_partial_generation(
    tmp_path,
    monkeypatch,
) -> None:
    paths = Paths(project_root=tmp_path)
    bundle = _bundle(horizons=(5, 10))
    writer = ProductionModelBundleWriter(paths, source_validator=_AcceptSources())

    def fail_replace(_source, _destination):
        raise OSError("simulated candidate publication interruption")

    monkeypatch.setattr("src.registry.writer.os.replace", fail_replace)
    with pytest.raises(OSError, match="publication interruption"):
        writer.write(bundle)

    key_root = paths.model_data_dir / "registry" / "bundles" / bundle.key.name
    assert not list(key_root.glob(".tmp-*"))
    assert not any(path.is_dir() for path in key_root.iterdir())


def test_bundle_reader_detects_corrupt_payload(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    bundle = _bundle(horizons=(5,))
    validator = _AcceptSources()
    result = ProductionModelBundleWriter(
        paths,
        source_validator=validator,
    ).write(bundle)
    manifest_path = result.reference.reference.resolve(paths.data_dir)
    payload_path = manifest_path.parent / "bundle.json"
    payload_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactContractError, match="partition (size|checksum)"):
        ProductionModelBundleReader(
            paths,
            source_validator=validator,
        ).read(result.reference)


def test_control_plane_contracts_reject_inconsistent_decisions() -> None:
    bundle = _bundle(horizons=(5,))
    reference = ProductionModelBundleReference(
        key=bundle.key,
        reference=_artifact(ArtifactStage.MODELS, bundle.key.artifact_name, 999),
        bundle_fingerprint=bundle.data_fingerprint,
    )
    now = datetime(2026, 9, 1, 8, tzinfo=UTC)
    decision = PromotionDecision(
        bundle_reference=reference,
        validation_fingerprint=_digest(1000),
        status=RegistryDecisionStatus.APPROVED,
        gates=("coverage", "lineage"),
        failures=(),
        decided_at_utc=now,
    )
    event = PromotionEvent(
        decision=decision,
        previous_champion=None,
        operator="model-ops",
        reason="accepted candidate",
        occurred_at_utc=now,
    )
    event_reference = _artifact(
        ArtifactStage.MODELS,
        f"registry_event:{event.data_fingerprint[:12]}",
        1001,
    )
    champion = ChampionReference(reference, event_reference, 1, now)
    other_reference = ProductionModelBundleReference(
        key=bundle.key,
        reference=_artifact(ArtifactStage.MODELS, bundle.key.artifact_name, 1002),
        bundle_fingerprint=bundle.data_fingerprint,
    )
    rollback = RollbackEvent(
        current_champion=champion,
        restored_bundle=other_reference,
        operator="model-ops",
        reason="operational regression",
        occurred_at_utc=now,
    )
    assert event.data_fingerprint != rollback.data_fingerprint

    with pytest.raises(ValueError, match="status and failures"):
        PromotionDecision(
            bundle_reference=reference,
            validation_fingerprint=_digest(1000),
            status=RegistryDecisionStatus.APPROVED,
            gates=("coverage",),
            failures=("failed",),
            decided_at_utc=now,
        )


def test_ranker_is_present_once_per_horizon() -> None:
    bundle = _bundle()
    for horizon in bundle.key.horizons:
        rankers = [
            value
            for value in bundle.key.required_model_keys
            if value.horizon == horizon and value.family is ModelFamily.RANKING
        ]
        assert len(rankers) == 1
        assert rankers[0].target_name == TARGET_RELEVANCE


def _bundle_reference(bundle: ProductionModelBundle) -> ProductionModelBundleReference:
    return ProductionModelBundleReference(
        key=bundle.key,
        reference=_artifact(ArtifactStage.MODELS, bundle.key.artifact_name, 2000),
        bundle_fingerprint=bundle.data_fingerprint,
    )


class _AcceptanceBundleReader:
    def __init__(self, bundle: ProductionModelBundle) -> None:
        reference = _bundle_reference(bundle)
        validation = BundleValidationReport(
            bundle_reference=reference,
            coverage=bundle.coverage,
            checksums_verified=True,
            lineage_verified=True,
            models_reloadable=True,
            feature_schemas_verified=True,
            evaluation_accepted=True,
            backtests_verified=True,
        )
        self.loaded = LoadedProductionModelBundle(
            reference,
            bundle,
            SimpleNamespace(),
            validation,
        )

    def read(self, reference: ProductionModelBundleReference):
        assert reference == self.loaded.reference
        return self.loaded


class _AcceptanceEvaluationReader:
    def __init__(
        self, bundle: ProductionModelBundle, *, mismatch: bool = False
    ) -> None:
        references = []
        self.selections = {}
        for index, (parameter, schema) in enumerate(
            zip(bundle.parameter_sets, bundle.feature_schemas, strict=True),
            start=2100,
        ):
            production = parameter.key
            historical = ModelKey(
                stage=(
                    ModelStage.STAGE_B
                    if production.family is ModelFamily.RANKING
                    else ModelStage.STAGE_A
                ),
                family=production.family,
                target_name=production.target_name,
                horizon=production.horizon,
                fold_id=0,
                backend=production.backend,
                quantiles=production.quantiles,
            )
            dataset = _artifact(
                ArtifactStage.DATASETS,
                f"model_dataset:{historical.target_name}:h{historical.horizon}:f0",
                index,
            )
            model_reference = parameter.source_model_references[0]
            if mismatch and index == 2100:
                model_reference = _artifact(
                    ArtifactStage.MODELS,
                    "trained_model:unrelated",
                    2999,
                )
            references.append(
                SimpleNamespace(
                    key=historical,
                    model_reference=model_reference,
                    dataset_reference=dataset,
                )
            )
            self.selections[dataset.artifact_id] = schema.source_selection_references[0]
        final = SimpleNamespace(
            phase=AcceptancePhase.FINAL,
            status=AcceptanceStatus.PASS,
        )
        candidate = SimpleNamespace(status=AcceptanceStatus.PASS)
        run = SimpleNamespace(
            acceptance=final,
            candidate_acceptance=candidate,
            failures=(),
            inputs=SimpleNamespace(
                training_run=SimpleNamespace(references=tuple(references))
            ),
            data_fingerprint=_digest(2500),
        )
        self.loaded = SimpleNamespace(run=run)

    def read(self, reference: EvaluationRunReference):
        return self.loaded


class _SelectionResolver:
    def __init__(self, selections) -> None:
        self.selections = selections

    def resolve(self, dataset_reference: ArtifactReference) -> ArtifactReference:
        return self.selections[dataset_reference.artifact_id]


class _AcceptanceBacktestReader:
    def __init__(
        self,
        bundle: ProductionModelBundle,
        *,
        total_return: float = 0.20,
    ) -> None:
        self.bundle = bundle
        self.total_return = total_return

    def read(self, reference: BacktestRunReference):
        metrics = {
            "portfolio": {
                "total_return": self.total_return,
                "maximum_drawdown": 0.12,
                "sharpe_ratio": 1.1,
                "information_ratio": 0.4,
            },
            "trades": {"closed_trades": 25},
            "acceptance": {"status": "pass"},
        }
        return SimpleNamespace(
            reference=reference,
            run=SimpleNamespace(
                sessions=250,
                inputs=SimpleNamespace(
                    evaluation_reference=self.bundle.evaluation_reference
                ),
            ),
            payloads=SimpleNamespace(metrics=metrics),
        )


class _UnusedModelReader:
    def read(self, reference):
        return SimpleNamespace(key=reference.key)


class _UnusedFeatureReader:
    def read(self, reference):
        return SimpleNamespace()


class _StructuralAcceptanceGate(ProductionCandidateAcceptanceGate):
    def _inference_gates(self, bundle, models, feature_set):
        return tuple(
            CandidateGateResult(
                name,
                True,
                "Synthetic inference contract passed.",
                _digest(3000 + index),
            )
            for index, name in enumerate(
                (
                    "model_reload_and_schema",
                    "classifier_output",
                    "quantile_output",
                    "ranker_output",
                    "temporal_integrity",
                )
            )
        )


def _acceptance_gate(
    bundle: ProductionModelBundle,
    *,
    config: CandidateAcceptanceConfig | None = None,
    mismatch: bool = False,
    total_return: float = 0.20,
) -> _StructuralAcceptanceGate:
    evaluation = _AcceptanceEvaluationReader(bundle, mismatch=mismatch)
    return _StructuralAcceptanceGate(
        config,
        bundle_reader=_AcceptanceBundleReader(bundle),
        evaluation_reader=evaluation,
        backtest_reader=_AcceptanceBacktestReader(
            bundle,
            total_return=total_return,
        ),
        model_reader=_UnusedModelReader(),
        feature_reader=_UnusedFeatureReader(),
        selection_resolver=_SelectionResolver(evaluation.selections),
    )


def test_candidate_acceptance_uses_only_oof_and_backtest_performance_evidence() -> None:
    bundle = _bundle(horizons=(5,))
    result = _acceptance_gate(
        bundle,
        config=CandidateAcceptanceConfig(
            backtest=BacktestAcceptanceConfig(
                minimum_sessions=100,
                minimum_closed_trades=10,
                minimum_total_return=0.05,
                maximum_drawdown=0.25,
                minimum_sharpe_ratio=0.5,
            )
        ),
    ).evaluate(_bundle_reference(bundle))

    assert result.decision.status is RegistryDecisionStatus.APPROVED
    assert not result.used_in_sample_performance_metrics
    assert all(value.passed for value in result.gates)
    assert {value.name for value in result.gates} == set(
        ProductionCandidateAcceptanceGate._GATE_NAMES
    )


def test_candidate_acceptance_rejects_failed_backtest_threshold() -> None:
    bundle = _bundle(horizons=(5,))
    result = _acceptance_gate(
        bundle,
        config=CandidateAcceptanceConfig(
            backtest=BacktestAcceptanceConfig(minimum_total_return=0.05)
        ),
        total_return=-0.10,
    ).evaluate(_bundle_reference(bundle))

    assert result.decision.status is RegistryDecisionStatus.REJECTED
    assert not next(
        value for value in result.gates if value.name == "realistic_backtests"
    ).passed


def test_candidate_acceptance_rejects_non_evaluated_parameter_lineage() -> None:
    bundle = _bundle(horizons=(5,))
    result = _acceptance_gate(bundle, mismatch=True).evaluate(_bundle_reference(bundle))

    assert result.decision.status is RegistryDecisionStatus.REJECTED
    assert not next(
        value for value in result.gates if value.name == "evaluated_fold_lineage"
    ).passed


def test_candidate_acceptance_fails_closed_when_independent_holdout_is_required() -> (
    None
):
    bundle = _bundle(horizons=(5,))
    result = _acceptance_gate(
        bundle,
        config=CandidateAcceptanceConfig(require_independent_temporal_holdout=True),
    ).evaluate(_bundle_reference(bundle))

    assert result.decision.status is RegistryDecisionStatus.REJECTED
    holdout = next(
        value
        for value in result.gates
        if value.name == "no_in_sample_performance_evaluation"
    )
    assert not holdout.passed
    assert "excluded from refitting" in holdout.message


def _approved_promotion(
    bundle_reference: ProductionModelBundleReference,
    occurred_at: datetime,
    *,
    previous: ChampionReference | None = None,
) -> PromotionEvent:
    decision = PromotionDecision(
        bundle_reference=bundle_reference,
        validation_fingerprint=_digest(4000),
        status=RegistryDecisionStatus.APPROVED,
        gates=("bundle", "evaluation", "backtest"),
        failures=(),
        decided_at_utc=occurred_at,
    )
    return PromotionEvent(
        decision=decision,
        previous_champion=previous,
        operator="model-ops",
        reason="candidate passed promotion gates",
        occurred_at_utc=occurred_at,
    )


def test_registry_event_codec_round_trips_nested_champion_identity() -> None:
    bundle = _bundle(horizons=(5,))
    bundle_reference = _bundle_reference(bundle)
    occurred_at = datetime(2026, 9, 2, 8, tzinfo=UTC)
    promotion = _approved_promotion(bundle_reference, occurred_at)

    restored = decode_registry_event(encode_registry_event(promotion))
    assert restored == promotion

    payload = encode_registry_event(promotion)
    payload["data_fingerprint"] = _digest(5000)
    with pytest.raises(ArtifactContractError, match="event fingerprint"):
        decode_registry_event(payload)


def test_atomic_event_publication_and_explicit_champion_resolution(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5,))
    bundle_writer = ProductionModelBundleWriter(
        paths,
        source_validator=source_validator,
    )
    bundle_reference = bundle_writer.write(bundle).reference
    bundle_reader = ProductionModelBundleReader(
        paths,
        source_validator=source_validator,
    )
    occurred_at = datetime(2026, 9, 2, 8, tzinfo=UTC)
    event = _approved_promotion(bundle_reference, occurred_at)
    event_writer = RegistryEventWriter(paths, bundle_reader=bundle_reader)

    first = event_writer.write(event, code_version="test-v1")
    second = event_writer.write(event, code_version="test-v1")
    assert first == second
    assert not (paths.model_data_dir / "registry" / "LATEST.json").exists()
    assert not (paths.model_data_dir / "registry" / "CHAMPION.json").exists()

    registry = RegistryReader(paths, bundle_reader=bundle_reader)
    loaded_event = registry.read_event(first)
    champion = ChampionReference(
        bundle_reference=bundle_reference,
        event_reference=first,
        generation=1,
        activated_at_utc=occurred_at,
    )
    resolved = registry.resolve_champion(champion)

    assert loaded_event.event == event
    assert resolved.champion == champion
    assert resolved.bundle.bundle == bundle
    assert resolved.bundle.validation.valid
    assert not hasattr(registry, "latest")

    invalid_generation = replace(champion, generation=2)
    with pytest.raises(ArtifactContractError, match="pointer disagrees"):
        registry.resolve_champion(invalid_generation)


def test_registry_reader_detects_corrupted_event_payload(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5,))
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
    event = _approved_promotion(
        bundle_reference,
        datetime(2026, 9, 2, 8, tzinfo=UTC),
    )
    reference = RegistryEventWriter(
        paths,
        bundle_reader=bundle_reader,
    ).write(event, code_version="test-v1")
    manifest_path = reference.resolve(paths.data_dir)
    (manifest_path.parent / "event.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactContractError, match="partition (size|checksum)"):
        RegistryReader(paths, bundle_reader=bundle_reader).read_event(reference)


def test_rollback_event_resolves_only_through_explicit_champion_chain(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    first_bundle = _bundle(horizons=(5,))
    restored_bundle = replace(first_bundle, code_version="test-v2")
    bundle_writer = ProductionModelBundleWriter(
        paths,
        source_validator=source_validator,
    )
    first_reference = bundle_writer.write(first_bundle).reference
    restored_reference = bundle_writer.write(restored_bundle).reference
    bundle_reader = ProductionModelBundleReader(
        paths,
        source_validator=source_validator,
    )
    registry = RegistryReader(paths, bundle_reader=bundle_reader)
    promoted_at = datetime(2026, 9, 2, 8, tzinfo=UTC)
    promotion = _approved_promotion(first_reference, promoted_at)
    event_writer = RegistryEventWriter(
        paths,
        bundle_reader=bundle_reader,
        champion_resolver=registry,
    )
    promotion_reference = event_writer.write(promotion, code_version="test-v1")
    current = ChampionReference(
        first_reference,
        promotion_reference,
        1,
        promoted_at,
    )
    rolled_back_at = datetime(2026, 9, 2, 9, tzinfo=UTC)
    rollback = RollbackEvent(
        current_champion=current,
        restored_bundle=restored_reference,
        operator="model-ops",
        reason="restore prior accepted behavior",
        occurred_at_utc=rolled_back_at,
    )
    rollback_reference = event_writer.write(rollback, code_version="test-v1")
    restored_champion = ChampionReference(
        restored_reference,
        rollback_reference,
        2,
        rolled_back_at,
    )

    resolved = registry.resolve_champion(restored_champion)
    assert isinstance(resolved.event.event, RollbackEvent)
    assert resolved.bundle.bundle == restored_bundle
    assert resolved.event.event.current_champion == current


def _promoter(
    paths: Paths,
    bundle: ProductionModelBundle,
    bundle_reader: ProductionModelBundleReader,
    *,
    acceptance_gate=None,
    replace_file=None,
) -> ChampionPromoter:
    registry = RegistryReader(paths, bundle_reader=bundle_reader)
    return ChampionPromoter(
        paths,
        registry_reader=registry,
        bundle_reader=bundle_reader,
        acceptance_gate=acceptance_gate or _PromotionAcceptanceGate(),
        replace_file=replace_file,
    )


class _PromotionAcceptanceGate:
    def __init__(self, *, approved: bool = True) -> None:
        self.approved = approved

    def evaluate(
        self,
        reference: ProductionModelBundleReference,
        *,
        operator: str,
    ) -> ProductionCandidateAcceptanceResult:
        message = "Candidate passed promotion gates."
        gate = CandidateGateResult(
            name="candidate_acceptance",
            passed=self.approved,
            message=message,
            evidence_fingerprint=_digest(6000),
        )
        decision = PromotionDecision(
            bundle_reference=reference,
            validation_fingerprint=_digest(6001),
            status=(
                RegistryDecisionStatus.APPROVED
                if self.approved
                else RegistryDecisionStatus.REJECTED
            ),
            gates=(gate.name,),
            failures=() if self.approved else (message,),
            decided_at_utc=datetime.now(tz=UTC),
        )
        return ProductionCandidateAcceptanceResult(
            bundle_reference=reference,
            bundle_validation=None,
            gates=(gate,),
            decision=decision,
        )


def test_atomic_champion_promotion_publishes_verified_pointer_and_event(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5,))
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
    promoter = _promoter(paths, bundle, bundle_reader)

    champion = promoter.promote(
        bundle_reference,
        expected_champion=None,
        operator="model-ops",
        reason="candidate passed production gates",
        code_version="test-v1",
    )

    assert champion.generation == 1
    assert champion.bundle_reference == bundle_reference
    assert promoter.read_current() == champion
    resolved = RegistryReader(paths, bundle_reader=bundle_reader).resolve_champion(
        champion
    )
    assert resolved.bundle.bundle == bundle
    assert isinstance(resolved.event.event, PromotionEvent)
    assert resolved.event.event.previous_champion is None
    assert (paths.model_data_dir / "registry" / "CHAMPION.json").is_file()
    assert not list((paths.model_data_dir / "registry").glob(".CHAMPION-*.tmp"))


def test_promoted_two_horizon_champion_loads_through_daily_inference(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5, 10))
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
    champion = _promoter(paths, bundle, bundle_reader).promote(
        bundle_reference,
        expected_champion=None,
        operator="model-ops",
        reason="daily inference integration",
        code_version="test-v1",
    )
    registry = RegistryReader(paths, bundle_reader=bundle_reader)
    pointer_reader = ChampionPointerReader(paths, registry_reader=registry)
    pinned = PinnedModelBundle.from_resolved(pointer_reader.pin())
    assert pinned.bundle_id == bundle_reference.reference.artifact_id
    assert pinned.generation == champion.generation
    assert pinned.model_keys == bundle.key.required_model_keys
    assert not hasattr(pinned, "dataframe")
    snapshot = FeatureSnapshotReference(
        feature_reference=bundle.feature_reference,
        trading_date="2026-09-01",
        symbols=("AAA", "BBB"),
        feature_columns=("FeatureA", "FeatureB"),
        feature_dtypes=("float64", "float64"),
        feature_data_fingerprint=_digest(9876),
    )
    resolved_input = ResolvedInferenceInput(
        request=DailyInferenceRequest(
            "2026-09-01",
            bundle.feature_reference,
            ("AAA", "BBB"),
        ),
        bundle=pinned,
        feature_snapshot=snapshot,
    )
    assert len(resolved_input.data_fingerprint) == 64
    assert not hasattr(resolved_input, "dataframe")
    seen_orders = []

    class Adapter:
        def __init__(self, key, columns):
            self.model_key = key
            self.feature_columns = columns

        def predict_quantiles(self, X):
            seen_orders.append(tuple(X.columns))
            columns = tuple(f"Q{value * 100:g}" for value in self.model_key.quantiles)
            values = pd.DataFrame(
                np.tile([0.1, 0.2, 0.3], (len(X), 1)),
                columns=columns,
                index=X.index,
            )
            return SimpleNamespace(
                values=values, raw_values=values.copy(), projected=True
            )

        def predict_score(self, X):
            seen_orders.append(tuple(X.columns))
            return np.arange(len(X), dtype=float)

    class Calibrator:
        def __init__(self, key, calibrator_fingerprint):
            self.model_key_fingerprint = key.data_fingerprint
            self.data_fingerprint = calibrator_fingerprint

        def predict(self, raw):
            return np.full(len(raw), 0.5)

    class Classifier:
        def __init__(self, key, adapter, calibrator_fingerprint):
            self.adapter = adapter
            self.calibrator = Calibrator(key, calibrator_fingerprint)

        def predict_raw_probability(self, X):
            seen_orders.append(tuple(X.columns))
            return np.full(len(X), 0.4)

    schemas = {value.key: value for value in bundle.feature_schemas}

    class ModelReader:
        def __init__(self):
            self.calls = 0

        def read(self, reference):
            self.calls += 1
            adapter = Adapter(reference.key, schemas[reference.key].feature_columns)
            calibrator_fingerprint = reference.reference.artifact_id
            return SimpleNamespace(
                reference=reference,
                adapter=adapter,
                manifest=SimpleNamespace(
                    columns=tuple(
                        ArtifactColumn(name, dtype, True, "feature")
                        for name, dtype in zip(
                            schemas[reference.key].feature_columns,
                            schemas[reference.key].feature_dtypes,
                            strict=True,
                        )
                    ),
                    attributes={
                        "feature_schema_fingerprint": schemas[
                            reference.key
                        ].data_fingerprint
                    },
                ),
                report=SimpleNamespace(
                    key=reference.key,
                    feature_schema_fingerprint=schemas[reference.key].data_fingerprint,
                    calibrator_fingerprint=(
                        calibrator_fingerprint
                        if reference.key.family is ModelFamily.CLASSIFICATION
                        else None
                    ),
                ),
                calibrated_classifier=(
                    Classifier(reference.key, adapter, calibrator_fingerprint)
                    if reference.key.family is ModelFamily.CLASSIFICATION
                    else None
                ),
            )

    class CountingChampionReader:
        def __init__(self):
            self.calls = 0

        def pin(self):
            self.calls += 1
            return pointer_reader.pin()

    class FeatureReader:
        def iter_partitions(self, _reference, **kwargs):
            frame = pd.DataFrame(
                {
                    "Date": [pd.Timestamp("2026-09-01")] * 2,
                    "Symbol": ["AAA", "BBB"],
                    "FeatureA": [1.0, 2.0],
                    "FeatureB": [3.0, 4.0],
                }
            )
            yield SimpleNamespace(dataframe=frame.loc[:, list(kwargs["columns"])])

    class PredictionWriter:
        frame = None

        def publish(self, forecast, *, code_version):
            assert forecast.lineage.bundle.champion == champion
            assert code_version == "test-v1"
            self.frame = forecast.dataframe.copy()
            return _artifact(ArtifactStage.PREDICTIONS, "daily:test", 9990)

    writer = PredictionWriter()
    champion_reader = CountingChampionReader()
    model_reader = ModelReader()
    bundle_loader = ChampionModelBundleLoader(
        paths,
        config=DailyInferenceConfig(horizons=(5, 10)),
        champion_reader=champion_reader,
        model_reader=model_reader,
    )

    class CapturingBundleLoader:
        def __init__(self, delegate):
            self.delegate = delegate
            self.calls = 0
            self.runtime = None

        def pin_champion(self):
            self.calls += 1
            self.runtime = self.delegate.pin_champion()
            return self.runtime

    capturing_loader = CapturingBundleLoader(bundle_loader)
    result = DailyInferenceCoordinator(
        paths,
        config=DailyInferenceConfig(horizons=(5, 10)),
        model_bundle_loader=capturing_loader,
        feature_reader=FeatureReader(),
        prediction_writer=writer,
    ).run(
        DailyInferenceRequest("2026-09-01", bundle.feature_reference),
        code_version="test-v1",
    )
    assert capturing_loader.calls == 1
    assert champion_reader.calls == 1
    assert model_reader.calls == 12
    assert capturing_loader.runtime is not None
    assert capturing_loader.runtime.expected_keys == bundle.key.required_model_keys
    with pytest.raises(TypeError):
        capturing_loader.runtime.models[bundle.key.required_model_keys[0]] = None

    assert result.champion_bundle_id == bundle_reference.reference.artifact_id
    assert result.champion_generation == 1
    assert len(writer.frame) == 4
    assert (
        tuple(writer.frame.columns)
        == DailyInferenceConfig(horizons=(5, 10)).output.columns
    )
    assert set(writer.frame["ChampionBundleId"]) == {
        bundle_reference.reference.artifact_id
    }
    assert seen_orders == [("FeatureA", "FeatureB")] * 12


def test_champion_promotion_advances_generation_and_preserves_history(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    first_bundle = _bundle(horizons=(5,))
    second_bundle = replace(first_bundle, code_version="test-v2")
    writer = ProductionModelBundleWriter(paths, source_validator=source_validator)
    first_reference = writer.write(first_bundle).reference
    second_reference = writer.write(second_bundle).reference
    bundle_reader = ProductionModelBundleReader(
        paths,
        source_validator=source_validator,
    )
    first = _promoter(paths, first_bundle, bundle_reader).promote(
        first_reference,
        expected_champion=None,
        operator="model-ops",
        reason="initial champion",
        code_version="test-v1",
    )

    second = _promoter(paths, second_bundle, bundle_reader).promote(
        second_reference,
        expected_champion=first,
        operator="model-ops",
        reason="new accepted generation",
        code_version="test-v2",
    )

    assert second.generation == 2
    loaded_event = RegistryReader(paths, bundle_reader=bundle_reader).read_event(
        second.event_reference
    )
    assert isinstance(loaded_event.event, PromotionEvent)
    assert loaded_event.event.previous_champion == first


def test_champion_promotion_rejects_stale_compare_and_swap_before_validation(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5,))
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
    champion = _promoter(paths, bundle, bundle_reader).promote(
        bundle_reference,
        expected_champion=None,
        operator="model-ops",
        reason="initial champion",
        code_version="test-v1",
    )

    class _MustNotRun:
        def evaluate(self, reference, *, operator):
            raise AssertionError("acceptance must run only after compare-and-swap")

    stale_promoter = _promoter(
        paths,
        bundle,
        bundle_reader,
        acceptance_gate=_MustNotRun(),
    )
    with pytest.raises(ChampionCompareAndSwapError, match="expected none"):
        stale_promoter.promote(
            bundle_reference,
            expected_champion=None,
            operator="stale-operator",
            reason="stale request",
            code_version="test-v1",
        )
    assert stale_promoter.read_current() == champion


def test_concurrent_promotion_allows_exactly_one_compare_and_swap_winner(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5, 10))
    reference = (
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
    promoters = (
        _promoter(paths, bundle, bundle_reader),
        _promoter(paths, bundle, bundle_reader),
    )
    start = Barrier(2)

    def promote(index: int):
        start.wait()
        return promoters[index].promote(
            reference,
            expected_champion=None,
            operator=f"operator-{index}",
            reason="concurrent promotion test",
            code_version="test-v1",
        )

    successes = []
    failures = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(promote, index) for index in range(2)]
        for future in futures:
            try:
                successes.append(future.result())
            except Exception as error:  # noqa: BLE001 - asserting concurrent outcome
                failures.append(error)

    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], ChampionCompareAndSwapError)
    assert promoters[0].read_current() == successes[0]


def test_champion_promotion_rejects_failed_candidate_without_pointer(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5,))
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
    rejected_gate = _PromotionAcceptanceGate(approved=False)
    promoter = _promoter(
        paths,
        bundle,
        bundle_reader,
        acceptance_gate=rejected_gate,
    )

    with pytest.raises(CandidatePromotionRejectedError, match="acceptance gates"):
        promoter.promote(
            bundle_reference,
            expected_champion=None,
            operator="model-ops",
            reason="must not be promoted",
            code_version="test-v1",
        )
    assert promoter.read_current() is None


def test_champion_promotion_does_not_overwrite_corrupt_current_pointer(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5,))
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
    promoter = _promoter(paths, bundle, bundle_reader)
    registry_root = paths.model_data_dir / "registry"
    registry_root.mkdir(parents=True, exist_ok=True)
    pointer = registry_root / "CHAMPION.json"
    pointer.write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactContractError, match="pointer schema"):
        promoter.promote(
            bundle_reference,
            expected_champion=None,
            operator="model-ops",
            reason="must fail closed",
            code_version="test-v1",
        )
    assert pointer.read_text(encoding="utf-8") == "{}"


def test_pointer_replace_failure_leaves_no_partial_champion_file(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    bundle = _bundle(horizons=(5,))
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

    def _fail_replace(source, destination):
        raise OSError("simulated pointer swap failure")

    promoter = _promoter(
        paths,
        bundle,
        bundle_reader,
        replace_file=_fail_replace,
    )
    with pytest.raises(OSError, match="simulated pointer swap"):
        promoter.promote(
            bundle_reference,
            expected_champion=None,
            operator="model-ops",
            reason="exercise atomic failure path",
            code_version="test-v1",
        )
    assert not (paths.model_data_dir / "registry" / "CHAMPION.json").exists()
    assert not list((paths.model_data_dir / "registry").glob(".CHAMPION-*.tmp"))


def test_interrupted_replacement_preserves_active_champion(tmp_path) -> None:
    paths, first_bundle, _, first_ref, _, reader, current = _promoted_pair(tmp_path)
    pointer = paths.model_data_dir / "registry" / "CHAMPION.json"
    original = pointer.read_bytes()

    def interrupt(source, destination):
        assert source.is_file() and destination == pointer
        raise InterruptedError("before champion replacement")

    promoter = _promoter(paths, first_bundle, reader, replace_file=interrupt)
    with pytest.raises(InterruptedError, match="before champion replacement"):
        promoter.promote(
            first_ref, expected_champion=current, operator="model-ops",
            reason="exercise interrupted replacement", code_version="test",
        )

    assert pointer.read_bytes() == original
    assert promoter.read_current() == current
    assert not list(pointer.parent.glob(".CHAMPION-*.tmp"))


def _promoted_pair(
    tmp_path,
    *,
    first_horizons: tuple[int, ...] = (5,),
    second_horizons: tuple[int, ...] = (5,),
) -> tuple[
    Paths,
    ProductionModelBundle,
    ProductionModelBundle,
    ProductionModelBundleReference,
    ProductionModelBundleReference,
    ProductionModelBundleReader,
    ChampionReference,
]:
    paths = Paths(project_root=tmp_path)
    source_validator = _AcceptSources()
    first_bundle = _bundle(horizons=first_horizons)
    second_bundle = (
        replace(first_bundle, code_version="test-v2")
        if first_horizons == second_horizons
        else _bundle(horizons=second_horizons)
    )
    writer = ProductionModelBundleWriter(paths, source_validator=source_validator)
    first_reference = writer.write(first_bundle).reference
    second_reference = writer.write(second_bundle).reference
    bundle_reader = ProductionModelBundleReader(
        paths,
        source_validator=source_validator,
    )
    first_champion = _promoter(paths, first_bundle, bundle_reader).promote(
        first_reference,
        expected_champion=None,
        operator="model-ops",
        reason="first accepted champion",
        code_version="test-v1",
    )
    current = _promoter(paths, second_bundle, bundle_reader).promote(
        second_reference,
        expected_champion=first_champion,
        operator="model-ops",
        reason="second accepted champion",
        code_version="test-v2",
    )
    return (
        paths,
        first_bundle,
        second_bundle,
        first_reference,
        second_reference,
        bundle_reader,
        current,
    )


def test_rollback_restores_a_previously_promoted_checksum_valid_bundle(
    tmp_path,
) -> None:
    (
        paths,
        first_bundle,
        _,
        first_reference,
        _,
        bundle_reader,
        current,
    ) = _promoted_pair(tmp_path)
    rollback = RollbackManager(
        paths,
        registry_reader=RegistryReader(paths, bundle_reader=bundle_reader),
        bundle_reader=bundle_reader,
    )

    restored = rollback.rollback(
        first_reference,
        expected_champion=current,
        operator="model-ops",
        reason="restore previously accepted bundle",
        code_version="test-v3",
    )

    assert restored.generation == current.generation + 1
    assert restored.bundle_reference == first_reference
    assert rollback.read_current() == restored
    resolved = RegistryReader(paths, bundle_reader=bundle_reader).resolve_champion(
        restored
    )
    assert isinstance(resolved.event.event, RollbackEvent)
    assert resolved.event.event.current_champion == current
    assert resolved.event.event.restored_bundle == first_reference
    assert resolved.bundle.bundle == first_bundle


def test_rollback_rejects_a_missing_bundle(tmp_path) -> None:
    (
        paths,
        first_bundle,
        _,
        _,
        _,
        bundle_reader,
        current,
    ) = _promoted_pair(tmp_path)
    missing = ProductionModelBundleReference(
        key=first_bundle.key,
        reference=_artifact(ArtifactStage.MODELS, first_bundle.key.artifact_name, 9900),
        bundle_fingerprint=first_bundle.data_fingerprint,
    )
    rollback = RollbackManager(
        paths,
        registry_reader=RegistryReader(paths, bundle_reader=bundle_reader),
        bundle_reader=bundle_reader,
    )

    with pytest.raises((ArtifactContractError, FileNotFoundError)):
        rollback.rollback(
            missing,
            expected_champion=current,
            operator="model-ops",
            reason="must reject missing bundle",
            code_version="test-v3",
        )
    assert rollback.read_current() == current


def test_rollback_rejects_a_corrupt_historic_bundle(tmp_path) -> None:
    (
        paths,
        _,
        _,
        first_reference,
        _,
        bundle_reader,
        current,
    ) = _promoted_pair(tmp_path)
    pointer = paths.model_data_dir / "registry" / "CHAMPION.json"
    pointer_before = pointer.read_bytes()
    manifest = first_reference.reference.resolve(paths.data_dir)
    (manifest.parent / "bundle.json").write_text("{}", encoding="utf-8")
    rollback = RollbackManager(
        paths,
        registry_reader=RegistryReader(paths, bundle_reader=bundle_reader),
        bundle_reader=bundle_reader,
    )

    with pytest.raises(ArtifactContractError, match="partition"):
        rollback.rollback(
            first_reference,
            expected_champion=current,
            operator="model-ops",
            reason="must reject corrupt bundle",
            code_version="test-v3",
        )
    assert pointer.read_bytes() == pointer_before


def test_rollback_rejects_a_historic_bundle_with_incompatible_coverage(
    tmp_path,
) -> None:
    (
        paths,
        _,
        _,
        first_reference,
        _,
        bundle_reader,
        current,
    ) = _promoted_pair(
        tmp_path,
        first_horizons=(5,),
        second_horizons=(5, 10),
    )
    rollback = RollbackManager(
        paths,
        registry_reader=RegistryReader(paths, bundle_reader=bundle_reader),
        bundle_reader=bundle_reader,
    )

    with pytest.raises(RollbackIncompatibleBundleError, match="coverage"):
        rollback.rollback(
            first_reference,
            expected_champion=current,
            operator="model-ops",
            reason="must retain model coverage",
            code_version="test-v3",
        )
    assert rollback.read_current() == current


def test_rollback_rejects_the_already_current_bundle(tmp_path) -> None:
    (
        paths,
        _,
        _,
        _,
        current_reference,
        bundle_reader,
        current,
    ) = _promoted_pair(tmp_path)
    rollback = RollbackManager(
        paths,
        registry_reader=RegistryReader(paths, bundle_reader=bundle_reader),
        bundle_reader=bundle_reader,
    )

    with pytest.raises(RollbackAlreadyCurrentBundleError, match="already"):
        rollback.rollback(
            current_reference,
            expected_champion=current,
            operator="model-ops",
            reason="must not republish current bundle",
            code_version="test-v3",
        )
    assert rollback.read_current() == current


def test_rollback_rejects_a_stale_expected_champion_before_writing(tmp_path) -> None:
    (
        paths,
        _,
        _,
        first_reference,
        _,
        bundle_reader,
        current,
    ) = _promoted_pair(tmp_path)
    stale = replace(current, generation=current.generation - 1)
    rollback = RollbackManager(
        paths,
        registry_reader=RegistryReader(paths, bundle_reader=bundle_reader),
        bundle_reader=bundle_reader,
    )

    with pytest.raises(ChampionCompareAndSwapError, match="compare-and-swap"):
        rollback.rollback(
            first_reference,
            expected_champion=stale,
            operator="stale-operator",
            reason="must reject stale current pointer",
            code_version="test-v3",
        )
    assert rollback.read_current() == current


def test_rollback_rejects_a_valid_bundle_that_was_never_promoted(tmp_path) -> None:
    (
        paths,
        first_bundle,
        _,
        _,
        _,
        bundle_reader,
        current,
    ) = _promoted_pair(tmp_path)
    unpromoted = replace(first_bundle, code_version="test-unpromoted")
    unpromoted_reference = (
        ProductionModelBundleWriter(
            paths,
            source_validator=_AcceptSources(),
        )
        .write(unpromoted)
        .reference
    )
    rollback = RollbackManager(
        paths,
        registry_reader=RegistryReader(paths, bundle_reader=bundle_reader),
        bundle_reader=bundle_reader,
    )

    with pytest.raises(RollbackNotPreviouslyPromotedError, match="previously promoted"):
        rollback.rollback(
            unpromoted_reference,
            expected_champion=current,
            operator="model-ops",
            reason="must not select an unpromoted bundle",
            code_version="test-v3",
        )
