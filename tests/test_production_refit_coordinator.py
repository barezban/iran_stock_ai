"""Ordered orchestration tests for the production refit coordinator."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from types import MethodType, SimpleNamespace

import pandas as pd
import pytest

from config.paths import Paths
from src.backtest import BacktestKey, BacktestRunReference
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.execution.refit import (
    PRODUCTION_REFIT_OPTIONAL_PHASE,
    PRODUCTION_REFIT_PHASE_ORDER,
    ProductionModelRefitCoordinator,
    ProductionModelRefitError,
    ProductionPromotionRequest,
    ProductionRefitRequest,
)
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelFitResult,
    ProductionModelKey,
    ProductionModelReference,
    ProductionRefitConfig,
    ProductionTrainingSpec,
    SelectedParameterSet,
)
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.models import ModelFamily, PredictionPartition
from src.refit.observations import ProductionObservationBuildResult
from src.registry import (
    CandidateGateResult,
    ChampionReference,
    ProductionCandidateAcceptanceResult,
    ProductionModelBundleReference,
    PromotionDecision,
    RegistryDecisionStatus,
)
from src.targets import TargetConfig, TargetDatasetReference


def _artifact(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = marker * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


class _ParameterSelector:
    def __init__(self, values, calls: list[str]) -> None:
        self.values = values
        self.calls = calls

    def validate_completed_fold_coverage(self, _reference) -> None:
        self.calls.append("fold_model_coverage")

    def select_all(self, _reference):
        self.calls.append("parameter_selection")
        return self.values


class _SchemaSelector:
    def __init__(self, values, calls: list[str]) -> None:
        self.values = values
        self.calls = calls

    def select_all(self, _reference):
        self.calls.append("feature_schema_freeze")
        return self.values


class _Observation:
    def __init__(self, key: ProductionModelKey) -> None:
        self.key = key
        self.training_cutoff = pd.Timestamp("2025-08-29")

    def classifier_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"key": [self.key.name]})


class _ObservationBuilder:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def build_all(self, *, feature_schemas, **_kwargs):
        self.calls.append("mature_observations")
        result = object.__new__(ProductionObservationBuildResult)
        object.__setattr__(
            result,
            "observations",
            tuple(_Observation(value.key) for value in feature_schemas),
        )
        return result


class _CalibrationSplitter:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def split(self, _frame, key):
        self.calls.append(f"calibration:{key.name}")
        return SimpleNamespace(key=key)


class _Refitter:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def refit(
        self,
        specification: ProductionTrainingSpec,
        _observations,
        *,
        code_version: str,
        calibration_split=None,
    ) -> ProductionModelFitResult:
        self.calls.append(f"refit:{specification.key.family.value}")
        if specification.key.family is ModelFamily.CLASSIFICATION:
            assert calibration_split is not None
        else:
            assert calibration_split is None
        assert code_version == "test-code"
        reference = ProductionModelReference(
            refit_key=specification.refit_key,
            key=specification.key,
            reference=_artifact(
                ArtifactStage.MODELS,
                f"production_model:{specification.key.name}",
                specification.key.data_fingerprint[0],
            ),
            training_spec_fingerprint=specification.data_fingerprint,
            parameter_fingerprint=specification.parameter_set.data_fingerprint,
            feature_schema_fingerprint=specification.feature_schema.data_fingerprint,
            training_cutoff=specification.training_cutoff,
        )
        result = object.__new__(ProductionModelFitResult)
        object.__setattr__(result, "reference", reference)
        return result


class _ModelReader:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def read(self, reference):
        self.calls.append("reload_model")
        return SimpleNamespace(reference=reference)


class _BundleWriter:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def write(self, bundle):
        self.calls.append("candidate_bundle_persistence")
        reference = ProductionModelBundleReference(
            key=bundle.key,
            reference=_artifact(
                ArtifactStage.MODELS,
                bundle.key.artifact_name,
                "d",
            ),
            bundle_fingerprint=bundle.data_fingerprint,
        )
        return SimpleNamespace(reference=reference)


class _AcceptanceGate:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def evaluate(self, reference, *, operator: str):
        self.calls.append("promotion_gates")
        gate = CandidateGateResult("test", True, "passed", "e" * 64)
        decision = PromotionDecision(
            bundle_reference=reference,
            validation_fingerprint="f" * 64,
            status=RegistryDecisionStatus.APPROVED,
            gates=(gate.name,),
            failures=(),
            decided_at_utc=datetime(2025, 8, 30, tzinfo=UTC),
        )
        return ProductionCandidateAcceptanceResult(
            bundle_reference=reference,
            bundle_validation=None,
            gates=(gate,),
            decision=decision,
        )


class _Promoter:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def promote(self, candidate, **kwargs):
        self.calls.append("champion_promotion")
        assert kwargs["expected_champion"] is None
        return ChampionReference(
            bundle_reference=candidate,
            event_reference=_artifact(
                ArtifactStage.MODELS,
                "registry_event:promotion",
                "a",
            ),
            generation=1,
            activated_at_utc=datetime(2025, 8, 30, tzinfo=UTC),
        )


def _inputs(
    promote: bool,
    horizons: tuple[int, ...] = (5,),
    target_schema_version: str = "1",
):
    config = ProductionRefitConfig.from_target_config(
        TargetConfig(horizons=horizons, schema_version=target_schema_version)
    )
    feature = _artifact(
        ArtifactStage.FEATURES,
        CROSS_SECTIONAL_ARTIFACT_NAME,
        "1",
    )
    target = TargetDatasetReference(
        dataset_id="2" * 64,
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256="3" * 64,
        schema_version=target_schema_version,
        data_fingerprint="4" * 64,
    )
    evaluation = EvaluationRunReference(
        reference=_artifact(ArtifactStage.EVALUATION, "model_evaluation", "5"),
        evaluation_fingerprint="6" * 64,
        acceptance_status=AcceptanceStatus.PASS,
    )
    backtests = tuple(
        BacktestRunReference(
            key=BacktestKey(
                strategy_name="top_k",
                horizon=horizon,
                partition=PredictionPartition.TEST,
                fold_ids=(0,),
            ),
            reference=_artifact(
                ArtifactStage.BACKTEST,
                BacktestKey(
                    strategy_name="top_k",
                    horizon=horizon,
                    partition=PredictionPartition.TEST,
                    fold_ids=(0,),
                ).artifact_name,
                str(7 + index),
            ),
            backtest_fingerprint=str(8 + index) * 64,
        )
        for index, horizon in enumerate(horizons)
    )
    request = ProductionRefitRequest(
        as_of_date="2025-08-30",
        feature_reference=feature,
        target_reference=target,
        evaluation_reference=evaluation,
        backtest_references=backtests,
        promotion=(
            ProductionPromotionRequest(
                expected_champion=None,
                operator="test-operator",
                reason="approved test candidate",
            )
            if promote
            else None
        ),
    )
    parameters = []
    schemas = []
    for index, key in enumerate(config.expected_model_keys()):
        parameters.append(
            SelectedParameterSet(
                key=key,
                parameters={"n_estimators": 1},
                source_model_references=(
                    _artifact(
                        ArtifactStage.MODELS,
                        f"trained_model:{key.name}:fold-0",
                        hex(index + 1)[2:],
                    ),
                ),
                source_fold_ids=(0,),
                selection_metric="validation_metric",
                configuration_fingerprint="9" * 64,
            )
        )
        schemas.append(
            FrozenFeatureSchema(
                key=key,
                feature_columns=("FeatureA",),
                feature_dtypes=("float64",),
                source_selection_references=(
                    _artifact(
                        ArtifactStage.FEATURES,
                        f"supervised_selection:{key.name}:fold-0",
                        hex(index + 9)[-1],
                    ),
                ),
                source_fold_ids=(0,),
                configuration_fingerprint="b" * 64,
            )
        )
    return config, request, tuple(parameters), tuple(schemas)


def test_refit_coordinator_runs_ordered_phases_and_returns_lightweight_candidate(
    tmp_path,
) -> None:
    config, request, parameters, schemas = _inputs(promote=False)
    calls: list[str] = []
    coordinator = ProductionModelRefitCoordinator(
        config,
        Paths(project_root=tmp_path),
        evaluation_reader=SimpleNamespace(),
        backtest_reader=SimpleNamespace(),
        parameter_selector=_ParameterSelector(parameters, calls),
        feature_schema_selector=_SchemaSelector(schemas, calls),
        observation_builder=_ObservationBuilder(calls),
        calibration_splitter=_CalibrationSplitter(calls),
        estimator_refitter=_Refitter(calls),
        model_reader=_ModelReader(calls),
        bundle_writer=_BundleWriter(calls),
        acceptance_gate=_AcceptanceGate(calls),
        promoter=_Promoter(calls),
    )

    def validate_evidence(self, _request) -> None:
        calls.append("evidence_validation")

    coordinator._validate_evidence = MethodType(validate_evidence, coordinator)
    result = coordinator.run(request, code_version="test-code")

    assert result.completed_phases == PRODUCTION_REFIT_PHASE_ORDER
    assert result.champion is None
    assert coordinator.last_result is result
    assert calls[:5] == [
        "evidence_validation",
        "fold_model_coverage",
        "parameter_selection",
        "feature_schema_freeze",
        "mature_observations",
    ]
    families = [value for value in calls if value.startswith("refit:")]
    assert families == [
        "refit:quantile",
        "refit:quantile",
        "refit:quantile",
        "refit:classification",
        "refit:classification",
        "refit:ranking",
    ]
    assert calls[-2:] == ["candidate_bundle_persistence", "promotion_gates"]


def test_refit_coordinator_promotes_only_when_explicitly_requested(tmp_path) -> None:
    config, request, parameters, schemas = _inputs(promote=True)
    calls: list[str] = []
    coordinator = ProductionModelRefitCoordinator(
        config,
        Paths(project_root=tmp_path),
        evaluation_reader=SimpleNamespace(),
        backtest_reader=SimpleNamespace(),
        parameter_selector=_ParameterSelector(parameters, calls),
        feature_schema_selector=_SchemaSelector(schemas, calls),
        observation_builder=_ObservationBuilder(calls),
        calibration_splitter=_CalibrationSplitter(calls),
        estimator_refitter=_Refitter(calls),
        model_reader=_ModelReader(calls),
        bundle_writer=_BundleWriter(calls),
        acceptance_gate=_AcceptanceGate(calls),
        promoter=_Promoter(calls),
    )
    coordinator._validate_evidence = MethodType(
        lambda _self, _request: calls.append("evidence_validation"),
        coordinator,
    )

    result = coordinator.run(request, code_version="test-code")

    assert result.champion is not None
    assert result.completed_phases == (
        *PRODUCTION_REFIT_PHASE_ORDER,
        PRODUCTION_REFIT_OPTIONAL_PHASE,
    )
    assert calls[-1] == "champion_promotion"


def test_refit_request_identity_excludes_no_evidence_and_is_deterministic() -> None:
    _config, request, _parameters, _schemas = _inputs(promote=False)

    duplicate = ProductionRefitRequest(
        as_of_date=request.as_of_date,
        feature_reference=request.feature_reference,
        target_reference=request.target_reference,
        evaluation_reference=request.evaluation_reference,
        backtest_references=tuple(reversed(request.backtest_references)),
    )

    assert duplicate.data_fingerprint == request.data_fingerprint
    assert len(request.data_fingerprint) == 64


def test_refit_coordinator_fails_closed_during_evidence_validation(tmp_path) -> None:
    config, request, parameters, schemas = _inputs(promote=False)
    calls: list[str] = []

    def reject_evaluation(_reference):
        raise ArtifactContractError("corrupt evaluation")

    coordinator = ProductionModelRefitCoordinator(
        config,
        Paths(project_root=tmp_path),
        evaluation_reader=SimpleNamespace(read=reject_evaluation),
        backtest_reader=SimpleNamespace(),
        parameter_selector=_ParameterSelector(parameters, calls),
        feature_schema_selector=_SchemaSelector(schemas, calls),
        observation_builder=_ObservationBuilder(calls),
        calibration_splitter=_CalibrationSplitter(calls),
        estimator_refitter=_Refitter(calls),
        model_reader=_ModelReader(calls),
        bundle_writer=_BundleWriter(calls),
        acceptance_gate=_AcceptanceGate(calls),
        promoter=_Promoter(calls),
    )

    with pytest.raises(ProductionModelRefitError) as captured:
        coordinator.run(request, code_version="test-code")

    assert captured.value.phase == "evidence_validation"
    assert captured.value.completed_phases == ()
    assert coordinator.last_result is None
    assert calls == []


def test_refit_evidence_rejects_target_schema_mismatch_before_artifact_reads(
    tmp_path,
) -> None:
    config, request, _, _ = _inputs(
        promote=False,
        target_schema_version="2",
    )
    mismatched = replace(
        request,
        target_reference=replace(request.target_reference, schema_version="1"),
    )

    class UnusedReader:
        def read(self, _reference):
            raise AssertionError("schema mismatch must fail before artifact reads")

    coordinator = ProductionModelRefitCoordinator(
        config,
        Paths(project_root=tmp_path),
        evaluation_reader=UnusedReader(),
    )

    with pytest.raises(ArtifactContractError, match="target schema differs"):
        coordinator._validate_evidence(mismatched)


def test_full_synthetic_two_horizon_refit_is_complete_and_deterministic(
    tmp_path,
) -> None:
    config, request, parameters, schemas = _inputs(False, horizons=(5, 10))

    def execute():
        calls: list[str] = []
        coordinator = ProductionModelRefitCoordinator(
            config,
            Paths(project_root=tmp_path),
            evaluation_reader=SimpleNamespace(),
            backtest_reader=SimpleNamespace(),
            parameter_selector=_ParameterSelector(parameters, calls),
            feature_schema_selector=_SchemaSelector(schemas, calls),
            observation_builder=_ObservationBuilder(calls),
            calibration_splitter=_CalibrationSplitter(calls),
            estimator_refitter=_Refitter(calls),
            model_reader=_ModelReader(calls),
            bundle_writer=_BundleWriter(calls),
            acceptance_gate=_AcceptanceGate(calls),
            promoter=_Promoter(calls),
        )
        coordinator._validate_evidence = MethodType(
            lambda _self, _request: calls.append("evidence_validation"),
            coordinator,
        )
        return coordinator.run(request, code_version="test-code"), calls

    first, first_calls = execute()
    second, second_calls = execute()

    assert len(first.run.references) == 12
    assert first.bundle_reference.key.horizons == (5, 10)
    assert all(
        sum(reference.key.horizon == horizon for reference in first.run.references) == 6
        for horizon in (5, 10)
    )
    assert first.data_fingerprint == second.data_fingerprint
    assert first.bundle_reference == second.bundle_reference
    assert first_calls == second_calls


def test_schema_v2_refit_runs_four_quantile_models_and_complete_bundle(
    tmp_path,
) -> None:
    config, request, parameters, schemas = _inputs(
        False,
        horizons=(5, 10),
        target_schema_version="2",
    )
    calls: list[str] = []
    coordinator = ProductionModelRefitCoordinator(
        config,
        Paths(project_root=tmp_path),
        evaluation_reader=SimpleNamespace(),
        backtest_reader=SimpleNamespace(),
        parameter_selector=_ParameterSelector(parameters, calls),
        feature_schema_selector=_SchemaSelector(schemas, calls),
        observation_builder=_ObservationBuilder(calls),
        calibration_splitter=_CalibrationSplitter(calls),
        estimator_refitter=_Refitter(calls),
        model_reader=_ModelReader(calls),
        bundle_writer=_BundleWriter(calls),
        acceptance_gate=_AcceptanceGate(calls),
        promoter=_Promoter(calls),
    )
    coordinator._validate_evidence = MethodType(
        lambda _self, _request: calls.append("evidence_validation"),
        coordinator,
    )

    result = coordinator.run(request, code_version="test-code")

    assert len(result.run.references) == 14
    assert result.bundle_reference.key.target_schema_version == "2"
    assert all(
        sum(reference.key.horizon == horizon for reference in result.run.references)
        == 7
        for horizon in (5, 10)
    )
    refit_calls = [value for value in calls if value.startswith("refit:")]
    assert refit_calls.count("refit:quantile") == 8
    assert refit_calls.count("refit:classification") == 4
    assert refit_calls.count("refit:ranking") == 2


def test_calibration_split_identity_fails_in_partition_phase(tmp_path) -> None:
    config, request, parameters, schemas = _inputs(False)
    calls: list[str] = []
    wrong_key = next(
        key
        for key in config.expected_model_keys()
        if key.family is ModelFamily.QUANTILE
    )

    class WrongCalibrationSplitter:
        def split(self, _frame, _key):
            return SimpleNamespace(key=wrong_key)

    coordinator = ProductionModelRefitCoordinator(
        config,
        Paths(project_root=tmp_path),
        evaluation_reader=SimpleNamespace(),
        backtest_reader=SimpleNamespace(),
        parameter_selector=_ParameterSelector(parameters, calls),
        feature_schema_selector=_SchemaSelector(schemas, calls),
        observation_builder=_ObservationBuilder(calls),
        calibration_splitter=WrongCalibrationSplitter(),
        estimator_refitter=_Refitter(calls),
        model_reader=_ModelReader(calls),
        bundle_writer=_BundleWriter(calls),
        acceptance_gate=_AcceptanceGate(calls),
        promoter=_Promoter(calls),
    )
    coordinator._validate_evidence = MethodType(
        lambda _self, _request: calls.append("evidence_validation"),
        coordinator,
    )

    with pytest.raises(ProductionModelRefitError) as captured:
        coordinator.run(request, code_version="test-code")

    assert captured.value.phase == "classifier_calibration_partitions"
    assert not any(value.startswith("refit:") for value in calls)


def test_mismatched_acceptance_is_rejected_before_optional_promotion(tmp_path) -> None:
    config, request, parameters, schemas = _inputs(True)
    calls: list[str] = []

    class MismatchedAcceptanceGate:
        def evaluate(self, reference, *, operator):
            valid = _AcceptanceGate(calls).evaluate(reference, operator=operator)
            wrong = ProductionModelBundleReference(
                key=reference.key,
                reference=_artifact(
                    ArtifactStage.MODELS,
                    reference.key.artifact_name,
                    "c",
                ),
                bundle_fingerprint=reference.bundle_fingerprint,
            )
            invalid = object.__new__(ProductionCandidateAcceptanceResult)
            object.__setattr__(invalid, "bundle_reference", wrong)
            object.__setattr__(invalid, "bundle_validation", valid.bundle_validation)
            object.__setattr__(invalid, "gates", valid.gates)
            object.__setattr__(invalid, "decision", valid.decision)
            object.__setattr__(invalid, "used_in_sample_performance_metrics", False)
            object.__setattr__(invalid, "data_fingerprint", valid.data_fingerprint)
            return invalid

    coordinator = ProductionModelRefitCoordinator(
        config,
        Paths(project_root=tmp_path),
        evaluation_reader=SimpleNamespace(),
        backtest_reader=SimpleNamespace(),
        parameter_selector=_ParameterSelector(parameters, calls),
        feature_schema_selector=_SchemaSelector(schemas, calls),
        observation_builder=_ObservationBuilder(calls),
        calibration_splitter=_CalibrationSplitter(calls),
        estimator_refitter=_Refitter(calls),
        model_reader=_ModelReader(calls),
        bundle_writer=_BundleWriter(calls),
        acceptance_gate=MismatchedAcceptanceGate(),
        promoter=_Promoter(calls),
    )
    coordinator._validate_evidence = MethodType(
        lambda _self, _request: calls.append("evidence_validation"),
        coordinator,
    )

    with pytest.raises(ProductionModelRefitError) as captured:
        coordinator.run(request, code_version="test-code")

    assert captured.value.phase == "promotion_gates"
    assert "champion_promotion" not in calls
    assert coordinator.last_result is None
