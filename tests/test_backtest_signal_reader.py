"""Tests for prediction-only, collision-safe backtest signal assembly."""

from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from config.constants import TARGET_RELEVANCE
from config.paths import Paths
from src.backtest import (
    BacktestConfig,
    BacktestInputBundle,
    BacktestKey,
    BacktestSignalReader,
    SignalPolicyConfig,
    signal_prediction_columns,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.evaluation import (
    AcceptanceStatus,
    EvaluationInputBundle,
    EvaluationRunReference,
    OOFCollisionError,
)
from src.models import (
    ModelFamily,
    ModelKey,
    ModelStage,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.models.predictions import (
    IDENTITY_COLUMNS,
    ModelPredictionSet,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import TargetConfig, TargetDatasetReference, TargetNameSchema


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


class _EvaluationReader:
    def __init__(self, bundle) -> None:
        self.bundle = bundle

    def read(self, _reference):
        return self.bundle


class _PredictionReader:
    def __init__(self, bundles) -> None:
        self.bundles = bundles

    def read(self, reference):
        return self.bundles[reference.artifact_id]


def _prediction_values(
    key: ModelKey,
    *,
    collision: bool = False,
    identity_shift: bool = False,
) -> pd.DataFrame:
    test_date = pd.Timestamp("2024-02-01") + pd.Timedelta(days=key.fold_id)
    test_symbol = "A" if key.fold_id == 0 else "B"
    if collision and key.fold_id == 1:
        test_date = pd.Timestamp("2024-02-01")
        test_symbol = "A"
    if identity_shift and key.target_name == "Target_MaxDrawdown" and key.fold_id == 1:
        test_symbol = "C"
    rows = [
        {
            "Date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=key.fold_id),
            "Symbol": test_symbol,
            "Horizon": key.horizon,
            "Fold": key.fold_id,
            "Partition": PredictionPartition.VALIDATION.value,
            "Target": key.target_name,
            "ModelFamily": key.family.value,
        },
        {
            "Date": test_date,
            "Symbol": test_symbol,
            "Horizon": key.horizon,
            "Fold": key.fold_id,
            "Partition": PredictionPartition.TEST.value,
            "Target": key.target_name,
            "ModelFamily": key.family.value,
        },
    ]
    if collision and key.fold_id == 1:
        rows.append(
            {
                "Date": pd.Timestamp("2024-02-02"),
                "Symbol": "B",
                "Horizon": key.horizon,
                "Fold": key.fold_id,
                "Partition": PredictionPartition.TEST.value,
                "Target": key.target_name,
                "ModelFamily": key.family.value,
            }
        )
    frame = pd.DataFrame(rows, columns=IDENTITY_COLUMNS)
    if key.family is ModelFamily.QUANTILE:
        frame["Raw_Q10"] = [0.01, *([0.02] * (len(frame) - 1))]
        frame["Raw_Q50"] = [0.05, *([0.06] * (len(frame) - 1))]
        frame["Raw_Q90"] = [0.09, *([0.10] * (len(frame) - 1))]
        frame["Q10"] = frame["Raw_Q10"]
        frame["Q50"] = frame["Raw_Q50"]
        frame["Q90"] = frame["Raw_Q90"]
        frame["QuantileProjected"] = False
    elif key.family is ModelFamily.CLASSIFICATION:
        frame["RawProbability"] = [0.40, *([0.60] * (len(frame) - 1))]
        frame["CalibratedProbability"] = [0.45, *([0.65] * (len(frame) - 1))]
    else:
        frame["RankingScore"] = [0.5, *([0.8] * (len(frame) - 1))]
        frame["Rank"] = [1] * len(frame)
    assert tuple(frame.columns) == (
        *IDENTITY_COLUMNS,
        *expected_prediction_columns(key),
    )
    return frame


def _fixture(
    tmp_path,
    *,
    collision: bool = False,
    identity_shift: bool = False,
    omit_target: str | None = None,
    loaded_acceptance: AcceptanceStatus = AcceptanceStatus.PASS,
    overlap_policy: str = "raise",
):
    paths = Paths(project_root=tmp_path)
    config = BacktestConfig(
        horizons=(5,),
        signal=SignalPolicyConfig(oof_overlap_policy=overlap_policy),
    )
    target_config = TargetConfig(horizons=(5,))
    target_columns = TargetNameSchema(target_config).for_horizon(5)
    references: list[TrainedModelReference] = []
    prediction_bundles = {}
    for fold_id in (0, 1):
        for target_name in target_columns.all:
            if omit_target == target_name and fold_id == 1:
                continue
            family = (
                ModelFamily.QUANTILE
                if target_name in target_columns.quantile_regression
                else ModelFamily.CLASSIFICATION
                if target_name in target_columns.classification
                else ModelFamily.RANKING
            )
            key = ModelKey(
                ModelStage.STAGE_B
                if family is ModelFamily.RANKING
                else ModelStage.STAGE_A,
                family,
                target_name,
                5,
                fold_id,
                quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
            )
            model_reference = _reference(
                ArtifactStage.MODELS,
                f"trained_model:{key.name}",
                f"model-{key.name}",
            )
            prediction_reference = _reference(
                ArtifactStage.PREDICTIONS,
                f"model_predictions:{key.name}",
                f"prediction-{key.name}",
            )
            dataset_reference = _reference(
                ArtifactStage.DATASETS,
                f"model_dataset:{target_name}:h5:f{fold_id}",
                f"dataset-{key.name}",
            )
            prediction_set = ModelPredictionSet(
                key=key,
                values=_prediction_values(
                    key,
                    collision=collision,
                    identity_shift=identity_shift,
                ),
                model_reference=model_reference,
                dataset_reference=dataset_reference,
                dataset_fingerprint=_digest(f"dataset-fingerprint-{key.name}"),
            )
            prediction_bundles[prediction_reference.artifact_id] = SimpleNamespace(
                reference=prediction_reference,
                prediction_set=prediction_set,
            )
            references.append(
                TrainedModelReference(
                    key=key,
                    model_reference=model_reference,
                    prediction_reference=prediction_reference,
                    dataset_reference=dataset_reference,
                    report_fingerprint=_digest(f"report-{key.name}"),
                    estimator_parameters_fingerprint=_digest(f"parameters-{key.name}"),
                )
            )
    training = UnifiedModelTrainingRun(
        references=tuple(references),
        plan_fingerprint=_digest("plan"),
        model_configuration_fingerprint=_digest("models"),
        target_configuration_fingerprint=configuration_fingerprint(target_config),
    )
    target_reference = TargetDatasetReference(
        dataset_id=_digest("targets-id"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("targets-manifest"),
        schema_version="1",
        data_fingerprint=_digest("targets-data"),
    )
    evaluation_inputs = EvaluationInputBundle(
        training_run=training,
        target_reference=target_reference,
        configuration_fingerprint=_digest("evaluation-config"),
    )
    evaluation_reference = EvaluationRunReference(
        _reference(
            ArtifactStage.EVALUATION,
            "model_evaluation:run",
            "evaluation",
        ),
        _digest("evaluation-fingerprint"),
        AcceptanceStatus.PASS,
    )
    evaluation_bundle = SimpleNamespace(
        reference=evaluation_reference,
        run=SimpleNamespace(
            inputs=evaluation_inputs,
            acceptance=SimpleNamespace(status=loaded_acceptance),
            failures=(),
        ),
    )
    market_symbols = ("A", "B", "C") if identity_shift else ("A", "B")
    inputs = BacktestInputBundle(
        key=BacktestKey(
            config.strategy_name,
            5,
            PredictionPartition.TEST,
            (0, 1),
        ),
        evaluation_reference=evaluation_reference,
        processed_market_references={
            symbol: _reference(
                ArtifactStage.PROCESSED,
                symbol,
                f"processed-{symbol}",
            )
            for symbol in market_symbols
        },
        diagnostic_context_reference=_reference(
            ArtifactStage.FEATURES,
            "market_cross_sectional",
            "features",
        ),
        configuration_fingerprint=configuration_fingerprint(config),
    )
    reader = BacktestSignalReader(
        config,
        paths,
        evaluation_reader=_EvaluationReader(evaluation_bundle),
        prediction_reader=_PredictionReader(prediction_bundles),
        target_config_loader=lambda _reference: target_config,
    )
    return reader, inputs, target_config, target_columns


def test_reader_assembles_complete_collision_free_test_oof_panel(tmp_path) -> None:
    reader, inputs, target_config, _ = _fixture(tmp_path)

    result = reader.read(inputs)

    assert len(result.values) == 2
    assert tuple(result.values.columns) == (
        "Date",
        "Symbol",
        "Horizon",
        "Fold",
        "Partition",
        *signal_prediction_columns(target_config, 5),
    )
    assert tuple(result.values["Symbol"]) == ("A", "B")
    assert result.values["Partition"].eq("test").all()
    assert result.values["MaximumReturn_Raw_Q10"].tolist() == [0.02, 0.02]
    assert result.values["MaximumReturn_Q50"].tolist() == [0.06, 0.06]
    assert result.values["ReturnThreshold_CalibratedProbability"].tolist() == [
        0.65,
        0.65,
    ]
    assert result.values["DrawdownSafety_CalibratedProbability"].tolist() == [
        0.65,
        0.65,
    ]
    assert result.values["RankingScore"].tolist() == [0.8, 0.8]
    assert len(result.prediction_references) == 12
    assert len(result.report.model_coverage) == 12
    assert result.report.rows == 2
    assert result.report.dates == 2
    assert result.report.symbols == ("A", "B")


def test_reader_rejects_cross_fold_prediction_collisions(tmp_path) -> None:
    reader, inputs, *_ = _fixture(tmp_path, collision=True)

    with pytest.raises(OOFCollisionError) as captured:
        reader.read(inputs)

    assert captured.value.summary.collision_keys == 1
    assert captured.value.summary.collision_rows == 2
    assert captured.value.summary.examples[0].fold_ids == (0, 1)


def test_reader_can_keep_earliest_fold_daily_cross_section(tmp_path) -> None:
    reader, inputs, *_ = _fixture(
        tmp_path,
        collision=True,
        overlap_policy="earliest_fold_per_date",
    )

    result = reader.read(inputs)

    assert len(result.values) == 2
    assert result.values[["Date", "Symbol", "Fold"]].to_dict("records") == [
        {"Date": pd.Timestamp("2024-02-01"), "Symbol": "A", "Fold": 0},
        {"Date": pd.Timestamp("2024-02-02"), "Symbol": "B", "Fold": 1},
    ]


def test_reader_rejects_incomplete_stage_a_or_stage_b_coverage(tmp_path) -> None:
    reader, inputs, _, target_columns = _fixture(
        tmp_path,
        omit_target=TARGET_RELEVANCE,
    )

    with pytest.raises(ArtifactContractError, match="Incomplete Stage-A/Stage-B"):
        reader.read(inputs)

    reader, inputs, *_ = _fixture(
        tmp_path,
        omit_target=target_columns.return_at_least_threshold,
    )
    with pytest.raises(ArtifactContractError, match="Incomplete Stage-A/Stage-B"):
        reader.read(inputs)


def test_reader_rejects_cross_model_identity_loss(tmp_path) -> None:
    reader, inputs, *_ = _fixture(tmp_path, identity_shift=True)

    with pytest.raises(DataValidationError, match="do not align"):
        reader.read(inputs)


def test_reader_rejects_loaded_evaluation_that_did_not_pass(tmp_path) -> None:
    reader, inputs, *_ = _fixture(
        tmp_path,
        loaded_acceptance=AcceptanceStatus.FAIL,
    )

    with pytest.raises(ArtifactContractError, match="did not pass"):
        reader.read(inputs)


def test_reader_rejects_backtest_configuration_mismatch(tmp_path) -> None:
    reader, inputs, *_ = _fixture(tmp_path)
    mismatched = BacktestInputBundle(
        key=inputs.key,
        evaluation_reference=inputs.evaluation_reference,
        processed_market_references=inputs.processed_market_references,
        diagnostic_context_reference=inputs.diagnostic_context_reference,
        configuration_fingerprint=_digest("different-backtest-config"),
    )

    with pytest.raises(ArtifactContractError, match="configuration differs"):
        reader.read(mismatched)


def test_reader_requires_processed_market_lineage_for_every_signal_symbol(
    tmp_path,
) -> None:
    reader, inputs, *_ = _fixture(tmp_path)
    incomplete = BacktestInputBundle(
        key=inputs.key,
        evaluation_reference=inputs.evaluation_reference,
        processed_market_references={
            "A": inputs.processed_market_references["A"],
        },
        diagnostic_context_reference=inputs.diagnostic_context_reference,
        configuration_fingerprint=inputs.configuration_fingerprint,
    )

    with pytest.raises(ArtifactContractError, match="lack processed market lineage"):
        reader.read(incomplete)
