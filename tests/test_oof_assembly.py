"""Focused tests for deterministic OOF assembly and collision detection."""

from __future__ import annotations

from hashlib import sha256

import pandas as pd
import pytest

from config.constants import TARGET_MAX_RETURN
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.evaluation import (
    EvaluationKey,
    OOFAssembler,
    OOFAssemblyConfig,
    OOFCollisionError,
    PredictionLabelAligner,
    PredictionLabelAlignmentResult,
)
from src.models import ModelFamily, ModelKey, ModelPredictionSet, ModelStage
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import TargetConfig, TargetDatasetReference


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _target_reference(marker: str = "targets") -> TargetDatasetReference:
    return TargetDatasetReference(
        dataset_id=_digest(marker),
        dataset_name="market_targets",
        manifest_path=f"targets/{_digest(marker)}/manifest.json",
        manifest_sha256=_digest(f"{marker}-manifest"),
        schema_version="1",
        data_fingerprint=_digest(f"{marker}-data"),
    )


def _model_key(fold_id: int) -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        fold_id,
        quantiles=(0.1, 0.5, 0.9),
    )


def _aligned(
    tmp_path,
    fold_id: int,
    validation_observations: tuple[tuple[str, str], ...],
    *,
    partition: PredictionPartition = PredictionPartition.VALIDATION,
    target_reference: TargetDatasetReference | None = None,
):
    key = _model_key(fold_id)
    prediction_columns = expected_prediction_columns(key)
    rows: list[dict[str, object]] = []
    partitions = {
        PredictionPartition.VALIDATION: validation_observations,
        PredictionPartition.TEST: tuple(
            (
                (pd.Timestamp(date) + pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
                symbol,
            )
            for date, symbol in validation_observations
        ),
    }
    for prediction_partition, observations in partitions.items():
        for number, (date, symbol) in enumerate(observations, start=1):
            rows.append(
                {
                    "Date": pd.Timestamp(date),
                    "Symbol": symbol,
                    "Horizon": 5,
                    "Fold": fold_id,
                    "Partition": prediction_partition.value,
                    "Target": TARGET_MAX_RETURN,
                    "ModelFamily": ModelFamily.QUANTILE.value,
                    "Raw_Q10": number * 0.01,
                    "Raw_Q50": number * 0.02,
                    "Raw_Q90": number * 0.03,
                    "Q10": number * 0.01,
                    "Q50": number * 0.02,
                    "Q90": number * 0.03,
                    "QuantileProjected": False,
                }
            )
    values = pd.DataFrame(rows).loc[:, (*IDENTITY_COLUMNS, *prediction_columns)]
    prediction_set = ModelPredictionSet(
        key=key,
        values=values,
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            f"model-{fold_id}",
        ),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{TARGET_MAX_RETURN}:h5:f{fold_id}",
            f"dataset-{fold_id}",
        ),
        dataset_fingerprint=_digest(f"dataset-values-{fold_id}"),
    )
    selected = partitions[partition]
    target_rows = [
        {
            "Date": pd.Timestamp(date),
            "Symbol": symbol,
            "Horizon": 5,
            "EntryDate": pd.Timestamp(date) + pd.Timedelta(days=1),
            "EntryPrice": float(100 + number),
            "LabelEndDate": pd.Timestamp(date) + pd.Timedelta(days=5),
            "LabelAvailable": True,
            TARGET_MAX_RETURN: float(number) / 10.0,
        }
        for number, (date, symbol) in enumerate(selected, start=1)
    ]
    targets = pd.DataFrame(target_rows)
    targets[TARGET_MAX_RETURN] = targets[TARGET_MAX_RETURN].astype("float32")
    prediction_reference = _reference(
        ArtifactStage.PREDICTIONS,
        f"model_predictions:{key.name}",
        f"predictions-{fold_id}",
    )
    return PredictionLabelAligner(Paths(project_root=tmp_path)).align_loaded(
        EvaluationKey(key, partition),
        prediction_set,
        targets,
        prediction_reference=prediction_reference,
        target_reference=target_reference or _target_reference(),
        target_config=TargetConfig(),
    )


def test_oof_assembly_pools_unique_folds_in_canonical_order(tmp_path) -> None:
    fold_one = _aligned(
        tmp_path,
        1,
        (("2024-01-03", "AAA"), ("2024-01-04", "BBB")),
    )
    fold_zero = _aligned(
        tmp_path,
        0,
        (("2024-01-01", "AAA"), ("2024-01-02", "BBB")),
    )

    result = OOFAssembler().assemble((fold_one, fold_zero))

    assert result.oof.key.fold_ids == (0, 1)
    assert result.oof.key.quantiles == (0.1, 0.5, 0.9)
    assert result.oof.values["Fold"].tolist() == [0, 0, 1, 1]
    assert result.oof.values["Date"].is_monotonic_increasing
    assert result.oof.report.rows == 4
    assert result.oof.report.dates == 4
    assert tuple(value.fold_id for value in result.oof.report.folds) == (0, 1)
    assert result.source_alignment_fingerprints == (
        fold_zero.data_fingerprint,
        fold_one.data_fingerprint,
    )
    assert len(result.oof.data_fingerprint) == 64


def test_oof_collision_fails_closed_with_fold_diagnostics(tmp_path) -> None:
    fold_zero = _aligned(
        tmp_path,
        0,
        (("2024-01-01", "AAA"), ("2024-01-02", "BBB")),
    )
    fold_one = _aligned(
        tmp_path,
        1,
        (("2024-01-02", "BBB"), ("2024-01-03", "AAA")),
    )

    with pytest.raises(OOFCollisionError) as captured:
        OOFAssembler().assemble((fold_zero, fold_one))

    summary = captured.value.summary
    assert summary.collision_keys == 1
    assert summary.collision_rows == 2
    assert summary.examples[0].symbol == "BBB"
    assert summary.examples[0].fold_ids == (0, 1)
    assert summary.examples_truncated is False


def test_collision_preview_is_bounded_without_losing_counts(tmp_path) -> None:
    observations = (("2024-01-01", "AAA"), ("2024-01-02", "BBB"))
    fold_zero = _aligned(tmp_path, 0, observations)
    fold_one = _aligned(tmp_path, 1, observations)

    with pytest.raises(OOFCollisionError) as captured:
        OOFAssembler(OOFAssemblyConfig(maximum_collision_examples=1)).assemble(
            (fold_zero, fold_one)
        )

    assert captured.value.summary.collision_keys == 2
    assert captured.value.summary.collision_rows == 4
    assert len(captured.value.summary.examples) == 1
    assert captured.value.summary.examples_truncated is True


def test_same_date_in_different_partitions_is_not_pooled_together(tmp_path) -> None:
    observations = (("2024-01-01", "AAA"), ("2024-01-02", "BBB"))
    validation = _aligned(
        tmp_path,
        0,
        observations,
        partition=PredictionPartition.VALIDATION,
    )
    test = _aligned(
        tmp_path,
        1,
        observations,
        partition=PredictionPartition.TEST,
    )

    groups = OOFAssembler().assemble_all((validation, test))

    assert len(groups) == 2
    assert {value.oof.key.partition for value in groups.values()} == {
        PredictionPartition.VALIDATION,
        PredictionPartition.TEST,
    }


def test_oof_sources_cannot_mix_target_generations(tmp_path) -> None:
    fold_zero = _aligned(
        tmp_path,
        0,
        (("2024-01-01", "AAA"),),
        target_reference=_target_reference("first"),
    )
    fold_one = _aligned(
        tmp_path,
        1,
        (("2024-01-02", "AAA"),),
        target_reference=_target_reference("second"),
    )

    with pytest.raises(ArtifactContractError, match="target artifact generations"):
        OOFAssembler().assemble((fold_zero, fold_one))


def test_oof_sources_cannot_repeat_a_fold(tmp_path) -> None:
    fold = _aligned(tmp_path, 0, (("2024-01-01", "AAA"),))

    with pytest.raises(ValueError, match="repeat a fold"):
        OOFAssembler().assemble((fold, fold))


def test_oof_assembler_accepts_memory_conscious_alignment_results(tmp_path) -> None:
    fold_zero = _aligned(tmp_path, 0, (("2024-01-01", "AAA"),))
    fold_one = _aligned(tmp_path, 1, (("2024-01-02", "AAA"),))

    result = OOFAssembler().assemble(
        (
            PredictionLabelAlignmentResult(fold_zero),
            PredictionLabelAlignmentResult(fold_one),
        )
    )

    assert result.oof.report.rows == 2


def test_explicit_overlap_policy_keeps_whole_earliest_daily_cross_section(tmp_path):
    first = _aligned(tmp_path, 0, (("2024-01-01", "AAA"), ("2024-01-02", "BBB")))
    second = _aligned(tmp_path, 1, (("2024-01-02", "BBB"), ("2024-01-02", "CCC"),
                                     ("2024-01-03", "AAA")))
    assembler = OOFAssembler(OOFAssemblyConfig(overlap_policy="earliest_fold_per_date"))
    result = assembler.assemble((second, first))
    assert result.oof.report.rows == 3
    assert result.oof.report.dropped_overlap_rows == 2
    assert result.oof.report.overlap_policy == "earliest_fold_per_date"
    shared = result.oof.values.loc[result.oof.values.Date.eq("2024-01-02")]
    assert shared.Symbol.tolist() == ["BBB"]  # no mixing in CCC from another ranking model
    assert shared.Fold.tolist() == [0]
    assert assembler.assemble((first, second)).oof.data_fingerprint == result.oof.data_fingerprint
    assert len(second.values) == 3  # original per-fold data is intact


def test_overlap_policy_rejects_complete_fold_removal(tmp_path):
    first = _aligned(tmp_path, 0, (("2024-01-01", "AAA"), ("2024-01-02", "BBB")))
    second = _aligned(tmp_path, 1, (("2024-01-01", "AAA"), ("2024-01-02", "BBB")))
    with pytest.raises(DataValidationError, match="entire fold"):
        OOFAssembler(OOFAssemblyConfig(overlap_policy="earliest_fold_per_date")).assemble((first, second))
