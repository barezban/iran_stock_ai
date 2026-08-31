"""Focused tests for joint-quantile metrics and evaluation contracts."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from config.constants import TARGET_MAX_RETURN
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.evaluation import (
    EvaluationConfig,
    EvaluationKey,
    OOFAssembler,
    QuantileEvaluationConfig,
    QuantileMetricEvaluator,
    RankingEvaluationConfig,
)
from src.evaluation.metrics import (
    crossing_diagnostics,
    empirical_quantile_coverage,
    interval_statistics,
    pinball_loss,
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


def _target_reference() -> TargetDatasetReference:
    return TargetDatasetReference(
        dataset_id=_digest("targets"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("target-data"),
    )


def _aligned_quantiles(
    tmp_path,
    *,
    fold_id: int = 0,
    date_offset: int = 0,
):
    key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        fold_id,
        quantiles=(0.1, 0.5, 0.9),
    )
    base_dates = pd.to_datetime(["2024-01-01", "2024-01-02"]) + pd.Timedelta(
        days=date_offset
    )
    observations = tuple(
        (date, symbol, realized)
        for date, outcomes in zip(
            base_dates,
            ((0.10, 0.20, 0.30), (0.15, 0.25, 0.35)),
            strict=True,
        )
        for symbol, realized in zip(("AAA", "BBB", "CCC"), outcomes, strict=True)
    )
    prediction_columns = expected_prediction_columns(key)
    rows: list[dict[str, object]] = []
    for partition in PredictionPartition:
        for number, (date, symbol, realized) in enumerate(observations):
            raw = (
                (0.15, 0.10, 0.05)
                if partition is PredictionPartition.VALIDATION and number == 0
                else (realized - 0.05, realized, realized + 0.05)
            )
            effective = tuple(sorted(raw))
            rows.append(
                {
                    "Date": date,
                    "Symbol": symbol,
                    "Horizon": 5,
                    "Fold": fold_id,
                    "Partition": partition.value,
                    "Target": TARGET_MAX_RETURN,
                    "ModelFamily": ModelFamily.QUANTILE.value,
                    "Raw_Q10": raw[0],
                    "Raw_Q50": raw[1],
                    "Raw_Q90": raw[2],
                    "Q10": effective[0],
                    "Q50": effective[1],
                    "Q90": effective[2],
                    "QuantileProjected": raw != effective,
                }
            )
    prediction_frame = pd.DataFrame(rows).loc[
        :, (*IDENTITY_COLUMNS, *prediction_columns)
    ]
    prediction_set = ModelPredictionSet(
        key=key,
        values=prediction_frame,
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
    targets = pd.DataFrame(
        [
            {
                "Date": date,
                "Symbol": symbol,
                "Horizon": 5,
                "EntryDate": date + pd.Timedelta(days=1),
                "EntryPrice": float(100 + number),
                "LabelEndDate": date + pd.Timedelta(days=5),
                "LabelAvailable": True,
                TARGET_MAX_RETURN: realized,
            }
            for number, (date, symbol, realized) in enumerate(observations)
        ]
    )
    targets[TARGET_MAX_RETURN] = targets[TARGET_MAX_RETURN].astype("float32")
    prediction_reference = _reference(
        ArtifactStage.PREDICTIONS,
        f"model_predictions:{key.name}",
        f"predictions-{fold_id}",
    )
    from src.evaluation import PredictionLabelAligner

    return PredictionLabelAligner(Paths(project_root=tmp_path)).align_loaded(
        EvaluationKey(key, PredictionPartition.VALIDATION),
        prediction_set,
        targets,
        prediction_reference=prediction_reference,
        target_reference=_target_reference(),
        target_config=TargetConfig(),
    )


def test_standalone_quantile_metric_formulas() -> None:
    assert pinball_loss([0.0, 1.0], [0.0, 0.0], 0.5) == pytest.approx(0.25)
    assert pinball_loss([0.0, 1.0], [0.0, 0.0], 0.9) == pytest.approx(0.45)
    assert pinball_loss([0.0, 1.0], [0.0, 0.0], 0.5, [0.0, 1.0]) == pytest.approx(0.5)
    assert empirical_quantile_coverage([0.0, 2.0], [1.0, 1.0]) == pytest.approx(0.5)

    interval = interval_statistics(
        [0.0, 1.0],
        [0.5, 0.8],
        [-0.5, 1.2],
        lower_quantile=0.1,
        upper_quantile=0.9,
    )
    assert interval.coverage == pytest.approx(1.0)
    assert interval.expected_coverage == pytest.approx(0.8)
    assert interval.coverage_error == pytest.approx(0.2)
    assert interval.mean_width == pytest.approx(0.7)


def test_crossing_diagnostics_validate_projection_contract() -> None:
    raw = np.array([[0.3, 0.2, 0.1], [0.1, 0.2, 0.3]])
    effective = np.sort(raw, axis=1)
    diagnostics = crossing_diagnostics(raw, effective, [True, False])

    assert diagnostics.crossing_rate == pytest.approx(0.5)
    assert diagnostics.projection_rate == pytest.approx(0.5)
    assert diagnostics.maximum_violation == pytest.approx(0.1)
    with pytest.raises(DataValidationError, match="must not cross"):
        crossing_diagnostics(raw, raw, [False, False])
    with pytest.raises(DataValidationError, match="differs"):
        crossing_diagnostics(raw, effective, [False, False])


def test_fold_quantile_evaluator_returns_complete_metric_set(tmp_path) -> None:
    observations = _aligned_quantiles(tmp_path)
    result = QuantileMetricEvaluator().evaluate(observations)

    assert result.key == observations.key
    assert result.rows == 6
    assert result.dates == 2
    assert len(result.metrics) == 39
    assert result.metrics["raw_crossing_rate"].value == pytest.approx(1.0 / 6.0)
    assert result.metrics["quantile_projection_rate"].value == pytest.approx(1.0 / 6.0)
    assert result.metrics["raw_maximum_crossing_violation"].value == pytest.approx(0.05)
    assert result.metrics["effective_ndcg_at_10"].value == pytest.approx(1.0)
    assert result.metrics["effective_precision_at_10"].value == pytest.approx(1.0)
    assert result.metrics["effective_map_at_10"].value == pytest.approx(1.0)
    assert result.metrics["effective_daily_spearman"].value == pytest.approx(1.0)
    assert result.metrics["effective_daily_spearman"].groups == 2
    assert result.metrics["effective_mean_pinball_loss"].value >= 0.0


def test_quantile_evaluator_can_disable_raw_metric_family(tmp_path) -> None:
    observations = _aligned_quantiles(tmp_path)
    config = EvaluationConfig(
        quantile=QuantileEvaluationConfig(
            evaluate_raw=False,
            evaluate_effective=True,
        )
    )
    result = QuantileMetricEvaluator(config).evaluate(observations)

    assert "raw_pinball_loss_q10" not in result.metrics
    assert "effective_pinball_loss_q10" in result.metrics
    assert "raw_crossing_rate" in result.metrics


def test_small_daily_groups_produce_explained_undefined_ranking_metrics(
    tmp_path,
) -> None:
    observations = _aligned_quantiles(tmp_path)
    config = EvaluationConfig(ranking=RankingEvaluationConfig(minimum_group_size=4))
    result = QuantileMetricEvaluator(config).evaluate(observations)

    spearman = result.metrics["effective_daily_spearman"]
    ndcg = result.metrics["effective_ndcg_at_10"]
    assert spearman.value is None and spearman.groups == 0
    assert ndcg.value is None and ndcg.groups == 0
    assert "No eligible" in spearman.undefined_reason


def test_quantile_evaluator_rejects_prediction_configuration_drift(tmp_path) -> None:
    observations = _aligned_quantiles(tmp_path)
    config = EvaluationConfig(
        quantile=QuantileEvaluationConfig(
            quantiles=(0.05, 0.5, 0.95),
            coverage_interval=(0.05, 0.95),
        )
    )

    with pytest.raises(ArtifactContractError, match="differ"):
        QuantileMetricEvaluator(config).evaluate(observations)


def test_quantile_evaluator_supports_collision_free_pooled_oof(tmp_path) -> None:
    first = _aligned_quantiles(tmp_path, fold_id=0, date_offset=0)
    second = _aligned_quantiles(tmp_path, fold_id=1, date_offset=10)
    pooled = OOFAssembler().assemble((second, first)).oof

    result = QuantileMetricEvaluator().evaluate(pooled)

    assert result.key == pooled.key
    assert result.rows == 12
    assert result.dates == 4
    assert result.metrics["effective_daily_spearman"].groups == 4


def test_quantile_configuration_requires_q50() -> None:
    with pytest.raises(ValueError, match="Q50"):
        QuantileEvaluationConfig(
            quantiles=(0.1, 0.9),
            coverage_interval=(0.1, 0.9),
        )
