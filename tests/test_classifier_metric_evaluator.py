"""Focused tests for binary-classifier metrics and evaluator contracts."""

from __future__ import annotations

import math
from dataclasses import replace
from hashlib import sha256

import pandas as pd
import pytest

from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import DataValidationError
from src.evaluation import (
    ClassificationEvaluationConfig,
    ClassifierMetricEvaluator,
    EvaluationConfig,
    EvaluationKey,
    OOFAssembler,
    PredictionLabelAligner,
)
from src.evaluation.metrics import (
    binary_log_loss,
    brier_score,
    calibration_summary,
    roc_auc,
)
from src.models import ModelFamily, ModelKey, ModelPredictionSet, ModelStage
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import (
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
)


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
        dataset_id=_digest("classifier-targets"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("classifier-target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("classifier-target-values"),
    )


def _aligned_classifier(
    tmp_path,
    *,
    fold_id: int = 0,
    date_offset: int = 0,
    labels: tuple[int, ...] = (0, 0, 1, 1, 0, 0, 1, 1),
):
    target_config = TargetConfig()
    schema = TargetNameSchema(target_config)
    target = schema.for_horizon(5).classification[0]
    key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.CLASSIFICATION,
        target,
        5,
        fold_id,
    )
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"]) + pd.Timedelta(
        days=date_offset
    )
    observations = tuple(
        (date, symbol, label)
        for date, date_labels in zip((dates[0], dates[1]), (labels[:4], labels[4:]))
        for symbol, label in zip(("AAA", "BBB", "CCC", "DDD"), date_labels)
    )
    raw_probabilities = (0.35, 0.45, 0.55, 0.65) * 2
    calibrated_probabilities = (0.10, 0.20, 0.80, 0.90) * 2
    prediction_columns = expected_prediction_columns(key)
    rows: list[dict[str, object]] = []
    for partition in PredictionPartition:
        for number, (date, symbol, _) in enumerate(observations):
            rows.append(
                {
                    "Date": date,
                    "Symbol": symbol,
                    "Horizon": 5,
                    "Fold": fold_id,
                    "Partition": partition.value,
                    "Target": target,
                    "ModelFamily": ModelFamily.CLASSIFICATION.value,
                    "RawProbability": raw_probabilities[number],
                    "CalibratedProbability": calibrated_probabilities[number],
                }
            )
    prediction_set = ModelPredictionSet(
        key=key,
        values=pd.DataFrame(rows).loc[:, (*IDENTITY_COLUMNS, *prediction_columns)],
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            f"classifier-model-{fold_id}",
        ),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{target}:h5:f{fold_id}",
            f"classifier-dataset-{fold_id}",
        ),
        dataset_fingerprint=_digest(f"classifier-dataset-values-{fold_id}"),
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
                target: label,
            }
            for number, (date, symbol, label) in enumerate(observations)
        ]
    )
    targets[target] = targets[target].astype("int8")
    return PredictionLabelAligner(Paths(project_root=tmp_path)).align_loaded(
        EvaluationKey(key, PredictionPartition.VALIDATION),
        prediction_set,
        targets,
        prediction_reference=_reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{key.name}",
            f"classifier-predictions-{fold_id}",
        ),
        target_reference=_target_reference(),
        target_config=target_config,
    )


def test_standalone_classifier_metric_formulas() -> None:
    assert brier_score([0, 1], [0.25, 0.75]) == pytest.approx(0.0625)
    assert binary_log_loss([0, 1], [0.25, 0.75]) == pytest.approx(-math.log(0.75))
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]).value == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]).value == pytest.approx(0.0)
    assert roc_auc([0, 1], [0.5, 0.5]).value == pytest.approx(0.5)


def test_roc_auc_is_explicitly_undefined_without_both_classes() -> None:
    result = roc_auc([1, 1, 1], [0.2, 0.7, 0.9])

    assert result.value is None
    assert "0 negative" in result.undefined_reason


def test_calibration_summary_supports_uniform_and_quantile_bins() -> None:
    uniform = calibration_summary(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        bins=2,
        strategy="uniform",
    )
    constant = calibration_summary(
        [0, 1, 0, 1],
        [0.5, 0.5, 0.5, 0.5],
        bins=10,
        strategy="quantile",
    )

    assert len(uniform.bins) == 2
    assert uniform.expected_calibration_error == pytest.approx(0.15)
    assert len(constant.bins) == 1
    assert constant.expected_calibration_error == pytest.approx(0.0)
    assert constant.bins[0].observations == 4


def test_classifier_evaluator_reports_raw_and_calibrated_metrics(tmp_path) -> None:
    observations = _aligned_classifier(tmp_path)
    report = ClassifierMetricEvaluator().evaluate_with_report(observations)
    metrics = report.metrics

    assert metrics.key == observations.key
    assert metrics.rows == 8
    assert metrics.dates == 2
    assert len(metrics.metrics) == 20
    assert metrics.metrics["raw_roc_auc"].value == pytest.approx(1.0)
    assert metrics.metrics["calibrated_roc_auc"].value == pytest.approx(1.0)
    assert metrics.metrics["observed_positive_rate"].value == pytest.approx(0.5)
    assert metrics.metrics["positive_count"].value == pytest.approx(4.0)
    assert metrics.metrics["calibration_brier_score_improvement"].value > 0.0
    assert set(report.calibration) == {"raw", "calibrated"}
    with pytest.raises(TypeError):
        report.calibration["extra"] = report.calibration["raw"]


def test_classifier_evaluator_can_disable_raw_metrics(tmp_path) -> None:
    observations = _aligned_classifier(tmp_path)
    config = EvaluationConfig(
        classification=ClassificationEvaluationConfig(
            evaluate_raw=False,
            evaluate_calibrated=True,
        )
    )
    metrics = ClassifierMetricEvaluator(config).evaluate(observations)

    assert len(metrics.metrics) == 10
    assert "raw_brier_score" not in metrics.metrics
    assert "calibrated_brier_score" in metrics.metrics
    assert not any(name.startswith("calibration_") for name in metrics.metrics)


def test_classifier_evaluator_preserves_undefined_auc_in_one_class_fold(
    tmp_path,
) -> None:
    observations = _aligned_classifier(tmp_path, labels=(1,) * 8)
    metrics = ClassifierMetricEvaluator().evaluate(observations)

    assert metrics.metrics["raw_roc_auc"].value is None
    assert metrics.metrics["raw_roc_auc"].undefined_reason is not None
    assert metrics.metrics["raw_brier_score"].value is not None


def test_classifier_evaluator_accepts_collision_free_pooled_oof(tmp_path) -> None:
    first = _aligned_classifier(tmp_path, fold_id=0, date_offset=0)
    second = _aligned_classifier(tmp_path, fold_id=1, date_offset=10)
    pooled = OOFAssembler().assemble((first, second)).oof

    metrics = ClassifierMetricEvaluator().evaluate(pooled)

    assert metrics.rows == 16
    assert metrics.dates == 4
    assert metrics.key == pooled.key


@pytest.mark.parametrize(
    "call",
    [
        lambda: binary_log_loss([0, 1], [0.2, 0.8], epsilon=0.0),
        lambda: brier_score([0, 2], [0.2, 0.8]),
        lambda: roc_auc([0, 1], [-0.1, 0.8]),
        lambda: calibration_summary([0, 1], [0.2, 0.8], bins=0),
    ],
)
def test_classifier_metric_primitives_reject_invalid_inputs(call) -> None:
    with pytest.raises((TypeError, ValueError, DataValidationError)):
        call()


def test_classifier_config_validates_probability_epsilon() -> None:
    config = ClassificationEvaluationConfig()

    assert config.probability_epsilon == pytest.approx(1e-15)
    with pytest.raises(ValueError, match="probability_epsilon"):
        replace(config, probability_epsilon=0.5)
