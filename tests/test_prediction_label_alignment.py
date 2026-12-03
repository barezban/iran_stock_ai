"""Focused tests for strict evaluation prediction/label alignment."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pandas as pd
import pytest

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
)
from config.paths import Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
)
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.evaluation import (
    EvaluationKey,
    PredictionLabelAligner,
    PredictionLabelAlignmentResult,
    evaluation_label_column,
)
from src.models import ModelFamily, ModelKey, ModelPredictionSet, ModelStage
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionArtifactBundle,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import TARGET_RELEVANCE_GRADE, TargetConfig, TargetDatasetReference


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


def _target_reference(schema_version: str = "1") -> TargetDatasetReference:
    marker = "targets" if schema_version == "1" else "targets-v2"
    return TargetDatasetReference(
        dataset_id=_digest(marker),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest(f"{marker}-manifest"),
        schema_version=schema_version,
        data_fingerprint=_digest(f"{marker}-data"),
    )


def _key(
    family: ModelFamily = ModelFamily.QUANTILE,
    *,
    target: str | None = None,
) -> ModelKey:
    target = (
        target
        or (
            TARGET_MAX_RETURN
            if family is not ModelFamily.RANKING
            else "Target_Relevance"
        )
    )
    return ModelKey(
        ModelStage.STAGE_B if family is ModelFamily.RANKING else ModelStage.STAGE_A,
        family,
        target,
        5,
        0,
        quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
    )


def _prediction_reference(key: ModelKey) -> ArtifactReference:
    return _reference(
        ArtifactStage.PREDICTIONS,
        f"model_predictions:{key.name}",
        f"predictions-{key.family.value}",
    )


def _prediction_set(key: ModelKey | None = None) -> ModelPredictionSet:
    model_key = key or _key()
    prediction_columns = expected_prediction_columns(model_key)
    rows: list[dict[str, object]] = []
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    for partition in PredictionPartition:
        for rank, (date, symbol) in enumerate(
            zip(dates, ("AAA", "BBB"), strict=True),
            start=1,
        ):
            row: dict[str, object] = {
                "Date": date,
                "Symbol": symbol,
                "Horizon": model_key.horizon,
                "Fold": model_key.fold_id,
                "Partition": partition.value,
                "Target": model_key.target_name,
                "ModelFamily": model_key.family.value,
            }
            if model_key.family is ModelFamily.QUANTILE:
                row.update(
                    {
                        "Raw_Q10": 0.01 * rank,
                        "Raw_Q50": 0.02 * rank,
                        "Raw_Q90": 0.03 * rank,
                        "Q10": 0.01 * rank,
                        "Q50": 0.02 * rank,
                        "Q90": 0.03 * rank,
                        "QuantileProjected": False,
                    }
                )
            elif model_key.family is ModelFamily.CLASSIFICATION:
                row.update(
                    {
                        "RawProbability": 0.2 * rank,
                        "CalibratedProbability": 0.15 * rank,
                    }
                )
            else:
                row.update({"RankingScore": float(3 - rank), "Rank": 1})
            rows.append(row)
    frame = pd.DataFrame(rows).loc[:, (*IDENTITY_COLUMNS, *prediction_columns)]
    return ModelPredictionSet(
        key=model_key,
        values=frame,
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{model_key.name}",
            f"model-{model_key.family.value}",
        ),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{model_key.target_name}:h5:f0",
            f"dataset-{model_key.family.value}",
        ),
        dataset_fingerprint=_digest(f"dataset-values-{model_key.family.value}"),
    )


def _targets(
    *,
    label: str = TARGET_MAX_RETURN,
    available: bool = True,
    include_extra: bool = True,
) -> pd.DataFrame:
    rows = [
        {
            "Date": pd.Timestamp("2024-01-01"),
            "Symbol": "AAA",
            "Horizon": 5,
            "EntryDate": pd.Timestamp("2024-01-02"),
            "EntryPrice": 100.0,
            "LabelEndDate": pd.Timestamp("2024-01-06"),
            "LabelAvailable": available,
            label: 0.12 if label != TARGET_RELEVANCE_GRADE else 31,
        },
        {
            "Date": pd.Timestamp("2024-01-02"),
            "Symbol": "BBB",
            "Horizon": 5,
            "EntryDate": pd.Timestamp("2024-01-03"),
            "EntryPrice": 200.0,
            "LabelEndDate": pd.Timestamp("2024-01-07"),
            "LabelAvailable": True,
            label: 0.08 if label != TARGET_RELEVANCE_GRADE else 17,
        },
    ]
    if include_extra:
        rows.append(
            {
                "Date": pd.Timestamp("2024-01-03"),
                "Symbol": "CCC",
                "Horizon": 5,
                "EntryDate": pd.Timestamp("2024-01-04"),
                "EntryPrice": 300.0,
                "LabelEndDate": pd.Timestamp("2024-01-08"),
                "LabelAvailable": True,
                label: 0.05 if label != TARGET_RELEVANCE_GRADE else 4,
            }
        )
    frame = pd.DataFrame(rows)
    if label == TARGET_RELEVANCE_GRADE:
        frame[label] = frame[label].astype("Int8")
    else:
        frame[label] = frame[label].astype("float32")
    return frame


def _align(
    tmp_path,
    *,
    model_key: ModelKey | None = None,
    target_frame: pd.DataFrame | None = None,
    target_config: TargetConfig | None = None,
):
    key = model_key or _key()
    target_config = target_config or TargetConfig()
    evaluation_key = EvaluationKey(key, PredictionPartition.VALIDATION)
    aligner = PredictionLabelAligner(Paths(project_root=tmp_path))
    return aligner.align_loaded(
        evaluation_key,
        _prediction_set(key),
        target_frame if target_frame is not None else _targets(),
        prediction_reference=_prediction_reference(key),
        target_reference=_target_reference(target_config.schema_version),
        target_config=target_config,
    )


def test_quantile_predictions_align_by_exact_identity_and_partition(tmp_path) -> None:
    aligned = _align(tmp_path)

    assert aligned.label_column == TARGET_MAX_RETURN
    assert aligned.values["Partition"].unique().tolist() == ["validation"]
    assert aligned.values["Symbol"].tolist() == ["AAA", "BBB"]
    assert aligned.labels.tolist() == pytest.approx([0.12, 0.08])
    assert aligned.report.prediction_rows == 2
    assert aligned.report.target_rows_examined == 3
    assert aligned.report.unused_target_rows == 1
    assert tuple(aligned.predictions.columns) == expected_prediction_columns(_key())
    assert len(aligned.data_fingerprint) == 64


@pytest.mark.parametrize(
    "target",
    (TARGET_PRE_PEAK_DRAWDOWN, TARGET_MAX_ADVERSE_EXCURSION),
)
def test_schema_v2_downside_quantiles_align_with_loss_bounds(
    tmp_path,
    target: str,
) -> None:
    target_config = TargetConfig(horizons=(5,), schema_version="2")
    key = _key(target=target)

    aligned = _align(
        tmp_path,
        model_key=key,
        target_frame=_targets(label=target),
        target_config=target_config,
    )

    assert aligned.label_column == target
    assert aligned.target_config == target_config

    invalid = _targets(label=target)
    invalid.loc[0, target] = 1.01
    with pytest.raises(DataValidationError, match="Loss-magnitude labels"):
        _align(
            tmp_path,
            model_key=key,
            target_frame=invalid,
            target_config=target_config,
        )


def test_ranking_predictions_route_to_relevance_grade(tmp_path) -> None:
    model_key = _key(ModelFamily.RANKING)
    aligned = _align(
        tmp_path,
        model_key=model_key,
        target_frame=_targets(label=TARGET_RELEVANCE_GRADE),
    )

    assert evaluation_label_column(aligned.key) == TARGET_RELEVANCE_GRADE
    assert aligned.labels.tolist() == [31, 17]


def test_unmatched_predictions_are_rejected(tmp_path) -> None:
    targets = _targets(include_extra=False).iloc[:1].copy()

    with pytest.raises(DataValidationError, match="no exact target label"):
        _align(tmp_path, target_frame=targets)


def test_unavailable_prediction_labels_are_rejected(tmp_path) -> None:
    with pytest.raises(DataValidationError, match="unavailable labels"):
        _align(tmp_path, target_frame=_targets(available=False))


def test_duplicate_target_observation_identities_are_rejected(tmp_path) -> None:
    targets = _targets(include_extra=False)
    targets = pd.concat([targets, targets.iloc[[0]]], ignore_index=True)

    with pytest.raises(DataValidationError, match="duplicate observation"):
        _align(tmp_path, target_frame=targets)


def test_prediction_artifact_reference_must_match_evaluation_key(tmp_path) -> None:
    key = _key()
    wrong = replace(
        _prediction_reference(key),
        name="model_predictions:wrong",
    )
    aligner = PredictionLabelAligner(Paths(project_root=tmp_path))

    with pytest.raises(ArtifactContractError, match="differs from EvaluationKey"):
        aligner.align_loaded(
            EvaluationKey(key, PredictionPartition.TEST),
            _prediction_set(key),
            _targets(),
            prediction_reference=wrong,
            target_reference=_target_reference(),
            target_config=TargetConfig(),
        )


def test_aligned_values_are_owned_and_accessor_results_are_defensive(tmp_path) -> None:
    targets = _targets()
    aligned = _align(tmp_path, target_frame=targets)
    targets.loc[0, TARGET_MAX_RETURN] = 0.99
    labels = aligned.labels
    labels.iloc[0] = 0.77

    assert aligned.values.loc[0, TARGET_MAX_RETURN] == pytest.approx(0.12)


def test_artifact_alignment_reads_only_the_required_target_projection(tmp_path) -> None:
    model_key = _key()
    prediction_set = _prediction_set(model_key)
    partition = ArtifactPartition(
        relative_path="predictions.joblib",
        sha256=_digest("payload"),
        size_bytes=1,
        rows=len(prediction_set.values),
    )
    manifest = ArtifactManifest.create(
        stage=ArtifactStage.PREDICTIONS,
        name=f"model_predictions:{model_key.name}",
        schema_version="1",
        storage_format="joblib",
        format_version="1",
        producer="test",
        configuration_fingerprint=_digest("configuration"),
        data_fingerprint=prediction_set.data_fingerprint,
        code_version="test",
        partitions=(partition,),
        rows=len(prediction_set.values),
    )
    reference = ArtifactReference(
        artifact_id=manifest.artifact_id,
        stage=ArtifactStage.PREDICTIONS,
        name=manifest.name,
        manifest_path=f"predictions/{manifest.artifact_id}/manifest.json",
        manifest_sha256=_digest("manifest"),
        schema_version="1",
    )
    bundle = PredictionArtifactBundle(prediction_set, manifest, reference)

    class PredictionReader:
        def read(self, requested):
            assert requested == reference
            return bundle

    class TargetReader:
        query = None

        def read_filtered_reference(self, requested, *, filter=None):
            assert requested == _target_reference()
            self.query = filter
            return _targets()

    class TestAligner(PredictionLabelAligner):
        def _load_target_config(self, reference):
            assert reference == _target_reference()
            return TargetConfig()

    target_reader = TargetReader()
    aligner = TestAligner(
        Paths(project_root=tmp_path),
        prediction_reader=PredictionReader(),
        target_reader=target_reader,
    )
    result = aligner.align(
        EvaluationKey(model_key, PredictionPartition.TEST),
        reference,
        _target_reference(),
    )

    assert isinstance(result, PredictionLabelAlignmentResult)
    assert result.report.aligned_rows == 2
    assert target_reader.query.horizons == (5,)
    assert target_reader.query.available is None
    assert target_reader.query.columns[-1] == TARGET_MAX_RETURN
