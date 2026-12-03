"""Focused tests for training-only fold baselines."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
    TARGET_RELEVANCE,
)
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.dataset_builder import (
    FoldRankingGroups,
    ModelDatasetKey,
    RankingGroup,
    RankingGroupSet,
    TargetFoldDataset,
)
from src.evaluation import (
    BaselineEvaluationConfig,
    BaselineStrategy,
    EvaluationConfig,
    EvaluationKey,
    LeakageSafeBaselineEvaluator,
    PredictionLabelAligner,
    RankingEvaluationConfig,
)
from src.models import ModelFamily, ModelKey, ModelPredictionSet, ModelStage
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
)
from src.validation import WalkForwardFold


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
    marker = "baseline-targets" if schema_version == "1" else "baseline-targets-v2"
    return TargetDatasetReference(
        dataset_id=_digest(marker),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest(f"{marker}-manifest"),
        schema_version=schema_version,
        data_fingerprint=_digest(f"{marker}-values"),
    )


def _dataset_reference(target: str) -> ArtifactReference:
    return _reference(
        ArtifactStage.DATASETS,
        f"model_dataset:{target}:h5:f0",
        f"dataset-{target}",
    )


def _selection_reference(target: str) -> ArtifactReference:
    return _reference(
        ArtifactStage.FEATURES,
        f"supervised_selection:{target}-h5-f0",
        f"selection-{target}",
    )


def _family_target(
    family: ModelFamily,
    *,
    config: TargetConfig | None = None,
    target: str | None = None,
) -> tuple[str, str]:
    config = config or TargetConfig()
    if family is ModelFamily.QUANTILE:
        selected = target or TARGET_MAX_RETURN
        if TargetNameSchema(config).route_for_target(5, selected) != "quantile":
            raise ValueError("Quantile baseline target is not a quantile route.")
        return selected, selected
    if family is ModelFamily.CLASSIFICATION:
        selected = (
            target
            or TargetNameSchema(config).for_horizon(5).return_at_least_threshold
        )
        if TargetNameSchema(config).route_for_target(5, selected) != "classification":
            raise ValueError("Classifier baseline target is not a classification route.")
        return selected, selected
    return TARGET_RELEVANCE, TARGET_RELEVANCE_GRADE


def _model_key(
    family: ModelFamily,
    *,
    target_config: TargetConfig | None = None,
    target: str | None = None,
) -> ModelKey:
    target, _ = _family_target(
        family,
        config=target_config,
        target=target,
    )
    return ModelKey(
        ModelStage.STAGE_B if family is ModelFamily.RANKING else ModelStage.STAGE_A,
        family,
        target,
        5,
        0,
        quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
    )


def _split(
    dates: pd.DatetimeIndex,
    symbols: tuple[str, ...],
    target_name: str,
    values: np.ndarray,
    *,
    weighted: bool,
    ranking: bool,
) -> tuple[DatasetSplit, RankingGroupSet | None]:
    rows = len(dates) * len(symbols)
    index = pd.RangeIndex(rows)
    row_dates = np.repeat(dates.to_numpy(), len(symbols))
    row_symbols = np.tile(symbols, len(dates))
    qid = np.repeat(np.arange(len(dates), dtype=np.int64), len(symbols))
    split = DatasetSplit(
        X=pd.DataFrame({"FeatureA": np.arange(rows, dtype=np.float64)}, index=index),
        y=pd.Series(values, index=index, name=target_name),
        dates=pd.Series(row_dates, index=index, name="Date"),
        symbols=pd.Series(row_symbols, index=index, name="Symbol"),
        sample_weight=(
            pd.Series(np.linspace(0.5, 1.5, rows), index=index, name="weight")
            if weighted
            else None
        ),
        ranking_group=(pd.Series(qid, index=index, name="qid") if ranking else None),
    )
    if not ranking:
        return split, None
    return split, RankingGroupSet(
        row_qid=pd.Series(qid, index=index, name="qid"),
        groups=tuple(
            RankingGroup(
                qid=position,
                date=date,
                horizon=5,
                start=position * len(symbols),
                size=len(symbols),
            )
            for position, date in enumerate(dates)
        ),
        minimum_group_size=2,
    )


def _dataset(
    family: ModelFamily,
    *,
    validation_override: np.ndarray | None = None,
    training_override: np.ndarray | None = None,
    target_config: TargetConfig | None = None,
    target: str | None = None,
) -> TargetFoldDataset:
    model_target, persisted_target = _family_target(
        family,
        config=target_config,
        target=target,
    )
    train_dates = pd.to_datetime(["2023-01-02", "2023-01-03", "2023-01-04"])
    validation_dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    test_dates = pd.to_datetime(["2024-02-01", "2024-02-02"])
    symbols = ("AAA", "BBB", "CCC")
    if family is ModelFamily.QUANTILE:
        train_y = np.array([0.01, 0.05, 0.09, 0.02, 0.06, 0.10, 0.03, 0.07, 0.11])
        validation_y = np.array([0.02, 0.04, 0.06, 0.03, 0.05, 0.07])
        test_y = validation_y + 0.01
    elif family is ModelFamily.CLASSIFICATION:
        train_y = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1], dtype=np.int8)
        validation_y = np.array([0, 1, 1, 0, 0, 1], dtype=np.int8)
        test_y = 1 - validation_y
    else:
        train_y = np.array([1, 4, 2, 1, 5, 2, 2, 6, 3], dtype=np.int8)
        validation_y = np.array([1, 5, 3, 2, 6, 4], dtype=np.int8)
        test_y = validation_y
    if validation_override is not None:
        validation_y = np.asarray(validation_override)
    if training_override is not None:
        training_y = np.asarray(training_override)
        if training_y.shape != train_y.shape:
            raise ValueError("training_override has the wrong shape.")
        train_y = training_y
    ranking = family is ModelFamily.RANKING
    train, train_groups = _split(
        train_dates,
        symbols,
        persisted_target,
        train_y,
        weighted=True,
        ranking=ranking,
    )
    validation, validation_groups = _split(
        validation_dates,
        symbols,
        persisted_target,
        validation_y,
        weighted=False,
        ranking=ranking,
    )
    test, test_groups = _split(
        test_dates,
        symbols,
        persisted_target,
        test_y,
        weighted=False,
        ranking=ranking,
    )
    fold = WalkForwardFold(
        fold_id=0,
        horizon=5,
        train_dates=train_dates,
        validation_dates=validation_dates,
        test_dates=test_dates,
    )
    groups = (
        FoldRankingGroups(train_groups, validation_groups, test_groups)
        if ranking
        else None
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(model_target, 5, 0),
        fold=fold,
        dataset=Dataset(
            train=train,
            validation=validation,
            test=test,
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff=train_dates[-1],
                task="ranking" if ranking else "forecasting",
            ),
        ),
        selected_features=("FeatureA",),
        selection_reference=_selection_reference(model_target),
        ranking_groups=groups,
    )


def _aligned(
    tmp_path,
    dataset: TargetFoldDataset,
    family: ModelFamily,
    *,
    target_config: TargetConfig | None = None,
):
    target_config = target_config or TargetConfig()
    key = _model_key(
        family,
        target_config=target_config,
        target=dataset.key.target_name,
    )
    prediction_columns = expected_prediction_columns(key)
    rows: list[dict[str, object]] = []
    for partition in PredictionPartition:
        split = getattr(dataset.dataset, partition.value)
        for position, (date, symbol) in enumerate(
            zip(split.dates, split.symbols, strict=True)
        ):
            identity = {
                "Date": date,
                "Symbol": str(symbol),
                "Horizon": 5,
                "Fold": 0,
                "Partition": partition.value,
                "Target": key.target_name,
                "ModelFamily": family.value,
            }
            if family is ModelFamily.QUANTILE:
                predictions = {
                    "Raw_Q10": 0.01,
                    "Raw_Q50": 0.05,
                    "Raw_Q90": 0.10,
                    "Q10": 0.01,
                    "Q50": 0.05,
                    "Q90": 0.10,
                    "QuantileProjected": False,
                }
            elif family is ModelFamily.CLASSIFICATION:
                predictions = {
                    "RawProbability": 0.5,
                    "CalibratedProbability": 0.5,
                }
            else:
                local_position = position % 3
                predictions = {
                    "RankingScore": float(3 - local_position),
                    "Rank": local_position + 1,
                }
            rows.append({**identity, **predictions})
    prediction_set = ModelPredictionSet(
        key=key,
        values=pd.DataFrame(rows).loc[:, (*IDENTITY_COLUMNS, *prediction_columns)],
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            f"model-{family.value}",
        ),
        dataset_reference=_dataset_reference(key.target_name),
        dataset_fingerprint=dataset.data_fingerprint,
    )
    schema = TargetNameSchema(target_config)
    target_rows: list[dict[str, object]] = []
    for split in (dataset.dataset.validation, dataset.dataset.test):
        labels = split.y.to_numpy()
        for date, symbol, label in zip(split.dates, split.symbols, labels, strict=True):
            target_rows.append(
                {
                    "Date": date,
                    "Symbol": str(symbol),
                    "Horizon": 5,
                    schema.entry_date: date + pd.Timedelta(days=1),
                    schema.entry_price: 100.0,
                    schema.label_end_date: date + pd.Timedelta(days=5),
                    schema.label_available: True,
                    dataset.model_target_name: label,
                }
            )
    targets = pd.DataFrame(target_rows)
    if family is ModelFamily.QUANTILE:
        targets[dataset.model_target_name] = targets[dataset.model_target_name].astype(
            "float32"
        )
    return PredictionLabelAligner(Paths(project_root=tmp_path)).align_loaded(
        EvaluationKey(key, PredictionPartition.VALIDATION),
        prediction_set,
        targets,
        prediction_reference=_reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{key.name}",
            f"prediction-{family.value}",
        ),
        target_reference=_target_reference(target_config.schema_version),
        target_config=target_config,
    )


def _evaluation_config(**baseline_overrides) -> EvaluationConfig:
    return EvaluationConfig(
        baseline=BaselineEvaluationConfig(**baseline_overrides),
        ranking=RankingEvaluationConfig(maximum_relevance_grade=31),
    )


def test_quantile_baseline_uses_training_empirical_distribution(tmp_path) -> None:
    dataset = _dataset(ModelFamily.QUANTILE)
    observations = _aligned(tmp_path, dataset, ModelFamily.QUANTILE)

    result = LeakageSafeBaselineEvaluator(_evaluation_config()).evaluate_loaded(
        observations,
        dataset,
        _dataset_reference(TARGET_MAX_RETURN),
    )

    assert result.predictions.strategy is BaselineStrategy.EMPIRICAL_QUANTILES
    assert result.predictions.training_cutoff == dataset.dataset.train.end_date
    assert result.predictions.values[["Q10", "Q50", "Q90"]].nunique().eq(1).all()
    assert result.predictions.values["QuantileProjected"].eq(False).all()
    assert result.metrics.observation_fingerprint == result.predictions.data_fingerprint
    assert "effective_mean_pinball_loss" in result.metrics.metrics


def test_schema_v2_downside_targets_receive_independent_fold_baselines(
    tmp_path,
) -> None:
    target_config = TargetConfig(horizons=(5,), schema_version="2")
    training = {
        TARGET_PRE_PEAK_DRAWDOWN: np.array(
            [0.01, 0.02, 0.03, 0.01, 0.03, 0.04, 0.02, 0.04, 0.05]
        ),
        TARGET_MAX_ADVERSE_EXCURSION: np.array(
            [0.05, 0.07, 0.09, 0.06, 0.08, 0.10, 0.07, 0.09, 0.11]
        ),
    }
    results = {}
    evaluator = LeakageSafeBaselineEvaluator(_evaluation_config())
    for target, values in training.items():
        dataset = _dataset(
            ModelFamily.QUANTILE,
            target_config=target_config,
            target=target,
            training_override=values,
        )
        observations = _aligned(
            tmp_path,
            dataset,
            ModelFamily.QUANTILE,
            target_config=target_config,
        )
        results[target] = evaluator.evaluate_loaded(
            observations,
            dataset,
            _dataset_reference(target),
        )

    assert set(results) == {
        TARGET_PRE_PEAK_DRAWDOWN,
        TARGET_MAX_ADVERSE_EXCURSION,
    }
    assert all(
        result.predictions.key.model_key.target_name == target
        for target, result in results.items()
    )
    assert (
        results[TARGET_PRE_PEAK_DRAWDOWN]
        .predictions.values["Q50"]
        .iloc[0]
        != results[TARGET_MAX_ADVERSE_EXCURSION]
        .predictions.values["Q50"]
        .iloc[0]
    )
    assert all(
        "effective_mean_pinball_loss" in result.metrics.metrics
        for result in results.values()
    )


def test_baseline_public_api_reads_the_explicit_dataset_reference(tmp_path) -> None:
    dataset = _dataset(ModelFamily.QUANTILE)
    observations = _aligned(tmp_path, dataset, ModelFamily.QUANTILE)
    reference = _dataset_reference(TARGET_MAX_RETURN)

    class Reader:
        def __init__(self) -> None:
            self.references: list[ArtifactReference] = []

        def read(self, supplied: ArtifactReference) -> TargetFoldDataset:
            self.references.append(supplied)
            return dataset

    reader = Reader()
    result = LeakageSafeBaselineEvaluator(
        _evaluation_config(),
        dataset_reader=reader,
    ).evaluate(observations, reference)

    assert reader.references == [reference]
    assert result.predictions.dataset_reference == reference


def test_held_out_label_mutation_cannot_change_baseline_predictions(tmp_path) -> None:
    first_dataset = _dataset(ModelFamily.QUANTILE)
    second_dataset = _dataset(
        ModelFamily.QUANTILE,
        validation_override=np.array([0.50, 0.60, 0.70, 0.55, 0.65, 0.75]),
    )
    evaluator = LeakageSafeBaselineEvaluator(_evaluation_config())
    first = evaluator.evaluate_loaded(
        _aligned(tmp_path, first_dataset, ModelFamily.QUANTILE),
        first_dataset,
        _dataset_reference(TARGET_MAX_RETURN),
    )
    second = evaluator.evaluate_loaded(
        _aligned(tmp_path, second_dataset, ModelFamily.QUANTILE),
        second_dataset,
        _dataset_reference(TARGET_MAX_RETURN),
    )

    prediction_columns = expected_prediction_columns(first.predictions.key.model_key)
    pd.testing.assert_frame_equal(
        first.predictions.values.loc[:, prediction_columns],
        second.predictions.values.loc[:, prediction_columns],
    )
    assert (
        first.metrics.metrics["effective_mean_pinball_loss"].value
        != second.metrics.metrics["effective_mean_pinball_loss"].value
    )


def test_classifier_baseline_uses_weighted_training_prevalence(tmp_path) -> None:
    dataset = _dataset(ModelFamily.CLASSIFICATION)
    observations = _aligned(tmp_path, dataset, ModelFamily.CLASSIFICATION)
    result = LeakageSafeBaselineEvaluator(_evaluation_config()).evaluate_loaded(
        observations,
        dataset,
        _dataset_reference(observations.key.model_key.target_name),
    )
    expected = np.average(
        dataset.dataset.train.y.to_numpy(dtype=np.float64),
        weights=dataset.dataset.train.sample_weight.to_numpy(dtype=np.float64),
    )

    assert result.predictions.strategy is BaselineStrategy.CLASS_PREVALENCE
    assert result.predictions.values["RawProbability"].eq(expected).all()
    assert result.predictions.values["CalibratedProbability"].eq(expected).all()
    assert "calibrated_brier_score" in result.metrics.metrics


def test_ranking_baseline_uses_training_symbol_means(tmp_path) -> None:
    dataset = _dataset(ModelFamily.RANKING)
    observations = _aligned(tmp_path, dataset, ModelFamily.RANKING)
    result = LeakageSafeBaselineEvaluator(_evaluation_config()).evaluate_loaded(
        observations,
        dataset,
        _dataset_reference(TARGET_RELEVANCE),
    )
    scores = result.predictions.values.groupby("Symbol")["RankingScore"].first()

    assert result.predictions.strategy is BaselineStrategy.SYMBOL_MEAN_RELEVANCE
    assert scores["BBB"] > scores["CCC"] > scores["AAA"]
    daily_ranks = (
        result.predictions.values.groupby("Date")["Rank"]
        .apply(lambda values: tuple(sorted(values)))
        .tolist()
    )
    assert daily_ranks == [(1, 2, 3), (1, 2, 3)]
    assert "ndcg_at_10" in result.metrics.metrics


def test_global_ranking_baseline_is_deterministically_symbol_tied(tmp_path) -> None:
    dataset = _dataset(ModelFamily.RANKING)
    observations = _aligned(tmp_path, dataset, ModelFamily.RANKING)
    config = _evaluation_config(ranking_strategy="global_mean")
    result = LeakageSafeBaselineEvaluator(config).evaluate_loaded(
        observations,
        dataset,
        _dataset_reference(TARGET_RELEVANCE),
    )

    assert result.predictions.strategy is BaselineStrategy.GLOBAL_MEAN_RELEVANCE
    assert result.predictions.values["RankingScore"].nunique() == 1
    first_date = result.predictions.values["Date"].min()
    ranks = result.predictions.values.loc[
        result.predictions.values["Date"].eq(first_date), ["Symbol", "Rank"]
    ]
    assert dict(ranks.to_numpy()) == {"AAA": 1, "BBB": 2, "CCC": 3}


def test_baseline_rejects_nonmatching_or_overlapping_dataset(tmp_path) -> None:
    dataset = _dataset(ModelFamily.QUANTILE)
    observations = _aligned(tmp_path, dataset, ModelFamily.QUANTILE)
    evaluator = LeakageSafeBaselineEvaluator(_evaluation_config())
    with pytest.raises(ArtifactContractError, match="lineage"):
        evaluator.evaluate_loaded(
            observations,
            dataset,
            _dataset_reference("WrongTarget"),
        )
    overlapping_metadata = replace(
        dataset.dataset.metadata,
        training_cutoff=dataset.dataset.validation.start_date,
    )
    with pytest.raises(ValueError, match="training_cutoff"):
        Dataset(
            train=dataset.dataset.train,
            validation=dataset.dataset.validation,
            test=dataset.dataset.test,
            metadata=overlapping_metadata,
        )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"use_training_sample_weight": 1}, TypeError),
        ({"ranking_strategy": "future_mean"}, ValueError),
        ({"minimum_training_rows": 0}, ValueError),
    ],
)
def test_baseline_configuration_is_strict(kwargs, error) -> None:
    with pytest.raises(error):
        BaselineEvaluationConfig(**kwargs)


def test_baseline_rejects_insufficient_training_rows(tmp_path) -> None:
    dataset = _dataset(ModelFamily.QUANTILE)
    observations = _aligned(tmp_path, dataset, ModelFamily.QUANTILE)
    evaluator = LeakageSafeBaselineEvaluator(
        _evaluation_config(minimum_training_rows=10)
    )
    with pytest.raises(DataValidationError, match="too small"):
        evaluator.evaluate_loaded(
            observations,
            dataset,
            _dataset_reference(TARGET_MAX_RETURN),
        )
