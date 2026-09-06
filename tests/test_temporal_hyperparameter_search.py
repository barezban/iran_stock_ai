"""Focused tests for deterministic inner temporal hyperparameter search."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import TARGET_MAX_RETURN, TARGET_RELEVANCE
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.dataset_builder import (
    FoldRankingGroups,
    ModelDatasetKey,
    RankingGroup,
    RankingGroupSet,
    TargetFoldDataset,
)
from src.models import (
    ClassifierModelConfig,
    HyperparameterSearchConfig,
    JointQuantileModelConfig,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingConfig,
    ModelTrainingSpec,
    RankingModelConfig,
    SearchDirection,
    TemporalHyperparameterSearch,
    XGBoostConfig,
)
from src.targets import TARGET_RELEVANCE_GRADE
from src.validation import (
    InnerExpandingWindowConfig,
    InnerExpandingWindowSplitter,
    WalkForwardFold,
)


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    return ArtifactReference(
        artifact_id=marker * 64,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=(str(int(marker) + 1) * 64),
        schema_version="1",
    )


def _key() -> ModelKey:
    return ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        0,
        quantiles=(0.1, 0.5, 0.9),
    )


def _split(
    dates: pd.DatetimeIndex,
    *,
    seed: int,
    target_shift: float = 0.0,
) -> DatasetSplit:
    rng = np.random.default_rng(seed)
    row_dates = np.repeat(dates.to_numpy(), 2)
    symbols = np.tile(["A", "B"], len(dates))
    rows = len(row_dates)
    signal = rng.normal(size=rows)
    noise = rng.normal(size=rows)
    index = pd.RangeIndex(rows)
    return DatasetSplit(
        X=pd.DataFrame({"Signal": signal, "Noise": noise}, index=index),
        y=pd.Series(
            0.1 * signal - 0.02 * noise + target_shift,
            index=index,
            name=TARGET_MAX_RETURN,
        ),
        dates=pd.Series(row_dates, index=index, name="Date"),
        symbols=pd.Series(symbols, index=index, name="Symbol"),
        sample_weight=pd.Series(
            np.repeat(np.linspace(0.5, 1.0, len(dates)), 2),
            index=index,
            name="sample_weight",
        ),
    )


def _dataset(*, held_out_shift: float = 0.0) -> TargetFoldDataset:
    train_dates = pd.bdate_range("2022-01-03", periods=36)
    validation_dates = pd.bdate_range("2022-04-01", periods=4)
    test_dates = pd.bdate_range("2022-05-02", periods=4)
    fold = WalkForwardFold(
        fold_id=0,
        horizon=5,
        train_dates=train_dates,
        validation_dates=validation_dates,
        test_dates=test_dates,
    )
    selection = _reference(
        ArtifactStage.FEATURES,
        "supervised_selection:temporal-search",
        "2",
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(TARGET_MAX_RETURN, 5, 0),
        fold=fold,
        dataset=Dataset(
            train=_split(train_dates, seed=10),
            validation=_split(
                validation_dates,
                seed=11,
                target_shift=held_out_shift,
            ),
            test=_split(test_dates, seed=12, target_shift=held_out_shift),
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff=train_dates[-1],
            ),
        ),
        selected_features=("Signal", "Noise"),
        selection_reference=selection,
    )


def _config(*, backend: str = "deterministic_grid") -> ModelTrainingConfig:
    quantile = JointQuantileModelConfig(
        booster=XGBoostConfig(
            n_estimators=10,
            learning_rate=0.1,
            max_depth=2,
            early_stopping_rounds=3,
            random_state=71,
            n_jobs=1,
        ),
        quantiles=(0.1, 0.5, 0.9),
    )
    search = HyperparameterSearchConfig(
        enabled=True,
        backend=backend,  # type: ignore[arg-type]
        inner_window=InnerExpandingWindowConfig(
            fold_count=2,
            minimum_train_sessions=15,
            validation_sessions=6,
            purge_sessions=None,
        ),
        parameter_grid={
            "max_depth": (1, 2),
            "min_child_weight": (1.0, 2.0),
        },
        max_trials=3,
        random_state=19,
    )
    return ModelTrainingConfig(
        quantile=quantile,
        hyperparameter_search=search,
    )


def _specification(
    value: TargetFoldDataset,
    config: ModelTrainingConfig,
) -> ModelTrainingSpec:
    return ModelTrainingSpec(
        key=_key(),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{TARGET_MAX_RETURN}:h5:f0",
            "4",
        ),
        selection_reference=value.selection_reference,
        dataset_fingerprint=value.data_fingerprint,
        configuration_fingerprint=configuration_fingerprint(config.quantile),
        feature_columns=value.selected_features,
        model_target_name=TARGET_MAX_RETURN,
        training_cutoff=value.dataset.metadata.training_cutoff,
    )


def test_inner_splitter_is_expanding_purged_and_tail_anchored() -> None:
    sessions = pd.bdate_range("2024-01-02", periods=30)
    dates = pd.Series(np.repeat(sessions.to_numpy(), 2), name="Date")
    splitter = InnerExpandingWindowSplitter(
        InnerExpandingWindowConfig(
            fold_count=2,
            minimum_train_sessions=10,
            validation_sessions=5,
            purge_sessions=3,
        )
    )

    first = splitter.split(
        dates,
        horizon=5,
        outer_training_fingerprint="a" * 64,
    )
    second = splitter.split(
        dates,
        horizon=5,
        outer_training_fingerprint="a" * 64,
    )

    assert first.data_fingerprint == second.data_fingerprint
    assert len(first.folds[0].train_dates) == 17
    assert len(first.folds[1].train_dates) == 22
    assert first.folds[0].validation_dates.equals(sessions[20:25])
    assert first.folds[1].validation_dates.equals(sessions[25:30])
    assert first.folds[0].purge_sessions == 3
    assert first.folds[0].train_dates.equals(
        first.folds[1].train_dates[: len(first.folds[0].train_dates)]
    )


def test_deterministic_search_uses_only_outer_training_scores() -> None:
    config = _config()
    first_value = _dataset()
    shifted_value = _dataset(held_out_shift=100.0)
    search = TemporalHyperparameterSearch(config)

    first = search.search(
        _specification(first_value, config),
        first_value,
    )
    repeated = search.search(
        _specification(first_value, config),
        first_value,
    )
    shifted = search.search(
        _specification(shifted_value, config),
        shifted_value,
    )

    assert first.direction is SearchDirection.MINIMIZE
    assert first.objective_name == "mean_pinball_loss"
    assert len(first.trials) == 3
    assert len(first.inner_plan.folds) == 2
    assert first.trials == repeated.trials
    assert first.best_trial_id == repeated.best_trial_id
    assert first.trials == shifted.trials
    assert first.best_trial_id == shifted.best_trial_id
    assert first.dataset_fingerprint != shifted.dataset_fingerprint
    assert first.trials[0].parameters == {}
    selected = search.selected_estimator_parameters(
        _specification(first_value, config),
        first,
    )
    assert selected["objective"] == "reg:quantileerror"
    assert selected["quantile_alpha"] == (0.1, 0.5, 0.9)


def test_temporal_search_result_serialization_preserves_full_inner_audit() -> None:
    config = _config()
    value = _dataset()
    specification = _specification(value, config)
    result = TemporalHyperparameterSearch(config).search(specification, value)

    restored = type(result).from_dict(result.to_dict())

    assert restored.data_fingerprint == result.data_fingerprint
    assert restored.key == result.key
    assert restored.inner_plan.data_fingerprint == result.inner_plan.data_fingerprint
    assert restored.trials == result.trials

    corrupted = result.to_dict()
    corrupted["best_trial_id"] = 999
    with pytest.raises(ArtifactContractError, match="Serialized temporal"):
        type(result).from_dict(corrupted)


def test_optuna_backend_is_lazy_and_actionably_optional() -> None:
    config = _config(backend="optuna")
    value = _dataset()

    with pytest.raises(ImportError, match="optional Optuna.*not installed"):
        TemporalHyperparameterSearch(config).search(
            _specification(value, config),
            value,
        )


def _classification_dataset() -> tuple[TargetFoldDataset, str]:
    source = _dataset()
    target_name = "Target_ReturnAtLeast10Pct"

    def convert(split: DatasetSplit) -> DatasetSplit:
        target = split.X["Signal"].gt(0.0).astype("int8").rename(target_name)
        return DatasetSplit(
            X=split.X,
            y=target,
            dates=split.dates,
            symbols=split.symbols,
            sample_weight=split.sample_weight,
        )

    dataset = Dataset(
        train=convert(source.dataset.train),
        validation=convert(source.dataset.validation),
        test=convert(source.dataset.test),
        metadata=source.dataset.metadata,
    )
    return (
        TargetFoldDataset(
            key=ModelDatasetKey(target_name, 5, 0),
            fold=source.fold,
            dataset=dataset,
            selected_features=source.selected_features,
            selection_reference=source.selection_reference,
        ),
        target_name,
    )


def _ranking_dataset() -> TargetFoldDataset:
    source = _dataset()

    def convert(split: DatasetSplit) -> tuple[DatasetSplit, RankingGroupSet]:
        dates = pd.DatetimeIndex(pd.unique(split.dates), name="Date")
        qid = np.repeat(np.arange(len(dates), dtype=np.int64), 2)
        ranking_group = pd.Series(qid, index=split.X.index, name="qid")
        converted = DatasetSplit(
            X=split.X,
            y=pd.Series(
                np.tile([0, 1], len(dates)),
                index=split.X.index,
                name=TARGET_RELEVANCE_GRADE,
                dtype="int8",
            ),
            dates=split.dates,
            symbols=split.symbols,
            sample_weight=split.sample_weight,
            ranking_group=ranking_group,
        )
        groups = RankingGroupSet(
            row_qid=ranking_group,
            groups=tuple(
                RankingGroup(index, date, 5, index * 2, 2)
                for index, date in enumerate(dates)
            ),
            minimum_group_size=2,
        )
        return converted, groups

    train, train_groups = convert(source.dataset.train)
    validation, validation_groups = convert(source.dataset.validation)
    test, test_groups = convert(source.dataset.test)
    dataset = Dataset(
        train=train,
        validation=validation,
        test=test,
        metadata=DatasetMetadata(
            fold_id=0,
            forecast_horizon=5,
            training_cutoff=source.dataset.metadata.training_cutoff,
            task="ranking",
        ),
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(TARGET_RELEVANCE, 5, 0),
        fold=source.fold,
        dataset=dataset,
        selected_features=source.selected_features,
        selection_reference=source.selection_reference,
        ranking_groups=FoldRankingGroups(
            train_groups,
            validation_groups,
            test_groups,
        ),
    )


def _one_trial_search() -> HyperparameterSearchConfig:
    return HyperparameterSearchConfig(
        enabled=True,
        inner_window=InnerExpandingWindowConfig(
            fold_count=2,
            minimum_train_sessions=15,
            validation_sessions=6,
        ),
        parameter_grid={},
        max_trials=1,
    )


def test_classifier_and_ranker_use_family_specific_temporal_objectives() -> None:
    booster = XGBoostConfig(
        n_estimators=8,
        learning_rate=0.1,
        max_depth=2,
        early_stopping_rounds=2,
        random_state=73,
        n_jobs=1,
    )
    classification_value, target_name = _classification_dataset()
    classifier = ClassifierModelConfig(booster=booster)
    classifier_config = ModelTrainingConfig(
        classifier=classifier,
        hyperparameter_search=_one_trial_search(),
    )
    classifier_key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.CLASSIFICATION,
        target_name,
        5,
        0,
    )
    classifier_spec = ModelTrainingSpec(
        key=classifier_key,
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{target_name}:h5:f0",
            "6",
        ),
        selection_reference=classification_value.selection_reference,
        dataset_fingerprint=classification_value.data_fingerprint,
        configuration_fingerprint=configuration_fingerprint(classifier),
        feature_columns=classification_value.selected_features,
        model_target_name=target_name,
        training_cutoff=classification_value.dataset.metadata.training_cutoff,
    )
    classifier_result = TemporalHyperparameterSearch(classifier_config).search(
        classifier_spec,
        classification_value,
    )

    ranking_value = _ranking_dataset()
    ranker = RankingModelConfig(
        booster=booster,
        top_k=2,
        pairs_per_sample=2,
    )
    ranker_config = ModelTrainingConfig(
        ranking=ranker,
        hyperparameter_search=_one_trial_search(),
    )
    ranking_key = ModelKey(
        ModelStage.STAGE_B,
        ModelFamily.RANKING,
        TARGET_RELEVANCE,
        5,
        0,
    )
    ranking_spec = ModelTrainingSpec(
        key=ranking_key,
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{TARGET_RELEVANCE}:h5:f0",
            "7",
        ),
        selection_reference=ranking_value.selection_reference,
        dataset_fingerprint=ranking_value.data_fingerprint,
        configuration_fingerprint=configuration_fingerprint(ranker),
        feature_columns=ranking_value.selected_features,
        model_target_name=TARGET_RELEVANCE_GRADE,
        training_cutoff=ranking_value.dataset.metadata.training_cutoff,
    )
    ranking_result = TemporalHyperparameterSearch(ranker_config).search(
        ranking_spec,
        ranking_value,
    )

    assert classifier_result.direction is SearchDirection.MINIMIZE
    assert classifier_result.objective_name == "raw_log_loss"
    assert ranking_result.direction is SearchDirection.MAXIMIZE
    assert ranking_result.objective_name == "ndcg_at_k"
    assert all(0.0 <= value <= 1.0 for value in ranking_result.trials[0].fold_scores)


def test_search_configuration_rejects_non_xgboost_parameters() -> None:
    with pytest.raises(ValueError, match="Unsupported XGBoost"):
        HyperparameterSearchConfig(parameter_grid={"objective": ("bad",)})
