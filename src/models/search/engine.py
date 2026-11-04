"""Leakage-safe inner temporal hyperparameter search for all model families."""

from __future__ import annotations
from ..progress import phase

from dataclasses import replace

import numpy as np
import pandas as pd

from src.core.dataset import DatasetSplit
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.core.provenance import configuration_fingerprint
from src.dataset_builder import RankingGroup, RankingGroupSet, TargetFoldDataset
from src.validation import InnerExpandingWindowSplitter, InnerTemporalFold

from ..classification import BinaryXGBoostClassifierAdapter
from ..configuration import (
    ClassifierModelConfig,
    JointQuantileModelConfig,
    ModelTrainingConfig,
    RankingModelConfig,
    XGBoostConfig,
)
from ..contracts import ModelFamily, ModelTrainingSpec
from ..dataset_validation import validated_model_dataset
from ..quantile import JointQuantileXGBoostAdapter
from ..ranking import RankingMetricEvaluator, XGBoostNDCGRankerAdapter
from ..ranking.metrics import validated_relevance_grades
from .backends import DeterministicGridBackend, require_optuna
from .contracts import (
    HyperparameterTrial,
    HyperparameterTrialFailure,
    SearchDirection,
    TemporalSearchResult,
)


class TemporalHyperparameterSearch:
    """Select XGBoost parameters using only an outer fold's train partition."""

    def __init__(self, config: ModelTrainingConfig | None = None) -> None:
        self.config = config or ModelTrainingConfig()
        if not isinstance(self.config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")
        self.search_config = self.config.hyperparameter_search
        self.splitter = InnerExpandingWindowSplitter(self.search_config.inner_window)

    def search(
        self,
        specification: ModelTrainingSpec,
        dataset: TargetFoldDataset,
    ) -> TemporalSearchResult:
        """Evaluate candidates without fitting or scoring on outer held-out rows."""
        if not self.search_config.enabled:
            raise ModelTrainingError("Temporal hyperparameter search is disabled.")
        family_config = self._family_config(specification)
        expected_task = (
            "ranking"
            if specification.key.family is ModelFamily.RANKING
            else "forecasting"
        )
        value = validated_model_dataset(
            dataset,
            specification,
            expected_task=expected_task,
            ranking_groups_required=(specification.key.family is ModelFamily.RANKING),
        )
        outer_train = value.dataset.train
        plan = self.splitter.split(
            outer_train.dates,
            horizon=specification.key.horizon,
            outer_training_fingerprint=outer_train.data_fingerprint,
        )
        direction, objective_name = self._objective(specification.key.family)
        if self.search_config.backend == "deterministic_grid":
            candidates = DeterministicGridBackend().candidates(
                self.search_config,
                baseline=family_config.booster.estimator_parameters(),
            )
            trials, failures = self._evaluate_candidates(
                specification,
                outer_train,
                plan.folds,
                family_config,
                candidates,
            )
        else:
            trials, failures = self._optuna_search(
                specification,
                outer_train,
                plan.folds,
                family_config,
                direction,
            )
        if not trials:
            details = failures[0].message if failures else "No candidate was produced."
            raise ModelTrainingError(
                f"Every temporal hyperparameter trial failed: {details}"
            )
        best = min(
            trials,
            key=lambda trial: (
                trial.mean_score
                if direction is SearchDirection.MINIMIZE
                else -trial.mean_score,
                trial.score_std,
                trial.candidate_fingerprint,
            ),
        )
        return TemporalSearchResult(
            key=specification.key,
            backend=self.search_config.backend,
            objective_name=objective_name,
            direction=direction,
            inner_plan=plan,
            dataset_fingerprint=value.data_fingerprint,
            search_configuration_fingerprint=configuration_fingerprint(
                self.search_config
            ),
            trials=tuple(trials),
            failures=tuple(failures),
            best_trial_id=best.trial_id,
        )

    def selected_estimator_parameters(
        self,
        specification: ModelTrainingSpec,
        result: TemporalSearchResult,
    ) -> dict[str, object]:
        """Resolve one result's overrides into complete family estimator parameters."""
        family_config = self._family_config(specification)
        if not isinstance(result, TemporalSearchResult):
            raise TypeError("result must be TemporalSearchResult.")
        if (
            result.key != specification.key
            or result.dataset_fingerprint != specification.dataset_fingerprint
            or result.search_configuration_fingerprint
            != configuration_fingerprint(self.search_config)
        ):
            raise ArtifactContractError(
                "Temporal search result differs from its training specification."
            )
        return self._estimator_parameters(
            family_config,
            dict(result.best_parameter_overrides),
        )

    def _family_config(
        self,
        specification: ModelTrainingSpec,
    ) -> JointQuantileModelConfig | ClassifierModelConfig | RankingModelConfig:
        if not isinstance(specification, ModelTrainingSpec):
            raise TypeError("specification must be ModelTrainingSpec.")
        family = specification.key.family
        if family is ModelFamily.QUANTILE:
            config: (
                JointQuantileModelConfig | ClassifierModelConfig | RankingModelConfig
            ) = self.config.quantile
        elif family is ModelFamily.CLASSIFICATION:
            config = self.config.classifier
        elif family is ModelFamily.RANKING:
            config = self.config.ranking
        else:  # pragma: no cover
            raise ValueError(f"Unsupported model family: {family!r}.")
        if specification.configuration_fingerprint != configuration_fingerprint(config):
            raise ArtifactContractError(
                "Specification configuration fingerprint differs from search config."
            )
        if (
            isinstance(config, JointQuantileModelConfig)
            and specification.key.quantiles != config.quantiles
        ):
            raise ArtifactContractError(
                "Specification quantiles differ from search configuration."
            )
        return config

    @staticmethod
    def _objective(family: ModelFamily) -> tuple[SearchDirection, str]:
        if family is ModelFamily.QUANTILE:
            return SearchDirection.MINIMIZE, "mean_pinball_loss"
        if family is ModelFamily.CLASSIFICATION:
            return SearchDirection.MINIMIZE, "raw_log_loss"
        return SearchDirection.MAXIMIZE, "ndcg_at_k"

    def _evaluate_candidates(
        self,
        specification: ModelTrainingSpec,
        outer_train: DatasetSplit,
        folds: tuple[InnerTemporalFold, ...],
        family_config: JointQuantileModelConfig
        | ClassifierModelConfig
        | RankingModelConfig,
        candidates: tuple[dict[str, object], ...],
    ) -> tuple[list[HyperparameterTrial], list[HyperparameterTrialFailure]]:
        trials: list[HyperparameterTrial] = []
        failures: list[HyperparameterTrialFailure] = []
        for trial_id, parameters in enumerate(candidates):
            phase(f"temporal search trial {trial_id + 1}/{len(candidates)}",
                  completed=trial_id, total=len(candidates), unit="attempted trials")
            try:
                scores = self._evaluate(
                    specification,
                    outer_train,
                    folds,
                    family_config,
                    parameters,
                )
                trials.append(
                    HyperparameterTrial(
                        trial_id=trial_id,
                        parameters=parameters,
                        fold_scores=scores,
                        mean_score=float(np.mean(scores)),
                        score_std=float(np.std(scores)),
                    )
                )
            except Exception as error:
                failures.append(
                    HyperparameterTrialFailure(
                        trial_id=trial_id,
                        parameters=parameters,
                        error_type=type(error).__name__,
                        message=str(error) or "Exception contained no message.",
                    )
                )
        return trials, failures

    def _optuna_search(
        self,
        specification: ModelTrainingSpec,
        outer_train: DatasetSplit,
        folds: tuple[InnerTemporalFold, ...],
        family_config: JointQuantileModelConfig
        | ClassifierModelConfig
        | RankingModelConfig,
        direction: SearchDirection,
    ) -> tuple[list[HyperparameterTrial], list[HyperparameterTrialFailure]]:
        optuna = require_optuna()
        trials: list[HyperparameterTrial] = []
        failures: list[HyperparameterTrialFailure] = []

        def objective(optuna_trial: object) -> float:
            phase(f"Optuna temporal search trial {optuna_trial.number + 1}")
            parameters = {
                name: optuna_trial.suggest_categorical(name, list(values))
                for name, values in self.search_config.parameter_grid.items()
            }
            try:
                scores = self._evaluate(
                    specification,
                    outer_train,
                    folds,
                    family_config,
                    parameters,
                )
                result = HyperparameterTrial(
                    trial_id=optuna_trial.number,
                    parameters=parameters,
                    fold_scores=scores,
                    mean_score=float(np.mean(scores)),
                    score_std=float(np.std(scores)),
                )
                trials.append(result)
                return result.mean_score
            except Exception as error:
                failures.append(
                    HyperparameterTrialFailure(
                        trial_id=optuna_trial.number,
                        parameters=parameters,
                        error_type=type(error).__name__,
                        message=str(error) or "Exception contained no message.",
                    )
                )
                raise ModelTrainingError(str(error)) from error

        sampler = optuna.samplers.TPESampler(seed=self.search_config.random_state)
        study = optuna.create_study(direction=direction.value, sampler=sampler)
        study.optimize(
            objective,
            n_trials=self.search_config.max_trials,
            n_jobs=1,
            catch=(ModelTrainingError,),
            show_progress_bar=False,
        )
        return trials, failures

    def _evaluate(
        self,
        specification: ModelTrainingSpec,
        outer_train: DatasetSplit,
        folds: tuple[InnerTemporalFold, ...],
        family_config: JointQuantileModelConfig
        | ClassifierModelConfig
        | RankingModelConfig,
        overrides: dict[str, object],
    ) -> tuple[float, ...]:
        if not isinstance(outer_train, DatasetSplit):
            raise TypeError("outer_train must be DatasetSplit.")
        parameters = self._estimator_parameters(family_config, overrides)
        scores: list[float] = []
        for fold_number, fold in enumerate(folds, 1):
            phase(f"temporal search inner fold {fold_number}/{len(folds)}",
                  completed=fold_number-1, total=len(folds), unit="inner folds")
            train_mask = outer_train.dates.isin(fold.train_dates)
            validation_mask = outer_train.dates.isin(fold.validation_dates)
            X_train = outer_train.X.loc[train_mask]
            y_train = outer_train.y.loc[train_mask]
            X_validation = outer_train.X.loc[validation_mask]
            y_validation = outer_train.y.loc[validation_mask]
            weight = (
                outer_train.sample_weight.loc[train_mask]
                if outer_train.sample_weight is not None
                else None
            )
            if specification.key.family is ModelFamily.QUANTILE:
                assert isinstance(family_config, JointQuantileModelConfig)
                adapter = JointQuantileXGBoostAdapter(
                    specification.key,
                    parameters,
                    crossing_policy=family_config.crossing_policy,
                ).fit_with_validation(
                    X_train,
                    y_train,
                    X_validation=X_validation,
                    y_validation=y_validation,
                    sample_weight=weight,
                )
                prediction = adapter.predict_quantiles(X_validation)
                scores.append(
                    self._pinball(y_validation, prediction.values, specification)
                )
            elif specification.key.family is ModelFamily.CLASSIFICATION:
                assert isinstance(family_config, ClassifierModelConfig)
                train_target = self._binary(y_train)
                validation_target = self._binary(y_validation)
                effective_weight = self._classifier_weight(
                    train_target,
                    weight,
                    family_config,
                )
                adapter = BinaryXGBoostClassifierAdapter(
                    specification.key,
                    parameters,
                ).fit_with_validation(
                    X_train,
                    train_target,
                    X_validation=X_validation,
                    y_validation=validation_target,
                    sample_weight=effective_weight,
                )
                scores.append(
                    self._log_loss(
                        validation_target,
                        adapter.predict_probability(X_validation),
                    )
                )
            else:
                assert isinstance(family_config, RankingModelConfig)
                train_dates = outer_train.dates.loc[train_mask]
                validation_dates = outer_train.dates.loc[validation_mask]
                train_groups = self._ranking_groups(
                    train_dates,
                    specification.key.horizon,
                )
                validation_groups = self._ranking_groups(
                    validation_dates,
                    specification.key.horizon,
                )
                train_labels = validated_relevance_grades(
                    y_train,
                    maximum_relevance_grade=(family_config.maximum_relevance_grade),
                    partition="inner training",
                )
                validation_labels = validated_relevance_grades(
                    y_validation,
                    maximum_relevance_grade=(family_config.maximum_relevance_grade),
                    partition="inner validation",
                )
                train_target = pd.Series(
                    train_labels.astype(np.float32),
                    index=y_train.index,
                    name=y_train.name,
                )
                validation_target = pd.Series(
                    validation_labels.astype(np.float32),
                    index=y_validation.index,
                    name=y_validation.name,
                )
                adapter = XGBoostNDCGRankerAdapter(
                    specification.key,
                    parameters,
                ).fit_with_groups(
                    X_train,
                    train_target,
                    qid=train_groups.row_qid,
                    X_validation=X_validation,
                    y_validation=validation_target,
                    validation_qid=validation_groups.row_qid,
                    sample_weight=weight,
                )
                score = adapter.predict_score(X_validation)
                metrics = RankingMetricEvaluator(
                    family_config.top_k,
                    maximum_relevance_grade=(family_config.maximum_relevance_grade),
                    exponential_gain=family_config.exponential_gain,
                ).evaluate(
                    validation_target,
                    score,
                    validation_groups,
                )
                scores.append(metrics.ndcg_at_k)
        return tuple(scores)

    @staticmethod
    def _estimator_parameters(
        family_config: JointQuantileModelConfig
        | ClassifierModelConfig
        | RankingModelConfig,
        overrides: dict[str, object],
    ) -> dict[str, object]:
        try:
            booster = replace(family_config.booster, **overrides)
        except (TypeError, ValueError) as error:
            raise ModelTrainingError(
                f"Invalid XGBoost hyperparameter candidate: {error}"
            ) from error
        if not isinstance(booster, XGBoostConfig):  # pragma: no cover
            raise TypeError("Candidate did not produce XGBoostConfig.")
        return replace(family_config, booster=booster).estimator_parameters()

    @staticmethod
    def _pinball(
        target: object,
        prediction: pd.DataFrame,
        specification: ModelTrainingSpec,
    ) -> float:
        actual = np.asarray(target, dtype=np.float64)
        predicted = prediction.to_numpy(dtype=np.float64)
        losses = []
        for index, quantile in enumerate(specification.key.quantiles):
            error = actual - predicted[:, index]
            losses.append(np.maximum(quantile * error, (quantile - 1.0) * error).mean())
        return float(np.mean(losses))

    @staticmethod
    def _binary(value: object) -> pd.Series:
        if not isinstance(value, pd.Series):
            raise ModelTrainingError("Classifier target must be a Series.")
        numeric = value.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
            raise ModelTrainingError("Classifier target must contain zero and one.")
        return pd.Series(numeric.astype(np.int8), index=value.index, name=value.name)

    @staticmethod
    def _classifier_weight(
        target: pd.Series,
        recency_weight: pd.Series | None,
        config: ClassifierModelConfig,
    ) -> pd.Series | None:
        if config.class_weight_policy == "none":
            return recency_weight
        counts = target.value_counts().reindex([0, 1], fill_value=0)
        if (counts == 0).any():
            raise ModelTrainingError(
                "Inner classifier train fold requires both classes."
            )
        values = (
            recency_weight.to_numpy(dtype=np.float64, copy=True)
            if recency_weight is not None
            else np.ones(len(target), dtype=np.float64)
        )
        factors = np.where(
            target.to_numpy(dtype=np.int8) == 1,
            len(target) / (2.0 * int(counts.loc[1])),
            len(target) / (2.0 * int(counts.loc[0])),
        )
        return pd.Series(values * factors, index=target.index, name="sample_weight")

    @staticmethod
    def _log_loss(target: pd.Series, probability: object) -> float:
        actual = target.to_numpy(dtype=np.int8)
        predicted = np.asarray(probability, dtype=np.float64)
        epsilon = np.finfo(np.float64).eps
        clipped = np.clip(predicted, epsilon, 1.0 - epsilon)
        return float(
            -np.mean(actual * np.log(clipped) + (1 - actual) * np.log1p(-clipped))
        )

    @staticmethod
    def _ranking_groups(
        dates: pd.Series,
        horizon: int,
    ) -> RankingGroupSet:
        values = dates.to_numpy(copy=False)
        unique_dates, first, counts = np.unique(
            values,
            return_index=True,
            return_counts=True,
        )
        order = np.argsort(first)
        unique_dates = unique_dates[order]
        counts = counts[order]
        qid = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        groups: list[RankingGroup] = []
        start = 0
        for group_id, (date, size) in enumerate(zip(unique_dates, counts, strict=True)):
            groups.append(
                RankingGroup(
                    qid=group_id,
                    date=pd.Timestamp(date),
                    horizon=horizon,
                    start=start,
                    size=int(size),
                )
            )
            start += int(size)
        return RankingGroupSet(
            row_qid=pd.Series(qid, index=dates.index, name="qid"),
            groups=tuple(groups),
            minimum_group_size=2,
        )
