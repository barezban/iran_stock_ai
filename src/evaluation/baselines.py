"""Fold-specific baselines fitted exclusively from persisted training rows."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

import numpy as np
import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.dataset import DatasetSplit
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.dataset_builder import ModelDatasetArtifactReader, TargetFoldDataset
from src.models import ModelFamily
from src.models.predictions import (
    DATE_COLUMN,
    FAMILY_COLUMN,
    FOLD_COLUMN,
    HORIZON_COLUMN,
    IDENTITY_COLUMNS,
    PARTITION_COLUMN,
    SYMBOL_COLUMN,
    TARGET_COLUMN,
    expected_prediction_columns,
)
from src.models.quantile import quantile_label
from src.targets import TargetDatasetReference

from .alignment import AlignedPredictionLabels
from .configuration import EvaluationConfig
from .contracts import EvaluationKey, EvaluationMetricSet
from .metrics.classification import ClassifierMetricEvaluator
from .metrics.common import stable_descending_order
from .metrics.quantile import QuantileMetricEvaluator
from .metrics.ranking import RankingMetricEvaluator


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class BaselineStrategy(StrEnum):
    """Training-only estimator used for one model family."""

    EMPIRICAL_QUANTILES = "training_empirical_quantiles"
    CLASS_PREVALENCE = "training_class_prevalence"
    SYMBOL_MEAN_RELEVANCE = "training_symbol_mean_relevance"
    GLOBAL_MEAN_RELEVANCE = "training_global_mean_relevance"


class _DatasetReader(Protocol):
    def read(self, reference: ArtifactReference) -> TargetFoldDataset: ...


@dataclass(frozen=True, slots=True)
class BaselinePredictionSet:
    """Held-out baseline predictions with explicit training-dataset lineage."""

    key: EvaluationKey
    strategy: BaselineStrategy
    values: pd.DataFrame
    dataset_reference: ArtifactReference
    dataset_fingerprint: str
    training_cutoff: pd.Timestamp | str
    training_rows: int
    training_fingerprint: str
    source_observation_fingerprint: str
    target_reference: TargetDatasetReference
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, EvaluationKey):
            raise TypeError("key must be EvaluationKey.")
        try:
            strategy = BaselineStrategy(self.strategy)
        except (TypeError, ValueError) as error:
            raise ValueError("strategy is unsupported.") from error
        expected_strategy = _strategy_for_family(
            self.key.model_key.family,
            ranking_strategy=(
                "global_mean"
                if strategy is BaselineStrategy.GLOBAL_MEAN_RELEVANCE
                else "symbol_mean"
            ),
        )
        if strategy is not expected_strategy:
            raise ValueError("strategy differs from the evaluation model family.")
        if (
            not isinstance(self.dataset_reference, ArtifactReference)
            or self.dataset_reference.stage is not ArtifactStage.DATASETS
            or self.dataset_reference.name
            != (
                f"model_dataset:{self.key.model_key.target_name}:"
                f"h{self.key.model_key.horizon}:f{self.key.model_key.fold_id}"
            )
        ):
            raise ArtifactContractError(
                "dataset_reference differs from the baseline identity."
            )
        for name in (
            "dataset_fingerprint",
            "training_fingerprint",
            "source_observation_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError(f"{name} must be a lowercase SHA-256 value.")
        if (
            not isinstance(self.training_rows, int)
            or isinstance(self.training_rows, bool)
            or self.training_rows <= 0
        ):
            raise ValueError("training_rows must be a positive integer.")
        cutoff = _normalized_date(self.training_cutoff, "training_cutoff")
        if not isinstance(self.target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        frame = _validated_prediction_frame(self.values, self.key)
        if not cutoff < frame[DATE_COLUMN].min():
            raise DataValidationError(
                "Baseline training cutoff must precede every held-out prediction."
            )
        object.__setattr__(self, "strategy", strategy)
        object.__setattr__(self, "values", frame)
        object.__setattr__(self, "training_cutoff", cutoff)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "strategy": strategy.value,
                    "dataset": self.dataset_reference.artifact_id,
                    "dataset_values": self.dataset_fingerprint,
                    "training_cutoff": cutoff,
                    "training_rows": self.training_rows,
                    "training_values": self.training_fingerprint,
                    "source_observations": self.source_observation_fingerprint,
                    "target_dataset": self.target_reference.dataset_id,
                    "values": fingerprint(frame),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BaselineEvaluationResult:
    """Baseline metrics and predictions linked to one fold training split."""

    predictions: BaselinePredictionSet
    metrics: EvaluationMetricSet
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.predictions, BaselinePredictionSet):
            raise TypeError("predictions must be BaselinePredictionSet.")
        if (
            not isinstance(self.metrics, EvaluationMetricSet)
            or self.metrics.key != self.predictions.key
            or self.metrics.observation_fingerprint != self.predictions.data_fingerprint
        ):
            raise ArtifactContractError(
                "Baseline metrics differ from their prediction identity."
            )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "predictions": self.predictions.data_fingerprint,
                    "metrics": self.metrics.data_fingerprint,
                }
            ),
        )


class LeakageSafeBaselineEvaluator:
    """Fit simple baselines on one fold's training partition and evaluate held-out rows."""

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        dataset_reader: _DatasetReader | None = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.dataset_reader = dataset_reader or ModelDatasetArtifactReader(paths)
        if not callable(getattr(self.dataset_reader, "read", None)):
            raise TypeError("dataset_reader must provide read().")

    def evaluate(
        self,
        observations: AlignedPredictionLabels,
        dataset_reference: ArtifactReference,
    ) -> BaselineEvaluationResult:
        """Read the exact fold dataset, fit on train only, and evaluate one partition."""
        dataset = self.dataset_reader.read(dataset_reference)
        if not isinstance(dataset, TargetFoldDataset):
            raise ArtifactContractError("Dataset reader returned an invalid payload.")
        return self.evaluate_loaded(observations, dataset, dataset_reference)

    def evaluate_loaded(
        self,
        observations: AlignedPredictionLabels,
        dataset: TargetFoldDataset,
        dataset_reference: ArtifactReference,
    ) -> BaselineEvaluationResult:
        """Evaluate an already-loaded dataset while retaining the same strict contracts."""
        self._validate_inputs(observations, dataset, dataset_reference)
        train = dataset.dataset.train
        weights = (
            train.sample_weight
            if self.config.baseline.use_training_sample_weight
            else None
        )
        predictions, strategy = self._predictions(observations, train, weights)
        # Outcome verification is deliberately sequenced after prediction fitting.
        # This makes the implementation-level leakage boundary auditable: the
        # prediction path above receives only the training split.
        self._validate_held_out_outcomes(
            observations,
            getattr(dataset.dataset, observations.key.partition.value),
        )
        prediction_set = BaselinePredictionSet(
            key=observations.key,
            strategy=strategy,
            values=predictions,
            dataset_reference=dataset_reference,
            dataset_fingerprint=dataset.data_fingerprint,
            training_cutoff=dataset.dataset.metadata.training_cutoff,
            training_rows=len(train.X),
            training_fingerprint=fingerprint(
                {
                    "dates": train.dates,
                    "symbols": train.symbols,
                    "target": train.y,
                    "weights": weights,
                }
            ),
            source_observation_fingerprint=observations.data_fingerprint,
            target_reference=observations.target_reference,
        )
        baseline_observations = self._metric_observations(
            observations,
            prediction_set,
        )
        metric_set = self._family_evaluator(observations.key.model_key.family).evaluate(
            baseline_observations
        )
        metric_set = replace(
            metric_set,
            observation_fingerprint=prediction_set.data_fingerprint,
        )
        del baseline_observations
        return BaselineEvaluationResult(prediction_set, metric_set)

    def _validate_inputs(
        self,
        observations: AlignedPredictionLabels,
        dataset: TargetFoldDataset,
        reference: ArtifactReference,
    ) -> None:
        if not isinstance(observations, AlignedPredictionLabels):
            raise TypeError("Baselines require one fold's aligned observations.")
        if not isinstance(dataset, TargetFoldDataset):
            raise TypeError("dataset must be TargetFoldDataset.")
        key = observations.key.model_key
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.DATASETS
            or reference.name
            != f"model_dataset:{key.target_name}:h{key.horizon}:f{key.fold_id}"
            or dataset.key != key.dataset_key
        ):
            raise ArtifactContractError(
                "Baseline dataset lineage differs from the evaluation key."
            )
        train = dataset.dataset.train
        if len(train.X) < self.config.baseline.minimum_training_rows:
            raise DataValidationError("Baseline training split is too small.")
        cutoff = dataset.dataset.metadata.training_cutoff
        if (
            train.end_date != cutoff
            or not cutoff < observations.values[DATE_COLUMN].min()
        ):
            raise DataValidationError(
                "Baseline training dates overlap the held-out prediction period."
            )
        held_out = getattr(dataset.dataset, observations.key.partition.value)
        expected = pd.DataFrame(
            {
                DATE_COLUMN: held_out.dates.to_numpy(),
                SYMBOL_COLUMN: held_out.symbols.astype(str).to_numpy(),
            }
        ).sort_values([DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True)
        observed = observations.values.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]]
        # Prediction artifacts use pandas StringDtype, whereas the table above
        # is constructed from NumPy arrays. DataFrame.equals also compares
        # dtypes, so identical identities can fail after a Parquet round trip.
        # Compare canonical values in their existing order; do not sort away
        # an observed ordering error or discard missing/extra observations.
        dates_match = np.array_equal(
            observed[DATE_COLUMN].to_numpy(dtype="datetime64[ns]"),
            expected[DATE_COLUMN].to_numpy(dtype="datetime64[ns]"),
        )
        symbols_match = np.array_equal(
            observed[SYMBOL_COLUMN].to_numpy(dtype=object),
            expected[SYMBOL_COLUMN].to_numpy(dtype=object),
        )
        if not dates_match or not symbols_match:
            raise ArtifactContractError(
                "Held-out identities differ from the persisted fold dataset "
                f"for {key.name}/{observations.key.partition.value}: "
                f"observed_rows={len(observed)}, expected_rows={len(expected)}, "
                f"dates_match={dates_match}, symbols_match={symbols_match}."
            )

    @staticmethod
    def _validate_held_out_outcomes(
        observations: AlignedPredictionLabels,
        held_out: DatasetSplit,
    ) -> None:
        expected = (
            pd.DataFrame(
                {
                    DATE_COLUMN: held_out.dates.to_numpy(),
                    SYMBOL_COLUMN: held_out.symbols.astype(str).to_numpy(),
                    "_Label": _target_vector(held_out.y),
                }
            )
            .sort_values(
                [DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True
            )["_Label"]
            .to_numpy(dtype=np.float64)
        )
        observed = observations.values[observations.label_column].to_numpy(
            dtype=np.float64
        )
        if not np.allclose(observed, expected, rtol=1e-6, atol=1e-7):
            raise ArtifactContractError(
                "Held-out labels differ from the persisted fold dataset."
            )

    def _predictions(
        self,
        observations: AlignedPredictionLabels,
        train: DatasetSplit,
        weights: pd.Series | None,
    ) -> tuple[pd.DataFrame, BaselineStrategy]:
        family = observations.key.model_key.family
        frame = observations.values.loc[:, IDENTITY_COLUMNS].copy(deep=True)
        target = _target_vector(train.y)
        numeric_weights = _weight_vector(weights, len(target))
        if family is ModelFamily.QUANTILE:
            levels = observations.key.model_key.quantiles
            values = _weighted_quantiles(target, numeric_weights, levels)
            labels = tuple(quantile_label(value) for value in levels)
            for label, value in zip(labels, values, strict=True):
                frame[f"Raw_{label}"] = value
            for label, value in zip(labels, values, strict=True):
                frame[label] = value
            frame["QuantileProjected"] = False
            strategy = BaselineStrategy.EMPIRICAL_QUANTILES
        elif family is ModelFamily.CLASSIFICATION:
            if not np.isin(target, (0.0, 1.0)).all():
                raise DataValidationError("Classifier training labels must be binary.")
            probability = float(np.average(target, weights=numeric_weights))
            frame["RawProbability"] = probability
            frame["CalibratedProbability"] = probability
            strategy = BaselineStrategy.CLASS_PREVALENCE
        else:
            strategy = _strategy_for_family(
                family,
                ranking_strategy=self.config.baseline.ranking_strategy,
            )
            global_mean = float(np.average(target, weights=numeric_weights))
            scores = np.full(len(frame), global_mean, dtype=np.float64)
            if strategy is BaselineStrategy.SYMBOL_MEAN_RELEVANCE:
                history = pd.DataFrame(
                    {
                        "Symbol": train.symbols.astype(str).to_numpy(),
                        "Target": target,
                        "Weight": numeric_weights,
                    }
                )
                numerator = (
                    (history["Target"] * history["Weight"])
                    .groupby(history["Symbol"], sort=True)
                    .sum()
                )
                denominator = (
                    history["Weight"].groupby(history["Symbol"], sort=True).sum()
                )
                means = numerator / denominator
                scores = (
                    frame[SYMBOL_COLUMN]
                    .map(means)
                    .fillna(global_mean)
                    .to_numpy(dtype=np.float64)
                )
            frame["RankingScore"] = scores
            frame["Rank"] = _daily_ranks(frame, scores)
        return frame.loc[
            :,
            (
                *IDENTITY_COLUMNS,
                *expected_prediction_columns(observations.key.model_key),
            ),
        ], strategy

    @staticmethod
    def _metric_observations(
        source: AlignedPredictionLabels,
        predictions: BaselinePredictionSet,
    ) -> AlignedPredictionLabels:
        values = source.values.copy(deep=True)
        for column in source.prediction_columns:
            values[column] = predictions.values[column].to_numpy(copy=True)
        return replace(source, values=values)

    def _family_evaluator(self, family: ModelFamily):
        if family is ModelFamily.QUANTILE:
            return QuantileMetricEvaluator(self.config)
        if family is ModelFamily.CLASSIFICATION:
            return ClassifierMetricEvaluator(self.config)
        if family is ModelFamily.RANKING:
            return RankingMetricEvaluator(self.config)
        raise ValueError("Unsupported baseline model family.")


def _strategy_for_family(
    family: ModelFamily,
    *,
    ranking_strategy: str,
) -> BaselineStrategy:
    if family is ModelFamily.QUANTILE:
        return BaselineStrategy.EMPIRICAL_QUANTILES
    if family is ModelFamily.CLASSIFICATION:
        return BaselineStrategy.CLASS_PREVALENCE
    if family is not ModelFamily.RANKING:
        raise ValueError("Unsupported baseline model family.")
    return (
        BaselineStrategy.SYMBOL_MEAN_RELEVANCE
        if ranking_strategy == "symbol_mean"
        else BaselineStrategy.GLOBAL_MEAN_RELEVANCE
    )


def _validated_prediction_frame(
    values: pd.DataFrame,
    key: EvaluationKey,
) -> pd.DataFrame:
    if not isinstance(values, pd.DataFrame) or values.empty:
        raise ValueError("Baseline predictions must be a non-empty DataFrame.")
    expected = (*IDENTITY_COLUMNS, *expected_prediction_columns(key.model_key))
    frame = values.copy(deep=True)
    frame.attrs = {}
    if (
        tuple(frame.columns) != expected
        or not frame.columns.is_unique
        or not frame.index.equals(pd.RangeIndex(len(frame)))
    ):
        raise DataValidationError("Baseline prediction schema or index is invalid.")
    dates = frame[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise DataValidationError("Baseline prediction dates are invalid.")
    symbols = frame[SYMBOL_COLUMN]
    if symbols.isna().any() or any(not isinstance(value, str) for value in symbols):
        raise DataValidationError("Baseline prediction symbols must be strings.")
    if symbols.str.strip().eq("").any() or not symbols.eq(symbols.str.strip()).all():
        raise DataValidationError("Baseline prediction symbols are invalid.")
    expected_identity = (
        (HORIZON_COLUMN, key.model_key.horizon),
        (FOLD_COLUMN, key.model_key.fold_id),
        (PARTITION_COLUMN, key.partition.value),
        (TARGET_COLUMN, key.model_key.target_name),
        (FAMILY_COLUMN, key.model_key.family.value),
    )
    if any(not frame[column].eq(value).all() for column, value in expected_identity):
        raise DataValidationError("Baseline prediction identity is invalid.")
    keys = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
    if frame.duplicated(keys).any() or not frame.loc[:, keys].equals(
        frame.sort_values(keys, kind="stable", ignore_index=True).loc[:, keys]
    ):
        raise DataValidationError("Baseline prediction rows are not canonical.")
    columns = expected_prediction_columns(key.model_key)
    if key.model_key.family is ModelFamily.QUANTILE:
        if not pd.api.types.is_bool_dtype(frame[columns[-1]].dtype):
            raise DataValidationError("QuantileProjected must be boolean.")
        numeric = frame.loc[:, columns[:-1]].to_numpy(dtype=np.float64)
        count = len(key.model_key.quantiles)
        if (
            not np.isfinite(numeric).all()
            or not np.array_equal(numeric[:, :count], numeric[:, count:])
            or (np.diff(numeric[:, count:], axis=1) < 0.0).any()
            or frame[columns[-1]].any()
        ):
            raise DataValidationError("Empirical quantile baseline values are invalid.")
    else:
        numeric = frame.loc[:, columns].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise DataValidationError("Baseline predictions must be finite.")
        if key.model_key.family is ModelFamily.CLASSIFICATION:
            if ((numeric < 0.0) | (numeric > 1.0)).any() or not np.array_equal(
                numeric[:, 0], numeric[:, 1]
            ):
                raise DataValidationError("Prevalence baseline values are invalid.")
        else:
            expected_ranks = _daily_ranks(frame, numeric[:, 0])
            if not np.array_equal(numeric[:, 1], expected_ranks):
                raise DataValidationError("Baseline ranking values are invalid.")
    return frame


def _weighted_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: tuple[float, ...],
) -> np.ndarray:
    positive = weights > 0.0
    values = values[positive]
    weights = weights[positive]
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    positions = (
        np.cumsum(sorted_weights) - 0.5 * sorted_weights
    ) / sorted_weights.sum()
    return np.interp(
        np.asarray(quantiles, dtype=np.float64),
        positions,
        sorted_values,
        left=sorted_values[0],
        right=sorted_values[-1],
    )


def _daily_ranks(frame: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(frame), dtype=np.int64)
    for _, group in frame.groupby(DATE_COLUMN, sort=True, observed=True):
        positions = group.index.to_numpy(dtype=np.int64)
        symbols = tuple(group[SYMBOL_COLUMN].astype(str).tolist())
        order = stable_descending_order(scores[positions], symbols)
        local = np.empty(len(group), dtype=np.int64)
        local[order] = np.arange(1, len(group) + 1, dtype=np.int64)
        ranks[positions] = local
    return ranks


def _target_vector(target: pd.Series | pd.DataFrame) -> np.ndarray:
    if isinstance(target, pd.DataFrame):
        if target.shape[1] != 1:
            raise DataValidationError("Baseline target must contain one column.")
        target = target.iloc[:, 0]
    try:
        values = target.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise DataValidationError("Baseline target must be numeric.") from error
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise DataValidationError("Baseline target must be a finite vector.")
    return values


def _weight_vector(weights: pd.Series | None, rows: int) -> np.ndarray:
    if weights is None:
        return np.ones(rows, dtype=np.float64)
    values = weights.to_numpy(dtype=np.float64)
    if (
        values.shape != (rows,)
        or not np.isfinite(values).all()
        or (values < 0.0).any()
        or not (values > 0.0).any()
    ):
        raise DataValidationError("Baseline training weights are invalid.")
    return values


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError(f"{name} must be normalized and timezone-naive.")
    return date


__all__ = [
    "BaselineEvaluationResult",
    "BaselinePredictionSet",
    "BaselineStrategy",
    "LeakageSafeBaselineEvaluator",
]
