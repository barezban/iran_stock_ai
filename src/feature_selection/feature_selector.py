"""Leakage-aware, configuration-driven feature selection.

Selectors learn only from a caller-declared training partition. The fitted
pipeline records content fingerprints and an explicit fold identity, then
applies the learned schema without refitting on validation, test, or inference
data. Optional XGBoost and SHAP dependencies are imported only when their
selectors are executed.
"""

from __future__ import annotations
from .progress import operation

import importlib
import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Literal, Self, cast

import numpy as np
import pandas as pd
from sklearn.feature_selection import (  # type: ignore[import-untyped]
    mutual_info_classif,
    mutual_info_regression,
)

from src.core.cache import fingerprint


LOGGER = logging.getLogger(__name__)
PredictionTask = Literal["regression", "classification", "ranking"]
Partition = Literal["train", "validation", "test", "inference"]
KNOWN_SELECTORS = frozenset(
    {
        "constant",
        "missing",
        "correlation",
        "mutual_information",
        "xgboost",
        "shap",
        "ensemble",
    }
)


def _finite_non_negative(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not np.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return normalized


def _positive_integer_or_none(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or None.")
    if value <= 0:
        raise ValueError(f"{name} must be positive when provided.")
    return value


def _validate_task(task: str) -> PredictionTask:
    if task not in ("regression", "classification", "ranking"):
        raise ValueError("task must be regression, classification, or ranking.")
    return cast(PredictionTask, task)


@dataclass(frozen=True, slots=True)
class FeatureSelectorConfig:
    """Validated construction settings for :class:`FeatureSelectionPipeline`."""

    copy: bool = True
    verbose: bool = True
    selector_order: tuple[str, ...] = ("constant", "missing", "correlation")
    constant_variance_tolerance: float = 1e-12
    missing_ratio_threshold: float = 0.30
    correlation_threshold: float = 0.95
    correlation_max_rows: int | None = 5_000
    correlation_block_size: int = 128
    mutual_information_top_k: int | None = None
    mutual_information_min_score: float = 0.0
    prediction_task: PredictionTask = "regression"
    xgb_importance_top_k: int | None = None
    xgb_importance_min_score: float = 0.0
    xgb_importance_type: str = "gain"
    xgb_random_state: int = 42
    xgb_n_estimators: int = 120
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_n_jobs: int = 2
    shap_top_k: int | None = None
    shap_min_score: float = 0.0
    shap_sample_size: int = 2_000
    shap_random_state: int = 42
    ensemble_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "mutual_information": 0.20,
            "xgboost": 0.30,
            "shap": 0.50,
        }
    )
    ensemble_min_score: float = 0.30
    ensemble_top_k: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.copy, bool) or not isinstance(self.verbose, bool):
            raise TypeError("copy and verbose must be boolean.")
        order = tuple(self.selector_order)
        if not order or any(not isinstance(name, str) for name in order):
            raise ValueError("selector_order must contain selector names.")
        order = tuple(name.strip().lower() for name in order)
        unknown = sorted(set(order).difference(KNOWN_SELECTORS))
        if unknown:
            raise ValueError(f"Unknown feature selectors: {', '.join(unknown)}.")
        if len(set(order)) != len(order):
            raise ValueError("selector_order cannot contain duplicates.")
        if "ensemble" in order and order[-1] != "ensemble":
            raise ValueError("ensemble must be the final configured selector.")
        object.__setattr__(self, "selector_order", order)

        object.__setattr__(
            self,
            "constant_variance_tolerance",
            _finite_non_negative(
                "constant_variance_tolerance", self.constant_variance_tolerance
            ),
        )
        if not 0.0 <= self.missing_ratio_threshold <= 1.0:
            raise ValueError("missing_ratio_threshold must be in [0, 1].")
        if not 0.0 < self.correlation_threshold < 1.0:
            raise ValueError("correlation_threshold must be in (0, 1).")
        object.__setattr__(
            self,
            "correlation_max_rows",
            _positive_integer_or_none(
                "correlation_max_rows", self.correlation_max_rows
            ),
        )
        if (
            not isinstance(self.correlation_block_size, int)
            or isinstance(self.correlation_block_size, bool)
            or self.correlation_block_size <= 0
        ):
            raise ValueError("correlation_block_size must be a positive integer.")
        object.__setattr__(
            self, "prediction_task", _validate_task(self.prediction_task)
        )
        for name in (
            "mutual_information_top_k",
            "xgb_importance_top_k",
            "shap_top_k",
            "ensemble_top_k",
        ):
            object.__setattr__(
                self, name, _positive_integer_or_none(name, getattr(self, name))
            )
        for name in (
            "mutual_information_min_score",
            "xgb_importance_min_score",
            "shap_min_score",
            "ensemble_min_score",
        ):
            object.__setattr__(
                self, name, _finite_non_negative(name, getattr(self, name))
            )
        if self.ensemble_min_score > 1.0:
            raise ValueError("ensemble_min_score must be in [0, 1].")
        if self.xgb_importance_type not in (
            "gain",
            "weight",
            "cover",
            "total_gain",
            "total_cover",
        ):
            raise ValueError("xgb_importance_type is unsupported.")
        for name in ("xgb_n_estimators", "xgb_max_depth", "shap_sample_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("xgb_learning_rate", "xgb_subsample", "xgb_colsample_bytree"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and greater than zero.")
            if name != "xgb_learning_rate" and value > 1.0:
                raise ValueError(f"{name} must be at most one.")
            object.__setattr__(self, name, value)
        if self.xgb_n_jobs == 0 or self.xgb_n_jobs < -1:
            raise ValueError("xgb_n_jobs must be -1 or a positive integer.")

        weights = dict(self.ensemble_weights)
        if not weights or any(
            key not in KNOWN_SELECTORS - {"ensemble"} for key in weights
        ):
            raise ValueError("ensemble_weights contains an unknown selector.")
        normalized_weights = {
            str(key): _finite_non_negative(f"ensemble_weights[{key!r}]", value)
            for key, value in weights.items()
        }
        if sum(normalized_weights.values()) <= 0.0:
            raise ValueError("ensemble_weights must contain a positive weight.")
        if "ensemble" in order:
            required = {key for key, value in normalized_weights.items() if value > 0.0}
            missing = required.difference(order)
            if missing:
                raise ValueError(
                    "Ensemble source selectors must precede ensemble: "
                    f"{sorted(missing)}."
                )
        object.__setattr__(
            self, "ensemble_weights", MappingProxyType(normalized_weights)
        )


@dataclass(frozen=True, slots=True)
class SelectionFitContext:
    """Caller assertion defining the fold and partition used for fitting."""

    fold_id: str
    partition: Partition = "train"
    split_strategy: str = "walk_forward"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        fold_id = self.fold_id.strip() if isinstance(self.fold_id, str) else ""
        strategy = (
            self.split_strategy.strip() if isinstance(self.split_strategy, str) else ""
        )
        if not fold_id:
            raise ValueError("fold_id cannot be blank.")
        if self.partition not in ("train", "validation", "test", "inference"):
            raise ValueError("partition is invalid.")
        if not strategy:
            raise ValueError("split_strategy cannot be blank.")
        object.__setattr__(self, "fold_id", fold_id)
        object.__setattr__(self, "split_strategy", strategy)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class RankingSelectionTarget:
    """Continuous MI target plus graded labels and daily ranker qids."""

    continuous: pd.Series
    relevance_grade: pd.Series
    qid: pd.Series

    def __post_init__(self) -> None:
        values: dict[str, pd.Series] = {}
        for name in ("continuous", "relevance_grade", "qid"):
            value = getattr(self, name)
            if not isinstance(value, pd.Series):
                raise TypeError(f"{name} must be a pandas Series.")
            if value.empty or value.isna().any() or not value.index.is_unique:
                raise ValueError(f"{name} must be non-empty, complete, and aligned.")
            values[name] = value.copy(deep=True)
        if not (
            values["continuous"].index.equals(values["relevance_grade"].index)
            and values["continuous"].index.equals(values["qid"].index)
        ):
            raise ValueError("Ranking target indices must match exactly.")
        continuous = values["continuous"].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(continuous).all():
            raise ValueError("continuous relevance values must be finite.")
        for name in ("relevance_grade", "qid"):
            series = values[name]
            if not pd.api.types.is_integer_dtype(series.dtype) or (series < 0).any():
                raise ValueError(f"{name} must contain non-negative integers.")
        qid = values["qid"].astype("int64", copy=False)
        if not qid.is_monotonic_increasing:
            raise ValueError("qid must be ordered contiguously by query.")
        observed = tuple(int(value) for value in qid.unique())
        if observed != tuple(range(len(observed))):
            raise ValueError("qid values must be contiguous and start at zero.")
        if qid.value_counts(sort=False).min() < 2:
            raise ValueError("Every ranking query must contain at least two rows.")
        object.__setattr__(self, "continuous", values["continuous"])
        object.__setattr__(self, "relevance_grade", values["relevance_grade"])
        object.__setattr__(self, "qid", qid)

    def validate_for(self, X: pd.DataFrame) -> None:
        if not self.continuous.index.equals(X.index):
            raise ValueError("Ranking targets must exactly align with feature rows.")

    @property
    def grade_fingerprint(self) -> str:
        return fingerprint(self.relevance_grade)

    @property
    def qid_fingerprint(self) -> str:
        return fingerprint(self.qid)

    @property
    def group_sizes(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.qid.value_counts(sort=False))


@dataclass(frozen=True, slots=True)
class TrainingProvenance:
    """Auditable identity of the exact training data used for selection."""

    fold_id: str
    partition: str
    split_strategy: str
    rows: int
    columns: tuple[str, ...]
    index_start: str
    index_end: str
    feature_fingerprint: str
    target_fingerprint: str
    fitted_at_utc: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SelectionResult:
    """Complete selection output and training-fold provenance."""

    support_mask: pd.Series | None = None
    selected_features: list[str] = field(default_factory=list)
    removed_features: list[str] = field(default_factory=list)
    feature_scores: dict[str, float] = field(default_factory=dict)
    selector_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    removal_reasons: dict[str, dict[str, Any]] = field(default_factory=dict)
    selection_history: list[str] = field(default_factory=list)
    statistics: dict[str, dict[str, Any]] = field(default_factory=dict)
    training_provenance: TrainingProvenance | None = None


@dataclass(frozen=True, slots=True)
class SelectionDecision:
    """One selector's aligned decision and diagnostics."""

    support_mask: pd.Series
    feature_scores: dict[str, float] = field(default_factory=dict)
    removal_reasons: dict[str, dict[str, Any]] = field(default_factory=dict)
    statistics: dict[str, Any] = field(default_factory=dict)


class BaseFeatureSelector(ABC):
    """State-safe base class for selectors that never modify their input."""

    selector_key = "base"

    def __init__(self) -> None:
        self.support_mask: pd.Series | None = None
        self.feature_scores: dict[str, float] = {}
        self.statistics: dict[str, Any] = {}
        self.removal_reasons: dict[str, dict[str, Any]] = {}
        self.feature_names_in_: tuple[str, ...] | None = None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        """Learn a feature support decision from training data."""
        raise NotImplementedError

    def _start_fit(self, X: pd.DataFrame) -> None:
        self._validate_frame(X)
        self.support_mask = None
        self.feature_scores = {}
        self.statistics = {}
        self.removal_reasons = {}
        self.feature_names_in_ = tuple(X.columns)

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Feature selectors require a pandas DataFrame.")
        if X.empty or X.shape[1] == 0:
            raise ValueError("Feature selectors require a non-empty DataFrame.")
        if not X.columns.is_unique or not X.index.is_unique:
            raise ValueError("Feature selector index and columns must be unique.")
        if any(
            not isinstance(column, str) or not column.strip() for column in X.columns
        ):
            raise ValueError("Feature selector columns must be non-blank strings.")

    def _finish_fit(
        self,
        support: pd.Series,
        *,
        scores: Mapping[str, float],
        reasons: Mapping[str, dict[str, Any]],
        statistics: Mapping[str, Any],
    ) -> None:
        if self.feature_names_in_ is None:
            raise RuntimeError("Selector fit was not initialized.")
        expected = pd.Index(self.feature_names_in_)
        if not support.index.equals(expected):
            raise ValueError("Selector support mask does not match fitted columns.")
        self.support_mask = support.astype(bool)
        self.feature_scores = {str(key): float(value) for key, value in scores.items()}
        self.removal_reasons = deepcopy(dict(reasons))
        self.statistics = dict(statistics)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted schema without learning from the supplied rows."""
        if self.support_mask is None or self.feature_names_in_ is None:
            raise RuntimeError(f"{type(self).__name__} has not been fitted.")
        self._validate_frame(X)
        if tuple(X.columns) != self.feature_names_in_:
            raise ValueError(
                f"{type(self).__name__} transform schema differs from its "
                "training schema."
            )
        return X.loc[:, self.support_mask].copy()

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_support(self) -> pd.Series:
        if self.support_mask is None:
            raise RuntimeError(f"{type(self).__name__} has not been fitted.")
        return self.support_mask.copy()

    def get_feature_scores(self) -> dict[str, float]:
        return dict(self.feature_scores)

    def get_statistics(self) -> dict[str, Any]:
        return deepcopy(self.statistics)


def _target_series(X: pd.DataFrame, y: Any) -> pd.Series:
    if y is None:
        raise ValueError("This selector requires target y.")
    if isinstance(y, pd.Series):
        if not y.index.equals(X.index):
            raise ValueError("Target index must exactly match feature index.")
        target = y.copy()
    else:
        values = np.asarray(y)
        if values.ndim != 1 or len(values) != len(X):
            raise ValueError("Target must be one-dimensional and match X rows.")
        target = pd.Series(values, index=X.index, name="target")
    return target


def _numeric_training_data(X: pd.DataFrame, y: Any) -> tuple[pd.DataFrame, pd.Series]:
    target = _target_series(X, y)
    numeric = X.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] == 0:
        raise ValueError("Supervised selectors require at least one numeric feature.")
    valid = target.notna()
    numeric = numeric.loc[valid]
    target = target.loc[valid]
    if len(numeric) < 3:
        raise ValueError("Supervised selectors require at least three valid rows.")
    medians = numeric.median(axis=0).fillna(0.0)
    return numeric.fillna(medians), target


def _ranking_training_data(
    X: pd.DataFrame, y: Any
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    if not isinstance(y, RankingSelectionTarget):
        raise TypeError("Ranking selectors require RankingSelectionTarget.")
    y.validate_for(X)
    numeric = X.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] == 0:
        raise ValueError("Ranking selectors require at least one numeric feature.")
    medians = numeric.median(axis=0).fillna(0.0)
    return numeric.fillna(medians), y.relevance_grade, y.qid


def _score_decision(
    X: pd.DataFrame,
    scores: pd.Series,
    *,
    min_score: float,
    top_k: int | None,
    selector_name: str,
    score_label: str,
) -> tuple[pd.Series, dict[str, dict[str, Any]]]:
    support = pd.Series(False, index=X.columns, dtype=bool)
    reasons: dict[str, dict[str, Any]] = {}
    keep = set(scores.index[scores.ge(min_score)])
    if top_k is not None:
        ranked = scores.sort_values(ascending=False, kind="mergesort")
        keep.intersection_update(ranked.iloc[:top_k].index)
    for feature in X.columns:
        if feature in keep:
            support.loc[feature] = True
        elif feature not in scores.index:
            reasons[feature] = {
                "selector": selector_name,
                "reason": "Non-numeric feature",
            }
        elif float(scores.loc[feature]) < min_score:
            reasons[feature] = {
                "selector": selector_name,
                "reason": (
                    f"{score_label} ({float(scores.loc[feature]):.6g}) "
                    f"< minimum ({min_score:.6g})"
                ),
            }
        else:
            reasons[feature] = {
                "selector": selector_name,
                "reason": f"Outside Top-{top_k}",
            }
    return support, reasons


class FeatureSelectionPipeline:
    """Fit ordered selectors on one explicitly identified training fold."""

    def __init__(
        self,
        selectors: Sequence[BaseFeatureSelector] | None = None,
        config: FeatureSelectorConfig | None = None,
    ) -> None:
        self.config = config or FeatureSelectorConfig()
        self.selectors = (
            list(selectors) if selectors is not None else self._build_selectors()
        )
        if not self.selectors or any(
            not isinstance(selector, BaseFeatureSelector) for selector in self.selectors
        ):
            raise ValueError("selectors must contain BaseFeatureSelector instances.")
        keys = [selector.selector_key for selector in self.selectors]
        if len(set(keys)) != len(keys):
            raise ValueError("Feature selector keys must be unique within a pipeline.")
        if "ensemble" in keys and keys[-1] != "ensemble":
            raise ValueError("EnsembleFeatureSelector must be the final selector.")
        self.result = SelectionResult()
        self._is_fitted = False
        self._training_columns: tuple[str, ...] | None = None

    def _build_selectors(self) -> list[BaseFeatureSelector]:
        config = self.config
        factories = {
            "constant": lambda: ConstantFeatureSelector(
                config.constant_variance_tolerance
            ),
            "missing": lambda: MissingValueSelector(config.missing_ratio_threshold),
            "correlation": lambda: CorrelationSelector(
                config.correlation_threshold,
                max_rows=config.correlation_max_rows,
                block_size=config.correlation_block_size,
            ),
            "mutual_information": lambda: MutualInformationSelector(
                task=(
                    "regression"
                    if config.prediction_task == "ranking"
                    else config.prediction_task
                ),
                min_score=config.mutual_information_min_score,
                top_k=config.mutual_information_top_k,
                random_state=config.xgb_random_state,
            ),
            "xgboost": lambda: XGBoostImportanceSelector(
                task=config.prediction_task,
                importance_type=config.xgb_importance_type,
                min_score=config.xgb_importance_min_score,
                top_k=config.xgb_importance_top_k,
                random_state=config.xgb_random_state,
                n_estimators=config.xgb_n_estimators,
                max_depth=config.xgb_max_depth,
                learning_rate=config.xgb_learning_rate,
                subsample=config.xgb_subsample,
                colsample_bytree=config.xgb_colsample_bytree,
                n_jobs=config.xgb_n_jobs,
            ),
            "shap": lambda: SHAPSelector(
                task=config.prediction_task,
                min_score=config.shap_min_score,
                top_k=config.shap_top_k,
                sample_size=config.shap_sample_size,
                random_state=config.shap_random_state,
                n_estimators=config.xgb_n_estimators,
                max_depth=config.xgb_max_depth,
                learning_rate=config.xgb_learning_rate,
                subsample=config.xgb_subsample,
                colsample_bytree=config.xgb_colsample_bytree,
                n_jobs=config.xgb_n_jobs,
            ),
            "ensemble": lambda: EnsembleFeatureSelector(
                weights=config.ensemble_weights,
                min_score=config.ensemble_min_score,
                top_k=config.ensemble_top_k,
            ),
        }
        return [factories[name]() for name in config.selector_order]

    def fit(
        self,
        X: pd.DataFrame,
        y: Any = None,
        *,
        fit_context: SelectionFitContext | None = None,
    ) -> Self:
        BaseFeatureSelector._validate_frame(X)
        if not isinstance(fit_context, SelectionFitContext):
            raise TypeError(
                "fit_context is required; pass SelectionFitContext for the "
                "walk-forward training fold."
            )
        if fit_context.partition != "train":
            raise ValueError(
                "Feature selection may only be fitted on partition='train'."
            )
        data = X.copy(deep=True) if self.config.copy else X
        ranking_target = y if isinstance(y, RankingSelectionTarget) else None
        if self.config.prediction_task == "ranking":
            if ranking_target is None:
                raise TypeError("Ranking selection requires RankingSelectionTarget.")
            ranking_target.validate_for(data)
            target = ranking_target.continuous
            expected_metadata = {
                "ranking_target_fingerprint": ranking_target.grade_fingerprint,
                "ranking_group_fingerprint": ranking_target.qid_fingerprint,
            }
            if any(
                fit_context.metadata.get(name) != value
                for name, value in expected_metadata.items()
            ):
                raise ValueError(
                    "Ranking fit context must record grade and qid fingerprints."
                )
        else:
            if ranking_target is not None:
                raise TypeError("RankingSelectionTarget requires task='ranking'.")
            target = _target_series(data, y) if y is not None else None
        active = pd.Series(True, index=data.columns, dtype=bool)
        result = SelectionResult()
        self.result = result
        self._is_fitted = False
        self._training_columns = None

        selectors_by_key: dict[str, BaseFeatureSelector] = {}
        ensemble_sources = {
            key
            for selector in self.selectors
            if isinstance(selector, EnsembleFeatureSelector)
            for key, weight in selector.weights.items()
            if weight > 0.0
        }
        for selector in self.selectors:
            if isinstance(selector, EnsembleFeatureSelector):
                selector.bind_sources(selectors_by_key)
            candidate_columns = data.columns[active]
            if candidate_columns.empty:
                raise ValueError("Feature selection removed every input feature.")
            operation(f"supervised: {selector.selector_key}")
            candidate_data = data.loc[:, candidate_columns]
            selector_target: Any = target
            if ranking_target is not None and isinstance(
                selector, XGBoostImportanceSelector
            ):
                selector_target = ranking_target
            xgboost_source = selectors_by_key.get("xgboost")
            if (
                isinstance(selector, SHAPSelector)
                and isinstance(xgboost_source, XGBoostImportanceSelector)
                and xgboost_source.model_ is not None
                and xgboost_source.feature_names_in_ == tuple(candidate_columns)
            ):
                selector.fit_from_model(
                    candidate_data,
                    selector_target,
                    source=xgboost_source,
                )
            else:
                selector.fit(candidate_data, selector_target)
            candidate_mask = selector.get_support()
            if not candidate_mask.index.equals(candidate_columns):
                raise ValueError(
                    f"{type(selector).__name__} support mask does not match its "
                    "candidate columns."
                )
            mask = pd.Series(False, index=data.columns, dtype=bool)
            mask.loc[candidate_columns] = candidate_mask
            apply_mask = selector.selector_key not in ensemble_sources or isinstance(
                selector, EnsembleFeatureSelector
            )
            if apply_mask:
                active &= mask
                result.removal_reasons.update(selector.removal_reasons)
                if not active.any():
                    raise ValueError("Feature selection removed every input feature.")
            result.selection_history.append(type(selector).__name__)
            result.selector_scores[selector.selector_key] = (
                selector.get_feature_scores()
            )
            result.statistics[type(selector).__name__] = selector.get_statistics()
            result.feature_scores.update(selector.feature_scores)
            selectors_by_key[selector.selector_key] = selector

        if not active.any():
            raise ValueError("Feature selection removed every input feature.")
        result.support_mask = active.copy()
        result.selected_features = [
            str(feature) for feature, selected in active.items() if bool(selected)
        ]
        result.removed_features = [
            str(feature) for feature, selected in active.items() if not bool(selected)
        ]
        result.training_provenance = self._provenance(data, target, fit_context)
        self._training_columns = tuple(data.columns)
        self._is_fitted = True
        if self.config.verbose:
            LOGGER.info(
                "Selected %d/%d features for fold %s.",
                len(result.selected_features),
                len(data.columns),
                fit_context.fold_id,
            )
        return self

    @staticmethod
    def _provenance(
        X: pd.DataFrame,
        y: pd.Series | None,
        context: SelectionFitContext,
    ) -> TrainingProvenance:
        metadata = dict(context.metadata)
        metadata["feature_dtypes"] = {
            str(name): str(X[name].dtype) for name in X.columns
        }
        return TrainingProvenance(
            fold_id=context.fold_id,
            partition=context.partition,
            split_strategy=context.split_strategy,
            rows=len(X),
            columns=tuple(X.columns),
            index_start=repr(X.index[0]),
            index_end=repr(X.index[-1]),
            feature_fingerprint=fingerprint(X),
            target_fingerprint=fingerprint(y) if y is not None else "",
            fitted_at_utc=datetime.now(UTC).isoformat(),
            metadata=metadata,
        )

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted or self.result.support_mask is None:
            raise RuntimeError("FeatureSelectionPipeline has not been fitted.")
        BaseFeatureSelector._validate_frame(X)
        if tuple(X.columns) != self._training_columns:
            raise ValueError(
                "Transform schema differs from the fitted training schema."
            )
        return X.loc[:, self.result.selected_features].copy()

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Any = None,
        *,
        fit_context: SelectionFitContext | None = None,
    ) -> pd.DataFrame:
        return self.fit(X, y, fit_context=fit_context).transform(X)

    def get_result(self) -> SelectionResult:
        if not self._is_fitted:
            raise RuntimeError("FeatureSelectionPipeline has not been fitted.")
        return deepcopy(self.result)

    def report(self) -> dict[str, Any]:
        result = self.get_result()
        return {
            "selected_features": result.selected_features,
            "removed_features": result.removed_features,
            "selection_history": result.selection_history,
            "statistics": result.statistics,
            "feature_scores": result.feature_scores,
            "selector_scores": result.selector_scores,
            "removal_reasons": result.removal_reasons,
            "support_mask": result.support_mask,
            "training_provenance": result.training_provenance,
        }


class ConstantFeatureSelector(BaseFeatureSelector):
    """Remove nonnumeric, constant, and nearly constant columns."""

    selector_key = "constant"

    def __init__(self, tolerance: float = 1e-12) -> None:
        super().__init__()
        self.tolerance = _finite_non_negative("tolerance", tolerance)

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        del y
        self._start_fit(X)
        numeric = X.select_dtypes(include=np.number).astype(np.float64)
        # Promote before squaring deviations so large float32 market features
        # (for example cumulative volume indicators) cannot overflow.
        variances = numeric.var(axis=0, skipna=True, ddof=0)
        support = pd.Series(False, index=X.columns, dtype=bool)
        scores: dict[str, float] = {}
        reasons: dict[str, dict[str, Any]] = {}
        for feature in X.columns:
            if feature not in numeric.columns:
                score = 0.0
                reason = "Non-numeric feature"
            else:
                variance = variances.loc[feature]
                score = float(variance) if pd.notna(variance) else 0.0
                reason = (
                    "Variance is undefined"
                    if pd.isna(variance)
                    else f"Variance ({score:.6g}) <= tolerance ({self.tolerance:.6g})"
                )
                support.loc[feature] = pd.notna(variance) and score > self.tolerance
            scores[feature] = score
            if not support.loc[feature]:
                reasons[feature] = {"selector": type(self).__name__, "reason": reason}
        self._finish_fit(
            support,
            scores=scores,
            reasons=reasons,
            statistics={
                "total_features": len(X.columns),
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
                "tolerance": self.tolerance,
            },
        )
        return self


class MissingValueSelector(BaseFeatureSelector):
    """Remove columns whose training-fold missing ratio exceeds a threshold."""

    selector_key = "missing"

    def __init__(self, threshold: float = 0.30) -> None:
        super().__init__()
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1].")
        self.threshold = float(threshold)

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        del y
        self._start_fit(X)
        ratios = X.isna().mean(axis=0).astype(np.float32)
        support = ratios.le(self.threshold).astype(bool)
        reasons = {
            str(feature): {
                "selector": type(self).__name__,
                "reason": (
                    f"Missing ratio ({float(ratios.loc[feature]):.2%}) "
                    f"> threshold ({self.threshold:.2%})"
                ),
            }
            for feature in X.columns
            if not support.loc[feature]
        }
        self._finish_fit(
            support,
            scores={str(feature): float(value) for feature, value in ratios.items()},
            reasons=reasons,
            statistics={
                "total_features": len(X.columns),
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
                "threshold": self.threshold,
                "average_missing_ratio": float(ratios.mean()),
                "maximum_missing_ratio": float(ratios.max()),
            },
        )
        return self


class CorrelationSelector(BaseFeatureSelector):
    """Remove redundant numeric columns using bounded Spearman correlation.

    Spearman ranks are computed once on a deterministic, evenly spaced row
    sample. Ranked values are mean-imputed per column, normalized, and compared
    in bounded column blocks. This preserves exact Spearman coefficients for
    complete columns and provides a stable approximation when values are
    missing, without materializing a dense feature-by-feature matrix.
    """

    selector_key = "correlation"

    def __init__(
        self,
        threshold: float = 0.95,
        *,
        max_rows: int | None = 5_000,
        block_size: int = 128,
    ) -> None:
        super().__init__()
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1).")
        self.threshold = float(threshold)
        self.max_rows = _positive_integer_or_none("max_rows", max_rows)
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer.")
        self.block_size = block_size

    def _sample(self, numeric: pd.DataFrame) -> pd.DataFrame:
        """Return deterministic rows spanning the complete training fold."""
        if self.max_rows is None or len(numeric) <= self.max_rows:
            return numeric
        positions = np.linspace(
            0,
            len(numeric) - 1,
            num=self.max_rows,
            dtype=np.int64,
        )
        return numeric.iloc[positions]

    @staticmethod
    def _normalized_ranks(sample: pd.DataFrame) -> np.ndarray:
        """Return mean-imputed, unit-norm ranks for blockwise dot products."""
        ranked = sample.rank(
            axis=0,
            method="average",
            na_option="keep",
        ).astype(np.float32)
        ranked = ranked.fillna(ranked.mean(axis=0)).fillna(0.0)
        values = ranked.to_numpy(dtype=np.float32, copy=True)
        values -= values.mean(axis=0, keepdims=True)
        norms = np.sqrt(np.square(values, dtype=np.float64).sum(axis=0))
        valid = norms > 0.0
        if bool(valid.any()):
            values[:, valid] /= norms[valid].astype(np.float32)
        if bool((~valid).any()):
            values[:, ~valid] = 0.0
        return values

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        del y
        self._validate_frame(X)
        missing, variances = self.quality_metrics(X)
        return self.fit_sample(self._sample(X), missing, variances, len(X))

    @staticmethod
    def quality_metrics(frame: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
        """Accumulate full-fold quality without converting a wide frame to float64."""
        missing, variances = {}, {}
        for name in frame.iloc[:0].select_dtypes(include=np.number).columns:
            values = frame[name].astype(np.float64)
            missing[name] = float(values.isna().mean())
            variances[name] = float(values.var(ddof=0))
        return missing, variances

    def fit_sample(self, sample: pd.DataFrame, missing: dict[str, float],
                   variances: dict[str, float], available_rows: int) -> Self:
        """Rank only sampled rows; choose representatives using full-fold statistics."""
        self._start_fit(sample)
        columns = [c for c in sample if c in missing]
        support = pd.Series(True, index=sample.columns, dtype=bool)
        scores: dict[str, float] = {}
        reasons: dict[str, dict[str, Any]] = {}
        removed: set[str] = set()
        evaluated_pairs = 0
        sampled_rows = available_rows
        if len(columns) > 1:
            original_position = {column: index for index, column in enumerate(columns)}
            ordered = sorted(
                columns,
                key=lambda column: (
                    missing[column],
                    -(
                        variances[column]
                        if pd.notna(variances[column])
                        else float("-inf")
                    ),
                    original_position[column],
                ),
            )
            sampled_rows = len(sample)
            normalized = self._normalized_ranks(sample.loc[:, columns].astype(np.float64))
            position = {column: index for index, column in enumerate(columns)}
            kept: list[str] = []
            for candidate in ordered:
                candidate_values = normalized[:, position[candidate]]
                maximum = 0.0
                winner: str | None = None
                for start in range(0, len(kept), self.block_size):
                    block = kept[start : start + self.block_size]
                    block_positions = [position[column] for column in block]
                    block_values = normalized[:, block_positions]
                    correlations = np.abs(
                        np.multiply(
                            candidate_values[:, np.newaxis],
                            block_values,
                            dtype=np.float64,
                        ).sum(axis=0, dtype=np.float64)
                    )
                    evaluated_pairs += len(block)
                    if correlations.size:
                        block_index = int(np.argmax(correlations))
                        block_maximum = float(correlations[block_index])
                        if block_maximum > maximum:
                            maximum = block_maximum
                            winner = block[block_index]
                    if maximum > self.threshold:
                        break
                scores[candidate] = maximum
                if winner is not None and maximum > self.threshold:
                    removed.add(candidate)
                    support.loc[candidate] = False
                    reasons[candidate] = {
                        "selector": type(self).__name__,
                        "reason": (
                            f"Highly correlated (rho={maximum:.3f}) with {winner!r}"
                        ),
                    }
                else:
                    kept.append(candidate)
        self._finish_fit(
            support,
            scores=scores,
            reasons=reasons,
            statistics={
                "total_features": len(sample.columns),
                "numeric_features": len(columns),
                "selected_features": int(support.sum()),
                "removed_features": len(removed),
                "threshold": self.threshold,
                "available_training_rows": available_rows,
                "correlation_training_rows": sampled_rows,
                "evaluated_pairs": evaluated_pairs,
                "high_correlation_pairs": len(removed),
                "sampling": (
                    "all_rows" if sampled_rows == available_rows else "evenly_spaced"
                ),
                "approximate": sampled_rows < available_rows or any(missing[c] > 0 for c in columns),
                "block_size": self.block_size,
            },
        )
        return self


class MutualInformationSelector(BaseFeatureSelector):
    """Select numeric features using supervised mutual information."""

    selector_key = "mutual_information"

    def __init__(
        self,
        task: PredictionTask = "regression",
        min_score: float = 0.0,
        top_k: int | None = None,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.task = _validate_task(task)
        if self.task == "ranking":
            raise ValueError(
                "MutualInformationSelector does not consume ranking labels; "
                "use task='regression' with the continuous relevance score."
            )
        self.min_score = _finite_non_negative("min_score", min_score)
        self.top_k = _positive_integer_or_none("top_k", top_k)
        self.random_state = int(random_state)

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._start_fit(X)
        numeric, target = _numeric_training_data(X, y)
        estimator = (
            mutual_info_regression if self.task == "regression" else mutual_info_classif
        )
        values = estimator(numeric, target, random_state=self.random_state)
        scores = pd.Series(values, index=numeric.columns, dtype=np.float32)
        support, reasons = _score_decision(
            X,
            scores,
            min_score=self.min_score,
            top_k=self.top_k,
            selector_name=type(self).__name__,
            score_label="Mutual information",
        )
        self._finish_fit(
            support,
            scores={feature: float(scores.get(feature, 0.0)) for feature in X.columns},
            reasons=reasons,
            statistics={
                "task": self.task,
                "numeric_features": numeric.shape[1],
                "training_rows": len(numeric),
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
                "minimum_score": self.min_score,
                "top_k": self.top_k,
                "maximum_score": float(scores.max()),
                "average_score": float(scores.mean()),
            },
        )
        return self


def _xgboost_estimator(task: PredictionTask, **parameters: Any) -> Any:
    try:
        module = importlib.import_module("xgboost")
    except ImportError as cause:
        raise ImportError(
            "XGBoostImportanceSelector requires the optional 'xgboost' package."
        ) from cause
    if task == "regression":
        estimator = module.XGBRegressor
    elif task == "classification":
        estimator = module.XGBClassifier
    else:
        estimator = module.XGBRanker
        parameters.setdefault("objective", "rank:ndcg")
    return estimator(**parameters)


class XGBoostImportanceSelector(BaseFeatureSelector):
    """Select numeric features from lazily loaded XGBoost importances."""

    selector_key = "xgboost"

    def __init__(
        self,
        task: PredictionTask = "regression",
        importance_type: str = "gain",
        min_score: float = 0.0,
        top_k: int | None = None,
        random_state: int = 42,
        n_estimators: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        n_jobs: int = 2,
    ) -> None:
        super().__init__()
        self.task = _validate_task(task)
        if importance_type not in (
            "gain",
            "weight",
            "cover",
            "total_gain",
            "total_cover",
        ):
            raise ValueError("importance_type is unsupported.")
        self.importance_type = importance_type
        self.min_score = _finite_non_negative("min_score", min_score)
        self.top_k = _positive_integer_or_none("top_k", top_k)
        if n_estimators <= 0 or max_depth <= 0:
            raise ValueError("n_estimators and max_depth must be positive.")
        if learning_rate <= 0.0 or not 0.0 < subsample <= 1.0:
            raise ValueError("learning_rate and subsample are invalid.")
        if not 0.0 < colsample_bytree <= 1.0:
            raise ValueError("colsample_bytree must be in (0, 1].")
        if n_jobs == 0 or n_jobs < -1:
            raise ValueError("n_jobs must be -1 or positive.")
        self.random_state = int(random_state)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.n_jobs = int(n_jobs)
        self.model_: Any = None

    def _model_parameters(self) -> dict[str, Any]:
        return {
            "random_state": self.random_state,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "importance_type": self.importance_type,
            "n_jobs": self.n_jobs,
        }

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._start_fit(X)
        self.model_ = None
        if self.task == "ranking":
            numeric, target, qid = _ranking_training_data(X, y)
        else:
            numeric, target = _numeric_training_data(X, y)
            qid = None
        model = _xgboost_estimator(self.task, **self._model_parameters())
        if qid is None:
            model.fit(numeric, target)
        else:
            model.fit(numeric, target, qid=qid)
        self.model_ = model
        scores = pd.Series(
            np.asarray(model.feature_importances_, dtype=np.float64),
            index=numeric.columns,
            dtype=np.float32,
        )
        support, reasons = _score_decision(
            X,
            scores,
            min_score=self.min_score,
            top_k=self.top_k,
            selector_name=type(self).__name__,
            score_label="Importance",
        )
        self._finish_fit(
            support,
            scores={feature: float(scores.get(feature, 0.0)) for feature in X.columns},
            reasons=reasons,
            statistics={
                "task": self.task,
                "importance_type": self.importance_type,
                "numeric_features": numeric.shape[1],
                "training_rows": len(numeric),
                "ranking_groups": (int(qid.nunique()) if qid is not None else None),
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
                "minimum_score": self.min_score,
                "top_k": self.top_k,
                "maximum_importance": float(scores.max()),
                "average_importance": float(scores.mean()),
            },
        )
        return self


class SHAPSelector(XGBoostImportanceSelector):
    """Select features by mean absolute SHAP contribution."""

    selector_key = "shap"

    def __init__(
        self,
        task: PredictionTask = "regression",
        min_score: float = 0.0,
        top_k: int | None = None,
        sample_size: int = 2_000,
        random_state: int = 42,
        n_estimators: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        n_jobs: int = 2,
    ) -> None:
        super().__init__(
            task=task,
            importance_type="gain",
            min_score=min_score,
            top_k=top_k,
            random_state=random_state,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            n_jobs=n_jobs,
        )
        if (
            not isinstance(sample_size, int)
            or isinstance(sample_size, bool)
            or sample_size <= 0
        ):
            raise ValueError("sample_size must be a positive integer.")
        self.sample_size = sample_size

    @staticmethod
    def _mean_absolute_shap(values: Any, feature_count: int) -> np.ndarray:
        if isinstance(values, list):
            arrays = [np.asarray(value, dtype=np.float64) for value in values]
            return np.mean(np.abs(np.stack(arrays)), axis=(0, 1))
        array = np.asarray(getattr(values, "values", values), dtype=np.float64)
        if array.ndim == 2:
            return np.mean(np.abs(array), axis=0)
        axes = [axis for axis, size in enumerate(array.shape) if size == feature_count]
        if not axes:
            raise ValueError("SHAP output does not contain the feature dimension.")
        feature_axis = axes[-1]
        array = np.moveaxis(array, feature_axis, -1)
        return np.mean(np.abs(array), axis=tuple(range(array.ndim - 1)))

    @staticmethod
    def _load_shap() -> Any:
        try:
            # SHAP imports ``tqdm.auto``. In notebook frontends such as
            # PyCharm, tqdm may select its experimental notebook adapter and
            # emit a warning even though feature selection does not request a
            # progress bar. Suppress only that exact dependency warning; all
            # other SHAP/tqdm warnings remain visible.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=(
                        r"Using `tqdm\.autonotebook\.tqdm` in notebook mode\."
                        r".*"
                    ),
                )
                return importlib.import_module("shap")
        except ImportError as cause:
            raise ImportError(
                "SHAPSelector requires the optional 'shap' package."
            ) from cause

    def _explanation_data(
        self, X: pd.DataFrame, y: Any
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
        if self.task == "ranking":
            numeric, target, qid = _ranking_training_data(X, y)
            if len(numeric) > self.sample_size:
                group_sizes = qid.value_counts(sort=False)
                retained: list[int] = []
                retained_rows = 0
                for group_id, size in reversed(tuple(group_sizes.items())):
                    if retained and retained_rows + int(size) > self.sample_size:
                        break
                    retained.append(int(group_id))
                    retained_rows += int(size)
                mask = qid.isin(retained)
                numeric = numeric.loc[mask]
                target = target.loc[mask]
                qid = pd.Series(
                    pd.factorize(qid.loc[mask], sort=True)[0],
                    index=numeric.index,
                    dtype="int64",
                    name="qid",
                )
        else:
            numeric, target = _numeric_training_data(X, y)
            qid = None
            if len(numeric) > self.sample_size:
                numeric = numeric.sample(
                    self.sample_size, random_state=self.random_state
                )
                target = target.loc[numeric.index]
        return numeric, target, qid

    def _finish_from_model(
        self,
        X: pd.DataFrame,
        *,
        numeric: pd.DataFrame,
        qid: pd.Series | None,
        model: Any,
        shap_module: Any,
        model_reused: bool,
        model_training_rows: int,
    ) -> Self:
        self.model_ = model
        explainer = shap_module.TreeExplainer(model)
        shap_values = explainer.shap_values(numeric)
        importance = self._mean_absolute_shap(shap_values, numeric.shape[1])
        scores = pd.Series(importance, index=numeric.columns, dtype=np.float32)
        support, reasons = _score_decision(
            X,
            scores,
            min_score=self.min_score,
            top_k=self.top_k,
            selector_name=type(self).__name__,
            score_label="Mean absolute SHAP",
        )
        self._finish_fit(
            support,
            scores={feature: float(scores.get(feature, 0.0)) for feature in X.columns},
            reasons=reasons,
            statistics={
                "task": self.task,
                "sample_size": len(numeric),
                "numeric_features": numeric.shape[1],
                "ranking_groups": (int(qid.nunique()) if qid is not None else None),
                "model_reused": model_reused,
                "model_training_rows": model_training_rows,
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
                "minimum_score": self.min_score,
                "top_k": self.top_k,
                "maximum_shap": float(scores.max()),
                "average_shap": float(scores.mean()),
            },
        )
        return self

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        """Fit a private tree model, then calculate SHAP importance.

        This preserves standalone selector behavior. Pipelines containing an
        earlier compatible XGBoost selector use :meth:`fit_from_model` instead.
        """
        self._start_fit(X)
        self.model_ = None
        shap_module = self._load_shap()
        numeric, target, qid = self._explanation_data(X, y)
        parameters = self._model_parameters()
        parameters.pop("importance_type", None)
        model = _xgboost_estimator(self.task, **parameters)
        if qid is None:
            model.fit(numeric, target)
        else:
            model.fit(numeric, target, qid=qid)
        return self._finish_from_model(
            X,
            numeric=numeric,
            qid=qid,
            model=model,
            shap_module=shap_module,
            model_reused=False,
            model_training_rows=len(numeric),
        )

    def fit_from_model(
        self,
        X: pd.DataFrame,
        y: Any,
        *,
        source: XGBoostImportanceSelector,
    ) -> Self:
        """Calculate SHAP importance from an earlier fitted XGBoost selector."""
        self._start_fit(X)
        self.model_ = None
        if not isinstance(source, XGBoostImportanceSelector) or isinstance(
            source, SHAPSelector
        ):
            raise TypeError("source must be a fitted XGBoostImportanceSelector.")
        if source.model_ is None or source.feature_names_in_ is None:
            raise ValueError("source XGBoost selector has not been fitted.")
        if source.task != self.task:
            raise ValueError("source XGBoost task does not match the SHAP task.")
        if source.feature_names_in_ != tuple(X.columns):
            raise ValueError("source XGBoost feature schema does not match SHAP input.")
        numeric, _, qid = self._explanation_data(X, y)
        shap_module = self._load_shap()
        model_training_rows = source.statistics.get("training_rows")
        if not isinstance(model_training_rows, int) or model_training_rows <= 0:
            raise ValueError("source XGBoost selector has invalid training statistics.")
        return self._finish_from_model(
            X,
            numeric=numeric,
            qid=qid,
            model=source.model_,
            shap_module=shap_module,
            model_reused=True,
            model_training_rows=model_training_rows,
        )


class EnsembleFeatureSelector(BaseFeatureSelector):
    """Combine normalized scores from preceding fitted selector instances."""

    selector_key = "ensemble"

    def __init__(
        self,
        weights: Mapping[str, float],
        min_score: float = 0.30,
        top_k: int | None = None,
    ) -> None:
        super().__init__()
        normalized = {
            str(key): _finite_non_negative(f"weights[{key!r}]", value)
            for key, value in dict(weights).items()
        }
        if not normalized or sum(normalized.values()) <= 0.0:
            raise ValueError("weights must contain at least one positive value.")
        if "ensemble" in normalized or any(
            key not in KNOWN_SELECTORS for key in normalized
        ):
            raise ValueError("weights contains an unsupported selector key.")
        self.weights = MappingProxyType(normalized)
        self.min_score = _finite_non_negative("min_score", min_score)
        if self.min_score > 1.0:
            raise ValueError("min_score must be in [0, 1].")
        self.top_k = _positive_integer_or_none("top_k", top_k)
        self._sources: dict[str, BaseFeatureSelector] = {}

    def bind_sources(self, selectors: Mapping[str, BaseFeatureSelector]) -> None:
        """Bind preceding pipeline selectors used as score providers."""
        required = {key for key, weight in self.weights.items() if weight > 0.0}
        missing = required.difference(selectors)
        if missing:
            raise ValueError(
                f"Ensemble source selectors are missing or out of order: {sorted(missing)}."
            )
        self._sources = {key: selectors[key] for key in required}

    @staticmethod
    def _normalize_scores(
        scores: Mapping[str, float],
        features: pd.Index,
    ) -> pd.Series:
        series = pd.Series(0.0, index=features, dtype=np.float32)
        for feature, value in scores.items():
            if feature in series.index and np.isfinite(value):
                series.loc[feature] = max(0.0, float(value))
        maximum = float(series.max())
        return series if maximum <= 0.0 else (series / maximum).astype(np.float32)

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        del y
        self._start_fit(X)
        if not self._sources:
            raise RuntimeError(
                "EnsembleFeatureSelector must be bound by FeatureSelectionPipeline."
            )
        total_weight = sum(
            weight for key, weight in self.weights.items() if key in self._sources
        )
        ensemble = pd.Series(0.0, index=X.columns, dtype=np.float32)
        for key, selector in self._sources.items():
            if selector.support_mask is None:
                raise RuntimeError(f"Ensemble source {key!r} has not been fitted.")
            ensemble += (
                self.weights[key]
                / total_weight
                * self._normalize_scores(selector.feature_scores, X.columns)
            )
        support, reasons = _score_decision(
            X,
            ensemble,
            min_score=self.min_score,
            top_k=self.top_k,
            selector_name=type(self).__name__,
            score_label="Ensemble score",
        )
        self._finish_fit(
            support,
            scores={str(feature): float(value) for feature, value in ensemble.items()},
            reasons=reasons,
            statistics={
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
                "minimum_score": self.min_score,
                "top_k": self.top_k,
                "maximum_score": float(ensemble.max()),
                "minimum_score_observed": float(ensemble.min()),
                "average_score": float(ensemble.mean()),
                "source_selectors": tuple(self._sources),
            },
        )
        return self
