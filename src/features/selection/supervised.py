"""Target-aware feature selection restricted to training rows and candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Self

import numpy as np
import pandas as pd

from ..feature_selector import (
    FeatureSelectionPipeline,
    FeatureSelectorConfig,
    PredictionTask,
    RankingSelectionTarget,
    SelectionFitContext,
    SelectionResult,
)


SUPERVISED_SELECTOR_KEYS = frozenset(
    {"mutual_information", "xgboost", "shap", "ensemble"}
)


@dataclass(frozen=True, slots=True)
class SupervisedFeatureSelectorConfig:
    """Configuration containing only target-aware selection policies."""

    copy: bool = True
    verbose: bool = True
    selector_order: tuple[str, ...] = (
        "mutual_information",
        "xgboost",
        "shap",
        "ensemble",
    )
    prediction_task: PredictionTask = "regression"
    mutual_information_top_k: int | None = None
    mutual_information_min_score: float = 0.0
    xgb_importance_top_k: int | None = None
    xgb_importance_min_score: float = 0.0
    xgb_importance_type: str = "gain"
    xgb_random_state: int = 42
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_n_jobs: int = -1
    shap_top_k: int | None = None
    shap_min_score: float = 0.0
    shap_sample_size: int = 10_000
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
        legacy = FeatureSelectorConfig(
            copy=self.copy,
            verbose=self.verbose,
            selector_order=self.selector_order,
            prediction_task=self.prediction_task,
            mutual_information_top_k=self.mutual_information_top_k,
            mutual_information_min_score=self.mutual_information_min_score,
            xgb_importance_top_k=self.xgb_importance_top_k,
            xgb_importance_min_score=self.xgb_importance_min_score,
            xgb_importance_type=self.xgb_importance_type,
            xgb_random_state=self.xgb_random_state,
            xgb_n_estimators=self.xgb_n_estimators,
            xgb_max_depth=self.xgb_max_depth,
            xgb_learning_rate=self.xgb_learning_rate,
            xgb_subsample=self.xgb_subsample,
            xgb_colsample_bytree=self.xgb_colsample_bytree,
            xgb_n_jobs=self.xgb_n_jobs,
            shap_top_k=self.shap_top_k,
            shap_min_score=self.shap_min_score,
            shap_sample_size=self.shap_sample_size,
            shap_random_state=self.shap_random_state,
            ensemble_weights=self.ensemble_weights,
            ensemble_min_score=self.ensemble_min_score,
            ensemble_top_k=self.ensemble_top_k,
        )
        unknown = sorted(set(legacy.selector_order).difference(SUPERVISED_SELECTOR_KEYS))
        if unknown:
            raise ValueError(f"Unsupported supervised selectors: {unknown}.")
        required = {"mutual_information", "xgboost", "shap"}
        missing = sorted(required.difference(legacy.selector_order))
        if missing:
            raise ValueError(f"Required supervised selectors are absent: {missing}.")
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, getattr(legacy, name))
        object.__setattr__(
            self,
            "ensemble_weights",
            MappingProxyType(dict(legacy.ensemble_weights)),
        )

    def to_legacy(self) -> FeatureSelectorConfig:
        """Build the implementation config used by the proven selector classes."""
        return FeatureSelectorConfig(
            **{
                name: getattr(self, name)
                for name in self.__dataclass_fields__
            }
        )

    @classmethod
    def from_legacy(
        cls, config: FeatureSelectorConfig
    ) -> SupervisedFeatureSelectorConfig:
        """Convert a transitional mixed config after rejecting unsupervised keys."""
        if not isinstance(config, FeatureSelectorConfig):
            raise TypeError("config must be FeatureSelectorConfig.")
        unknown = sorted(set(config.selector_order).difference(SUPERVISED_SELECTOR_KEYS))
        if unknown:
            raise ValueError(
                "Legacy config contains unsupervised selectors; configure the two "
                f"stages separately: {unknown}."
            )
        names = cls.__dataclass_fields__
        return cls(**{name: getattr(config, name) for name in names})


class SupervisedFeatureSelectionPipeline:
    """Fit target-aware selectors only on candidate training features.

    Ranking fits use the continuous relevance score for mutual information and
    the relevance grade plus daily qids for XGBoost and SHAP.
    """

    def __init__(self, config: SupervisedFeatureSelectorConfig | None = None) -> None:
        self.config = config or SupervisedFeatureSelectorConfig()
        if not isinstance(self.config, SupervisedFeatureSelectorConfig):
            raise TypeError("config must be SupervisedFeatureSelectorConfig.")
        self._pipeline = FeatureSelectionPipeline(config=self.config.to_legacy())

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        *,
        fit_context: SelectionFitContext,
        relevance_grade: pd.Series | None = None,
        qid: pd.Series | None = None,
    ) -> Self:
        if y is None:
            raise ValueError("Supervised selection requires target y.")
        if self.config.prediction_task == "ranking":
            if not isinstance(y, pd.Series):
                y = pd.Series(y, index=X.index, name="Target_RelevanceScore")
            if relevance_grade is None or qid is None:
                raise ValueError(
                    "Ranking selection requires relevance_grade and daily qid."
                )
            target: pd.Series | RankingSelectionTarget = RankingSelectionTarget(
                continuous=y,
                relevance_grade=relevance_grade,
                qid=qid,
            )
        else:
            if relevance_grade is not None or qid is not None:
                raise ValueError(
                    "relevance_grade and qid are only valid for ranking selection."
                )
            target = y
        self._pipeline.fit(X, target, fit_context=fit_context)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._pipeline.transform(X)

    def get_result(self) -> SelectionResult:
        return self._pipeline.get_result()
