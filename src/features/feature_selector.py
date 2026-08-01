"""
===============================================================================
Feature Selection Framework
===============================================================================

Infrastructure for feature selection.

Responsibilities
----------------
1. Pipeline management
2. Selection metadata
3. Reporting
4. Common selector interface

Concrete selectors are implemented in later iterations.

===============================================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from sklearn.feature_selection import (
    mutual_info_regression,
    mutual_info_classif,
)

from xgboost import (
    XGBRegressor,
    XGBClassifier,
)

import shap

###############################################################################
# Configuration
###############################################################################

@dataclass(slots=True)
class FeatureSelectorConfig:

    copy: bool = True

    verbose: bool = True

    ###############################################################################
    # Constant Feature Selector
    ###############################################################################

    constant_variance_tolerance: float = 1e-12

    ###############################################################################
    # Missing Value Selector
    ###############################################################################

    missing_ratio_threshold: float = 0.30

    ###############################################################################
    # Correlation Selector
    ###############################################################################

    correlation_threshold: float = 0.95

    ###############################################################################
    # Mutual Information Selector
    ###############################################################################

    mutual_information_top_k: int | None = None

    mutual_information_min_score: float = 0.0

    prediction_task: str = "regression" ## classification or regression

    ###############################################################################
    # XGBoost Importance Selector
    ###############################################################################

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

    ###############################################################################
    # SHAP Selector
    ###############################################################################

    shap_top_k: int | None = None

    shap_min_score: float = 0.0

    shap_sample_size: int = 10000

    shap_random_state: int = 42

    ###############################################################################
    # Ensemble Selector
    ###############################################################################

    ensemble_weights: dict[str, float] = field(
        default_factory=lambda: {
            "mutual_information": 0.20,
            "xgboost": 0.30,
            "shap": 0.50,
        }
    )

    ensemble_min_score: float = 0.30

    ensemble_top_k: int | None = None

###############################################################################
# Selection Result
###############################################################################

@dataclass(slots=True)
class SelectionResult:

    ###########################################################################
    # Final output
    ###########################################################################

    ###############################################################################
    # Final support mask
    ###############################################################################

    support_mask: pd.Series | None = None

    ###############################################################################
    # Convenience lists
    ###############################################################################

    selected_features: list[str] = field(default_factory=list)

    removed_features: list[str] = field(default_factory=list)

    ###########################################################################
    # Feature scores
    ###########################################################################

    feature_scores: dict[str, float] = field(default_factory=dict)

    ###########################################################################
    # Removal reasons
    ###########################################################################

    removal_reasons: dict[str, dict] = field(default_factory=dict)

    ###########################################################################
    # Selection history
    ###########################################################################

    selection_history: list[str] = field(default_factory=list)

    ###########################################################################
    # Statistics
    ###########################################################################

    statistics: dict = field(default_factory=dict)

###############################################################################
# Selection Decision
###############################################################################

@dataclass(slots=True)
class SelectionDecision:

    support_mask: pd.Series

    feature_scores: dict[str, float] = field(
        default_factory=dict
    )

    removal_reasons: dict[str, dict] = field(
        default_factory=dict
    )

    statistics: dict = field(
        default_factory=dict
    )

###############################################################################
# Base Selector
###############################################################################

class BaseFeatureSelector(ABC):
    """
    Abstract base class for all feature selectors.

    Each selector is responsible only for deciding which features should
    remain active. Selectors never modify the input DataFrame.

    After fit(), every selector must populate:

        support_mask
        feature_scores
        statistics
        removal_reasons
    """

    def __init__(self):

        self.support_mask: pd.Series | None = None

        self.feature_scores: dict[str, float] = {}

        self.statistics: dict = {}

        self.removal_reasons: dict[str, dict] = {}

    ###########################################################################

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ) -> None:
        ...

    ###########################################################################

    @abstractmethod
    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Apply the learned support mask.
        """

        if self.support_mask is None:
            raise RuntimeError(
                f"{self.__class__.__name__} has not been fitted."
            )

        return X.loc[
            :,
            self.support_mask
        ]

    ###########################################################################

    def fit_transform(
        self,
        X: pd.DataFrame,
        y=None,
    ) -> pd.DataFrame:

        self.fit(X, y)

        return self.transform(X)

    ###########################################################################

    def get_support(
        self,
    ) -> pd.Series:
        if self.support_mask is None:
            raise RuntimeError(
                f"{self.__class__.__name__} has not been fitted."
            )

        return self.support_mask.copy()

    ###########################################################################

    def get_feature_scores(
        self,
    ) -> dict[str, float]:

        return self.feature_scores

    ###########################################################################

    def get_statistics(
        self,
    ) -> dict:

        return self.statistics

###############################################################################
# Pipeline
###############################################################################

class FeatureSelectionPipeline:

    def __init__(
        self,
        selectors: list[BaseFeatureSelector],
        config: FeatureSelectorConfig | None = None,
    ):

        self.config = config or FeatureSelectorConfig()

        self.selectors = selectors

        self.result = SelectionResult()

    ###########################################################################

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ):

        data = X.copy() if self.config.copy else X

        #######################################################################
        # Global support mask
        #######################################################################

        active_mask = pd.Series(
            True,
            index=data.columns,
            dtype=bool,
        )

        #######################################################################
        # Execute selectors
        #######################################################################

        for selector in self.selectors:

            selector.fit(data, y)

            selector_mask = selector.get_support()

            ###################################################################
            # Validation
            ###################################################################

            if not selector_mask.index.equals(data.columns):
                raise ValueError(
                    f"{selector.__class__.__name__}: "
                    "support mask index does not match feature columns."
                )

            # Combine masks
            active_mask &= selector_mask

            # Metadata
            self.result.selection_history.append(
                selector.__class__.__name__
            )

            self.result.feature_scores.update(
                selector.feature_scores
            )

            self.result.statistics[
                selector.__class__.__name__
            ] = selector.statistics

            self.result.removal_reasons.update(
                selector.removal_reasons
            )
        #######################################################################
        # Final mask
        #######################################################################

        self.result.support_mask = active_mask.copy()

        self.result.selected_features = (
            active_mask.index[
                active_mask
            ].tolist()
        )

        self.result.removed_features = (
            active_mask.index[
                ~active_mask
            ].tolist()
        )

        return self

    ###########################################################################

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:

        if self.result.support_mask is None:

            raise RuntimeError(
                "FeatureSelectionPipeline has not been fitted."
            )

        return X.loc[
            :,
            self.result.selected_features,
        ]

    ###########################################################################

    def fit_transform(
        self,
        X: pd.DataFrame,
        y=None,
    ) -> pd.DataFrame:

        self.fit(X, y)

        return self.transform(X)

    ###########################################################################

    def get_result(
        self,
    ) -> SelectionResult:

        return self.result

    ###########################################################################

    def report(
        self,
    ) -> dict:

        return {

            "selected_features":
                self.result.selected_features,

            "removed_features":
                self.result.removed_features,

            "selection_history":
                self.result.selection_history,

            "statistics":
                self.result.statistics,

            "feature_scores":
                self.result.feature_scores,

            "removal_reasons":
                self.result.removal_reasons,

            "support_mask":
                self.result.support_mask,
        }

###############################################################################
# Constant Feature Selector
###############################################################################

class ConstantFeatureSelector(BaseFeatureSelector):
    """
    Remove constant (or nearly constant) features.

    A feature is removed when

        variance <= tolerance

    Parameters
    ----------
    tolerance
        Maximum allowed variance.
    """

    def __init__(
        self,
        tolerance: float = 1e-12,
    ):

        super().__init__()

        self.tolerance = tolerance

    ###########################################################################

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ) -> None:

        #######################################################################
        # Compute variance
        #######################################################################

        variances = X.var(
            axis=0,
            skipna=True,
            numeric_only=False,
        )

        #######################################################################
        # Initial mask
        #######################################################################

        support = pd.Series(
            True,
            index=X.columns,
            dtype=bool,
        )

        #######################################################################
        # Evaluate features
        #######################################################################

        for feature in X.columns:

            variance = variances.loc[feature]

            # Treat NaN variance (all NaN or unsupported dtype)
            # as constant.
            if pd.isna(variance):

                support.loc[feature] = False

                self.removal_reasons[feature] = {
                    "selector": self.__class__.__name__,
                    "reason": "Variance is NaN",
                }

                self.feature_scores[feature] = 0.0

                continue

            self.feature_scores[feature] = float(variance)

            if variance <= self.tolerance:

                support.loc[feature] = False

                self.removal_reasons[feature] = {
                    "selector": self.__class__.__name__,
                    "reason": (
                        f"Variance ({variance:.6g}) "
                        f"<= tolerance ({self.tolerance:.6g})"
                    ),
                }

        #######################################################################
        # Save mask
        #######################################################################

        self.support_mask = support

        #######################################################################
        # Statistics
        #######################################################################

        self.statistics = {

            "total_features": len(X.columns),

            "selected_features": int(support.sum()),

            "removed_features": int((~support).sum()),

            "tolerance": self.tolerance,
        }

###############################################################################
# Missing Value Selector
###############################################################################

class MissingValueSelector(BaseFeatureSelector):
    """
    Remove features with excessive missing values.

    A feature is removed when

        missing_ratio > threshold
    """

    def __init__(
        self,
        threshold: float = 0.30,
    ):

        super().__init__()

        if not (0.0 <= threshold <= 1.0):
            raise ValueError(
                "threshold must be between 0 and 1."
            )

        self.threshold = threshold

    ###########################################################################

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ) -> None:

        #######################################################################
        # Missing ratio
        #######################################################################

        missing_ratio = (
            X.isna()
             .mean(axis=0)
             .astype(np.float32)
        )

        #######################################################################
        # Initial support mask
        #######################################################################

        support = pd.Series(
            True,
            index=X.columns,
            dtype=bool,
        )

        #######################################################################
        # Evaluate features
        #######################################################################

        for feature in X.columns:

            ratio = float(
                missing_ratio.loc[feature]
            )

            self.feature_scores[feature] = ratio

            if ratio > self.threshold:

                support.loc[feature] = False

                self.removal_reasons[feature] = {
                    "selector": self.__class__.__name__,
                    "reason": (
                        f"Missing ratio ({ratio:.2%}) "
                        f"> threshold ({self.threshold:.2%})"
                    ),
                }

        #######################################################################
        # Save support mask
        #######################################################################

        self.support_mask = support

        #######################################################################
        # Statistics
        #######################################################################

        removed = int((~support).sum())

        self.statistics = {

            "total_features": len(X.columns),

            "selected_features": int(support.sum()),

            "removed_features": removed,

            "threshold": self.threshold,

            "average_missing_ratio":
                float(missing_ratio.mean()),

            "maximum_missing_ratio":
                float(missing_ratio.max()),
        }

###############################################################################
# Correlation Selector
###############################################################################

class CorrelationSelector(BaseFeatureSelector):
    """
    Remove highly correlated features using Spearman correlation.

    When two features exceed the correlation threshold,
    the lower-quality feature is removed.
    """

    def __init__(
        self,
        threshold: float = 0.95,
    ):

        super().__init__()

        if not (0.0 < threshold < 1.0):
            raise ValueError(
                "threshold must be in (0,1)."
            )

        self.threshold = threshold

    ###########################################################################

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ) -> None:

        #######################################################################
        # Numeric features only
        #######################################################################

        numeric = X.select_dtypes(
            include=np.number,
        )

        #######################################################################
        # Initial support
        #######################################################################

        support = pd.Series(
            True,
            index=X.columns,
            dtype=bool,
        )

        #######################################################################
        # Nothing to do
        #######################################################################

        if numeric.shape[1] <= 1:

            self.support_mask = support

            self.statistics = {
                "total_features": len(X.columns),
                "removed_features": 0,
                "selected_features": len(X.columns),
                "threshold": self.threshold,
            }

            return

        #######################################################################
        # Spearman correlation
        #######################################################################

        corr = (
            numeric.corr(
                method="spearman",
            )
            .abs()
        )

        #######################################################################
        # Feature quality
        #
        # Higher score = better feature
        #######################################################################

        variance = numeric.var(
            ddof=0,
        )

        missing = numeric.isna().mean()

        quality = (

            variance.rank(
                ascending=False,
            )

            +

            missing.rank(
                ascending=True,
            )

        )

        #######################################################################
        # Greedy elimination
        #######################################################################

        columns = corr.columns.tolist()

        removed = set()

        for i in range(len(columns)):

            f1 = columns[i]

            if f1 in removed:
                continue

            for j in range(i + 1, len(columns)):

                f2 = columns[j]

                if f2 in removed:
                    continue

                r = corr.loc[f1, f2]

                self.feature_scores[
                    f"{f1}|{f2}"
                ] = float(r)

                if r <= self.threshold:
                    continue

                ###############################################################
                # Remove lower-quality feature
                ###############################################################

                if quality.loc[f1] >= quality.loc[f2]:

                    loser = f2

                    winner = f1

                else:

                    loser = f1

                    winner = f2

                removed.add(loser)

                support.loc[loser] = False

                self.removal_reasons[loser] = {

                    "selector":
                        self.__class__.__name__,

                    "reason":
                        (
                            f"Highly correlated "
                            f"(ρ={r:.3f}) "
                            f"with '{winner}'"
                        ),
                }

        #######################################################################
        # Save mask
        #######################################################################

        self.support_mask = support

        #######################################################################
        # Statistics
        #######################################################################

        self.statistics = {

            "total_features":
                len(X.columns),

            "numeric_features":
                numeric.shape[1],

            "removed_features":
                len(removed),

            "selected_features":
                int(support.sum()),

            "threshold":
                self.threshold,
        }

###############################################################################
# Mutual Information Selector
###############################################################################

class MutualInformationSelector(BaseFeatureSelector):
    """
    Supervised feature selector based on Mutual Information.

    Features are retained when

        MI >= min_score

    and optionally

        Top-K highest MI features.
    """

    def __init__(
        self,
        task: str = "regression",
        min_score: float = 0.0,
        top_k: int | None = None,
        random_state: int = 42,
    ):

        super().__init__()

        if task not in (
            "regression",
            "classification",
        ):
            raise ValueError(
                "task must be "
                "'regression' or 'classification'."
            )

        self.task = task

        self.min_score = min_score

        self.top_k = top_k

        self.random_state = random_state

    ###########################################################################

    def fit(
        self,
        X: pd.DataFrame,
        y,
    ) -> None:

        if y is None:
            raise ValueError(
                "MutualInformationSelector requires target y."
            )

        #######################################################################
        # Numeric features only
        #######################################################################

        numeric = X.select_dtypes(
            include=np.number,
        )

        support = pd.Series(
            True,
            index=X.columns,
            dtype=bool,
        )

        #######################################################################
        # Compute MI
        #######################################################################

        if self.task == "regression":

            scores = mutual_info_regression(
                numeric,
                y,
                random_state=self.random_state,
            )

        else:

            scores = mutual_info_classif(
                numeric,
                y,
                random_state=self.random_state,
            )

        mi = pd.Series(
            scores,
            index=numeric.columns,
            dtype=np.float32,
        )

        #######################################################################
        # Store scores
        #######################################################################

        self.feature_scores.update(
            mi.to_dict()
        )

        #######################################################################
        # Minimum score filter
        #######################################################################

        for feature, score in mi.items():

            if score < self.min_score:

                support.loc[feature] = False

                self.removal_reasons[feature] = {

                    "selector":
                        self.__class__.__name__,

                    "reason":
                        (
                            f"Mutual information "
                            f"({score:.6f}) "
                            f"< minimum "
                            f"({self.min_score:.6f})"
                        ),
                }

        #######################################################################
        # Top-K filter
        #######################################################################

        if self.top_k is not None:

            ranked = (
                mi.sort_values(
                    ascending=False,
                )
            )

            keep = set(
                ranked.iloc[: self.top_k].index
            )

            for feature in numeric.columns:

                if feature not in keep:

                    support.loc[feature] = False

                    if feature not in self.removal_reasons:

                        self.removal_reasons[feature] = {

                            "selector":
                                self.__class__.__name__,

                            "reason":
                                (
                                    "Outside Top-"
                                    f"{self.top_k}"
                                ),
                        }

        #######################################################################
        # Non-numeric features
        #######################################################################

        for feature in X.columns:

            if feature not in numeric.columns:

                support.loc[feature] = False

                self.feature_scores[feature] = 0.0

                self.removal_reasons[feature] = {

                    "selector":
                        self.__class__.__name__,

                    "reason":
                        "Non-numeric feature",
                }

        #######################################################################
        # Save mask
        #######################################################################

        self.support_mask = support

        #######################################################################
        # Statistics
        #######################################################################

        self.statistics = {

            "task":
                self.task,

            "numeric_features":
                numeric.shape[1],

            "selected_features":
                int(support.sum()),

            "removed_features":
                int((~support).sum()),

            "minimum_score":
                self.min_score,

            "top_k":
                self.top_k,

            "maximum_score":
                float(mi.max()),

            "average_score":
                float(mi.mean()),
        }

###############################################################################
# XGBoost Importance Selector
###############################################################################

class XGBoostImportanceSelector(BaseFeatureSelector):
    """
    Embedded feature selector based on XGBoost feature importance.
    """

    def __init__(
        self,
        task: str = "regression",
        importance_type: str = "gain",
        min_score: float = 0.0,
        top_k: int | None = None,
        random_state: int = 42,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        n_jobs: int = -1,
    ):

        super().__init__()

        self.task = task

        self.importance_type = importance_type

        self.min_score = min_score

        self.top_k = top_k

        self.random_state = random_state

        self.n_estimators = n_estimators

        self.max_depth = max_depth

        self.learning_rate = learning_rate

        self.subsample = subsample

        self.colsample_bytree = colsample_bytree

        self.n_jobs = n_jobs

    ###########################################################################

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:

        if y is None:
            raise ValueError(
                "XGBoostImportanceSelector requires target y."
            )

        #######################################################################
        # Numeric features
        #######################################################################

        numeric = X.select_dtypes(
            include=np.number,
        )

        support = pd.Series(
            True,
            index=X.columns,
            dtype=bool,
        )

        #######################################################################
        # Remove rows containing NaN
        #######################################################################

        valid_rows = (
            numeric.notna().all(axis=1)
        )

        X_train = numeric.loc[valid_rows]

        y_train = pd.Series(y).loc[valid_rows]

        #######################################################################
        # Train model
        #######################################################################

        if self.task == "regression":

            model = XGBRegressor(

                random_state=self.random_state,

                n_estimators=self.n_estimators,

                max_depth=self.max_depth,

                learning_rate=self.learning_rate,

                subsample=self.subsample,

                colsample_bytree=self.colsample_bytree,

                importance_type=self.importance_type,

                n_jobs=self.n_jobs,
            )

        else:

            model = XGBClassifier(

                random_state=self.random_state,

                n_estimators=self.n_estimators,

                max_depth=self.max_depth,

                learning_rate=self.learning_rate,

                subsample=self.subsample,

                colsample_bytree=self.colsample_bytree,

                importance_type=self.importance_type,

                n_jobs=self.n_jobs,
            )

        model.fit(
            X_train,
            y_train,
        )

        #######################################################################
        # Importance
        #######################################################################

        importance = pd.Series(

            model.feature_importances_,

            index=numeric.columns,

            dtype=np.float32,

        )

        self.feature_scores.update(
            importance.to_dict()
        )

        #######################################################################
        # Minimum score
        #######################################################################

        for feature, score in importance.items():

            if score < self.min_score:

                support.loc[feature] = False

                self.removal_reasons[feature] = {

                    "selector":
                        self.__class__.__name__,

                    "reason":
                        (
                            f"Importance ({score:.6f}) "
                            f"< minimum "
                            f"({self.min_score:.6f})"
                        ),
                }

        #######################################################################
        # Top-K
        #######################################################################

        if self.top_k is not None:

            keep = set(

                importance.sort_values(
                    ascending=False,
                ).iloc[: self.top_k].index

            )

            for feature in numeric.columns:

                if feature not in keep:

                    support.loc[feature] = False

                    if feature not in self.removal_reasons:

                        self.removal_reasons[feature] = {

                            "selector":
                                self.__class__.__name__,

                            "reason":
                                (
                                    f"Outside Top-{self.top_k}"
                                ),
                        }

        #######################################################################
        # Non-numeric features
        #######################################################################

        for feature in X.columns:

            if feature not in numeric.columns:

                support.loc[feature] = False

                self.feature_scores[feature] = 0.0

                self.removal_reasons[feature] = {

                    "selector":
                        self.__class__.__name__,

                    "reason":
                        "Non-numeric feature",
                }

        #######################################################################
        # Save support
        #######################################################################

        self.support_mask = support

        #######################################################################
        # Statistics
        #######################################################################

        self.statistics = {

            "task":
                self.task,

            "importance_type":
                self.importance_type,

            "numeric_features":
                numeric.shape[1],

            "selected_features":
                int(support.sum()),

            "removed_features":
                int((~support).sum()),

            "minimum_score":
                self.min_score,

            "top_k":
                self.top_k,

            "maximum_importance":
                float(importance.max()),

            "average_importance":
                float(importance.mean()),
        }

###############################################################################
# SHAP Feature Selector
###############################################################################

class SHAPSelector(BaseFeatureSelector):
    """
    Feature selector based on mean absolute SHAP values.
    """

    def __init__(
        self,
        task: str = "regression",
        min_score: float = 0.0,
        top_k: int | None = None,
        sample_size: int = 10000,
        random_state: int = 42,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        n_jobs: int = -1,
    ):

        super().__init__()

        self.task = task

        self.min_score = min_score

        self.top_k = top_k

        self.sample_size = sample_size

        self.random_state = random_state

        self.n_estimators = n_estimators

        self.max_depth = max_depth

        self.learning_rate = learning_rate

        self.subsample = subsample

        self.colsample_bytree = colsample_bytree

        self.n_jobs = n_jobs

    ###########################################################################

    def fit(
        self,
        X: pd.DataFrame,
        y,
    ) -> None:

        if y is None:
            raise ValueError(
                "SHAPSelector requires target y."
            )

        #######################################################################
        # Numeric features
        #######################################################################

        numeric = X.select_dtypes(
            include=np.number,
        )

        support = pd.Series(
            True,
            index=X.columns,
            dtype=bool,
        )

        #######################################################################
        # Remove NaN rows
        #######################################################################

        valid_rows = numeric.notna().all(axis=1)

        X_train = numeric.loc[valid_rows]

        y_train = pd.Series(y).loc[valid_rows]

        #######################################################################
        # Optional sampling
        #######################################################################

        if len(X_train) > self.sample_size:

            X_train = X_train.sample(
                self.sample_size,
                random_state=self.random_state,
            )

            y_train = y_train.loc[X_train.index]

        #######################################################################
        # Train XGBoost
        #######################################################################

        if self.task == "regression":

            model = XGBRegressor(

                random_state=self.random_state,

                n_estimators=self.n_estimators,

                max_depth=self.max_depth,

                learning_rate=self.learning_rate,

                subsample=self.subsample,

                colsample_bytree=self.colsample_bytree,

                n_jobs=self.n_jobs,
            )

        else:

            model = XGBClassifier(

                random_state=self.random_state,

                n_estimators=self.n_estimators,

                max_depth=self.max_depth,

                learning_rate=self.learning_rate,

                subsample=self.subsample,

                colsample_bytree=self.colsample_bytree,

                n_jobs=self.n_jobs,
            )

        model.fit(
            X_train,
            y_train,
        )

        #######################################################################
        # SHAP values
        #######################################################################

        explainer = shap.TreeExplainer(
            model,
        )

        shap_values = explainer.shap_values(
            X_train,
        )

        #######################################################################
        # Classification compatibility
        #######################################################################

        if isinstance(shap_values, list):

            shap_values = shap_values[1]

        #######################################################################
        # Global importance
        #######################################################################

        importance = pd.Series(

            np.abs(shap_values).mean(axis=0),

            index=X_train.columns,

            dtype=np.float32,

        )

        self.feature_scores.update(
            importance.to_dict()
        )

        #######################################################################
        # Minimum score
        #######################################################################

        for feature, score in importance.items():

            if score < self.min_score:

                support.loc[feature] = False

                self.removal_reasons[feature] = {

                    "selector":
                        self.__class__.__name__,

                    "reason":
                        (
                            f"SHAP ({score:.6f}) "
                            f"< minimum "
                            f"({self.min_score:.6f})"
                        ),
                }

        #######################################################################
        # Top-K
        #######################################################################

        if self.top_k is not None:

            keep = set(

                importance
                .sort_values(
                    ascending=False,
                )
                .iloc[: self.top_k]
                .index

            )

            for feature in importance.index:

                if feature not in keep:

                    support.loc[feature] = False

                    if feature not in self.removal_reasons:

                        self.removal_reasons[feature] = {

                            "selector":
                                self.__class__.__name__,

                            "reason":
                                (
                                    f"Outside Top-{self.top_k}"
                                ),
                        }

        #######################################################################
        # Non-numeric features
        #######################################################################

        for feature in X.columns:

            if feature not in importance.index:

                support.loc[feature] = False

                self.feature_scores[feature] = 0.0

                self.removal_reasons[feature] = {

                    "selector":
                        self.__class__.__name__,

                    "reason":
                        "Non-numeric feature",
                }

        #######################################################################
        # Save support
        #######################################################################

        self.support_mask = support

        #######################################################################
        # Statistics
        #######################################################################

        self.statistics = {

            "task":
                self.task,

            "sample_size":
                len(X_train),

            "numeric_features":
                numeric.shape[1],

            "selected_features":
                int(support.sum()),

            "removed_features":
                int((~support).sum()),

            "minimum_score":
                self.min_score,

            "top_k":
                self.top_k,

            "maximum_shap":
                float(importance.max()),

            "average_shap":
                float(importance.mean()),
        }

###############################################################################
# Ensemble Feature Selector
###############################################################################

class EnsembleFeatureSelector(BaseFeatureSelector):
    """
    Ensemble feature selector.

    Combines the normalized scores produced by multiple supervised
    feature selectors into a single consensus score.

    Supported selectors
    -------------------
    - MutualInformationSelector
    - XGBoostImportanceSelector
    - SHAPSelector
    """

    def __init__(
        self,
        weights: dict[str, float],
        min_score: float = 0.30,
        top_k: int | None = None,
    ):

        super().__init__()

        self.weights = weights

        self.min_score = min_score

        self.top_k = top_k

    @staticmethod
    def _normalize_scores(
        scores: dict[str, float],
        features: pd.Index,
    ) -> pd.Series:
        """
        Normalize feature scores into [0,1].
        """

        series = pd.Series(
            0.0,
            index=features,
            dtype=np.float32,
        )

        for feature, value in scores.items():

            if feature in series.index:

                series.loc[feature] = float(value)

        minimum = float(series.min())

        maximum = float(series.max())

        if maximum == minimum:

            return pd.Series(
                1.0,
                index=series.index,
                dtype=np.float32,
            )

        return (
            (series - minimum)
            /
            (maximum - minimum)
        ).astype(np.float32)

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
        previous_selectors: dict[str, BaseFeatureSelector] | None = None,
    ) -> None:
        if previous_selectors is None:

            raise ValueError(
                "previous_selectors cannot be None."
            )

        #######################################################################
        # Required selectors
        #######################################################################

        mi_selector = previous_selectors[
            "MutualInformationSelector"
        ]

        xgb_selector = previous_selectors[
            "XGBoostImportanceSelector"
        ]

        shap_selector = previous_selectors[
            "SHAPSelector"
        ]

        #######################################################################
        # Normalize scores
        #######################################################################

        mi_scores = self._normalize_scores(
            mi_selector.feature_scores,
            X.columns,
        )

        xgb_scores = self._normalize_scores(
            xgb_selector.feature_scores,
            X.columns,
        )

        shap_scores = self._normalize_scores(
            shap_selector.feature_scores,
            X.columns,
        )

        #######################################################################
        # Ensemble score
        #######################################################################

        ensemble_score = (

            self.weights["mutual_information"]
            * mi_scores
            +
            self.weights["xgboost"]
            * xgb_scores
            +
            self.weights["shap"]
            * shap_scores
        )

        #######################################################################
        # Save feature scores
        #######################################################################

        self.feature_scores = (
            ensemble_score.to_dict()
        )

        #######################################################################
        # Initial support mask
        #######################################################################

        support = pd.Series(
            True,
            index=X.columns,
            dtype=bool,
        )

        #######################################################################
        # Minimum score threshold
        #######################################################################

        for feature, score in ensemble_score.items():
            if score < self.min_score:
                support.loc[feature] = False
                self.removal_reasons[feature] = {
                    "selector": self.__class__.__name__,
                    "reason":
                        (
                            f"Ensemble score "
                            f"({score:.4f}) "
                            f"< "
                            f"{self.min_score:.4f}"
                        ),
                }

        #######################################################################
        # Top-K
        #######################################################################

        if self.top_k is not None:
            keep = set(
                ensemble_score
                .sort_values(
                    ascending=False,
                )
                .iloc[: self.top_k]
                .index
            )
            for feature in X.columns:
                if feature not in keep:
                    support.loc[feature] = False
                    if feature not in self.removal_reasons:
                        self.removal_reasons[feature] = {
                            "selector": self.__class__.__name__,
                            "reason": f"Outside Top-{self.top_k}",
                        }

        #######################################################################
        # Save support mask
        #######################################################################

        self.support_mask = support

        #######################################################################
        # Statistics
        #######################################################################
        self.statistics = {
            "selected_features": int(support.sum()),
            "removed_features": int((~support).sum()),
            "minimum_score": self.min_score,
            "top_k": self.top_k,
            "maximum_score": float(ensemble_score.max()),
            "minimum_score_observed": float(ensemble_score.min()),
            "average_score": float(ensemble_score.mean()),
        }

