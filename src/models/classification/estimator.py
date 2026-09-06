"""Native XGBoost binary-probability adapter for Stage A classifiers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import xgboost as xgb

from ..contracts import ModelFamily, ModelIdentity, ModelStage
from ..estimators import XGBoostEstimatorAdapter


class BinaryXGBoostClassifierAdapter(XGBoostEstimatorAdapter):
    """Predict the positive-class probability instead of hard class labels."""

    def __init__(
        self,
        model_key: ModelIdentity,
        parameters: Mapping[str, object],
    ) -> None:
        if (
            model_key.stage is not ModelStage.STAGE_A
            or model_key.family is not ModelFamily.CLASSIFICATION
        ):
            raise ValueError("Binary classifiers require a Stage A classification key.")
        if parameters.get("objective") != "binary:logistic":
            raise ValueError("Binary classifier objective must be binary:logistic.")
        if parameters.get("eval_metric") != "logloss":
            raise ValueError("Binary classifier evaluation metric must be logloss.")
        super().__init__(model_key, parameters)

    @classmethod
    def estimator_class(cls) -> type[xgb.XGBModel]:
        return xgb.XGBClassifier

    def _predict_estimator(
        self,
        estimator: xgb.XGBModel,
        X: pd.DataFrame,
    ) -> object:
        probabilities = np.asarray(estimator.predict_proba(X))
        if probabilities.shape != (len(X), 2):
            raise ValueError("Binary XGBoost predict_proba must return two columns.")
        return probabilities[:, 1]

    def predict_probability(self, X: pd.DataFrame) -> np.ndarray:
        """Return a copied, finite positive-class probability vector."""
        probability = self.predict(X)
        if (
            probability.shape != (len(X),)
            or ((probability < 0.0) | (probability > 1.0)).any()
        ):
            raise ValueError("Binary probabilities must lie in [0, 1].")
        return probability
