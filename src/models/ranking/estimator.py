"""Date-grouped XGBoost ranker adapter for Stage B."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import xgboost as xgb

from src.core.cache import fingerprint
from src.core.exceptions import ModelTrainingError

from ..contracts import ModelFamily, ModelIdentity, ModelStage
from ..estimators import EstimatorFitReport, XGBoostEstimatorAdapter


class XGBoostNDCGRankerAdapter(XGBoostEstimatorAdapter):
    """Fit ``rank:ndcg`` with aligned contiguous daily query IDs."""

    def __init__(
        self,
        model_key: ModelIdentity,
        parameters: Mapping[str, object],
    ) -> None:
        if (
            model_key.stage is not ModelStage.STAGE_B
            or model_key.family is not ModelFamily.RANKING
        ):
            raise ValueError("NDCG rankers require a Stage B ranking key.")
        if parameters.get("objective") != "rank:ndcg":
            raise ValueError("Ranking objective must be rank:ndcg.")
        metric = parameters.get("eval_metric")
        if not isinstance(metric, str) or not metric.startswith("ndcg@"):
            raise ValueError("Ranking evaluation metric must be ndcg@K.")
        if not isinstance(parameters.get("ndcg_exp_gain"), bool):
            raise ValueError("Ranking parameters must declare boolean ndcg_exp_gain.")
        super().__init__(model_key, parameters)
        self._fit_qid: pd.Series | None = None
        self._validation_qid: pd.Series | None = None
        self._fit_group_weight: np.ndarray | None = None
        self._validation_group_weight: np.ndarray | None = None

    @classmethod
    def estimator_class(cls) -> type[xgb.XGBModel]:
        return xgb.XGBRanker

    def fit_with_groups(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        qid: pd.Series,
        X_validation: pd.DataFrame,
        y_validation: pd.Series,
        validation_qid: pd.Series,
        sample_weight: pd.Series | None = None,
        validation_weight: pd.Series | None = None,
    ) -> XGBoostNDCGRankerAdapter:
        """Fit once after validating query contiguity and query-level weights."""
        train_qid = self._validated_qid(qid, X.index, partition="training")
        valid_qid = self._validated_qid(
            validation_qid,
            X_validation.index,
            partition="validation",
        )
        qid_fingerprints = (fingerprint(train_qid), fingerprint(valid_qid))
        fit_group_weight = self._group_weights(
            sample_weight,
            train_qid,
            partition="training",
        )
        validation_group_weight = self._group_weights(
            validation_weight,
            valid_qid,
            partition="validation",
        )
        self._fit_qid = train_qid
        self._validation_qid = valid_qid
        self._fit_group_weight = fit_group_weight
        self._validation_group_weight = validation_group_weight
        try:
            super().fit_with_validation(
                X,
                y,
                X_validation=X_validation,
                y_validation=y_validation,
                sample_weight=sample_weight,
                validation_weight=validation_weight,
            )
            if (
                fingerprint(train_qid) != qid_fingerprints[0]
                or fingerprint(valid_qid) != qid_fingerprints[1]
            ):
                raise ModelTrainingError("XGBoost ranking mutated query IDs.")
            self._bind_qid_fingerprints(*qid_fingerprints)
            return self
        finally:
            self._fit_qid = None
            self._validation_qid = None
            self._fit_group_weight = None
            self._validation_group_weight = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        sample_weight: pd.Series | None = None,
    ) -> XGBoostNDCGRankerAdapter:
        raise ModelTrainingError(
            "Ranking fit requires explicit train and validation qids."
        )

    def fit_production(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        qid: pd.Series,
        sample_weight: pd.Series | None = None,
    ) -> XGBoostNDCGRankerAdapter:
        """Fit all mature groups with fixed rounds and no validation holdout."""
        train_qid = self._validated_qid(qid, X.index, partition="training")
        qid_fingerprint = fingerprint(train_qid)
        self._fit_qid = train_qid
        self._fit_group_weight = self._group_weights(
            sample_weight,
            train_qid,
            partition="training",
        )
        try:
            super().fit_with_validation(X, y, sample_weight=sample_weight)
            if fingerprint(train_qid) != qid_fingerprint:
                raise ModelTrainingError("XGBoost ranking mutated query IDs.")
            self._bind_qid_fingerprints(qid_fingerprint, None)
            return self
        finally:
            self._fit_qid = None
            self._fit_group_weight = None

    def _fit_estimator(
        self,
        estimator: xgb.XGBModel,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        sample_weight: pd.Series | None,
        validation: tuple[pd.DataFrame, pd.Series, pd.Series | None] | None,
    ) -> None:
        if (
            not isinstance(estimator, xgb.XGBRanker)
            or self._fit_qid is None
        ):
            raise ModelTrainingError("Ranking fit context is incomplete.")
        kwargs: dict[str, object] = {
            "qid": self._fit_qid.to_numpy(dtype=np.int64, copy=False),
            "verbose": False,
        }
        if validation is not None:
            if self._validation_qid is None:
                raise ModelTrainingError("Ranking validation qid is missing.")
            X_validation, y_validation, _validation_row_weight = validation
            kwargs["eval_set"] = [(X_validation, y_validation)]
            kwargs["eval_qid"] = [
                self._validation_qid.to_numpy(dtype=np.int64, copy=False)
            ]
        if self._fit_group_weight is not None:
            kwargs["sample_weight"] = self._fit_group_weight
        if self._validation_group_weight is not None:
            kwargs["sample_weight_eval_set"] = [self._validation_group_weight]
        estimator.fit(X, y, **kwargs)

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        score = self.predict(X)
        if score.shape != (len(X),):
            raise ModelTrainingError(
                "Ranking prediction must contain one score per row."
            )
        return score

    @staticmethod
    def _validated_qid(
        value: pd.Series,
        index: pd.Index,
        *,
        partition: str,
    ) -> pd.Series:
        if not isinstance(value, pd.Series):
            raise TypeError(f"{partition} qid must be a pandas Series.")
        if not value.index.equals(index) or len(value) != len(index):
            raise ValueError(f"{partition} qid must align exactly with features.")
        if value.isna().any():
            raise ValueError(f"{partition} qid cannot contain missing values.")
        try:
            numeric = value.to_numpy(dtype=np.int64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{partition} qid must contain integers.") from error
        if not np.array_equal(numeric, value.to_numpy()) or (numeric < 0).any():
            raise ValueError(f"{partition} qid must contain non-negative integers.")
        unique, first, counts = np.unique(
            numeric,
            return_index=True,
            return_counts=True,
        )
        if (
            not np.array_equal(unique, np.arange(len(unique), dtype=np.int64))
            or not np.array_equal(first, np.cumsum(np.r_[0, counts[:-1]]))
            or (counts < 2).any()
        ):
            raise ValueError(
                f"{partition} qids must be contiguous, ordered, and contain at least two rows."
            )
        return pd.Series(numeric, index=index, name="qid", dtype="int64")

    @staticmethod
    def _group_weights(
        row_weight: pd.Series | None,
        qid: pd.Series,
        *,
        partition: str,
    ) -> np.ndarray | None:
        if row_weight is None:
            return None
        if not isinstance(row_weight, pd.Series) or not row_weight.index.equals(
            qid.index
        ):
            raise ValueError(f"{partition} row weights must align with qids.")
        frame = pd.DataFrame({"qid": qid, "weight": row_weight.astype(float)})
        ranges = frame.groupby("qid", sort=False)["weight"].agg(["min", "max", "first"])
        if not np.allclose(
            ranges["min"].to_numpy(),
            ranges["max"].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                f"{partition} recency weights must be constant within each ranking query."
            )
        weights = ranges["first"].to_numpy(dtype=np.float64)
        if (
            not np.isfinite(weights).all()
            or (weights < 0.0).any()
            or not (weights > 0.0).any()
        ):
            raise ValueError(f"{partition} query weights are invalid.")
        return weights

    def _bind_qid_fingerprints(
        self,
        training_qid_fingerprint: str,
        validation_qid_fingerprint: str | None,
    ) -> None:
        report: EstimatorFitReport | None = getattr(self, "last_fit_report", None)
        if report is None:
            raise ModelTrainingError("Ranking fit produced no report.")
        training = fingerprint(
            {
                "base": report.training_fingerprint,
                "qid": training_qid_fingerprint,
            }
        )
        validation = (
            fingerprint(
                {
                    "base": report.validation_fingerprint,
                    "qid": validation_qid_fingerprint,
                }
            )
            if validation_qid_fingerprint is not None
            else None
        )
        self._training_fingerprint = training
        self.last_fit_report = EstimatorFitReport(
            training_rows=report.training_rows,
            validation_rows=report.validation_rows,
            feature_count=report.feature_count,
            training_fingerprint=training,
            validation_fingerprint=validation,
            best_iteration=report.best_iteration,
        )
