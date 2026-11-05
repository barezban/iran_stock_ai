"""Joint multi-quantile XGBoost estimator with crossing correction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self

import numpy as np
import pandas as pd
import xgboost as xgb

from ..configuration import QuantileCrossingPolicy
from ..contracts import ModelFamily, ModelIdentity, ModelStage
from ..estimators import XGBoostEstimatorAdapter
from .contracts import JointQuantilePrediction, quantile_label


class JointQuantileXGBoostAdapter(XGBoostEstimatorAdapter):
    """One native XGBoost regressor that predicts every configured quantile."""

    def __init__(
        self,
        model_key: ModelIdentity,
        parameters: Mapping[str, object],
        *,
        crossing_policy: QuantileCrossingPolicy = "report_and_project",
    ) -> None:
        if (
            model_key.stage is not ModelStage.STAGE_A
            or model_key.family is not ModelFamily.QUANTILE
        ):
            raise ValueError("Joint quantile adapters require a Stage A quantile key.")
        if crossing_policy not in ("report", "report_and_project"):
            raise ValueError("crossing_policy is unsupported.")
        if parameters.get("objective") != "reg:quantileerror":
            raise ValueError("Joint quantile objective must be reg:quantileerror.")
        try:
            alpha = tuple(float(value) for value in parameters["quantile_alpha"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "quantile_alpha must contain the model-key quantiles."
            ) from error
        if alpha != model_key.quantiles:
            raise ValueError("quantile_alpha must exactly equal model-key quantiles.")
        self.crossing_policy = crossing_policy
        super().__init__(model_key, parameters)

    @classmethod
    def estimator_class(cls) -> type[xgb.XGBModel]:
        return xgb.XGBRegressor

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return validated, optionally projected quantiles as an ndarray."""
        return self.predict_quantiles(X).values.to_numpy(copy=True)

    def predict_quantiles(self, X: pd.DataFrame) -> JointQuantilePrediction:
        """Return aligned labeled quantiles and pre-correction crossing diagnostics."""
        raw = super().predict(X)
        expected_shape = (len(X), len(self.model_key.quantiles))
        if raw.shape != expected_shape:
            raise ValueError(
                "Joint quantile prediction shape must be rows by configured quantiles."
            )
        # The prediction contract recomputes diagnostics in float64. Subtract
        # there too: float32 subtraction can differ by more than its 1e-12
        # tolerance even though both calculations use identical raw values.
        # Leave raw itself untouched for lossless prediction provenance.
        differences = np.diff(np.asarray(raw, dtype=np.float64), axis=1)
        crossings = differences < 0.0
        crossing_rows = int(crossings.any(axis=1).sum())
        maximum_violation = float(np.maximum(-differences, 0.0).max(initial=0.0))
        projected = self.crossing_policy == "report_and_project"
        values = self._project_rows(raw) if projected and crossing_rows else raw.copy()
        frame = pd.DataFrame(
            values,
            index=X.index.copy(),
            columns=tuple(quantile_label(value) for value in self.model_key.quantiles),
        )
        raw_frame = pd.DataFrame(
            raw.copy(),
            index=X.index.copy(),
            columns=frame.columns.copy(),
        )
        return JointQuantilePrediction(
            values=frame,
            raw_values=raw_frame,
            quantiles=self.model_key.quantiles,
            raw_crossing_rows=crossing_rows,
            maximum_raw_violation=maximum_violation,
            projected=projected,
        )

    def _adapter_state(self) -> Mapping[str, object]:
        return {"crossing_policy": self.crossing_policy}

    @classmethod
    def _from_persisted_metadata(
        cls,
        key: ModelIdentity,
        parameters: Mapping[str, object],
        adapter_state: object,
    ) -> Self:
        if not isinstance(adapter_state, Mapping) or set(adapter_state) != {
            "crossing_policy"
        }:
            raise ValueError("Joint quantile adapter state is invalid.")
        return cls(
            key,
            parameters,
            crossing_policy=str(adapter_state["crossing_policy"]),  # type: ignore[arg-type]
        )

    @staticmethod
    def _project_rows(values: np.ndarray) -> np.ndarray:
        """Project each row onto the non-decreasing cone using equal-weight PAVA."""
        projected = np.empty_like(values, dtype=np.float64)
        for row_index, row in enumerate(values):
            levels: list[float] = []
            weights: list[int] = []
            for raw_value in row:
                levels.append(float(raw_value))
                weights.append(1)
                while len(levels) >= 2 and levels[-2] > levels[-1]:
                    total_weight = weights[-2] + weights[-1]
                    pooled = (
                        levels[-2] * weights[-2] + levels[-1] * weights[-1]
                    ) / total_weight
                    levels[-2:] = [pooled]
                    weights[-2:] = [total_weight]
            projected[row_index] = np.repeat(levels, weights)
        return projected
