"""Target-independent feature filtering fitted on training-period rows only."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd

from ..feature_selector import (
    BaseFeatureSelector,
    ConstantFeatureSelector,
    CorrelationSelector,
    MissingValueSelector,
    SelectionFitContext,
    SelectionResult,
    FeatureSelectionPipeline,
)


UNSUPERVISED_SELECTOR_KEYS = frozenset(
    {"missing", "duplicate", "constant", "low_variance", "correlation"}
)


def _non_negative(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not np.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return normalized


@dataclass(frozen=True, slots=True)
class UnsupervisedFeatureSelectionConfig:
    """Configuration containing only target-independent selection policies."""

    copy: bool = True
    verbose: bool = True
    selector_order: tuple[str, ...] = (
        "missing",
        "duplicate",
        "constant",
        "low_variance",
        "correlation",
    )
    missing_ratio_threshold: float = 0.30
    constant_variance_tolerance: float = 0.0
    low_variance_threshold: float = 1e-12
    correlation_threshold: float = 0.95
    correlation_max_rows: int | None = 5_000
    correlation_block_size: int = 128

    def __post_init__(self) -> None:
        if not isinstance(self.copy, bool) or not isinstance(self.verbose, bool):
            raise TypeError("copy and verbose must be boolean.")
        order = tuple(str(value).strip().lower() for value in self.selector_order)
        if not order or any(not value for value in order):
            raise ValueError("selector_order cannot be empty.")
        unknown = sorted(set(order).difference(UNSUPERVISED_SELECTOR_KEYS))
        if unknown:
            raise ValueError(f"Unsupported unsupervised selectors: {unknown}.")
        if len(set(order)) != len(order):
            raise ValueError("selector_order cannot contain duplicates.")
        object.__setattr__(self, "selector_order", order)
        if not 0.0 <= self.missing_ratio_threshold <= 1.0:
            raise ValueError("missing_ratio_threshold must be in [0, 1].")
        object.__setattr__(
            self,
            "constant_variance_tolerance",
            _non_negative(
                "constant_variance_tolerance", self.constant_variance_tolerance
            ),
        )
        object.__setattr__(
            self,
            "low_variance_threshold",
            _non_negative("low_variance_threshold", self.low_variance_threshold),
        )
        if self.low_variance_threshold < self.constant_variance_tolerance:
            raise ValueError(
                "low_variance_threshold cannot be below constant_variance_tolerance."
            )
        if not 0.0 < self.correlation_threshold < 1.0:
            raise ValueError("correlation_threshold must be in (0, 1).")
        if self.correlation_max_rows is not None and (
            not isinstance(self.correlation_max_rows, int)
            or isinstance(self.correlation_max_rows, bool)
            or self.correlation_max_rows <= 0
        ):
            raise ValueError("correlation_max_rows must be positive or None.")
        if (
            not isinstance(self.correlation_block_size, int)
            or isinstance(self.correlation_block_size, bool)
            or self.correlation_block_size <= 0
        ):
            raise ValueError("correlation_block_size must be positive.")


class DuplicateFeatureSelector(BaseFeatureSelector):
    """Remove exact duplicate columns while retaining the first occurrence."""

    selector_key = "duplicate"

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        del y
        self._start_fit(X)
        support = pd.Series(True, index=X.columns, dtype=bool)
        reasons: dict[str, dict[str, Any]] = {}
        signatures: dict[tuple[int, int], list[str]] = {}
        for feature in X.columns:
            hashes = pd.util.hash_pandas_object(X[feature], index=False)
            signature = (len(hashes), int(hashes.sum()))
            duplicate_of: str | None = None
            for candidate in signatures.get(signature, []):
                if X[feature].equals(X[candidate]):
                    duplicate_of = candidate
                    break
            if duplicate_of is None:
                signatures.setdefault(signature, []).append(str(feature))
            else:
                support.loc[feature] = False
                reasons[str(feature)] = {
                    "selector": type(self).__name__,
                    "reason": f"Exact duplicate of {duplicate_of!r}",
                    "duplicate_of": duplicate_of,
                }
        self._finish_fit(
            support,
            scores={name: float(support.loc[name]) for name in X.columns},
            reasons=reasons,
            statistics={
                "total_features": len(X.columns),
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
            },
        )
        return self


class LowVarianceFeatureSelector(BaseFeatureSelector):
    """Remove numeric columns whose population variance is too small."""

    selector_key = "low_variance"

    def __init__(self, threshold: float = 1e-12) -> None:
        super().__init__()
        self.threshold = _non_negative("threshold", threshold)

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        del y
        self._start_fit(X)
        numeric = X.select_dtypes(include=np.number).astype(np.float64)
        variances = numeric.var(axis=0, skipna=True, ddof=0)
        support = pd.Series(False, index=X.columns, dtype=bool)
        reasons: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = {}
        for feature in X.columns:
            variance = variances.get(feature, np.nan)
            score = float(variance) if pd.notna(variance) else 0.0
            keep = pd.notna(variance) and score > self.threshold
            support.loc[feature] = bool(keep)
            scores[str(feature)] = score
            if not keep:
                reasons[str(feature)] = {
                    "selector": type(self).__name__,
                    "reason": (
                        "Non-numeric or undefined variance"
                        if pd.isna(variance)
                        else f"Variance ({score:.6g}) <= threshold ({self.threshold:.6g})"
                    ),
                }
        self._finish_fit(
            support,
            scores=scores,
            reasons=reasons,
            statistics={
                "total_features": len(X.columns),
                "selected_features": int(support.sum()),
                "removed_features": int((~support).sum()),
                "threshold": self.threshold,
            },
        )
        return self


class UnsupervisedFeatureSelectionPipeline:
    """Sequentially fit target-independent filters on training-period rows."""

    def __init__(
        self,
        config: UnsupervisedFeatureSelectionConfig | None = None,
    ) -> None:
        self.config = config or UnsupervisedFeatureSelectionConfig()
        if not isinstance(self.config, UnsupervisedFeatureSelectionConfig):
            raise TypeError("config must be UnsupervisedFeatureSelectionConfig.")
        self.selectors = self._build_selectors()
        self.result = SelectionResult()
        self._training_columns: tuple[str, ...] | None = None
        self._is_fitted = False

    def _build_selectors(self) -> list[BaseFeatureSelector]:
        config = self.config
        factories = {
            "missing": lambda: MissingValueSelector(config.missing_ratio_threshold),
            "duplicate": DuplicateFeatureSelector,
            "constant": lambda: ConstantFeatureSelector(
                config.constant_variance_tolerance
            ),
            "low_variance": lambda: LowVarianceFeatureSelector(
                config.low_variance_threshold
            ),
            "correlation": lambda: CorrelationSelector(
                config.correlation_threshold,
                max_rows=config.correlation_max_rows,
                block_size=config.correlation_block_size,
            ),
        }
        return [factories[name]() for name in config.selector_order]

    def fit(
        self,
        X: pd.DataFrame,
        *,
        fit_context: SelectionFitContext,
    ) -> Self:
        BaseFeatureSelector._validate_frame(X)
        if not isinstance(fit_context, SelectionFitContext):
            raise TypeError("fit_context must be SelectionFitContext.")
        if fit_context.partition != "train":
            raise ValueError("Unsupervised selection may only fit training rows.")
        data = X.copy(deep=True) if self.config.copy else X
        active = pd.Series(True, index=data.columns, dtype=bool)
        result = SelectionResult()
        for selector in self.selectors:
            candidates = data.columns[active]
            if candidates.empty:
                raise ValueError("Unsupervised selection removed every feature.")
            selector.fit(data.loc[:, candidates])
            local = selector.get_support()
            active.loc[candidates] = local
            result.removal_reasons.update(selector.removal_reasons)
            result.selector_scores[selector.selector_key] = selector.get_feature_scores()
            result.feature_scores.update(selector.feature_scores)
            result.statistics[type(selector).__name__] = selector.get_statistics()
            result.selection_history.append(type(selector).__name__)
        if not active.any():
            raise ValueError("Unsupervised selection removed every feature.")
        result.support_mask = active.copy()
        result.selected_features = [str(name) for name in data.columns[active]]
        result.removed_features = [str(name) for name in data.columns[~active]]
        result.training_provenance = FeatureSelectionPipeline._provenance(
            data, None, fit_context
        )
        self.result = result
        self._training_columns = tuple(data.columns)
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("UnsupervisedFeatureSelectionPipeline is not fitted.")
        BaseFeatureSelector._validate_frame(X)
        if tuple(X.columns) != self._training_columns:
            raise ValueError("Transform schema differs from the fitted schema.")
        return X.loc[:, self.result.selected_features].copy()

    def get_result(self) -> SelectionResult:
        if not self._is_fitted:
            raise RuntimeError("UnsupervisedFeatureSelectionPipeline is not fitted.")
        return deepcopy(self.result)
