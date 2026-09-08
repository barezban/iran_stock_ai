"""Neutral configuration and contracts for walk-forward validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.core.cache import fingerprint
from src.core.dataset import FoldBoundaries

from config.constants import (
    FORECAST_HORIZONS,
    TEST_YEARS,
    TRAIN_YEARS,
    VALIDATION_YEARS,
)

if TYPE_CHECKING:
    from config.settings import Settings


def _positive_integer(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _nonnegative_integer(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} cannot be negative.")
    return value


def _positive_float(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return normalized


@dataclass(frozen=True, slots=True)
class DatasetBuilderConfig:
    """Policies shared by joining, splitting, leakage, and ranking stages.

    Year boundaries are interpreted by the future splitter as calendar
    offsets and then snapped to observed market trading sessions. Training is
    always expanding: its first date remains fixed while its end advances by
    ``step_years`` for each fold.

    Purging labels whose ``LabelEndDate`` reaches the next split is mandatory
    and therefore intentionally not exposed as a switch.
    """

    horizons: tuple[int, ...] = FORECAST_HORIZONS
    initial_train_years: int = TRAIN_YEARS
    validation_years: int = VALIDATION_YEARS
    test_years: int = TEST_YEARS
    step_years: int = TEST_YEARS
    embargo_sessions: int = 0
    minimum_ranking_group_size: int = 2
    recency_half_life_years: float | None = 3.0
    feature_columns: tuple[str, ...] | None = None
    drop_rows_with_missing_features: bool = False
    require_all_feature_symbols: bool = True
    require_complete_feature_coverage: bool = True
    allow_partial_final_test: bool = False
    max_folds: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.horizons, (str, bytes)):
            raise TypeError("horizons must be a tuple of integers.")
        try:
            horizons = tuple(self.horizons)
        except TypeError as error:
            raise TypeError("horizons must be an iterable of integers.") from error
        if not horizons:
            raise ValueError("horizons cannot be empty.")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in horizons):
            raise TypeError("horizons must contain integers.")
        if any(value <= 0 for value in horizons):
            raise ValueError("horizons must contain positive values.")
        if tuple(sorted(set(horizons))) != horizons:
            raise ValueError("horizons must be unique and strictly increasing.")
        object.__setattr__(self, "horizons", horizons)

        for name in (
            "initial_train_years",
            "validation_years",
            "test_years",
            "step_years",
            "minimum_ranking_group_size",
        ):
            object.__setattr__(self, name, _positive_integer(name, getattr(self, name)))
        object.__setattr__(
            self,
            "embargo_sessions",
            _nonnegative_integer("embargo_sessions", self.embargo_sessions),
        )
        if self.minimum_ranking_group_size < 2:
            raise ValueError("minimum_ranking_group_size must be at least 2.")
        if self.recency_half_life_years is not None:
            object.__setattr__(
                self,
                "recency_half_life_years",
                _positive_float(
                    "recency_half_life_years",
                    self.recency_half_life_years,
                ),
            )

        if self.feature_columns is not None:
            if isinstance(self.feature_columns, (str, bytes)):
                raise TypeError("feature_columns must be a tuple of names or None.")
            columns = tuple(self.feature_columns)
            if not columns:
                raise ValueError("feature_columns cannot be empty when provided.")
            if any(not isinstance(name, str) or not name.strip() for name in columns):
                raise ValueError("feature_columns must contain non-blank strings.")
            normalized = tuple(name.strip() for name in columns)
            if len(set(normalized)) != len(normalized):
                raise ValueError("feature_columns cannot contain duplicates.")
            forbidden = [
                name
                for name in normalized
                if name.startswith("Target_")
                or name in {"EntryDate", "EntryPrice", "LabelEndDate", "LabelAvailable"}
            ]
            if forbidden:
                raise ValueError(
                    f"feature_columns contains target or label-audit fields: {forbidden}."
                )
            object.__setattr__(self, "feature_columns", normalized)

        for name in (
            "drop_rows_with_missing_features",
            "require_all_feature_symbols",
            "require_complete_feature_coverage",
            "allow_partial_final_test",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        if self.max_folds is not None:
            object.__setattr__(
                self,
                "max_folds",
                _positive_integer("max_folds", self.max_folds),
            )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        **overrides: Any,
    ) -> DatasetBuilderConfig:
        """Build configuration from validated application window settings."""
        from config.settings import Settings

        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        protected = {
            "horizons",
            "initial_train_years",
            "validation_years",
            "test_years",
        }
        overlap = sorted(protected.intersection(overrides))
        if overlap:
            raise TypeError(
                f"Settings-derived fields cannot be overridden: {overlap}."
            )
        step_years = overrides.pop("step_years", settings.test_years)
        return cls(
            horizons=settings.forecast_horizons,
            initial_train_years=settings.train_years,
            validation_years=settings.validation_years,
            test_years=settings.test_years,
            step_years=step_years,
            **overrides,
        )

    @property
    def purge_overlapping_labels(self) -> bool:
        """Document the non-optional label-overlap purge invariant."""
        return True

    @property
    def recency_weighting_enabled(self) -> bool:
        """Return whether training rows receive exponential recency weights."""
        return self.recency_half_life_years is not None


def _validated_dates(name: str, value: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if not isinstance(value, pd.DatetimeIndex):
        raise TypeError(f"{name} must be a pandas DatetimeIndex.")
    dates = value.copy()
    if dates.empty:
        raise ValueError(f"{name} cannot be empty.")
    if dates.hasnans or not dates.is_unique:
        raise ValueError(f"{name} must contain unique, non-missing dates.")
    if dates.tz is not None:
        raise ValueError(f"{name} must be timezone-naive.")
    if not dates.equals(dates.normalize()):
        raise ValueError(f"{name} must contain normalized daily dates.")
    if not dates.is_monotonic_increasing:
        raise ValueError(f"{name} must be strictly increasing.")
    return dates


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Observed trading-session membership for one horizon-specific fold."""

    fold_id: int
    horizon: int
    train_dates: pd.DatetimeIndex = field(repr=False)
    validation_dates: pd.DatetimeIndex = field(repr=False)
    test_dates: pd.DatetimeIndex = field(repr=False)
    embargo_sessions: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.fold_id, int) or isinstance(self.fold_id, bool):
            raise TypeError("fold_id must be an integer.")
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if not isinstance(self.embargo_sessions, int) or isinstance(
            self.embargo_sessions, bool
        ):
            raise TypeError("embargo_sessions must be an integer.")
        if self.embargo_sessions < 0:
            raise ValueError("embargo_sessions cannot be negative.")

        train = _validated_dates("train_dates", self.train_dates)
        validation = _validated_dates("validation_dates", self.validation_dates)
        test = _validated_dates("test_dates", self.test_dates)
        if not train[-1] < validation[0]:
            raise ValueError("Training dates must precede validation dates.")
        if not validation[-1] < test[0]:
            raise ValueError("Validation dates must precede test dates.")
        object.__setattr__(self, "train_dates", train)
        object.__setattr__(self, "validation_dates", validation)
        object.__setattr__(self, "test_dates", test)

    @property
    def boundaries(self) -> FoldBoundaries:
        return FoldBoundaries(
            train_start=pd.Timestamp(self.train_dates[0]),
            train_end=pd.Timestamp(self.train_dates[-1]),
            validation_start=pd.Timestamp(self.validation_dates[0]),
            validation_end=pd.Timestamp(self.validation_dates[-1]),
            test_start=pd.Timestamp(self.test_dates[0]),
            test_end=pd.Timestamp(self.test_dates[-1]),
        )

    @property
    def data_fingerprint(self) -> str:
        return fingerprint(
            {
                "fold_id": self.fold_id,
                "horizon": self.horizon,
                # Keep nested fingerprint values JSON-canonical. Passing NumPy
                # arrays here makes the enclosing mapping fall back to pickle,
                # whose bytes are not stable after an artifact is reloaded in a
                # different Python process.
                "train_dates": self.train_dates.astype("int64").tolist(),
                "validation_dates": self.validation_dates.astype("int64").tolist(),
                "test_dates": self.test_dates.astype("int64").tolist(),
                "embargo_sessions": self.embargo_sessions,
            }
        )


@dataclass(frozen=True, slots=True)
class WalkForwardPlan:
    """Validated expanding-window fold sequence for one forecast horizon."""

    horizon: int
    folds: tuple[WalkForwardFold, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        folds = tuple(self.folds)
        if not folds:
            raise ValueError("folds cannot be empty.")
        if any(not isinstance(fold, WalkForwardFold) for fold in folds):
            raise TypeError("folds must contain WalkForwardFold instances.")
        if tuple(fold.fold_id for fold in folds) != tuple(range(len(folds))):
            raise ValueError("fold IDs must be contiguous and start at zero.")
        if any(fold.horizon != self.horizon for fold in folds):
            raise ValueError("Every fold must match the plan horizon.")
        first_train_date = folds[0].train_dates[0]
        for previous, current in zip(folds, folds[1:], strict=False):
            if current.train_dates[0] != first_train_date:
                raise ValueError("Expanding folds must retain a fixed training start.")
            if not previous.train_dates[-1] < current.train_dates[-1]:
                raise ValueError("Training end dates must expand strictly by fold.")
            if not previous.train_dates.equals(
                current.train_dates[: len(previous.train_dates)]
            ):
                raise ValueError(
                    "Each expanding training window must preserve the prior "
                    "window as an exact prefix."
                )
            if not previous.validation_dates[0] < current.validation_dates[0]:
                raise ValueError("Validation windows must advance strictly by fold.")
            if not previous.test_dates[0] < current.test_dates[0]:
                raise ValueError("Test windows must advance strictly by fold.")
        object.__setattr__(self, "folds", folds)

    @property
    def data_fingerprint(self) -> str:
        return fingerprint(
            {
                "horizon": self.horizon,
                "folds": [fold.data_fingerprint for fold in self.folds],
            }
        )
