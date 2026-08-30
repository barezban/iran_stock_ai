"""Deterministic inner expanding-window folds for model selection."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ModelTrainingError


def _positive_integer(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


@dataclass(frozen=True, slots=True)
class InnerExpandingWindowConfig:
    """Session-count policy for folds built only inside an outer train split."""

    fold_count: int = 3
    minimum_train_sessions: int = 504
    validation_sessions: int = 126
    purge_sessions: int | None = None

    def __post_init__(self) -> None:
        for name in ("fold_count", "minimum_train_sessions", "validation_sessions"):
            object.__setattr__(
                self,
                name,
                _positive_integer(name, getattr(self, name)),
            )
        if self.purge_sessions is not None:
            if not isinstance(self.purge_sessions, int) or isinstance(
                self.purge_sessions, bool
            ):
                raise TypeError("purge_sessions must be an integer or None.")
            if self.purge_sessions < 0:
                raise ValueError("purge_sessions cannot be negative.")


def _dates(name: str, value: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if not isinstance(value, pd.DatetimeIndex):
        raise TypeError(f"{name} must be a DatetimeIndex.")
    dates = value.copy()
    if (
        dates.empty
        or dates.hasnans
        or not dates.is_unique
        or dates.tz is not None
        or not dates.equals(dates.normalize())
        or not dates.is_monotonic_increasing
    ):
        raise ValueError(
            f"{name} must contain unique, normalized, increasing timezone-naive dates."
        )
    return dates


@dataclass(frozen=True, slots=True)
class InnerTemporalFold:
    """One expanding inner train window and its following validation block."""

    fold_id: int
    horizon: int
    train_dates: pd.DatetimeIndex = field(repr=False)
    validation_dates: pd.DatetimeIndex = field(repr=False)
    purge_sessions: int
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.fold_id, int) or isinstance(self.fold_id, bool):
            raise TypeError("fold_id must be an integer.")
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if not isinstance(self.purge_sessions, int) or isinstance(
            self.purge_sessions, bool
        ):
            raise TypeError("purge_sessions must be an integer.")
        if self.purge_sessions < 0:
            raise ValueError("purge_sessions cannot be negative.")
        train = _dates("train_dates", self.train_dates)
        validation = _dates("validation_dates", self.validation_dates)
        if not train[-1] < validation[0]:
            raise ValueError("Inner training dates must precede validation dates.")
        object.__setattr__(self, "train_dates", train)
        object.__setattr__(self, "validation_dates", validation)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "fold_id": self.fold_id,
                    "horizon": self.horizon,
                    "train_dates": train.astype("int64").to_numpy(),
                    "validation_dates": validation.astype("int64").to_numpy(),
                    "purge_sessions": self.purge_sessions,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class InnerTemporalPlan:
    """Complete deterministic inner plan for one outer training partition."""

    horizon: int
    outer_training_fingerprint: str
    folds: tuple[InnerTemporalFold, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if (
            not isinstance(self.outer_training_fingerprint, str)
            or len(self.outer_training_fingerprint) != 64
        ):
            raise ValueError("outer_training_fingerprint must be SHA-256.")
        folds = tuple(self.folds)
        if not folds or any(
            not isinstance(value, InnerTemporalFold) for value in folds
        ):
            raise TypeError("folds must contain InnerTemporalFold values.")
        if tuple(value.fold_id for value in folds) != tuple(range(len(folds))):
            raise ValueError("Inner fold IDs must be contiguous from zero.")
        if any(value.horizon != self.horizon for value in folds):
            raise ValueError("Inner folds must share the plan horizon.")
        first_date = folds[0].train_dates[0]
        for previous, current in zip(folds, folds[1:], strict=False):
            if current.train_dates[0] != first_date:
                raise ValueError("Inner expanding folds must retain their first date.")
            if not previous.train_dates.equals(
                current.train_dates[: len(previous.train_dates)]
            ):
                raise ValueError(
                    "Each inner train window must preserve the prior prefix."
                )
            if not previous.validation_dates[-1] < current.validation_dates[0]:
                raise ValueError(
                    "Inner validation windows must be ordered and disjoint."
                )
        object.__setattr__(self, "folds", folds)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "horizon": self.horizon,
                    "outer_training": self.outer_training_fingerprint,
                    "folds": tuple(value.data_fingerprint for value in folds),
                }
            ),
        )


class InnerExpandingWindowSplitter:
    """Anchor inner validation blocks at the end of an outer train split."""

    def __init__(self, config: InnerExpandingWindowConfig | None = None) -> None:
        self.config = config or InnerExpandingWindowConfig()
        if not isinstance(self.config, InnerExpandingWindowConfig):
            raise TypeError("config must be InnerExpandingWindowConfig.")

    def split(
        self,
        dates: pd.Series,
        *,
        horizon: int,
        outer_training_fingerprint: str,
    ) -> InnerTemporalPlan:
        """Build folds exclusively from dates present in one outer train split."""
        if not isinstance(dates, pd.Series):
            raise TypeError("dates must be a pandas Series.")
        if dates.empty or dates.isna().any() or not dates.is_monotonic_increasing:
            raise ValueError("dates must be non-empty, complete, and increasing.")
        try:
            sessions = pd.DatetimeIndex(pd.unique(dates), name="Date")
        except (TypeError, ValueError) as error:
            raise ValueError("dates must contain valid timestamps.") from error
        sessions = _dates("outer training sessions", sessions)
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
            raise ValueError("horizon must be a positive integer.")
        purge = (
            horizon
            if self.config.purge_sessions is None
            else self.config.purge_sessions
        )
        validation_total = self.config.fold_count * self.config.validation_sessions
        first_validation = len(sessions) - validation_total
        first_train_stop = first_validation - purge
        if first_train_stop < self.config.minimum_train_sessions:
            required = self.config.minimum_train_sessions + purge + validation_total
            raise ModelTrainingError(
                "Outer training partition has insufficient sessions for deterministic "
                f"inner search; observed={len(sessions)}, required={required}."
            )
        folds: list[InnerTemporalFold] = []
        for fold_id in range(self.config.fold_count):
            validation_start = (
                first_validation + fold_id * self.config.validation_sessions
            )
            validation_stop = validation_start + self.config.validation_sessions
            train_stop = validation_start - purge
            folds.append(
                InnerTemporalFold(
                    fold_id=fold_id,
                    horizon=horizon,
                    train_dates=sessions[:train_stop],
                    validation_dates=sessions[validation_start:validation_stop],
                    purge_sessions=purge,
                )
            )
        return InnerTemporalPlan(
            horizon=horizon,
            outer_training_fingerprint=outer_training_fingerprint,
            folds=tuple(folds),
        )
