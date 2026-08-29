"""Canonical, horizon-aware names for target datasets."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable

from config.constants import (
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)

from .configuration import TargetConfig


TARGET_SCHEMA_VERSION = "1"


def _validate_horizon(horizon: int) -> int:
    if not isinstance(horizon, int) or isinstance(horizon, bool):
        raise TypeError("horizon must be an integer.")
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    return horizon


def _threshold_label(value: float) -> str:
    """Encode a decimal fraction as a stable percentage identifier."""
    percentage = Decimal(str(value)) * Decimal(100)
    normalized = format(percentage.normalize(), "f")
    if normalized.startswith("-"):
        normalized = f"minus{normalized[1:]}"
    return normalized.replace(".", "p")


@dataclass(frozen=True, slots=True)
class TargetColumns:
    """All generated label columns for one validated forecast horizon.

    The names deliberately do not contain the horizon: target artifacts use a
    normalized long format in which ``Horizon`` is part of the row identity.
    """

    horizon: int
    maximum_return: str
    maximum_drawdown: str
    time_to_peak: str
    return_at_least_threshold: str
    drawdown_at_most_threshold: str
    relevance_score: str

    def __post_init__(self) -> None:
        _validate_horizon(self.horizon)
        names = self.all
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Target column names must be non-blank strings.")
        if len(set(names)) != len(names):
            raise ValueError("Target column names must be unique.")

    @property
    def quantile_regression(self) -> tuple[str, str, str]:
        """Return the three realized labels shared by Q10/Q50/Q90 models."""
        return self.maximum_return, self.maximum_drawdown, self.time_to_peak

    @property
    def classification(self) -> tuple[str, str]:
        """Return the two realized binary classification labels."""
        return self.return_at_least_threshold, self.drawdown_at_most_threshold

    @property
    def ranking(self) -> tuple[str]:
        """Return the Stage-B ranking label."""
        return (self.relevance_score,)

    @property
    def all(self) -> tuple[str, ...]:
        """Return all labels in stable training order."""
        return (*self.quantile_regression, *self.classification, *self.ranking)


@dataclass(frozen=True, slots=True)
class TargetNameSchema:
    """Build an immutable target schema from a validated configuration."""

    config: TargetConfig

    date: str = "Date"
    symbol: str = "Symbol"
    horizon: str = "Horizon"
    entry_date: str = "EntryDate"
    entry_price: str = "EntryPrice"
    label_end_date: str = "LabelEndDate"
    label_available: str = "LabelAvailable"

    def __post_init__(self) -> None:
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")
        identity = self.identity_columns
        if any(not isinstance(name, str) or not name.strip() for name in identity):
            raise ValueError("Identity column names must be non-blank strings.")
        if len(set(identity)) != len(identity):
            raise ValueError("Identity column names must be unique.")
        target_names = self.all_target_columns
        collisions = set(identity).intersection(target_names)
        if collisions:
            joined = ", ".join(sorted(collisions))
            raise ValueError(f"Identity and target column names collide: {joined}.")

    @property
    def version(self) -> str:
        """Return the configured schema version used for persisted artifacts."""
        return self.config.schema_version

    @property
    def identity_columns(self) -> tuple[str, ...]:
        """Return columns that identify and audit every label row."""
        return (
            self.date,
            self.symbol,
            self.horizon,
            self.entry_date,
            self.entry_price,
            self.label_end_date,
            self.label_available,
        )

    def for_horizon(self, horizon: int) -> TargetColumns:
        """Return canonical target names for one configured horizon."""
        normalized_horizon = _validate_horizon(horizon)
        if normalized_horizon not in self.config.horizons:
            raise ValueError(
                f"horizon {normalized_horizon} is not configured; "
                f"expected one of {self.config.horizons}."
            )
        return_threshold = _threshold_label(self.config.return_threshold)
        drawdown_threshold = _threshold_label(
            self.config.maximum_drawdown_threshold
        )
        return TargetColumns(
            horizon=normalized_horizon,
            maximum_return=TARGET_MAX_RETURN,
            maximum_drawdown=TARGET_MAX_DRAWDOWN,
            time_to_peak=TARGET_TIME_TO_PEAK,
            return_at_least_threshold=(
                f"Target_ReturnAtLeast{return_threshold}Pct"
            ),
            drawdown_at_most_threshold=(
                f"Target_DrawdownAtMost{drawdown_threshold}Pct"
            ),
            relevance_score=TARGET_RELEVANCE,
        )

    def iter_horizons(self) -> Iterable[TargetColumns]:
        """Yield horizon schemas in configured order."""
        for horizon in self.config.horizons:
            yield self.for_horizon(horizon)

    @property
    def all_target_columns(self) -> tuple[str, ...]:
        """Return the six long-format label names in deterministic order."""
        return self.for_horizon(self.config.horizons[0]).all

    @property
    def dataset_columns(self) -> tuple[str, ...]:
        """Return the complete long-format target-table schema."""
        return (*self.identity_columns, *self.all_target_columns)

    @property
    def forward_path_columns(self) -> tuple[str, ...]:
        """Return the schema produced before classifiers and ranking labels."""
        continuous = self.for_horizon(self.config.horizons[0]).quantile_regression
        return (*self.identity_columns, *continuous)

    @property
    def binary_outcome_columns(self) -> tuple[str, ...]:
        """Return the schema after appending the two classification labels."""
        classification = self.for_horizon(
            self.config.horizons[0]
        ).classification
        return (*self.forward_path_columns, *classification)
