"""Canonical, horizon-aware names for target datasets."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Literal, TypeAlias

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)

from .configuration import TargetConfig

from .versioning import (
    LEGACY_TARGET_SCHEMA_VERSION,
    SUPPORTED_TARGET_SCHEMA_VERSIONS,
    TARGET_SCHEMA_V2_VERSION,
    TARGET_SCHEMA_V3_VERSION,
    TARGET_SCHEMA_VERSION as TARGET_SCHEMA_VERSION,
)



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
    """Schema-v1 label columns for one validated forecast horizon.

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
    def loss_magnitude_targets(self) -> tuple[str]:
        """Return continuous non-negative loss magnitudes bounded by one."""
        return (self.maximum_drawdown,)

    @property
    def ranking(self) -> tuple[str]:
        """Return the Stage-B ranking label."""
        return (self.relevance_score,)

    @property
    def all(self) -> tuple[str, ...]:
        """Return all labels in stable training order."""
        return (*self.quantile_regression, *self.classification, *self.ranking)


@dataclass(frozen=True, slots=True)
class TargetColumnsV2:
    """Schema-v2 label columns for one validated forecast horizon.

    Pre-peak drawdown preserves the schema-v1 calculation, while maximum
    adverse excursion measures loss below entry across the complete horizon.
    Both are independently trainable quantile-regression targets.
    """

    horizon: int
    maximum_return: str
    pre_peak_drawdown: str
    maximum_adverse_excursion: str
    time_to_peak: str
    return_at_least_threshold: str
    maximum_adverse_excursion_at_most_threshold: str
    relevance_score: str

    def __post_init__(self) -> None:
        _validate_horizon(self.horizon)
        names = self.all
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Target column names must be non-blank strings.")
        if len(set(names)) != len(names):
            raise ValueError("Target column names must be unique.")

    @property
    def quantile_regression(self) -> tuple[str, str, str, str]:
        """Return the four labels modeled with joint Q10/Q50/Q90 outputs."""
        return (
            self.maximum_return,
            self.pre_peak_drawdown,
            self.maximum_adverse_excursion,
            self.time_to_peak,
        )

    @property
    def classification(self) -> tuple[str, str]:
        """Return the two realized binary classification labels."""
        return (
            self.return_at_least_threshold,
            self.maximum_adverse_excursion_at_most_threshold,
        )

    @property
    def loss_magnitude_targets(self) -> tuple[str, str]:
        """Return both continuous non-negative loss magnitudes bounded by one."""
        return self.pre_peak_drawdown, self.maximum_adverse_excursion

    @property
    def ranking(self) -> tuple[str]:
        """Return the Stage-B ranking label."""
        return (self.relevance_score,)

    @property
    def all(self) -> tuple[str, ...]:
        """Return all seven labels in stable training order."""
        return (*self.quantile_regression, *self.classification, *self.ranking)


@dataclass(frozen=True, slots=True)
class TargetColumnsV3:
    """Schema-v3 label columns for one validated forecast horizon.

    V3 removes pre-peak drawdown and time-to-peak. Maximum adverse excursion
    is the sole downside magnitude used by both forecasting and classification.
    """

    horizon: int
    maximum_return: str
    maximum_adverse_excursion: str
    return_at_least_threshold: str
    maximum_adverse_excursion_at_most_threshold: str
    relevance_score: str

    def __post_init__(self) -> None:
        _validate_horizon(self.horizon)
        names = self.all
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Target column names must be non-blank strings.")
        if len(set(names)) != len(names):
            raise ValueError("Target column names must be unique.")

    @property
    def quantile_regression(self) -> tuple[str, str]:
        """Return the two labels modeled with joint Q10/Q50/Q90 outputs."""
        return self.maximum_return, self.maximum_adverse_excursion

    @property
    def classification(self) -> tuple[str, str]:
        """Return the two realized binary classification labels."""
        return (
            self.return_at_least_threshold,
            self.maximum_adverse_excursion_at_most_threshold,
        )

    @property
    def loss_magnitude_targets(self) -> tuple[str]:
        """Return the sole continuous non-negative loss magnitude."""
        return (self.maximum_adverse_excursion,)

    @property
    def ranking(self) -> tuple[str]:
        """Return the Stage-B ranking label."""
        return (self.relevance_score,)

    @property
    def all(self) -> tuple[str, ...]:
        """Return all five labels in stable training order."""
        return (*self.quantile_regression, *self.classification, *self.ranking)


TargetColumnSet: TypeAlias = TargetColumns | TargetColumnsV2 | TargetColumnsV3
TargetRoute: TypeAlias = Literal["quantile", "classification", "ranking"]
TargetPredictionTask: TypeAlias = Literal[
    "regression", "classification", "ranking"
]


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
        if self.version not in SUPPORTED_TARGET_SCHEMA_VERSIONS:
            choices = ", ".join(sorted(SUPPORTED_TARGET_SCHEMA_VERSIONS))
            raise ValueError(
                f"Unsupported target schema version {self.version!r}; "
                f"expected one of: {choices}."
            )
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

    def for_horizon(self, horizon: int) -> TargetColumnSet:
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
        if self.version == LEGACY_TARGET_SCHEMA_VERSION:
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
        if self.version == TARGET_SCHEMA_V2_VERSION:
            return TargetColumnsV2(
                horizon=normalized_horizon,
                maximum_return=TARGET_MAX_RETURN,
                pre_peak_drawdown=TARGET_PRE_PEAK_DRAWDOWN,
                maximum_adverse_excursion=TARGET_MAX_ADVERSE_EXCURSION,
                time_to_peak=TARGET_TIME_TO_PEAK,
                return_at_least_threshold=(
                    f"Target_ReturnAtLeast{return_threshold}Pct"
                ),
                maximum_adverse_excursion_at_most_threshold=(
                    f"Target_MaxAdverseExcursionAtMost{drawdown_threshold}Pct"
                ),
                relevance_score=TARGET_RELEVANCE,
            )
        if self.version == TARGET_SCHEMA_V3_VERSION:
            return TargetColumnsV3(
                horizon=normalized_horizon,
                maximum_return=TARGET_MAX_RETURN,
                maximum_adverse_excursion=TARGET_MAX_ADVERSE_EXCURSION,
                return_at_least_threshold=(
                    f"Target_ReturnAtLeast{return_threshold}Pct"
                ),
                maximum_adverse_excursion_at_most_threshold=(
                    f"Target_MaxAdverseExcursionAtMost{drawdown_threshold}Pct"
                ),
                relevance_score=TARGET_RELEVANCE,
            )
        raise AssertionError(f"Unhandled target schema version {self.version!r}.")

    def iter_horizons(self) -> Iterable[TargetColumnSet]:
        """Yield horizon schemas in configured order."""
        for horizon in self.config.horizons:
            yield self.for_horizon(horizon)

    def route_for_target(self, horizon: int, target_name: str) -> TargetRoute:
        """Return the canonical downstream route for one target column.

        Downstream stages intentionally consume this version-aware route rather
        than recognizing individual target names.  Consequently, adding the
        schema-v2 downside target expands the quantile route without requiring
        name-specific branches in feature selection, dataset construction, or
        model planning.
        """
        if not isinstance(target_name, str):
            raise TypeError("target_name must be a string.")
        normalized = target_name.strip()
        if not normalized:
            raise ValueError("target_name must be non-blank.")
        if normalized != target_name:
            raise ValueError("target_name must be a canonical column name.")
        columns = self.for_horizon(horizon)
        if normalized in columns.quantile_regression:
            return "quantile"
        if normalized in columns.classification:
            return "classification"
        if normalized in columns.ranking:
            return "ranking"
        raise ValueError(
            f"Target {normalized!r} is not defined by target schema "
            f"version {self.version!r} for horizon {horizon}."
        )

    def prediction_task(
        self,
        horizon: int,
        target_name: str,
    ) -> TargetPredictionTask:
        """Return the downstream task for a versioned target route."""
        route = self.route_for_target(horizon, target_name)
        return "regression" if route == "quantile" else route

    @property
    def all_target_columns(self) -> tuple[str, ...]:
        """Return all versioned label names in deterministic order."""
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
