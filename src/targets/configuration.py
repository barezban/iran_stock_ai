"""Validated configuration for forward-looking target generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from config.constants import FORECAST_HORIZONS, HIGH, LOW, OPEN

from .versioning import (
    LEGACY_RELEVANCE_FORMULA_VERSION as LEGACY_RELEVANCE_FORMULA_VERSION,
    RELEVANCE_FORMULA_V2_VERSION,
    RELEVANCE_FORMULA_V3_VERSION,
    RELEVANCE_FORMULA_VERSION,
    SUPPORTED_RELEVANCE_FORMULA_VERSIONS as SUPPORTED_RELEVANCE_FORMULA_VERSIONS,
    validate_target_relevance_versions,
)

if TYPE_CHECKING:
    from config.settings import Settings


SUPPORTED_TARGET_FLOAT_DTYPES = frozenset({"float32", "float64"})
PERCENTAGE_POINTS_PER_RATIO = 100.0


def _positive_integer(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _finite_float(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not np.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None:
        invalid = normalized < minimum if minimum_inclusive else normalized <= minimum
        if invalid:
            relation = "at least" if minimum_inclusive else "greater than"
            raise ValueError(f"{name} must be {relation} {minimum}.")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return normalized


def _column_name(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank.")
    return normalized


@dataclass(frozen=True, slots=True)
class TargetConfig:
    """Policies controlling causal target generation.

    A row dated ``t`` is assumed to represent a decision made after candle ``t``.
    With the production default ``entry_lag=1``, entry occurs at the next
    available candle's ``Open``. Each horizon then counts tradable candles from
    that entry candle.

    Maximum drawdown is stored as a non-negative loss magnitude. By default the
    low of the peak candle is included because daily OHLC data cannot reveal
    whether that candle's high or low occurred first.
    """

    horizons: tuple[int, ...] = FORECAST_HORIZONS
    entry_lag: int = 1
    entry_price_column: str = OPEN
    peak_price_column: str = HIGH
    drawdown_price_column: str = LOW
    include_peak_candle_in_drawdown: bool = True

    return_threshold: float = 0.10
    maximum_drawdown_threshold: float = 0.05

    relevance_return_power: float = 1.5
    relevance_time_decay: float = 0.001
    relevance_drawdown_weight: float = 0.2
    relevance_grade_count: int = 32
    relevance_formula_version: str = RELEVANCE_FORMULA_VERSION

    float_dtype: str = "float32"
    schema_version: str = "1"

    def __post_init__(self) -> None:
        if isinstance(self.horizons, (str, bytes)):
            raise TypeError("horizons must be a tuple of integers.")
        try:
            horizons = tuple(self.horizons)
        except TypeError as cause:
            raise TypeError("horizons must be an iterable of integers.") from cause
        if not horizons:
            raise ValueError("horizons must contain at least one value.")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in horizons):
            raise TypeError("horizons must contain integers.")
        if any(value <= 0 for value in horizons):
            raise ValueError("horizons must contain positive values.")
        if tuple(sorted(set(horizons))) != horizons:
            raise ValueError("horizons must be unique and strictly increasing.")
        object.__setattr__(self, "horizons", horizons)

        object.__setattr__(
            self,
            "entry_lag",
            _positive_integer("entry_lag", self.entry_lag),
        )
        for field_name in (
            "entry_price_column",
            "peak_price_column",
            "drawdown_price_column",
        ):
            object.__setattr__(
                self,
                field_name,
                _column_name(field_name, getattr(self, field_name)),
            )
        price_columns = (
            self.entry_price_column,
            self.peak_price_column,
            self.drawdown_price_column,
        )
        if len(set(price_columns)) != len(price_columns):
            raise ValueError("Entry, peak, and drawdown price columns must be distinct.")
        if not isinstance(self.include_peak_candle_in_drawdown, bool):
            raise TypeError("include_peak_candle_in_drawdown must be boolean.")

        object.__setattr__(
            self,
            "return_threshold",
            _finite_float("return_threshold", self.return_threshold, minimum=0.0),
        )
        object.__setattr__(
            self,
            "maximum_drawdown_threshold",
            _finite_float(
                "maximum_drawdown_threshold",
                self.maximum_drawdown_threshold,
                minimum=0.0,
                maximum=1.0,
            ),
        )
        object.__setattr__(
            self,
            "relevance_return_power",
            _finite_float(
                "relevance_return_power",
                self.relevance_return_power,
                minimum=0.0,
                minimum_inclusive=False,
            ),
        )
        object.__setattr__(
            self,
            "relevance_time_decay",
            _finite_float(
                "relevance_time_decay",
                self.relevance_time_decay,
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "relevance_drawdown_weight",
            _finite_float(
                "relevance_drawdown_weight",
                self.relevance_drawdown_weight,
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "relevance_grade_count",
            _positive_integer("relevance_grade_count", self.relevance_grade_count),
        )
        if self.relevance_grade_count < 2:
            raise ValueError("relevance_grade_count must be at least 2.")
        relevance_formula_version = _column_name(
            "relevance_formula_version",
            self.relevance_formula_version,
        )
        object.__setattr__(
            self,
            "relevance_formula_version",
            relevance_formula_version,
        )

        try:
            float_dtype = np.dtype(self.float_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError("float_dtype must identify a NumPy floating dtype.") from cause
        if float_dtype.name not in SUPPORTED_TARGET_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_TARGET_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype.name)
        schema_version = _column_name("schema_version", self.schema_version)
        validate_target_relevance_versions(
            schema_version,
            relevance_formula_version,
        )
        object.__setattr__(self, "schema_version", schema_version)

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> TargetConfig:
        """Create target configuration using the application's horizons.

        Explicit keyword overrides remain available for target-specific policies.
        """
        from config.settings import Settings

        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        if "horizons" in overrides:
            raise TypeError("horizons cannot be overridden when using from_settings().")
        return cls(horizons=settings.forecast_horizons, **overrides)

    @property
    def required_price_columns(self) -> tuple[str, str, str]:
        """Return the ordered, unique price columns needed by the target engine."""
        return (
            self.entry_price_column,
            self.peak_price_column,
            self.drawdown_price_column,
        )

    @property
    def relevance_input_scale(self) -> float:
        """Return the ratio-to-formula scale for relevance inputs.

        Formula v1 consumed decimal return ratios directly. Formula v2 converts
        maximum return and pre-peak drawdown to percentage-point numbers. Formula
        v3 uses the same scale for maximum return and maximum adverse excursion.
        """
        if self.relevance_formula_version in {
            RELEVANCE_FORMULA_V2_VERSION,
            RELEVANCE_FORMULA_V3_VERSION,
        }:
            return PERCENTAGE_POINTS_PER_RATIO
        return 1.0
