"""Family-neutral, deterministic metric primitives for model evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.models.predictions import DATE_COLUMN, SYMBOL_COLUMN

from ..contracts import MetricDirection, MetricValue


@dataclass(frozen=True, slots=True)
class MetricArrayPair:
    """Owned finite one-dimensional observed/predicted arrays and weights."""

    observed: Any = field(repr=False, compare=False)
    predicted: Any = field(repr=False, compare=False)
    sample_weight: Any | None = field(default=None, repr=False, compare=False)
    observations: int = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        observed = finite_vector(self.observed, name="observed")
        predicted = finite_vector(self.predicted, name="predicted")
        if observed.shape != predicted.shape:
            raise DataValidationError(
                "observed and predicted must contain the same number of values."
            )
        weights = None
        if self.sample_weight is not None:
            weights = finite_vector(self.sample_weight, name="sample_weight")
            if weights.shape != observed.shape:
                raise DataValidationError(
                    "sample_weight must align exactly with observed values."
                )
            if (weights < 0.0).any() or not (weights > 0.0).any():
                raise DataValidationError(
                    "sample_weight must be non-negative with positive total weight."
                )
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "predicted", predicted)
        object.__setattr__(self, "sample_weight", weights)
        object.__setattr__(self, "observations", len(observed))
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "observed": observed,
                    "predicted": predicted,
                    "sample_weight": weights,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class MetricComputation:
    """A finite scalar result or an explicit mathematical non-result."""

    value: float | None
    undefined_reason: str | None = None

    def __post_init__(self) -> None:
        if self.value is None:
            if (
                not isinstance(self.undefined_reason, str)
                or not self.undefined_reason.strip()
            ):
                raise ValueError("Undefined computations require a reason.")
            object.__setattr__(
                self,
                "undefined_reason",
                self.undefined_reason.strip(),
            )
            return
        value = float(self.value)
        if not math.isfinite(value):
            raise ValueError("Defined metric computations must be finite.")
        if self.undefined_reason is not None:
            raise ValueError("Defined computations cannot have an undefined reason.")
        object.__setattr__(self, "value", value)

    @property
    def is_defined(self) -> bool:
        return self.value is not None


@dataclass(frozen=True, slots=True)
class MetricAggregate:
    """Macro aggregate with exact contributing-group accounting."""

    computation: MetricComputation
    total_groups: int
    defined_groups: int

    def __post_init__(self) -> None:
        if not isinstance(self.computation, MetricComputation):
            raise TypeError("computation must be MetricComputation.")
        for name in ("total_groups", "defined_groups"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.defined_groups > self.total_groups:
            raise ValueError("Metric aggregate group accounting is invalid.")
        if self.computation.is_defined != (self.defined_groups > 0):
            raise ValueError("Aggregate value and defined_groups disagree.")


@dataclass(frozen=True, slots=True)
class DailyMetricGroup:
    """Deterministically symbol-ordered positional rows for one trading date."""

    date: pd.Timestamp | str
    positions: Any = field(repr=False, compare=False)
    symbols: tuple[str, ...]

    def __post_init__(self) -> None:
        date = normalized_date(self.date, name="group date")
        positions = _integer_positions(self.positions)
        symbols = tuple(self.symbols)
        if len(symbols) != len(positions):
            raise ValueError("symbols must align with group positions.")
        if (
            not symbols
            or any(not isinstance(value, str) or not value for value in symbols)
            or tuple(sorted(set(symbols))) != symbols
        ):
            raise ValueError("Group symbols must be unique, sorted, and non-blank.")
        object.__setattr__(self, "date", date)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "symbols", symbols)

    @property
    def size(self) -> int:
        return len(self.positions)


@dataclass(frozen=True, slots=True)
class DailyGroupCollection:
    """Eligible daily groups and explicitly excluded small-date coverage."""

    groups: tuple[DailyMetricGroup, ...]
    total_dates: int
    total_rows: int
    excluded_dates: int
    excluded_rows: int
    minimum_group_size: int
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        groups = tuple(self.groups)
        if any(not isinstance(value, DailyMetricGroup) for value in groups):
            raise TypeError("groups must contain DailyMetricGroup values.")
        dates = tuple(value.date for value in groups)
        if dates != tuple(sorted(set(dates))):
            raise ValueError("Daily groups must use unique increasing dates.")
        for name in (
            "total_dates",
            "total_rows",
            "excluded_dates",
            "excluded_rows",
            "minimum_group_size",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if (
            self.total_dates <= 0
            or self.total_rows <= 0
            or self.minimum_group_size <= 0
        ):
            raise ValueError("Total coverage and minimum_group_size must be positive.")
        if len(groups) + self.excluded_dates != self.total_dates:
            raise ValueError("Daily date accounting is inconsistent.")
        eligible_rows = sum(value.size for value in groups)
        if eligible_rows + self.excluded_rows != self.total_rows:
            raise ValueError("Daily row accounting is inconsistent.")
        if any(value.size < self.minimum_group_size for value in groups):
            raise ValueError("Eligible groups are below minimum_group_size.")
        object.__setattr__(self, "groups", groups)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "groups": tuple(
                        (value.date, value.positions, value.symbols) for value in groups
                    ),
                    "total_dates": self.total_dates,
                    "total_rows": self.total_rows,
                    "excluded_dates": self.excluded_dates,
                    "excluded_rows": self.excluded_rows,
                    "minimum_group_size": self.minimum_group_size,
                }
            ),
        )

    @property
    def eligible_dates(self) -> int:
        return len(self.groups)

    @property
    def eligible_rows(self) -> int:
        return self.total_rows - self.excluded_rows


@dataclass(frozen=True, slots=True)
class TopKSelection:
    """Deterministic requested/effective Top-K selection."""

    requested_k: int
    positions: Any = field(repr=False, compare=False)
    order: Any = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        k = positive_integer(self.requested_k, name="requested_k")
        positions = _integer_positions(self.positions)
        order = _integer_positions(self.order)
        if len(order) < len(positions) or len(positions) != min(k, len(order)):
            raise ValueError("Top-K positions differ from requested/effective K.")
        if not np.array_equal(positions, order[: len(positions)]):
            raise ValueError("Top-K positions must be the leading full-order values.")
        object.__setattr__(self, "requested_k", k)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "order", order)

    @property
    def effective_k(self) -> int:
        return len(self.positions)


def finite_vector(values: Any, *, name: str) -> np.ndarray:
    """Return an owned, read-only finite float64 vector."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name cannot be blank.")
    try:
        if isinstance(values, pd.Series):
            array = values.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must contain numeric values.") from error
    if array.ndim != 1 or array.size == 0:
        raise DataValidationError(f"{name} must be a non-empty one-dimensional vector.")
    owned = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(owned).all():
        raise DataValidationError(f"{name} must contain only finite values.")
    owned.setflags(write=False)
    return owned


def normalized_date(value: pd.Timestamp | str, *, name: str) -> pd.Timestamp:
    """Normalize one already-daily timezone-naive timestamp without coercion."""
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must be a valid date.") from error
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise DataValidationError(f"{name} must be normalized and timezone-naive.")
    return date


def positive_integer(value: int, *, name: str) -> int:
    """Validate a positive non-boolean integer."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def weighted_mean(values: Any, sample_weight: Any | None = None) -> float:
    """Return an unweighted or non-negative-weighted finite mean."""
    vector = finite_vector(values, name="values")
    if sample_weight is None:
        return float(np.mean(vector))
    weights = finite_vector(sample_weight, name="sample_weight")
    if weights.shape != vector.shape:
        raise DataValidationError("sample_weight must align with values.")
    if (weights < 0.0).any() or not (weights > 0.0).any():
        raise DataValidationError(
            "sample_weight must be non-negative with positive total weight."
        )
    return float(np.average(vector, weights=weights))


def safe_divide(
    numerator: float,
    denominator: float,
    *,
    zero_reason: str,
) -> MetricComputation:
    """Divide finite scalars or return an explained undefined result."""
    numerator_value = float(numerator)
    denominator_value = float(denominator)
    if not math.isfinite(numerator_value) or not math.isfinite(denominator_value):
        raise ValueError("safe_divide inputs must be finite.")
    if denominator_value == 0.0:
        return MetricComputation(None, zero_reason)
    return MetricComputation(numerator_value / denominator_value)


def pearson_correlation(observed: Any, predicted: Any) -> MetricComputation:
    """Return Pearson correlation or an explicit insufficient/constant reason."""
    pair = MetricArrayPair(observed, predicted)
    return _pearson_arrays(pair.observed, pair.predicted, label="Pearson")


def spearman_correlation(observed: Any, predicted: Any) -> MetricComputation:
    """Return tie-aware Spearman correlation without a SciPy dependency."""
    pair = MetricArrayPair(observed, predicted)
    if pair.observations < 2:
        return MetricComputation(
            None, "Spearman correlation requires two observations."
        )
    observed_rank = (
        pd.Series(pair.observed, copy=False).rank(method="average").to_numpy()
    )
    predicted_rank = (
        pd.Series(pair.predicted, copy=False).rank(method="average").to_numpy()
    )
    return _pearson_arrays(observed_rank, predicted_rank, label="Spearman")


def daily_metric_groups(
    frame: pd.DataFrame,
    *,
    minimum_group_size: int = 1,
) -> DailyGroupCollection:
    """Build deterministic eligible Date groups and audit excluded small dates."""
    minimum = positive_integer(minimum_group_size, name="minimum_group_size")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError("frame must be a non-empty DataFrame.")
    if not frame.columns.is_unique or any(
        name not in frame for name in (DATE_COLUMN, SYMBOL_COLUMN)
    ):
        raise DataValidationError("frame requires unique Date and Symbol columns.")
    dates = frame[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise DataValidationError("Daily metric Date values are invalid.")
    raw_symbols = frame[SYMBOL_COLUMN]
    if raw_symbols.isna().any() or any(
        not isinstance(value, str) for value in raw_symbols.tolist()
    ):
        raise DataValidationError("Daily metric Symbol values must be strings.")
    symbols = raw_symbols.astype("string")
    if symbols.str.strip().eq("").any() or not symbols.eq(symbols.str.strip()).all():
        raise DataValidationError(
            "Daily metric Symbol values cannot be missing or blank."
        )
    keys = pd.DataFrame(
        {
            DATE_COLUMN: dates.to_numpy(copy=False),
            SYMBOL_COLUMN: symbols.to_numpy(copy=False),
            "_position": np.arange(len(frame), dtype=np.int64),
        }
    )
    if keys.duplicated([DATE_COLUMN, SYMBOL_COLUMN]).any():
        raise DataValidationError("Daily metric Date/Symbol identities must be unique.")
    keys = keys.sort_values(
        [DATE_COLUMN, SYMBOL_COLUMN],
        kind="stable",
        ignore_index=True,
    )
    groups: list[DailyMetricGroup] = []
    excluded_dates = 0
    excluded_rows = 0
    for date, group in keys.groupby(DATE_COLUMN, sort=True, observed=True):
        if len(group) < minimum:
            excluded_dates += 1
            excluded_rows += len(group)
            continue
        groups.append(
            DailyMetricGroup(
                date=pd.Timestamp(date),
                positions=group["_position"].to_numpy(dtype=np.int64),
                symbols=tuple(group[SYMBOL_COLUMN].astype(str).tolist()),
            )
        )
    return DailyGroupCollection(
        groups=tuple(groups),
        total_dates=int(keys[DATE_COLUMN].nunique()),
        total_rows=len(keys),
        excluded_dates=excluded_dates,
        excluded_rows=excluded_rows,
        minimum_group_size=minimum,
    )


def stable_descending_order(scores: Any, tie_breakers: Any) -> np.ndarray:
    """Sort high-to-low scores with unique ascending string tie breakers."""
    values = finite_vector(scores, name="scores")
    try:
        raw_ties = tuple(tie_breakers)
    except TypeError as error:
        raise DataValidationError("tie_breakers must be iterable strings.") from error
    if any(not isinstance(value, str) or not value for value in raw_ties):
        raise DataValidationError("tie_breakers must contain non-blank strings.")
    ties = np.asarray(raw_ties, dtype=str)
    if ties.ndim != 1 or ties.shape != values.shape:
        raise DataValidationError("tie_breakers must align exactly with scores.")
    if len(set(ties.tolist())) != len(ties):
        raise DataValidationError("tie_breakers must be unique and non-blank.")
    order = np.lexsort((ties, -values)).astype(np.int64, copy=False)
    order.setflags(write=False)
    return order


def select_top_k(scores: Any, k: int, tie_breakers: Any) -> TopKSelection:
    """Select up to K deterministic positions from one cross-section."""
    requested = positive_integer(k, name="k")
    order = stable_descending_order(scores, tie_breakers)
    positions = np.array(order[: min(requested, len(order))], copy=True)
    positions.setflags(write=False)
    return TopKSelection(requested, positions, order)


def ndcg_at_k(
    relevance: Any,
    scores: Any,
    k: int,
    tie_breakers: Any,
    *,
    exponential_gain: bool,
) -> MetricComputation:
    """Calculate deterministic NDCG@K or explain an all-zero ideal ranking."""
    if not isinstance(exponential_gain, bool):
        raise TypeError("exponential_gain must be boolean.")
    pair = MetricArrayPair(relevance, scores)
    if (pair.observed < 0.0).any():
        raise DataValidationError("NDCG relevance must be non-negative.")
    if exponential_gain and (pair.observed > 31.0).any():
        raise DataValidationError(
            "Exponential NDCG gain supports relevance only through 31."
        )
    predicted = select_top_k(pair.predicted, k, tie_breakers)
    ideal = select_top_k(pair.observed, k, tie_breakers)
    effective = predicted.effective_k
    discounts = np.log2(np.arange(2, effective + 2, dtype=np.float64))
    gains = np.exp2(pair.observed) - 1.0 if exponential_gain else pair.observed
    dcg = float(np.sum(gains[predicted.positions] / discounts))
    ideal_dcg = float(np.sum(gains[ideal.positions] / discounts))
    return safe_divide(
        dcg,
        ideal_dcg,
        zero_reason="NDCG is undefined when ideal discounted gain is zero.",
    )


def top_k_overlap_precision(
    relevance: Any,
    scores: Any,
    k: int,
    tie_breakers: Any,
) -> MetricComputation:
    """Measure overlap between deterministic predicted and realized Top-K sets."""
    pair = MetricArrayPair(relevance, scores)
    predicted = select_top_k(pair.predicted, k, tie_breakers)
    realized = select_top_k(pair.observed, k, tie_breakers)
    hits = len(
        set(predicted.positions.tolist()).intersection(realized.positions.tolist())
    )
    return MetricComputation(hits / predicted.effective_k)


def average_precision_at_k(
    relevance: Any,
    scores: Any,
    k: int,
    tie_breakers: Any,
) -> MetricComputation:
    """Calculate AP@K using deterministic realized Top-K membership as relevance."""
    pair = MetricArrayPair(relevance, scores)
    predicted = select_top_k(pair.predicted, k, tie_breakers)
    realized = select_top_k(pair.observed, k, tie_breakers)
    relevant = set(realized.positions.tolist())
    hits = np.fromiter(
        (position in relevant for position in predicted.positions.tolist()),
        dtype=bool,
        count=predicted.effective_k,
    )
    cumulative_precision = np.cumsum(hits) / np.arange(
        1,
        predicted.effective_k + 1,
        dtype=np.float64,
    )
    return MetricComputation(float(np.sum(cumulative_precision * hits) / len(relevant)))


def macro_average(
    computations: Any,
    *,
    undefined_reason: str,
) -> MetricAggregate:
    """Macro-average defined group computations and retain excluded counts."""
    try:
        values = tuple(computations)
    except TypeError as error:
        raise TypeError("computations must be iterable.") from error
    if any(not isinstance(value, MetricComputation) for value in values):
        raise ValueError("computations must contain MetricComputation values.")
    defined = tuple(value.value for value in values if value.value is not None)
    computation = (
        MetricComputation(float(np.mean(defined)))
        if defined
        else MetricComputation(None, undefined_reason)
    )
    return MetricAggregate(
        computation=computation,
        total_groups=len(values),
        defined_groups=len(defined),
    )


def metric_value(
    name: str,
    direction: MetricDirection,
    computation: MetricComputation | MetricAggregate,
    *,
    observations: int,
) -> MetricValue:
    """Convert common computation output to the canonical result contract."""
    if isinstance(computation, MetricAggregate):
        scalar = computation.computation
        groups = computation.defined_groups
    elif isinstance(computation, MetricComputation):
        scalar = computation
        groups = None
    else:
        raise TypeError("computation must be MetricComputation or MetricAggregate.")
    return MetricValue(
        name=name,
        value=scalar.value,
        direction=direction,
        observations=observations,
        groups=groups,
        undefined_reason=scalar.undefined_reason,
    )


def _pearson_arrays(
    observed: np.ndarray,
    predicted: np.ndarray,
    *,
    label: str,
) -> MetricComputation:
    if len(observed) < 2:
        return MetricComputation(
            None, f"{label} correlation requires two observations."
        )
    observed_centered = observed - observed.mean()
    predicted_centered = predicted - predicted.mean()
    observed_scale = float(np.max(np.abs(observed_centered)))
    predicted_scale = float(np.max(np.abs(predicted_centered)))
    if observed_scale == 0.0 or predicted_scale == 0.0:
        return MetricComputation(
            None,
            f"{label} correlation is undefined for a constant vector.",
        )
    observed_scaled = observed_centered / observed_scale
    predicted_scaled = predicted_centered / predicted_scale
    observed_norm = float(np.linalg.norm(observed_scaled))
    predicted_norm = float(np.linalg.norm(predicted_scaled))
    value = float(
        np.dot(observed_scaled / observed_norm, predicted_scaled / predicted_norm)
    )
    return MetricComputation(float(np.clip(value, -1.0, 1.0)))


def _integer_positions(values: Any) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise DataValidationError("positions must be an integer vector.") from error
    if raw.ndim != 1 or raw.size == 0:
        raise DataValidationError(
            "positions must be a non-empty one-dimensional vector."
        )
    if not np.issubdtype(raw.dtype, np.integer):
        raise DataValidationError("positions must use an integer dtype.")
    positions = np.array(raw, dtype=np.int64, copy=True)
    if (positions < 0).any() or len(np.unique(positions)) != len(positions):
        raise DataValidationError("positions must be unique and non-negative.")
    positions.setflags(write=False)
    return positions


__all__ = [
    "DailyGroupCollection",
    "DailyMetricGroup",
    "MetricAggregate",
    "MetricArrayPair",
    "MetricComputation",
    "TopKSelection",
    "average_precision_at_k",
    "daily_metric_groups",
    "finite_vector",
    "macro_average",
    "metric_value",
    "ndcg_at_k",
    "normalized_date",
    "pearson_correlation",
    "positive_integer",
    "safe_divide",
    "select_top_k",
    "spearman_correlation",
    "stable_descending_order",
    "top_k_overlap_precision",
    "weighted_mean",
]
