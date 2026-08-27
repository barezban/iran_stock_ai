"""Reusable validation contract for chronological OHLC price frames."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from typing import Final

import numpy as np
import pandas as pd

from config.constants import CLOSE, HIGH, LOW, OPEN

from .exceptions import DataValidationError


OHLC_COLUMNS: tuple[str, ...] = (OPEN, HIGH, LOW, CLOSE)
VALIDATED_OHLC_FRAME_CACHE_KEY: Final[str] = "validation.ohlc_frame"


@dataclass(frozen=True, slots=True)
class OHLCValidationConfig:
    """Rules enforced by :func:`validate_ohlc_frame`.

    ``additional_price_columns`` supports canonical price fields such as
    ``Final`` that must obey numeric, finite, and positive-price rules but are
    not intraday extrema and therefore do not participate in High/Low bounds.
    """

    require_sorted: bool = True
    enforce_price_bounds: bool = True
    enforce_positive_prices: bool = True
    require_finite_prices: bool = True
    allow_missing_prices: bool = False
    date_column: str | None = None
    additional_price_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "require_sorted",
            "enforce_price_bounds",
            "enforce_positive_prices",
            "require_finite_prices",
            "allow_missing_prices",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")

        if self.date_column is not None:
            if not isinstance(self.date_column, str) or not self.date_column.strip():
                raise TypeError("date_column must be a non-blank string or None.")
            object.__setattr__(self, "date_column", self.date_column.strip())

        if isinstance(self.additional_price_columns, (str, bytes)):
            raise TypeError(
                "additional_price_columns must be a tuple of column names."
            )
        columns = tuple(self.additional_price_columns)
        if any(not isinstance(column, str) or not column.strip() for column in columns):
            raise TypeError(
                "additional_price_columns must contain non-blank strings."
            )
        normalized = tuple(column.strip() for column in columns)
        if len(set(normalized)) != len(normalized):
            raise ValueError("additional_price_columns must be unique.")
        overlap = set(normalized).intersection(OHLC_COLUMNS)
        if overlap:
            raise ValueError(
                "additional_price_columns cannot repeat OHLC columns: "
                f"{sorted(overlap)}."
            )
        object.__setattr__(self, "additional_price_columns", normalized)


@dataclass(frozen=True, slots=True)
class ValidatedOHLCFrameEntry:
    """Identity of a frame that passed a specific OHLC validation policy."""

    rows: int
    source_columns: tuple[str, ...]
    frame_fingerprint: int
    config: OHLCValidationConfig

    def matches(self, frame: pd.DataFrame) -> bool:
        """Return whether ``frame`` has the validated source identity."""

        if not isinstance(frame, pd.DataFrame) or len(frame) != self.rows:
            return False
        if any(column not in frame for column in self.source_columns):
            return False
        return self.frame_fingerprint == _fingerprint_frame(
            frame,
            self.source_columns,
        )


@dataclass(frozen=True, slots=True)
class OHLCViolation:
    """One failed OHLC rule and its aligned row mask when available."""

    rule: str
    message: str
    mask: pd.Series | None = None


def inspect_ohlc_frame(
    frame: pd.DataFrame,
    config: OHLCValidationConfig | None = None,
) -> tuple[OHLCViolation, ...]:
    """Return every applicable OHLC violation without raising for bad data."""

    rules = config or OHLCValidationConfig()
    if not isinstance(rules, OHLCValidationConfig):
        raise TypeError("config must be OHLCValidationConfig when provided.")
    if not isinstance(frame, pd.DataFrame):
        return (
            OHLCViolation(
                rule="not_dataframe",
                message="OHLC data must be a pandas DataFrame.",
            ),
        )
    if frame.empty:
        return (
            OHLCViolation(
                rule="empty_frame",
                message="OHLC data cannot be empty.",
                mask=pd.Series(False, index=frame.index, dtype=bool),
            ),
        )
    if not frame.columns.is_unique:
        return (
            OHLCViolation(
                rule="duplicate_columns",
                message="OHLC data columns must be unique.",
                mask=_all_rows(frame),
            ),
        )
    if not frame.index.is_unique:
        return (
            OHLCViolation(
                rule="duplicate_index",
                message="OHLC data index must be unique.",
                mask=pd.Series(frame.index.duplicated(keep=False), index=frame.index),
            ),
        )

    price_columns = OHLC_COLUMNS + rules.additional_price_columns
    missing = [column for column in price_columns if column not in frame]
    if missing:
        return (
            OHLCViolation(
                rule="missing_ohlc_columns",
                message=f"Missing required OHLC columns: {missing}.",
                mask=_all_rows(frame),
            ),
        )

    violations = list(_inspect_chronology(frame, rules))
    non_numeric = [
        column
        for column in price_columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        violations.extend(
            OHLCViolation(
                rule="non_numeric_price",
                message=f"Column {column!r} must be numeric.",
                mask=_all_rows(frame),
            )
            for column in non_numeric
        )
        return tuple(violations)

    prices = frame.loc[:, price_columns]
    values = prices.to_numpy(dtype=np.float64, copy=False)
    finite_rows = np.isfinite(values).all(axis=1)
    missing_rows = np.isnan(values).all(axis=1)

    if rules.require_finite_prices:
        if rules.allow_missing_prices:
            invalid_finite = ~np.logical_or(finite_rows, missing_rows)
            finite_message = (
                "Aligned price rows must be entirely finite or entirely missing."
            )
        else:
            invalid_finite = ~finite_rows
            finite_message = "OHLC prices must be finite."
        if invalid_finite.any():
            violations.append(
                OHLCViolation(
                    rule="non_finite_prices",
                    message=finite_message,
                    mask=pd.Series(invalid_finite, index=frame.index),
                )
            )

    complete_prices = prices.loc[finite_rows]
    if rules.enforce_positive_prices:
        non_positive = pd.Series(False, index=frame.index, dtype=bool)
        non_positive.loc[complete_prices.index] = complete_prices.le(0).any(axis=1)
        if non_positive.any():
            violations.append(
                OHLCViolation(
                    rule="non_positive_prices",
                    message="OHLC prices must be positive.",
                    mask=non_positive,
                )
            )

    if rules.enforce_price_bounds:
        complete_ohlc = complete_prices.loc[:, OHLC_COLUMNS]
        bound_rules = (
            (
                "high_below_low",
                complete_ohlc[HIGH] < complete_ohlc[LOW],
                "High must be at least Low.",
            ),
            (
                "high_below_open",
                complete_ohlc[HIGH] < complete_ohlc[OPEN],
                "High must be at least Open.",
            ),
            (
                "high_below_close",
                complete_ohlc[HIGH] < complete_ohlc[CLOSE],
                "High must be at least Close.",
            ),
            (
                "low_above_open",
                complete_ohlc[LOW] > complete_ohlc[OPEN],
                "Low must be at most Open.",
            ),
            (
                "low_above_close",
                complete_ohlc[LOW] > complete_ohlc[CLOSE],
                "Low must be at most Close.",
            ),
        )
        for rule, partial_mask, message in bound_rules:
            if partial_mask.any():
                mask = pd.Series(False, index=frame.index, dtype=bool)
                mask.loc[partial_mask.index] = partial_mask
                violations.append(OHLCViolation(rule, message, mask))

    return tuple(violations)


def validate_ohlc_frame(
    frame: pd.DataFrame,
    config: OHLCValidationConfig | None = None,
) -> ValidatedOHLCFrameEntry:
    """Validate OHLC prices and chronological ordering without mutating input.

    Raises
    ------
    DataValidationError
        If the frame violates the configured canonical market-data contract.
    """

    rules = config or OHLCValidationConfig()
    violations = inspect_ohlc_frame(frame, rules)
    if violations:
        raise DataValidationError(violations[0].message)

    price_columns = OHLC_COLUMNS + rules.additional_price_columns
    identity_columns = price_columns
    if rules.date_column is not None:
        identity_columns += (rules.date_column,)
    return ValidatedOHLCFrameEntry(
        rows=len(frame),
        source_columns=identity_columns,
        frame_fingerprint=_fingerprint_frame(frame, identity_columns),
        config=rules,
    )


def _inspect_chronology(
    frame: pd.DataFrame,
    config: OHLCValidationConfig,
) -> tuple[OHLCViolation, ...]:
    """Return chronological-order violations for an otherwise valid frame."""

    if config.date_column is None:
        if config.require_sorted and not frame.index.is_monotonic_increasing:
            return (
                OHLCViolation(
                    rule="non_monotonic_index",
                    message="OHLC data index must be chronologically sorted.",
                    mask=_all_rows(frame),
                ),
            )
        return ()

    if config.date_column not in frame:
        return (
            OHLCViolation(
                rule="missing_date_column",
                message=f"Missing required date column: {config.date_column!r}.",
                mask=_all_rows(frame),
            ),
        )
    try:
        dates = pd.to_datetime(frame[config.date_column], errors="raise")
    except (TypeError, ValueError):
        return (
            OHLCViolation(
                rule="invalid_dates",
                message="Gregorian Date values must be valid.",
                mask=_all_rows(frame),
            ),
        )
    if dates.isna().any():
        return (
            OHLCViolation(
                rule="missing_dates",
                message="Gregorian Date cannot contain missing values.",
                mask=pd.Series(dates.isna(), index=frame.index),
            ),
        )
    if dates.duplicated().any():
        return (
            OHLCViolation(
                rule="duplicate_dates",
                message="Gregorian Date values must be unique per symbol.",
                mask=pd.Series(dates.duplicated(keep=False), index=frame.index),
            ),
        )
    if config.require_sorted and not dates.is_monotonic_increasing:
        return (
            OHLCViolation(
                rule="non_monotonic_dates",
                message="Stock data must be sorted by Gregorian Date.",
                mask=_all_rows(frame),
            ),
        )
    return ()


def _all_rows(frame: pd.DataFrame) -> pd.Series:
    """Return an aligned mask selecting every row."""

    return pd.Series(True, index=frame.index, dtype=bool)


def _fingerprint_frame(
    frame: pd.DataFrame,
    source_columns: tuple[str, ...],
) -> int:
    """Return an order-sensitive fingerprint of validated source data."""

    hashes = pd.util.hash_pandas_object(
        frame.loc[:, list(source_columns)],
        index=True,
    )
    values = hashes.to_numpy(dtype=np.uint64, copy=False).astype(
        "<u8",
        copy=False,
    )
    digest = blake2b(values.tobytes(), digest_size=16).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)
