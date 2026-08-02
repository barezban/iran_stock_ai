"""Validated container for one Iranian stock's daily market history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)

from .exceptions import DataValidationError
from .provenance import SourceProvenance


@dataclass(slots=True)
class StockData:
    """One symbol and its validated, chronologically ordered daily history."""

    REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = (
        DATE_COLUMN,
        JALALI_DATE_COLUMN,
        WEEKDAY_COLUMN,
        VALUE,
        VOLUME,
        OPEN,
        HIGH,
        LOW,
        CLOSE,
        FINAL,
    )
    NUMERIC_COLUMNS: ClassVar[tuple[str, ...]] = (
        VALUE,
        VOLUME,
        OPEN,
        HIGH,
        LOW,
        CLOSE,
        FINAL,
    )

    symbol: str
    data: pd.DataFrame
    provenance: SourceProvenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise DataValidationError("Stock symbol must be a non-blank string.")
        self.symbol = self.symbol.strip()
        if self.provenance is not None and not isinstance(
            self.provenance, SourceProvenance
        ):
            raise DataValidationError(
                "Stock provenance must be SourceProvenance when provided."
            )
        self.validate_frame(self.data, require_sorted=True)

        normalized = self.data.copy()
        normalized[DATE_COLUMN] = pd.to_datetime(
            normalized[DATE_COLUMN],
            errors="raise",
        )
        self.data = normalized

    @classmethod
    def validate_frame(
        cls,
        frame: pd.DataFrame,
        *,
        require_sorted: bool,
    ) -> None:
        """Validate the canonical raw daily schema and price invariants."""
        if not isinstance(frame, pd.DataFrame):
            raise DataValidationError("Stock data must be a pandas DataFrame.")
        if frame.empty:
            raise DataValidationError("Stock data cannot be empty.")
        if not frame.columns.is_unique:
            raise DataValidationError("Stock data columns must be unique.")

        missing = [column for column in cls.REQUIRED_COLUMNS if column not in frame]
        if missing:
            raise DataValidationError(f"Missing required stock columns: {missing}.")

        try:
            dates = pd.to_datetime(frame[DATE_COLUMN], errors="raise")
        except (TypeError, ValueError) as exc:
            raise DataValidationError("Gregorian Date values must be valid.") from exc
        if dates.isna().any():
            raise DataValidationError("Gregorian Date cannot contain missing values.")
        if dates.duplicated().any():
            raise DataValidationError("Gregorian Date values must be unique per symbol.")
        if require_sorted and not dates.is_monotonic_increasing:
            raise DataValidationError("Stock data must be sorted by Gregorian Date.")

        for column in cls.NUMERIC_COLUMNS:
            if not pd.api.types.is_numeric_dtype(frame[column]):
                raise DataValidationError(f"Column {column!r} must be numeric.")
        prices = frame.loc[:, (OPEN, HIGH, LOW, CLOSE, FINAL)]
        if not np.isfinite(prices.to_numpy(dtype=float)).all():
            raise DataValidationError("OHLC and Final prices must be finite.")
        if (prices <= 0).to_numpy().any():
            raise DataValidationError("OHLC and Final prices must be positive.")
        if (frame[VOLUME].dropna() < 0).any() or (frame[VALUE].dropna() < 0).any():
            raise DataValidationError("Volume and Value cannot be negative.")
        if (frame[HIGH] < prices.loc[:, (OPEN, CLOSE, FINAL)].max(axis=1)).any():
            raise DataValidationError("High must be at least every observed price.")
        if (frame[LOW] > prices.loc[:, (OPEN, HIGH, CLOSE, FINAL)].min(axis=1)).any():
            raise DataValidationError("Low must be at most every observed price.")

    @property
    def start_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.data[DATE_COLUMN].iloc[0])

    @property
    def end_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.data[DATE_COLUMN].iloc[-1])

    @property
    def row_count(self) -> int:
        return len(self.data)
