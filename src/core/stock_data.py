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
    enforce_price_bounds: bool = True
    enforce_positive_prices: bool = True
    allow_missing_prices: bool = False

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
        self.validate_frame(
            self.data,
            require_sorted=True,
            enforce_price_bounds=self.enforce_price_bounds,
            enforce_positive_prices=self.enforce_positive_prices,
            allow_missing_prices=self.allow_missing_prices,
        )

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
        enforce_price_bounds: bool = True,
        enforce_positive_prices: bool = True,
        allow_missing_prices: bool = False,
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
        price_values = prices.to_numpy(dtype=float)
        finite_rows = np.isfinite(price_values).all(axis=1)
        missing_rows = np.isnan(price_values).all(axis=1)
        if allow_missing_prices:
            if not np.logical_or(finite_rows, missing_rows).all():
                raise DataValidationError(
                    "Aligned price rows must be entirely finite or entirely missing."
                )
        elif not finite_rows.all():
            raise DataValidationError("OHLC and Final prices must be finite.")
        complete_prices = prices.loc[finite_rows]
        if enforce_positive_prices and (complete_prices <= 0).to_numpy().any():
            raise DataValidationError("OHLC and Final prices must be positive.")
        if (frame[VOLUME].dropna() < 0).any() or (frame[VALUE].dropna() < 0).any():
            raise DataValidationError("Volume and Value cannot be negative.")
        # ``Final`` is the exchange's official settlement/weighted closing
        # value, not an intraday trade tick. Historical rounding and corporate
        # action adjustments can place it just outside the reported high/low.
        if enforce_price_bounds:
            trade_prices = complete_prices.loc[:, (OPEN, CLOSE)]
            if (complete_prices[HIGH] < trade_prices.max(axis=1)).any():
                raise DataValidationError("High must be at least Open and Close.")
            if (complete_prices[LOW] > trade_prices.min(axis=1)).any():
                raise DataValidationError("Low must be at most Open and Close.")

    @property
    def start_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.data[DATE_COLUMN].iloc[0])

    @property
    def end_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.data[DATE_COLUMN].iloc[-1])

    @property
    def row_count(self) -> int:
        return len(self.data)

    def __len__(self) -> int:
        """Return the number of daily observations for pipeline reporting."""
        return self.row_count

    def with_data(self, data: pd.DataFrame) -> "StockData":
        """Return a validated replacement while preserving source identity."""
        return type(self)(
            symbol=self.symbol,
            data=data,
            provenance=self.provenance,
            enforce_price_bounds=self.enforce_price_bounds,
            enforce_positive_prices=self.enforce_positive_prices,
            allow_missing_prices=self.allow_missing_prices,
        )

    def with_validation_policy(
        self,
        *,
        enforce_price_bounds: bool,
        enforce_positive_prices: bool,
        allow_missing_prices: bool = False,
    ) -> "StockData":
        """Revalidate this stock under an explicit downstream policy.

        Raw ingestion may deliberately relax repairable price invariants. A
        preprocessing boundary uses this method to promote cleaned data back
        to the strict canonical contract without losing source provenance.
        """
        policies = {
            "enforce_price_bounds": enforce_price_bounds,
            "enforce_positive_prices": enforce_positive_prices,
            "allow_missing_prices": allow_missing_prices,
        }
        if any(not isinstance(value, bool) for value in policies.values()):
            raise TypeError("Stock validation policies must be boolean.")
        return type(self)(
            symbol=self.symbol,
            data=self.data,
            provenance=self.provenance,
            **policies,
        )
