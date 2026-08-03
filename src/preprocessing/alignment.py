"""Authoritative, non-fabricating cross-symbol calendar alignment."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import cast

import pandas as pd

from config.constants import DATE_COLUMN
from src.core.stock_data import StockData
from src.core.types import StockDictionary

from .base import BasePreprocessor
from .exceptions import CalendarAlignmentError


CALENDAR_ALIGNMENT_REPORT_ATTR = "iran_stock_ai.calendar_alignment_report"
IS_OBSERVED = "IsObserved"
IS_LISTED = "IsListed"
IS_MISSING_OBSERVATION = "IsMissingObservation"


def _date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(timestamp):
        raise ValueError(f"{name} cannot be missing.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp.normalize()


def _symbol_identity(symbol: str) -> str:
    return unicodedata.normalize("NFC", symbol).strip().casefold()


@dataclass(frozen=True, slots=True)
class TradingCalendarConfig:
    """Authoritative sessions and point-in-time alignment cutoff."""

    sessions: tuple[pd.Timestamp | str, ...]
    calendar_name: str = "TSE"
    as_of_date: pd.Timestamp | str | None = None
    truncate_after_as_of: bool = True

    def __post_init__(self) -> None:
        if not self.calendar_name.strip():
            raise ValueError("calendar_name cannot be blank.")
        if not self.sessions:
            raise ValueError("Trading calendar sessions cannot be empty.")
        sessions = tuple(_date(value, "calendar session") for value in self.sessions)
        if len(set(sessions)) != len(sessions):
            raise ValueError("Trading calendar sessions must be unique.")
        if tuple(sorted(sessions)) != sessions:
            raise ValueError("Trading calendar sessions must be increasing.")
        cutoff = (
            _date(self.as_of_date, "as_of_date")
            if self.as_of_date is not None
            else sessions[-1]
        )
        if cutoff < sessions[0]:
            raise ValueError("as_of_date cannot precede the first calendar session.")
        bounded = tuple(session for session in sessions if session <= cutoff)
        if not bounded:
            raise ValueError("No calendar sessions exist on or before as_of_date.")
        object.__setattr__(self, "calendar_name", self.calendar_name.strip())
        object.__setattr__(self, "sessions", sessions)
        object.__setattr__(self, "as_of_date", cutoff)

    @property
    def active_sessions(self) -> pd.DatetimeIndex:
        """Return authoritative sessions visible at the configured cutoff."""
        cutoff = cast(pd.Timestamp, self.as_of_date)
        return pd.DatetimeIndex(
            cast(pd.Timestamp, session)
            for session in self.sessions
            if cast(pd.Timestamp, session) <= cutoff
        )


@dataclass(frozen=True, slots=True)
class CalendarAlignmentReport:
    """Per-symbol audit summary attached to an aligned frame."""

    symbol: str
    calendar_name: str
    as_of_date: pd.Timestamp
    listing_date: pd.Timestamp
    source_last_observation: pd.Timestamp
    calendar_sessions: int
    observed_sessions: int
    pre_listing_sessions: int
    missing_observations: int
    truncated_observations: int


class TradingCalendarAligner(
    BasePreprocessor[StockDictionary, StockDictionary],
):
    """Align stocks without imputing price, volume, or trading activity."""

    def __init__(self, config: TradingCalendarConfig) -> None:
        self.config = config
        super().__init__(
            name="trading_calendar_aligner",
            cache_config={
                "sessions": self.config.sessions,
                "calendar_name": self.config.calendar_name,
                "as_of_date": self.config.as_of_date,
                "truncate_after_as_of": self.config.truncate_after_as_of,
            },
        )

    def validate_input(self, data: StockDictionary) -> None:
        if not isinstance(data, dict):
            raise TypeError("TradingCalendarAligner requires a stock dictionary.")
        normalized_keys: set[str] = set()
        for key, stock in data.items():
            if not isinstance(key, str) or not isinstance(stock, StockData):
                raise TypeError("Stock dictionaries must map symbols to StockData.")
            if _symbol_identity(key) != _symbol_identity(stock.symbol):
                raise CalendarAlignmentError(
                    f"Stock dictionary key {key!r} does not match {stock.symbol!r}."
                )
            identity = _symbol_identity(key)
            if identity in normalized_keys:
                raise CalendarAlignmentError(
                    f"Duplicate normalized stock symbol: {key!r}."
                )
            normalized_keys.add(identity)

    def transform(self, data: StockDictionary) -> StockDictionary:
        self.validate_input(data)
        return {
            symbol: self._align(stock)
            for symbol, stock in sorted(data.items(), key=lambda item: item[0])
        }

    def _align(self, stock: StockData) -> StockData:
        sessions = self.config.active_sessions
        cutoff = cast(pd.Timestamp, self.config.as_of_date)
        source = stock.data.copy()
        dates = pd.to_datetime(source[DATE_COLUMN], errors="raise").dt.normalize()
        outside = dates[~dates.isin(pd.DatetimeIndex(self.config.sessions))]
        if not outside.empty:
            examples = tuple(str(value.date()) for value in outside.iloc[:5])
            raise CalendarAlignmentError(
                f"Symbol {stock.symbol!r} contains observations outside calendar "
                f"{self.config.calendar_name!r}: {examples}."
            )
        future_mask = dates > cutoff
        future_count = int(future_mask.sum())
        if future_count and not self.config.truncate_after_as_of:
            raise CalendarAlignmentError(
                f"Symbol {stock.symbol!r} has {future_count} observations after "
                f"as_of_date {cutoff.date()}."
            )
        source = source.loc[~future_mask].copy()
        source_dates = dates.loc[~future_mask]
        if source.empty:
            raise CalendarAlignmentError(
                f"Symbol {stock.symbol!r} has no observations by {cutoff.date()}."
            )

        listing_date = pd.Timestamp(source_dates.min())
        last_observation = pd.Timestamp(source_dates.max())
        source[DATE_COLUMN] = source_dates
        source = source.set_index(DATE_COLUMN)
        aligned = source.reindex(sessions)
        aligned.index.name = DATE_COLUMN
        aligned.reset_index(inplace=True)

        observed = aligned[DATE_COLUMN].isin(source_dates)
        listed = aligned[DATE_COLUMN] >= listing_date
        aligned[IS_OBSERVED] = observed.astype(bool)
        aligned[IS_LISTED] = listed.astype(bool)
        aligned[IS_MISSING_OBSERVATION] = (listed & ~observed).astype(bool)
        aligned.attrs.update(source.attrs)
        aligned.attrs[CALENDAR_ALIGNMENT_REPORT_ATTR] = CalendarAlignmentReport(
            symbol=stock.symbol,
            calendar_name=self.config.calendar_name,
            as_of_date=cutoff,
            listing_date=listing_date,
            source_last_observation=last_observation,
            calendar_sessions=len(sessions),
            observed_sessions=int(observed.sum()),
            pre_listing_sessions=int((~listed).sum()),
            missing_observations=int((listed & ~observed).sum()),
            truncated_observations=future_count,
        )
        return StockData(
            symbol=stock.symbol,
            data=aligned,
            provenance=stock.provenance,
            enforce_price_bounds=stock.enforce_price_bounds,
            enforce_positive_prices=stock.enforce_positive_prices,
            allow_missing_prices=True,
        )
