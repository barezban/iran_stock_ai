"""Authoritative trading-session calendar contracts for portfolio backtests."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.core.cache import fingerprint


def _normalized_session(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        session = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(session) or session.tz is not None or session != session.normalize():
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return session


@dataclass(frozen=True, slots=True)
class TradingSessionCalendar:
    """Explicit point-in-time session sequence used by one backtest.

    The calendar never infers sessions from symbol observations. This prevents
    suspensions and missing source rows from being mistaken for market holidays.
    """

    name: str
    sessions: tuple[pd.Timestamp | str, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Calendar name must be a non-blank string.")
        name = self.name.strip()
        if isinstance(self.sessions, (str, bytes)):
            raise TypeError("sessions must be an iterable of dates.")
        sessions = tuple(
            _normalized_session(value, "calendar session") for value in self.sessions
        )
        if not sessions:
            raise ValueError("Trading calendar sessions cannot be empty.")
        if tuple(sorted(set(sessions))) != sessions:
            raise ValueError(
                "Trading calendar sessions must be unique and strictly increasing."
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "sessions", sessions)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "name": name,
                    "sessions": sessions,
                }
            ),
        )

    @property
    def index(self) -> pd.DatetimeIndex:
        """Return a new immutable-by-convention session index."""
        return pd.DatetimeIndex(self.sessions, name="Date")

    @property
    def start_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.sessions[0])

    @property
    def end_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.sessions[-1])

    def contains(self, value: pd.Timestamp | str) -> bool:
        """Return whether a normalized date belongs to this calendar."""
        return _normalized_session(value, "session") in set(self.sessions)

    def ordinal(self, value: pd.Timestamp | str) -> int:
        """Return the zero-based ordinal of an exact trading session."""
        session = _normalized_session(value, "session")
        try:
            return self.sessions.index(session)
        except ValueError as error:
            raise KeyError(
                f"Date {session.date()} is not a trading session."
            ) from error

    def offset(
        self,
        value: pd.Timestamp | str,
        sessions: int,
    ) -> pd.Timestamp:
        """Return an exact session offset without extending the calendar."""
        if not isinstance(sessions, int) or isinstance(sessions, bool):
            raise TypeError("sessions must be an integer.")
        position = self.ordinal(value) + sessions
        if position < 0 or position >= len(self.sessions):
            raise IndexError("Trading-session offset falls outside the calendar.")
        return pd.Timestamp(self.sessions[position])


__all__ = ["TradingSessionCalendar"]
