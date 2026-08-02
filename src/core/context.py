"""Validated runtime context shared across pipeline components."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from config.settings import Settings

from .types import DateLike


@dataclass(slots=True)
class Context:
    """Runtime settings and temporal position for one pipeline operation."""

    settings: Settings
    current_date: DateLike | None = None
    fold: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.settings, Settings):
            raise TypeError("settings must be a Settings instance.")
        if self.fold < 0:
            raise ValueError("fold cannot be negative.")
        if self.current_date is not None:
            parsed_date = pd.Timestamp(self.current_date)
            if pd.isna(parsed_date):
                raise ValueError("current_date must be valid when provided.")
            self.current_date = parsed_date

    @property
    def has_current_date(self) -> bool:
        return self.current_date is not None
