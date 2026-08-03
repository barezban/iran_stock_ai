"""Duplicate trading-date resolution stage."""

from __future__ import annotations

import pandas as pd

from src.core.duplicates import (
    DuplicateResolutionConfig,
    resolve_duplicate_dates,
)

from .base import StockDataPreprocessor


class DuplicateHandler(StockDataPreprocessor):
    """Apply the shared, auditable duplicate trading-date policy."""

    def __init__(self, config: DuplicateResolutionConfig | None = None) -> None:
        self.config = config or DuplicateResolutionConfig()
        super().__init__(
            name="duplicate_handler",
            cache_config={
                "policy": self.config.policy,
                "date_column": self.config.date_column,
                "optional_column_policy": self.config.optional_column_policy,
            },
        )

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        resolved, _ = resolve_duplicate_dates(frame, self.config)
        return resolved
