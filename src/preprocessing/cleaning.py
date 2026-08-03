"""General stock-history cleaning stage."""

from __future__ import annotations

import pandas as pd

from config.constants import DATE_COLUMN

from .base import StockDataPreprocessor


class DataCleaner(StockDataPreprocessor):
    """Chronologically order stock history without discarding observations."""

    def __init__(self) -> None:
        super().__init__(name="data_cleaner")

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)
