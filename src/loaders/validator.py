"""Raw stock-data validation at the loader boundary."""

from __future__ import annotations

import pandas as pd

from src.core.stock_data import StockData


class DataValidator:
    """Validate raw frames before sorting and container construction."""

    REQUIRED_COLUMNS = StockData.REQUIRED_COLUMNS

    @classmethod
    def validate(cls, df: pd.DataFrame) -> bool:
        StockData.validate_frame(df, require_sorted=False)
        return True
