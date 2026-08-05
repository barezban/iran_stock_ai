"""Raw stock-data validation at the loader boundary."""

from __future__ import annotations

import pandas as pd

from src.core.stock_data import StockData


class DataValidator:
    """Validate schema and configured raw policies before construction."""

    REQUIRED_COLUMNS = StockData.REQUIRED_COLUMNS

    @classmethod
    def validate(
        cls,
        df: pd.DataFrame,
        *,
        enforce_price_bounds: bool = True,
        enforce_positive_prices: bool = True,
    ) -> bool:
        StockData.validate_frame(
            df,
            require_sorted=False,
            enforce_price_bounds=enforce_price_bounds,
            enforce_positive_prices=enforce_positive_prices,
        )
        return True
