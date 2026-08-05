"""General stock-history cleaning stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from config.constants import CLOSE, DATE_COLUMN, FINAL, HIGH, LOW, OPEN

from .base import StockDataPreprocessor


NonPositivePricePolicy = Literal["drop_rows", "error"]


@dataclass(frozen=True, slots=True)
class DataCleaningConfig:
    """Causal repairs permitted between raw and canonical data boundaries."""

    repair_price_bounds: bool = True
    non_positive_price_policy: NonPositivePricePolicy = "drop_rows"

    def __post_init__(self) -> None:
        if not isinstance(self.repair_price_bounds, bool):
            raise TypeError("repair_price_bounds must be boolean.")
        if self.non_positive_price_policy not in ("drop_rows", "error"):
            raise ValueError(
                "non_positive_price_policy must be 'drop_rows' or 'error'."
            )


class DataCleaner(StockDataPreprocessor):
    """Sort raw history and repair explicitly permitted price anomalies.

    Non-positive OHLC/Final rows are exchange sentinels without a defensible
    traded price and are dropped rather than imputed from future data. Reported
    High/Low values are expanded to encompass Open and Close on the same row.
    """

    def __init__(self, config: DataCleaningConfig | None = None) -> None:
        self.config = config or DataCleaningConfig()
        super().__init__(
            name="data_cleaner",
            cache_config={
                "repair_price_bounds": self.config.repair_price_bounds,
                "non_positive_price_policy": (
                    self.config.non_positive_price_policy
                ),
            },
        )

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)
        price_columns = (OPEN, HIGH, LOW, CLOSE, FINAL)
        non_positive = result.loc[:, price_columns].le(0).any(axis=1)
        if bool(non_positive.any()):
            if self.config.non_positive_price_policy == "error":
                raise ValueError(
                    f"Found {int(non_positive.sum())} rows with non-positive prices."
                )
            result = result.loc[~non_positive].reset_index(drop=True)
        if result.empty:
            raise ValueError("Cleaning removed every stock observation.")

        if self.config.repair_price_bounds:
            result[HIGH] = result.loc[:, (HIGH, OPEN, CLOSE)].max(axis=1)
            result[LOW] = result.loc[:, (LOW, OPEN, CLOSE)].min(axis=1)
        return result
