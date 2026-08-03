"""Safe, configuration-driven price normalization."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from config.constants import CLOSE
from src.core.exceptions import DataValidationError

from .base import StockDataPreprocessor


@dataclass(frozen=True, slots=True)
class PriceNormalizationConfig:
    """Configuration for adding a natural-log price without changing raw prices."""

    price_column: str = CLOSE
    output_column: str = "LogClose"
    allow_overwrite: bool = False

    def __post_init__(self) -> None:
        if not self.price_column.strip():
            raise ValueError("price_column cannot be blank.")
        if not self.output_column.strip():
            raise ValueError("output_column cannot be blank.")
        if self.price_column == self.output_column:
            raise ValueError("output_column must differ from price_column.")


class PriceNormalizer(StockDataPreprocessor):
    """Add a finite log-price column while preserving the canonical price data."""

    def __init__(self, config: PriceNormalizationConfig | None = None) -> None:
        self.config = config or PriceNormalizationConfig()
        super().__init__(name="price_normalizer", cache_config=asdict(self.config))

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        source = self.config.price_column
        output = self.config.output_column
        if source not in frame:
            raise DataValidationError(f"Price normalization requires {source!r}.")
        if output in frame and not self.config.allow_overwrite:
            raise DataValidationError(
                f"Price normalization output {output!r} already exists."
            )
        values = pd.to_numeric(frame[source], errors="coerce")
        invalid = values.notna() & ((values <= 0) | ~np.isfinite(values))
        if invalid.any():
            raise DataValidationError(
                f"Cannot log-normalize {source!r}: {int(invalid.sum())} values "
                "are non-positive or non-finite."
            )
        result = frame.copy()
        result[output] = np.log(values)
        return result
