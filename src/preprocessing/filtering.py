"""Causal and explicit liquidity screening."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

from config.constants import VALUE, VOLUME
from src.core.exceptions import DataValidationError

from .base import StockDataPreprocessor


LiquidityAction = Literal["flag", "drop"]


@dataclass(frozen=True, slots=True)
class LiquidityFilterConfig:
    """Rolling liquidity thresholds and an explicit retention policy."""

    min_average_volume: float = 1_000.0
    min_average_value: float | None = None
    window: int = 20
    min_periods: int = 1
    action: LiquidityAction = "flag"
    output_column: str = "IsLiquid"

    def __post_init__(self) -> None:
        if not np.isfinite(self.min_average_volume) or self.min_average_volume < 0:
            raise ValueError("min_average_volume must be finite and non-negative.")
        if self.min_average_value is not None and (
            not np.isfinite(self.min_average_value) or self.min_average_value < 0
        ):
            raise ValueError("min_average_value must be finite and non-negative.")
        if self.window <= 0:
            raise ValueError("window must be positive.")
        if not 1 <= self.min_periods <= self.window:
            raise ValueError("min_periods must be between one and window.")
        if self.action not in {"flag", "drop"}:
            raise ValueError("action must be 'flag' or 'drop'.")
        if not self.output_column.strip():
            raise ValueError("output_column cannot be blank.")


class LiquidityFilter(StockDataPreprocessor):
    """Flag rolling liquidity by default; drop rows only when explicitly requested."""

    def __init__(
        self,
        min_volume: float | None = None,
        *,
        config: LiquidityFilterConfig | None = None,
    ) -> None:
        if config is not None and min_volume is not None:
            raise ValueError("Pass either min_volume or config, not both.")
        self.config = config or LiquidityFilterConfig(
            min_average_volume=1_000.0 if min_volume is None else min_volume
        )
        # Compatibility attribute for callers of the former single-threshold API.
        self.min_volume = self.config.min_average_volume
        super().__init__(name="liquidity_filter", cache_config=asdict(self.config))

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        required = [VOLUME]
        if self.config.min_average_value is not None:
            required.append(VALUE)
        missing = [column for column in required if column not in frame]
        if missing:
            raise DataValidationError(f"Liquidity filtering requires columns: {missing}.")
        if self.config.output_column in frame:
            raise DataValidationError(
                f"Liquidity output {self.config.output_column!r} already exists."
            )

        average_volume = pd.to_numeric(frame[VOLUME], errors="coerce").rolling(
            self.config.window,
            min_periods=self.config.min_periods,
        ).mean()
        liquid = average_volume.ge(self.config.min_average_volume)
        if self.config.min_average_value is not None:
            average_value = pd.to_numeric(frame[VALUE], errors="coerce").rolling(
                self.config.window,
                min_periods=self.config.min_periods,
            ).mean()
            liquid &= average_value.ge(self.config.min_average_value)
        liquid = liquid.fillna(False)

        result = frame.copy()
        result[self.config.output_column] = liquid.astype(bool)
        if self.config.action == "drop":
            result = result.loc[liquid].copy()
            if result.empty:
                raise DataValidationError(
                    "Liquidity filtering would remove every observation."
                )
        return result
