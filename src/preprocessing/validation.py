"""Configurable financial-data validation stage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config.constants import CLOSE, DATE_COLUMN, FINAL, HIGH, LOW, OPEN, VOLUME
from src.core.stock_data import StockData

from .base import StockDataPreprocessor
from .exceptions import FinancialDataValidationError, FinancialViolation


@dataclass(frozen=True, slots=True)
class FinancialValidationConfig:
    """Financial invariants enforced after raw ingestion.

    Validation is strict by default because this stage represents the cleaned
    canonical boundary. Rules may be explicitly relaxed for research only.
    """

    enforce_price_bounds: bool = True
    enforce_positive_prices: bool = True
    require_finite_ohlcv: bool = True
    enforce_nonnegative_volume: bool = True
    max_error_examples: int = 5

    def __post_init__(self) -> None:
        if not isinstance(self.enforce_price_bounds, bool):
            raise TypeError("enforce_price_bounds must be boolean.")
        if not isinstance(self.enforce_positive_prices, bool):
            raise TypeError("enforce_positive_prices must be boolean.")
        if self.max_error_examples <= 0:
            raise ValueError("max_error_examples must be positive.")


class FinancialDataValidator(StockDataPreprocessor):
    """Validate OHLCV invariants with structured, contextual failures."""

    def __init__(self, config: FinancialValidationConfig | None = None) -> None:
        self.config = config or FinancialValidationConfig()
        super().__init__(
            name="financial_data_validator",
            cache_config={
                "enforce_price_bounds": self.config.enforce_price_bounds,
                "enforce_positive_prices": self.config.enforce_positive_prices,
                "require_finite_ohlcv": self.config.require_finite_ohlcv,
                "enforce_nonnegative_volume": (
                    self.config.enforce_nonnegative_volume
                ),
                "max_error_examples": self.config.max_error_examples,
            },
        )

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Validate a standalone frame using the configured canonical rules."""
        self._validate(
            frame,
            enforce_price_bounds=self.config.enforce_price_bounds,
            enforce_positive_prices=self.config.enforce_positive_prices,
            symbol=None,
            source=None,
        )
        return frame

    def transform_frame_for_stock(
        self,
        frame: pd.DataFrame,
        stock: StockData,
    ) -> pd.DataFrame:
        """Validate canonical rules while retaining source error context."""
        source = stock.provenance.source_path if stock.provenance else None
        self._validate(
            frame,
            enforce_price_bounds=self.config.enforce_price_bounds,
            enforce_positive_prices=self.config.enforce_positive_prices,
            symbol=stock.symbol,
            source=source,
        )
        return frame

    def _validate(
        self,
        frame: pd.DataFrame,
        *,
        enforce_price_bounds: bool,
        enforce_positive_prices: bool,
        symbol: str | None,
        source: Path | None,
    ) -> None:
        masks: list[tuple[str, pd.Series]] = []
        ohlcv_columns = (OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME)

        if self.config.require_finite_ohlcv:
            numeric = frame.loc[:, ohlcv_columns].to_numpy(dtype=float)
            masks.append(
                (
                    "non_finite_ohlcv",
                    pd.Series(~np.isfinite(numeric).all(axis=1), index=frame.index),
                )
            )
        if self.config.enforce_nonnegative_volume:
            masks.append(("negative_volume", frame[VOLUME] < 0))
        if enforce_positive_prices:
            masks.append(
                (
                    "non_positive_prices",
                    frame.loc[:, (OPEN, HIGH, LOW, CLOSE, FINAL)].le(0).any(axis=1),
                )
            )
        if enforce_price_bounds:
            masks.extend(
                (
                    ("high_below_low", frame[HIGH] < frame[LOW]),
                    ("high_below_open", frame[HIGH] < frame[OPEN]),
                    ("high_below_close", frame[HIGH] < frame[CLOSE]),
                    ("low_above_open", frame[LOW] > frame[OPEN]),
                    ("low_above_close", frame[LOW] > frame[CLOSE]),
                )
            )

        violations = tuple(
            self._violation(rule, mask, frame)
            for rule, mask in masks
            if bool(mask.fillna(True).any())
        )
        if violations:
            raise FinancialDataValidationError(
                symbol=symbol,
                source=source,
                violations=violations,
            )

    def _violation(
        self,
        rule: str,
        mask: pd.Series,
        frame: pd.DataFrame,
    ) -> FinancialViolation:
        normalized_mask = mask.fillna(True).astype(bool)
        if DATE_COLUMN in frame:
            examples = frame.loc[normalized_mask, DATE_COLUMN]
        else:
            examples = pd.Series(frame.index[normalized_mask])
        dates = tuple(
            str(value)
            for value in examples.iloc[: self.config.max_error_examples].tolist()
        )
        return FinancialViolation(
            rule=rule,
            count=int(normalized_mask.sum()),
            example_dates=dates,
        )
