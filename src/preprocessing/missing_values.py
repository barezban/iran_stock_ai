"""Causal, configuration-driven missing-value handling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import pandas as pd

from config.constants import DATE_COLUMN
from src.core.stock_data import StockData

from .base import StockDataPreprocessor
from .exceptions import (
    MissingValueConfigurationError,
    MissingValueError,
    MissingValueIssue,
)


MissingStrategy = Literal["error", "forward_fill", "zero", "drop_rows", "leave"]
VALID_STRATEGIES: frozenset[str] = frozenset(
    {"error", "forward_fill", "zero", "drop_rows", "leave"}
)


@dataclass(frozen=True, slots=True)
class MissingValueConfig:
    """Per-column causal imputation and rejection policy."""

    default_strategy: MissingStrategy = "error"
    column_strategies: Mapping[str, MissingStrategy] = field(default_factory=dict)
    forward_fill_limit: int | None = None
    allow_remaining_missing: bool = False
    max_error_examples: int = 5

    def __post_init__(self) -> None:
        if self.default_strategy not in VALID_STRATEGIES:
            raise ValueError(f"Unknown default_strategy: {self.default_strategy!r}.")
        strategies = dict(self.column_strategies)
        if any(not isinstance(column, str) or not column.strip() for column in strategies):
            raise ValueError("Missing-value strategy columns must be non-blank strings.")
        unknown = sorted(set(strategies.values()).difference(VALID_STRATEGIES))
        if unknown:
            raise ValueError(f"Unknown missing-value strategies: {unknown}.")
        if self.forward_fill_limit is not None and self.forward_fill_limit <= 0:
            raise ValueError("forward_fill_limit must be positive when provided.")
        if self.max_error_examples <= 0:
            raise ValueError("max_error_examples must be positive.")
        object.__setattr__(
            self,
            "column_strategies",
            MappingProxyType(strategies),
        )


class MissingValueHandler(StockDataPreprocessor):
    """Handle missing values without reading future observations."""

    def __init__(self, config: MissingValueConfig | None = None) -> None:
        self.config = config or MissingValueConfig()
        super().__init__(
            name="missing_value_handler",
            cache_config={
                "default_strategy": self.config.default_strategy,
                "column_strategies": dict(self.config.column_strategies),
                "forward_fill_limit": self.config.forward_fill_limit,
                "allow_remaining_missing": self.config.allow_remaining_missing,
                "max_error_examples": self.config.max_error_examples,
            },
        )

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self._transform(frame, symbol=None, source=None)

    def transform_frame_for_stock(
        self,
        frame: pd.DataFrame,
        stock: StockData,
    ) -> pd.DataFrame:
        source = stock.provenance.source_path if stock.provenance else None
        return self._transform(frame, symbol=stock.symbol, source=source)

    def _transform(
        self,
        frame: pd.DataFrame,
        *,
        symbol: str | None,
        source: Path | None,
    ) -> pd.DataFrame:
        configured_missing = sorted(
            set(self.config.column_strategies).difference(frame.columns)
        )
        if configured_missing:
            raise MissingValueConfigurationError(
                f"Configured missing-value columns are absent: {configured_missing}."
            )

        result = frame.copy()
        original_missing = result.isna()
        needs_forward_fill = any(
            self._strategy(column) == "forward_fill"
            and bool(original_missing[column].any())
            for column in result.columns
        )
        if needs_forward_fill:
            self._validate_causal_order(result)
        drop_mask = pd.Series(False, index=result.index)
        for column in result.columns:
            strategy = self._strategy(column)
            if strategy == "drop_rows":
                drop_mask |= original_missing[column]
        if bool(drop_mask.any()):
            result = result.loc[~drop_mask].copy()

        issues: list[MissingValueIssue] = []
        for column in result.columns:
            strategy = self._strategy(column)
            if not bool(result[column].isna().any()):
                continue
            if strategy == "forward_fill":
                result[column] = result[column].ffill(
                    limit=self.config.forward_fill_limit
                )
            elif strategy == "zero":
                if not pd.api.types.is_numeric_dtype(result[column]):
                    raise MissingValueConfigurationError(
                        f"Column {column!r} must be numeric for zero filling."
                    )
                result[column] = result[column].fillna(0)

            remaining = result[column].isna()
            must_report = strategy == "error" or (
                strategy != "leave"
                and not self.config.allow_remaining_missing
                and bool(remaining.any())
            )
            if must_report and bool(remaining.any()):
                issues.append(self._issue(column, strategy, remaining, result))

        if issues:
            raise MissingValueError(
                symbol=symbol,
                source=source,
                issues=tuple(issues),
            )
        return result.reset_index(drop=True)

    @staticmethod
    def _validate_causal_order(frame: pd.DataFrame) -> None:
        if DATE_COLUMN not in frame:
            raise MissingValueConfigurationError(
                "Forward filling requires a chronological Date column."
            )
        try:
            dates = pd.to_datetime(frame[DATE_COLUMN], errors="raise")
        except (TypeError, ValueError) as error:
            raise MissingValueConfigurationError(
                "Forward filling requires valid Date values."
            ) from error
        if dates.isna().any() or dates.duplicated().any():
            raise MissingValueConfigurationError(
                "Forward filling requires non-missing, unique Date values."
            )
        if not dates.is_monotonic_increasing:
            raise MissingValueConfigurationError(
                "Forward filling requires Date values in increasing order."
            )

    def _strategy(self, column: str) -> MissingStrategy:
        return self.config.column_strategies.get(
            column,
            self.config.default_strategy,
        )

    def _issue(
        self,
        column: str,
        strategy: MissingStrategy,
        mask: pd.Series,
        frame: pd.DataFrame,
    ) -> MissingValueIssue:
        if DATE_COLUMN in frame:
            examples = frame.loc[mask, DATE_COLUMN]
        else:
            examples = pd.Series(frame.index[mask])
        dates = tuple(
            str(value)
            for value in examples.iloc[: self.config.max_error_examples].tolist()
        )
        return MissingValueIssue(
            column=column,
            strategy=strategy,
            count=int(mask.sum()),
            example_dates=dates,
        )
