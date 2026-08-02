"""Validated loader for daily Iranian market-context data."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from config.constants import CSV_EXTENSION, DATE_COLUMN
from src.core.types import PathLikeValue
from src.core.provenance import DATAFRAME_PROVENANCE_ATTR, SourceProvenance

from .base_loader import BaseLoader
from .exceptions import (
    CSVParseError,
    MarketDataValidationError,
    SourceAccessError,
    SourceTooLargeError,
)
from .error_boundary import loader_error_boundary


@dataclass(frozen=True, slots=True)
class MarketLoaderConfig:
    """Schema and parsing configuration for market-context CSV files."""

    date_column: str = DATE_COLUMN
    market_close_column: str = "TEDPIX_Close"
    equal_weight_column: str = "EqualWeight_Close"
    advance_count_column: str = "AdvanceCount"
    decline_count_column: str = "DeclineCount"
    up_volume_column: str = "UpVolume"
    down_volume_column: str = "DownVolume"
    market_turnover_column: str = "MarketTurnover"
    money_flow_column: str = "MoneyFlow"
    encoding: str = "utf-8-sig"
    delimiter: str = ","
    decimal: str = "."
    thousands: str | None = None
    date_format: str = "%Y-%m-%d"
    max_file_size_bytes: int = 512 * 1024 * 1024
    required_extension: str = CSV_EXTENSION

    def __post_init__(self) -> None:
        column_names = self.required_columns
        if any(not column.strip() for column in column_names):
            raise ValueError("Market schema column names cannot be blank.")
        if len(set(column_names)) != len(column_names):
            raise ValueError("Market schema column names must be unique.")
        if not self.encoding.strip():
            raise ValueError("encoding cannot be blank.")
        if len(self.delimiter) != 1 or len(self.decimal) != 1:
            raise ValueError("delimiter and decimal must each be one character.")
        if self.delimiter == self.decimal:
            raise ValueError("delimiter and decimal characters must differ.")
        if self.thousands is not None and len(self.thousands) != 1:
            raise ValueError("thousands must be one character when provided.")
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be positive.")
        extension = self.required_extension.strip().lower()
        if not extension.startswith(".") or len(extension) == 1:
            raise ValueError("required_extension must begin with a dot.")
        object.__setattr__(self, "required_extension", extension)

    @property
    def numeric_columns(self) -> tuple[str, ...]:
        return (
            self.market_close_column,
            self.equal_weight_column,
            self.advance_count_column,
            self.decline_count_column,
            self.up_volume_column,
            self.down_volume_column,
            self.market_turnover_column,
            self.money_flow_column,
        )

    @property
    def required_columns(self) -> tuple[str, ...]:
        return (self.date_column, *self.numeric_columns)


class MarketLoader(BaseLoader[PathLikeValue, pd.DataFrame]):
    """Load chronologically ordered market context with strict validation."""

    def __init__(self, config: MarketLoaderConfig | None = None) -> None:
        self.config = config or MarketLoaderConfig()

    @loader_error_boundary
    def load(self, source: PathLikeValue) -> pd.DataFrame:
        filepath = Path(source).expanduser().resolve()
        self._validate_source(filepath)
        dtype_mapping: dict[Hashable, str] = {
            column: "float64" for column in self.config.numeric_columns
        }
        parse_dates: list[str] = [self.config.date_column]
        bad_line_policy: Literal["error"] = "error"

        try:
            frame = pd.read_csv(
                filepath,
                encoding=self.config.encoding,
                sep=self.config.delimiter,
                decimal=self.config.decimal,
                thousands=self.config.thousands,
                dtype=dtype_mapping,
                parse_dates=parse_dates,
                date_format=self.config.date_format,
                on_bad_lines=bad_line_policy,
                low_memory=False,
            )
        except UnicodeError as error:
            raise CSVParseError(
                f"Unable to decode market CSV {filepath} using "
                f"{self.config.encoding!r}."
            ) from error
        except (pd.errors.ParserError, ValueError, TypeError) as error:
            raise CSVParseError(f"Unable to parse market CSV {filepath}: {error}") from error
        except OSError as error:
            raise SourceAccessError(f"Unable to read market CSV {filepath}.") from error

        try:
            self.validate(frame)
        except MarketDataValidationError as error:
            raise MarketDataValidationError(
                f"Invalid market CSV {filepath}: {error}"
            ) from error

        result = frame.sort_values(self.config.date_column).reset_index(drop=True)
        result.attrs[DATAFRAME_PROVENANCE_ATTR] = SourceProvenance.capture(
            filepath,
            loader_name=type(self).__name__,
            config=self.config,
        )
        return result

    def validate(self, frame: pd.DataFrame) -> None:
        """Validate market schema, dates, breadth, liquidity, and index levels."""
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise MarketDataValidationError("Market data cannot be empty.")
        if not frame.columns.is_unique:
            raise MarketDataValidationError("Market data columns must be unique.")
        missing = [
            column for column in self.config.required_columns if column not in frame
        ]
        if missing:
            raise MarketDataValidationError(
                f"Missing required market columns: {missing}."
            )

        try:
            dates = pd.to_datetime(
                frame[self.config.date_column],
                format=self.config.date_format,
                errors="raise",
            )
        except (TypeError, ValueError) as error:
            raise MarketDataValidationError("Market dates must be valid.") from error
        if dates.isna().any():
            raise MarketDataValidationError("Market dates cannot be missing.")
        if dates.duplicated().any():
            raise MarketDataValidationError("Market dates must be unique.")

        numeric = frame.loc[:, self.config.numeric_columns]
        if any(not pd.api.types.is_numeric_dtype(numeric[column]) for column in numeric):
            raise MarketDataValidationError("All market context columns must be numeric.")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise MarketDataValidationError("Market context values must be finite.")
        if (frame[self.config.market_close_column] <= 0).any():
            raise MarketDataValidationError("TEDPIX close values must be positive.")
        if (frame[self.config.equal_weight_column] <= 0).any():
            raise MarketDataValidationError(
                "Equal-weight close values must be positive."
            )
        non_negative = (
            self.config.advance_count_column,
            self.config.decline_count_column,
            self.config.up_volume_column,
            self.config.down_volume_column,
            self.config.market_turnover_column,
        )
        if (frame.loc[:, non_negative] < 0).to_numpy().any():
            raise MarketDataValidationError(
                "Market counts, directional volumes, and turnover cannot be negative."
            )

    def _validate_source(self, filepath: Path) -> None:
        if not filepath.exists():
            raise SourceAccessError(f"Market CSV does not exist: {filepath}.")
        if not filepath.is_file():
            raise SourceAccessError(f"Market CSV source is not a file: {filepath}.")
        if filepath.suffix.lower() != self.config.required_extension:
            raise SourceAccessError(
                f"Market CSV must use {self.config.required_extension!r}: {filepath}."
            )
        try:
            file_size = filepath.stat().st_size
        except OSError as error:
            raise SourceAccessError(f"Unable to inspect market CSV {filepath}.") from error
        if file_size == 0:
            raise SourceAccessError(f"Market CSV is empty: {filepath}.")
        if file_size > self.config.max_file_size_bytes:
            raise SourceTooLargeError(
                f"Market CSV {filepath} is {file_size} bytes; configured maximum is "
                f"{self.config.max_file_size_bytes} bytes."
            )
