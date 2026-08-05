"""Configuration-driven loader for one stock CSV file."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping

import pandas as pd

from config.constants import (
    CLOSE,
    CSV_EXTENSION,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from src.core.exceptions import DataValidationError, DuplicateDateError
from src.core.duplicates import (
    DuplicateResolutionConfig,
    resolve_duplicate_dates,
)
from src.core.stock_data import StockData
from src.core.provenance import SourceProvenance
from src.core.types import PathLikeValue

from .base_loader import BaseLoader
from .exceptions import CSVParseError, SourceAccessError, SourceTooLargeError
from .error_boundary import loader_error_boundary
from .validator import DataValidator


def _default_dtypes() -> dict[str, str]:
    return {
        JALALI_DATE_COLUMN: "string",
        WEEKDAY_COLUMN: "string",
        VALUE: "float64",
        VOLUME: "float64",
        OPEN: "float64",
        HIGH: "float64",
        LOW: "float64",
        CLOSE: "float64",
        FINAL: "float64",
    }


@dataclass(frozen=True, slots=True)
class CSVLoaderConfig:
    """Validated parsing and raw-boundary policies.

    Repairable price bounds and non-positive exchange sentinels are admitted by
    default so the preprocessing pipeline can handle them explicitly. Set both
    enforcement flags to ``True`` when loading an already canonical source.
    """

    encoding: str = "utf-8-sig"
    delimiter: str = ","
    decimal: str = "."
    thousands: str | None = None
    na_values: tuple[str, ...] = ("", "NA", "N/A", "null", "None")
    keep_default_na: bool = True
    low_memory: bool = False
    date_format: str = "%Y-%m-%d"
    max_file_size_bytes: int = 512 * 1024 * 1024
    required_extension: str = CSV_EXTENSION
    dtypes: Mapping[str, str] = field(default_factory=_default_dtypes)
    normalize_column_case: bool = True
    enforce_price_bounds: bool = False
    enforce_positive_prices: bool = False
    duplicate_resolution: DuplicateResolutionConfig = field(
        default_factory=DuplicateResolutionConfig
    )

    def __post_init__(self) -> None:
        if not self.encoding.strip():
            raise ValueError("encoding cannot be blank.")
        if len(self.delimiter) != 1:
            raise ValueError("delimiter must be one character.")
        if len(self.decimal) != 1:
            raise ValueError("decimal must be one character.")
        if self.thousands is not None and len(self.thousands) != 1:
            raise ValueError("thousands must be one character when provided.")
        if self.delimiter == self.decimal:
            raise ValueError("delimiter and decimal characters must differ.")
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be positive.")
        extension = self.required_extension.strip().lower()
        if not extension.startswith(".") or len(extension) == 1:
            raise ValueError("required_extension must begin with a dot.")
        object.__setattr__(self, "required_extension", extension)
        object.__setattr__(self, "dtypes", MappingProxyType(dict(self.dtypes)))
        if not isinstance(self.enforce_price_bounds, bool):
            raise TypeError("enforce_price_bounds must be boolean.")
        if not isinstance(self.enforce_positive_prices, bool):
            raise TypeError("enforce_positive_prices must be boolean.")
        if not isinstance(self.duplicate_resolution, DuplicateResolutionConfig):
            raise TypeError(
                "duplicate_resolution must be a DuplicateResolutionConfig."
            )


class CSVLoader(BaseLoader[PathLikeValue, StockData]):
    """Parse one stock CSV into a schema-safe, potentially repairable stock."""

    def __init__(self, config: CSVLoaderConfig | None = None) -> None:
        self.config = config or CSVLoaderConfig()

    @loader_error_boundary
    def load(self, source: PathLikeValue) -> StockData:
        filepath = Path(source).expanduser().resolve()
        self._validate_source(filepath)

        try:
            parse_dates: list[str] = [str(DATE_COLUMN)]
            bad_line_policy: Literal["error"] = "error"
            dtype_mapping: dict[Hashable, str] = {
                column: dtype for column, dtype in self.config.dtypes.items()
            }
            if self.config.normalize_column_case:
                dtype_mapping.update(
                    {
                        column.casefold(): dtype
                        for column, dtype in self.config.dtypes.items()
                    }
                )
            frame = pd.read_csv(
                filepath,
                encoding=self.config.encoding,
                sep=self.config.delimiter,
                decimal=self.config.decimal,
                thousands=self.config.thousands,
                na_values=list(self.config.na_values),
                keep_default_na=self.config.keep_default_na,
                low_memory=self.config.low_memory,
                dtype=dtype_mapping,
                parse_dates=parse_dates,
                date_format=self.config.date_format,
                on_bad_lines=bad_line_policy,
            )
        except UnicodeError as error:
            raise CSVParseError(
                f"Unable to decode stock CSV {filepath} using "
                f"{self.config.encoding!r}."
            ) from error
        except (pd.errors.ParserError, ValueError, TypeError) as error:
            raise CSVParseError(f"Unable to parse stock CSV {filepath}: {error}") from error
        except OSError as error:
            raise SourceAccessError(f"Unable to read stock CSV {filepath}.") from error

        try:
            frame = self._normalize_columns(frame)
            frame, _ = resolve_duplicate_dates(
                frame,
                self.config.duplicate_resolution,
            )
            DataValidator.validate(
                frame,
                enforce_price_bounds=self.config.enforce_price_bounds,
                enforce_positive_prices=self.config.enforce_positive_prices,
            )
        except DuplicateDateError as error:
            raise DuplicateDateError(
                f"Invalid stock CSV {filepath}: {error}",
                duplicate_dates=error.duplicate_dates,
            ) from error
        except DataValidationError as error:
            raise DataValidationError(
                f"Invalid stock CSV {filepath}: {error}"
            ) from error

        provenance = SourceProvenance.capture(
            filepath,
            loader_name=type(self).__name__,
            config=self.config,
        )
        return StockData(
            symbol=filepath.stem,
            data=frame,
            provenance=provenance,
            enforce_price_bounds=self.config.enforce_price_bounds,
            enforce_positive_prices=self.config.enforce_positive_prices,
        )

    def _normalize_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Normalize canonical stock headers without altering optional columns."""
        stripped = [str(column).strip() for column in frame.columns]
        if len(set(stripped)) != len(stripped):
            raise DataValidationError(
                "Stock CSV columns must be unique after whitespace normalization."
            )

        canonical_columns = StockData.REQUIRED_COLUMNS
        canonical_by_case = {
            column.casefold(): column for column in canonical_columns
        }
        normalized = [
            canonical_by_case.get(column.casefold(), column)
            if self.config.normalize_column_case
            else column
            for column in stripped
        ]
        if len(set(normalized)) != len(normalized):
            raise DataValidationError(
                "Stock CSV columns must be unique after canonical normalization."
            )

        result = frame.copy()
        result.columns = normalized
        return result

    def _validate_source(self, filepath: Path) -> None:
        if not filepath.exists():
            raise SourceAccessError(f"Stock CSV does not exist: {filepath}.")
        if not filepath.is_file():
            raise SourceAccessError(f"Stock CSV source is not a file: {filepath}.")
        if filepath.suffix.lower() != self.config.required_extension:
            raise SourceAccessError(
                f"Stock CSV must use {self.config.required_extension!r}: {filepath}."
            )
        try:
            file_size = filepath.stat().st_size
        except OSError as error:
            raise SourceAccessError(f"Unable to inspect stock CSV {filepath}.") from error
        if file_size == 0:
            raise SourceAccessError(f"Stock CSV is empty: {filepath}.")
        if file_size > self.config.max_file_size_bytes:
            raise SourceTooLargeError(
                f"Stock CSV {filepath} is {file_size} bytes; configured maximum is "
                f"{self.config.max_file_size_bytes} bytes."
            )
