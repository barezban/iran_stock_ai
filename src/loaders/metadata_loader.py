"""Validated loader for the stock symbol-master metadata table."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable, Literal

import pandas as pd

from config.constants import CSV_EXTENSION, SYMBOL_COLUMN
from src.core.types import PathLikeValue
from src.core.provenance import DATAFRAME_PROVENANCE_ATTR, SourceProvenance

from .base_loader import BaseLoader
from .exceptions import (
    CSVParseError,
    MetadataValidationError,
    SourceAccessError,
    SourceTooLargeError,
)
from .error_boundary import loader_error_boundary


@dataclass(frozen=True, slots=True)
class MetadataLoaderConfig:
    """Schema, boolean vocabulary, and parsing options for symbol metadata."""

    symbol_column: str = SYMBOL_COLUMN
    industry_column: str = "Industry"
    listing_date_column: str = "ListingDate"
    board_column: str = "Board"
    active_column: str = "IsActive"
    encoding: str = "utf-8-sig"
    delimiter: str = ","
    date_format: str = "%Y-%m-%d"
    true_values: tuple[str, ...] = ("true", "1", "yes", "active", "فعال")
    false_values: tuple[str, ...] = ("false", "0", "no", "inactive", "غیرفعال")
    allow_future_listing_dates: bool = False
    max_file_size_bytes: int = 64 * 1024 * 1024
    required_extension: str = CSV_EXTENSION

    def __post_init__(self) -> None:
        if any(not column.strip() for column in self.required_columns):
            raise ValueError("Metadata schema column names cannot be blank.")
        if len(set(self.required_columns)) != len(self.required_columns):
            raise ValueError("Metadata schema column names must be unique.")
        if not self.encoding.strip():
            raise ValueError("encoding cannot be blank.")
        if len(self.delimiter) != 1:
            raise ValueError("delimiter must be one character.")
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be positive.")
        normalized_true = tuple(value.strip().casefold() for value in self.true_values)
        normalized_false = tuple(value.strip().casefold() for value in self.false_values)
        if not normalized_true or not normalized_false:
            raise ValueError("true_values and false_values cannot be empty.")
        overlap = set(normalized_true).intersection(normalized_false)
        if overlap:
            raise ValueError("true_values and false_values cannot overlap.")
        object.__setattr__(self, "true_values", normalized_true)
        object.__setattr__(self, "false_values", normalized_false)
        extension = self.required_extension.strip().lower()
        if not extension.startswith(".") or len(extension) == 1:
            raise ValueError("required_extension must begin with a dot.")
        object.__setattr__(self, "required_extension", extension)

    @property
    def required_columns(self) -> tuple[str, ...]:
        return (
            self.symbol_column,
            self.industry_column,
            self.listing_date_column,
            self.board_column,
            self.active_column,
        )


class MetadataLoader(BaseLoader[PathLikeValue, pd.DataFrame]):
    """Load and normalize a unique, typed stock symbol-master table."""

    def __init__(self, config: MetadataLoaderConfig | None = None) -> None:
        self.config = config or MetadataLoaderConfig()

    @loader_error_boundary
    def load(self, source: PathLikeValue) -> pd.DataFrame:
        filepath = Path(source).expanduser().resolve()
        self._validate_source(filepath)
        bad_line_policy: Literal["error"] = "error"
        dtypes: dict[Hashable, str] = {
            column: "string" for column in self.config.required_columns
        }

        try:
            frame = pd.read_csv(
                filepath,
                encoding=self.config.encoding,
                sep=self.config.delimiter,
                dtype=dtypes,
                on_bad_lines=bad_line_policy,
                low_memory=False,
            )
        except UnicodeError as error:
            raise CSVParseError(
                f"Unable to decode metadata CSV {filepath} using "
                f"{self.config.encoding!r}."
            ) from error
        except (pd.errors.ParserError, ValueError, TypeError) as error:
            raise CSVParseError(
                f"Unable to parse metadata CSV {filepath}: {error}"
            ) from error
        except OSError as error:
            raise SourceAccessError(f"Unable to read metadata CSV {filepath}.") from error

        try:
            result = self.validate_and_normalize(frame)
        except MetadataValidationError as error:
            raise MetadataValidationError(
                f"Invalid metadata CSV {filepath}: {error}"
            ) from error
        result.attrs[DATAFRAME_PROVENANCE_ATTR] = SourceProvenance.capture(
            filepath,
            loader_name=type(self).__name__,
            config=self.config,
        )
        return result

    def validate_and_normalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Validate metadata and return a normalized independent frame."""
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise MetadataValidationError("Metadata cannot be empty.")
        if not frame.columns.is_unique:
            raise MetadataValidationError("Metadata columns must be unique.")
        missing = [
            column for column in self.config.required_columns if column not in frame
        ]
        if missing:
            raise MetadataValidationError(
                f"Missing required metadata columns: {missing}."
            )
        required = frame.loc[:, self.config.required_columns]
        if required.isna().to_numpy().any():
            raise MetadataValidationError(
                "Required metadata fields cannot contain missing values."
            )

        result = frame.copy()
        for column in (
            self.config.symbol_column,
            self.config.industry_column,
            self.config.board_column,
        ):
            result[column] = result[column].astype("string").str.strip()
            if result[column].eq("").any():
                raise MetadataValidationError(
                    f"Metadata column {column!r} cannot contain blank values."
                )

        result[self.config.symbol_column] = result[self.config.symbol_column].map(
            lambda value: unicodedata.normalize("NFC", str(value)).strip()
        ).astype("string")
        normalized_symbols = result[self.config.symbol_column].map(
            lambda value: unicodedata.normalize("NFC", str(value)).casefold()
        )
        if normalized_symbols.duplicated().any():
            duplicates = sorted(
                result.loc[
                    normalized_symbols.duplicated(keep=False),
                    self.config.symbol_column,
                ].unique()
            )
            raise MetadataValidationError(
                f"Metadata symbols must be unique after normalization: {duplicates}."
            )

        try:
            listing_dates = pd.to_datetime(
                result[self.config.listing_date_column],
                format=self.config.date_format,
                errors="raise",
            )
        except (TypeError, ValueError) as error:
            raise MetadataValidationError("Listing dates must be valid.") from error
        if (
            not self.config.allow_future_listing_dates
            and (listing_dates > pd.Timestamp.today().normalize()).any()
        ):
            raise MetadataValidationError("Listing dates cannot be in the future.")
        result[self.config.listing_date_column] = listing_dates

        active_values = result[self.config.active_column].map(
            lambda value: str(value).strip().casefold()
        )
        known_values = set(self.config.true_values).union(self.config.false_values)
        unknown = sorted(set(active_values).difference(known_values))
        if unknown:
            raise MetadataValidationError(
                f"Unknown active-status values: {unknown}."
            )
        truthy = set(self.config.true_values)
        result[self.config.active_column] = active_values.isin(truthy).astype(bool)

        return result.sort_values(
            self.config.symbol_column,
            kind="stable",
        ).reset_index(drop=True)

    def _validate_source(self, filepath: Path) -> None:
        if not filepath.exists():
            raise SourceAccessError(f"Metadata CSV does not exist: {filepath}.")
        if not filepath.is_file():
            raise SourceAccessError(f"Metadata CSV source is not a file: {filepath}.")
        if filepath.suffix.lower() != self.config.required_extension:
            raise SourceAccessError(
                f"Metadata CSV must use {self.config.required_extension!r}: {filepath}."
            )
        try:
            file_size = filepath.stat().st_size
        except OSError as error:
            raise SourceAccessError(f"Unable to inspect metadata CSV {filepath}.") from error
        if file_size == 0:
            raise SourceAccessError(f"Metadata CSV is empty: {filepath}.")
        if file_size > self.config.max_file_size_bytes:
            raise SourceTooLargeError(
                f"Metadata CSV {filepath} is {file_size} bytes; configured maximum is "
                f"{self.config.max_file_size_bytes} bytes."
            )
