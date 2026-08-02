"""Domain exceptions raised at data-loader boundaries."""

from __future__ import annotations

from src.core.exceptions import IranStockAIException
from src.core.exceptions import DataValidationError


class LoaderError(IranStockAIException):
    """Base exception for loader source and parsing failures."""


class LoaderConfigurationError(LoaderError, ValueError):
    """Raised when factory configuration is incompatible with a loader."""


class UnknownLoaderError(LoaderConfigurationError):
    """Raised when a requested loader kind is not registered."""


class LoaderExecutionError(LoaderError, RuntimeError):
    """Raised when an unexpected failure escapes a public loader operation."""

    def __init__(
        self,
        *,
        loader_name: str,
        operation: str,
        source: object,
        cause: Exception,
    ) -> None:
        self.loader_name = loader_name
        self.operation = operation
        self.source = source
        self.cause_type = type(cause).__name__
        super().__init__(
            f"{loader_name}.{operation} failed unexpectedly for source "
            f"{source!r}: {self.cause_type}: {cause}"
        )


class SourceAccessError(LoaderError, OSError):
    """Raised when a loader source is missing, invalid, or unreadable."""


class SourceTooLargeError(LoaderError, ValueError):
    """Raised when a source exceeds its configured safety limit."""


class CSVParseError(LoaderError, ValueError):
    """Raised when CSV decoding or parsing fails."""


class EmptySourceError(LoaderError, ValueError):
    """Raised when a required loader source contains no input files."""


class DuplicateSymbolError(LoaderError, ValueError):
    """Raised when multiple files resolve to the same normalized symbol."""


class BatchLoadError(LoaderError, RuntimeError):
    """Raised after a batch finishes with one or more file failures."""

    def __init__(self, message: str, result: object) -> None:
        super().__init__(message)
        self.result = result


class MarketDataValidationError(DataValidationError):
    """Raised when market-context data violates its schema or invariants."""


class MetadataValidationError(DataValidationError):
    """Raised when symbol-master metadata violates its schema or invariants."""
