"""Data loading package.

Loader artifacts must use :class:`src.core.cache.CacheManager` with an explicit
:class:`src.core.cache.CacheIdentity`. The loaders package intentionally does
not provide an independent serialization or cache implementation. All supported
loader APIs are available directly from this package namespace.
"""

from src.core.provenance import (
    DATAFRAME_PROVENANCE_ATTR,
    SourceProvenance,
    configuration_fingerprint,
)
from src.core.duplicates import DuplicateResolutionConfig

from .base_loader import BaseLoader
from .csv_loader import CSVLoader, CSVLoaderConfig
from .error_boundary import loader_error_boundary
from .exceptions import (
    BatchLoadError,
    CSVParseError,
    DuplicateSymbolError,
    EmptySourceError,
    LoaderConfigurationError,
    LoaderError,
    LoaderExecutionError,
    MarketDataValidationError,
    MetadataValidationError,
    SourceAccessError,
    SourceTooLargeError,
    UnknownLoaderError,
)
from .loader_factory import LoaderConfig, LoaderFactory, LoaderKind
from .market_loader import MarketLoader, MarketLoaderConfig
from .metadata_loader import MetadataLoader, MetadataLoaderConfig
from .stock_directory_loader import (
    DirectoryLoadReport,
    DirectoryLoadResult,
    ErrorPolicy,
    FileLoadFailure,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
)
from .validator import DataValidator


__all__ = (
    "BaseLoader",
    "CSVLoader",
    "CSVLoaderConfig",
    "DuplicateResolutionConfig",
    "MarketLoader",
    "MarketLoaderConfig",
    "MetadataLoader",
    "MetadataLoaderConfig",
    "StockDirectoryLoader",
    "StockDirectoryLoaderConfig",
    "DirectoryLoadReport",
    "DirectoryLoadResult",
    "FileLoadFailure",
    "ErrorPolicy",
    "DataValidator",
    "LoaderFactory",
    "LoaderKind",
    "LoaderConfig",
    "loader_error_boundary",
    "SourceProvenance",
    "DATAFRAME_PROVENANCE_ATTR",
    "configuration_fingerprint",
    "LoaderError",
    "LoaderConfigurationError",
    "UnknownLoaderError",
    "LoaderExecutionError",
    "SourceAccessError",
    "SourceTooLargeError",
    "CSVParseError",
    "EmptySourceError",
    "DuplicateSymbolError",
    "BatchLoadError",
    "MarketDataValidationError",
    "MetadataValidationError",
)
