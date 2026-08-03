"""Contract tests for the supported :mod:`src.loaders` package API."""

from __future__ import annotations

import src.loaders as loaders


EXPECTED_PUBLIC_API = {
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
}


def test_public_api_is_complete_and_every_export_resolves() -> None:
    assert set(loaders.__all__) == EXPECTED_PUBLIC_API
    assert all(hasattr(loaders, name) for name in loaders.__all__)


def test_public_api_does_not_restore_deprecated_independent_cache_loader() -> None:
    assert "CacheLoader" not in loaders.__all__
    assert not hasattr(loaders, "CacheLoader")


def test_public_exports_are_unique() -> None:
    assert len(loaders.__all__) == len(set(loaders.__all__))
