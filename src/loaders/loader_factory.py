"""Type-safe, configuration-driven construction of public data loaders."""

from __future__ import annotations

import logging
from typing import Any, Literal, TypeAlias, cast, overload

from config.paths import DEFAULT_PATHS, Paths
from src.core.stock_data import StockData
from src.core.types import PathLikeValue

from .base_loader import BaseLoader
from .csv_loader import CSVLoader, CSVLoaderConfig
from .exceptions import LoaderConfigurationError, UnknownLoaderError
from .market_loader import MarketLoader, MarketLoaderConfig
from .metadata_loader import MetadataLoader, MetadataLoaderConfig
from .stock_directory_loader import (
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
)


LoaderKind = Literal["csv", "directory", "market", "metadata"]
LoaderConfig: TypeAlias = (
    CSVLoaderConfig
    | StockDirectoryLoaderConfig
    | MarketLoaderConfig
    | MetadataLoaderConfig
)


class LoaderFactory:
    """Create fresh loaders with validated configuration and dependencies.

    The factory is deliberately stateless: each call returns a new loader and
    never shares mutable loader state between ingestion jobs. Directory loaders
    may receive a custom per-file loader; otherwise their :class:`CSVLoader` is
    created using ``csv_config``.
    """

    _CONFIG_TYPES: dict[LoaderKind, type[LoaderConfig]] = {
        "csv": CSVLoaderConfig,
        "directory": StockDirectoryLoaderConfig,
        "market": MarketLoaderConfig,
        "metadata": MetadataLoaderConfig,
    }

    @overload
    @classmethod
    def create(
        cls,
        loader_name: Literal["csv"],
        *,
        config: CSVLoaderConfig | None = None,
    ) -> CSVLoader: ...

    @overload
    @classmethod
    def create(
        cls,
        loader_name: Literal["directory"],
        *,
        config: StockDirectoryLoaderConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        stock_loader: BaseLoader[PathLikeValue, StockData] | None = None,
        csv_config: CSVLoaderConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> StockDirectoryLoader: ...

    @overload
    @classmethod
    def create(
        cls,
        loader_name: Literal["market"],
        *,
        config: MarketLoaderConfig | None = None,
    ) -> MarketLoader: ...

    @overload
    @classmethod
    def create(
        cls,
        loader_name: Literal["metadata"],
        *,
        config: MetadataLoaderConfig | None = None,
    ) -> MetadataLoader: ...

    @overload
    @classmethod
    def create(
        cls,
        loader_name: str,
        *,
        config: LoaderConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        stock_loader: BaseLoader[PathLikeValue, StockData] | None = None,
        csv_config: CSVLoaderConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> BaseLoader[Any, Any]: ...

    @classmethod
    def create(
        cls,
        loader_name: str,
        *,
        config: LoaderConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        stock_loader: BaseLoader[PathLikeValue, StockData] | None = None,
        csv_config: CSVLoaderConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> BaseLoader[Any, Any]:
        """Build a loader, rejecting unknown kinds and mismatched options."""
        kind = cls._normalize_kind(loader_name)
        cls._validate_config(kind, config)

        if kind == "directory":
            directory_config = (
                config
                if isinstance(config, StockDirectoryLoaderConfig)
                else StockDirectoryLoaderConfig()
            )
            file_loader = stock_loader or CSVLoader(csv_config)
            return StockDirectoryLoader(
                paths=paths,
                loader=file_loader,
                config=directory_config,
                logger=logger,
            )

        cls._reject_directory_options(
            paths=paths,
            stock_loader=stock_loader,
            csv_config=csv_config,
            logger=logger,
        )
        if kind == "csv":
            return CSVLoader(config if isinstance(config, CSVLoaderConfig) else None)
        if kind == "market":
            return MarketLoader(
                config if isinstance(config, MarketLoaderConfig) else None
            )
        return MetadataLoader(
            config if isinstance(config, MetadataLoaderConfig) else None
        )

    @classmethod
    def available_loaders(cls) -> tuple[LoaderKind, ...]:
        """Return supported loader names in stable order."""
        return tuple(cls._CONFIG_TYPES)

    @classmethod
    def _normalize_kind(cls, loader_name: str) -> LoaderKind:
        if not isinstance(loader_name, str) or not loader_name.strip():
            raise UnknownLoaderError("Loader name must be a non-blank string.")
        normalized = loader_name.strip().casefold()
        if normalized not in cls._CONFIG_TYPES:
            available = ", ".join(cls.available_loaders())
            raise UnknownLoaderError(
                f"Unknown loader {loader_name!r}. Available loaders: {available}."
            )
        return cast(LoaderKind, normalized)

    @classmethod
    def _validate_config(
        cls,
        kind: LoaderKind,
        config: LoaderConfig | None,
    ) -> None:
        expected = cls._CONFIG_TYPES[kind]
        if config is not None and not isinstance(config, expected):
            raise LoaderConfigurationError(
                f"Loader {kind!r} requires {expected.__name__}; received "
                f"{type(config).__name__}."
            )

    @staticmethod
    def _reject_directory_options(
        *,
        paths: Paths,
        stock_loader: BaseLoader[PathLikeValue, StockData] | None,
        csv_config: CSVLoaderConfig | None,
        logger: logging.Logger | None,
    ) -> None:
        supplied: list[str] = []
        if paths is not DEFAULT_PATHS:
            supplied.append("paths")
        if stock_loader is not None:
            supplied.append("stock_loader")
        if csv_config is not None:
            supplied.append("csv_config")
        if logger is not None:
            supplied.append("logger")
        if supplied:
            raise LoaderConfigurationError(
                "Directory-only options cannot be used for this loader: "
                f"{', '.join(supplied)}."
            )
