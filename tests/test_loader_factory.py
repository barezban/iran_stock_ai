"""Tests for configuration-driven loader construction."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from config.paths import Paths
from src.core.stock_data import StockData
from src.core.types import PathLikeValue
from src.loaders import (
    BaseLoader,
    CSVLoader,
    CSVLoaderConfig,
    LoaderConfigurationError,
    LoaderFactory,
    MarketLoader,
    MarketLoaderConfig,
    MetadataLoader,
    MetadataLoaderConfig,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
    UnknownLoaderError,
)


class StubStockLoader(BaseLoader[PathLikeValue, StockData]):
    """Minimal injectable dependency used to verify factory wiring."""

    def load(self, source: PathLikeValue) -> StockData:
        raise AssertionError(f"Unexpected load call for {source}")


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("csv", CSVLoader),
        ("directory", StockDirectoryLoader),
        ("market", MarketLoader),
        ("metadata", MetadataLoader),
    ],
)
def test_factory_creates_every_public_loader(
    name: str, expected_type: type[BaseLoader[object, object]]
) -> None:
    assert isinstance(LoaderFactory.create(name), expected_type)


def test_factory_normalizes_loader_name_and_returns_fresh_instances() -> None:
    first = LoaderFactory.create(" CSV ")
    second = LoaderFactory.create("csv")

    assert isinstance(first, CSVLoader)
    assert first is not second


def test_factory_injects_each_loader_config() -> None:
    csv_config = CSVLoaderConfig(delimiter=";")
    market_config = MarketLoaderConfig(delimiter=";")
    metadata_config = MetadataLoaderConfig(delimiter=";")
    directory_config = StockDirectoryLoaderConfig(max_workers=2)

    assert LoaderFactory.create("csv", config=csv_config).config is csv_config
    assert LoaderFactory.create("market", config=market_config).config is market_config
    assert (
        LoaderFactory.create("metadata", config=metadata_config).config
        is metadata_config
    )
    assert (
        LoaderFactory.create("directory", config=directory_config).config
        is directory_config
    )


def test_directory_factory_injects_paths_file_loader_and_logger(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    file_loader = StubStockLoader()
    logger = logging.getLogger("tests.loader_factory")

    result = LoaderFactory.create(
        "directory",
        paths=paths,
        stock_loader=file_loader,
        logger=logger,
    )

    assert result.paths is paths
    assert result.loader is file_loader
    assert result.logger is logger


def test_directory_factory_builds_csv_dependency_from_config() -> None:
    csv_config = CSVLoaderConfig(delimiter=";")

    result = LoaderFactory.create("directory", csv_config=csv_config)

    assert isinstance(result.loader, CSVLoader)
    assert result.loader.config is csv_config


def test_factory_rejects_mismatched_config() -> None:
    with pytest.raises(LoaderConfigurationError, match="CSVLoaderConfig"):
        LoaderFactory.create("csv", config=MarketLoaderConfig())


@pytest.mark.parametrize("name", ["unknown", "", "   "])
def test_factory_rejects_unknown_or_blank_names(name: str) -> None:
    with pytest.raises(UnknownLoaderError, match="loader|Loader"):
        LoaderFactory.create(name)


def test_factory_rejects_directory_only_options_for_other_loaders() -> None:
    with pytest.raises(LoaderConfigurationError, match="csv_config"):
        LoaderFactory.create("market", csv_config=CSVLoaderConfig())


def test_available_loaders_is_stable_and_immutable() -> None:
    assert LoaderFactory.available_loaders() == (
        "csv",
        "directory",
        "market",
        "metadata",
    )
