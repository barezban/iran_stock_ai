"""Tests for typed loader source and result contracts."""

from __future__ import annotations

from inspect import signature
from pathlib import Path
from typing import get_type_hints

import pandas as pd
import pytest

from src.core.stock_data import StockData
from src.loaders import (
    BaseLoader,
    CSVLoader,
    MarketLoader,
    MetadataLoader,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
)


def test_base_loader_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseLoader()


@pytest.mark.parametrize(
    "loader",
    [CSVLoader(), MarketLoader(), MetadataLoader(), StockDirectoryLoader()],
)
def test_every_public_loader_implements_base_contract(loader) -> None:
    assert isinstance(loader, BaseLoader)


def test_csv_loader_declares_stock_data_result() -> None:
    hints = get_type_hints(CSVLoader.load)

    assert hints["return"] is StockData
    assert "source" in signature(CSVLoader.load).parameters


def test_dataframe_loaders_declare_dataframe_results() -> None:
    assert get_type_hints(MarketLoader.load)["return"] is pd.DataFrame
    assert get_type_hints(MetadataLoader.load)["return"] is pd.DataFrame


def test_directory_loader_supports_explicit_source_override(tmp_path: Path) -> None:
    configured_loader = StockDirectoryLoader(
        config=StockDirectoryLoaderConfig(allow_empty=True)
    )

    result = configured_loader.load(source=tmp_path)

    assert result == {}
    source_parameter = signature(StockDirectoryLoader.load).parameters["source"]
    assert source_parameter.default is None
