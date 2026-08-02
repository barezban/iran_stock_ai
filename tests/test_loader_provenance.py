"""Tests for loader source and configuration provenance."""

from __future__ import annotations

import hashlib
from datetime import UTC
from pathlib import Path

import pandas as pd

from config.constants import (
    CLOSE,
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
from src.loaders import (
    DATAFRAME_PROVENANCE_ATTR,
    CSVLoader,
    CSVLoaderConfig,
    MarketLoader,
    MetadataLoader,
    SourceProvenance,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
    configuration_fingerprint,
)


def _write_stock(path: Path) -> None:
    pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01"],
            JALALI_DATE_COLUMN: ["1403-10-12"],
            WEEKDAY_COLUMN: ["Wednesday"],
            VALUE: [1_000_000.0],
            VOLUME: [10_000.0],
            OPEN: [100.0],
            HIGH: [110.0],
            LOW: [95.0],
            CLOSE: [105.0],
            FINAL: [104.0],
        }
    ).to_csv(path, index=False, encoding="utf-8-sig")


def _write_market(path: Path) -> None:
    pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01"],
            "TEDPIX_Close": [2_000_000.0],
            "EqualWeight_Close": [700_000.0],
            "AdvanceCount": [300.0],
            "DeclineCount": [200.0],
            "UpVolume": [1_000.0],
            "DownVolume": [800.0],
            "MarketTurnover": [10_000.0],
            "MoneyFlow": [50.0],
        }
    ).to_csv(path, index=False)


def _write_metadata(path: Path) -> None:
    pd.DataFrame(
        {
            "Symbol": ["FOLD"],
            "Industry": ["Metals"],
            "ListingDate": ["2000-01-01"],
            "Board": ["Main"],
            "IsActive": ["true"],
        }
    ).to_csv(path, index=False)


def test_csv_loader_attaches_complete_content_provenance(tmp_path: Path) -> None:
    source = tmp_path / "FOLD.csv"
    _write_stock(source)

    stock = CSVLoader().load(source)

    assert isinstance(stock.provenance, SourceProvenance)
    provenance = stock.provenance
    assert provenance.source_path == source.resolve()
    assert provenance.source_size_bytes == source.stat().st_size
    assert provenance.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert provenance.loader_name == "CSVLoader"
    assert provenance.source_modified_at.tzinfo is UTC
    assert provenance.loaded_at.tzinfo is UTC


def test_configuration_fingerprint_is_stable_and_configuration_sensitive() -> None:
    default = CSVLoaderConfig()

    assert configuration_fingerprint(default) == configuration_fingerprint(default)
    assert configuration_fingerprint(default) != configuration_fingerprint(
        CSVLoaderConfig(delimiter=";")
    )


def test_dataframe_loaders_attach_provenance_without_data_columns(tmp_path: Path) -> None:
    market_source = tmp_path / "market.csv"
    metadata_source = tmp_path / "metadata.csv"
    _write_market(market_source)
    _write_metadata(metadata_source)

    market = MarketLoader().load(market_source)
    metadata = MetadataLoader().load(metadata_source)

    market_provenance = market.attrs[DATAFRAME_PROVENANCE_ATTR]
    metadata_provenance = metadata.attrs[DATAFRAME_PROVENANCE_ATTR]
    assert isinstance(market_provenance, SourceProvenance)
    assert isinstance(metadata_provenance, SourceProvenance)
    assert market_provenance.loader_name == "MarketLoader"
    assert metadata_provenance.loader_name == "MetadataLoader"
    assert DATAFRAME_PROVENANCE_ATTR not in market.columns
    assert DATAFRAME_PROVENANCE_ATTR not in metadata.columns


def test_directory_report_aggregates_loaded_source_provenance(tmp_path: Path) -> None:
    _write_stock(tmp_path / "FOLD.csv")
    _write_stock(tmp_path / "KHODRO.csv")
    loader = StockDirectoryLoader(
        config=StockDirectoryLoaderConfig(max_workers=2)
    )

    result = loader.load_with_report(tmp_path)

    assert result.report.provenance_count == 2
    assert {item.source_path.name for item in result.report.loaded_provenance} == {
        "FOLD.csv",
        "KHODRO.csv",
    }
