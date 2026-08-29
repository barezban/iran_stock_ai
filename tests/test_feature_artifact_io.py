"""Tests for canonical feature artifact persistence and loading."""

from __future__ import annotations

import pandas as pd
import pytest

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
from config.paths import Paths
from src.core import ArtifactContractError, ArtifactStage, StockData
from src.features import FeatureDataReader, FeatureDataWriter, FeatureSet
from src.preprocessing import ProcessedDataWriter


def _stock(symbol: str = "TEST") -> StockData:
    frame = pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2025-01-01", periods=4, freq="D"),
            JALALI_DATE_COLUMN: ["1403/10/12", "1403/10/13", "1403/10/14", "1403/10/15"],
            WEEKDAY_COLUMN: ["Wed", "Thu", "Fri", "Sat"],
            VALUE: [1_000.0, 1_200.0, 1_100.0, 1_300.0],
            VOLUME: [100.0, 120.0, 110.0, 130.0],
            OPEN: [10.0, 11.0, 12.0, 13.0],
            HIGH: [11.0, 12.0, 13.0, 14.0],
            LOW: [9.0, 10.0, 11.0, 12.0],
            CLOSE: [10.5, 11.5, 12.5, 13.5],
            FINAL: [10.4, 11.4, 12.4, 13.4],
        }
    )
    return StockData(symbol, frame)


def _source_reference(paths: Paths, stock: StockData):
    return ProcessedDataWriter(paths).write(
        stock,
        configuration_fingerprint="a" * 64,
        code_version="preprocessing-v1",
    ).reference


def _feature_set(stock: StockData) -> FeatureSet:
    frame = stock.data.copy()
    frame["TestFeature"] = frame[CLOSE].pct_change()
    result = FeatureSet(
        frame,
        metadata={
            "source_columns": tuple(stock.data.columns),
            "generator_order": ("TestFeatures",),
        },
    )
    result.add_feature_group(
        "price_action",
        ["TestFeature"],
        owner_name="TestFeatures",
    )
    return result


def test_feature_writer_and_reader_preserve_schema_identity_and_lineage(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    stock = _stock("کگل")
    source = _source_reference(paths, stock)
    writer = FeatureDataWriter(paths)

    written = writer.write(
        stock.symbol,
        _feature_set(stock),
        source_reference=source,
        configuration_fingerprint="b" * 64,
        code_version="features-v1",
    )
    loaded = FeatureDataReader(paths).read(written.reference)

    assert written.manifest.stage is ArtifactStage.FEATURES
    assert written.manifest.source_artifacts == (source,)
    assert loaded.symbol == stock.symbol
    assert loaded.feature_set.feature_groups == {
        "price_action": ["TestFeature"]
    }
    assert loaded.feature_set.feature_owners == {
        "TestFeature": "TestFeatures"
    }
    pd.testing.assert_frame_equal(
        loaded.feature_set.dataframe,
        _feature_set(stock).dataframe,
    )


def test_feature_writer_reuses_identical_generation(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    stock = _stock()
    source = _source_reference(paths, stock)
    writer = FeatureDataWriter(paths)
    kwargs = {
        "source_reference": source,
        "configuration_fingerprint": "b" * 64,
        "code_version": "features-v1",
    }

    first = writer.write(stock.symbol, _feature_set(stock), **kwargs)
    second = writer.write(stock.symbol, _feature_set(stock), **kwargs)

    assert not first.reused
    assert second.reused
    assert second.reference == first.reference
    assert FeatureDataReader(paths).latest(stock.symbol) == first.reference


def test_feature_writer_rejects_modified_processed_source_values(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    stock = _stock()
    source = _source_reference(paths, stock)
    features = _feature_set(stock)
    features.dataframe.loc[0, CLOSE] *= 2.0

    with pytest.raises(ArtifactContractError, match="altered processed source"):
        FeatureDataWriter(paths).write(
            stock.symbol,
            features,
            source_reference=source,
            configuration_fingerprint="b" * 64,
            code_version="features-v1",
        )
