"""Tests for atomic canonical persistence of cleaned stock data."""

from __future__ import annotations

import joblib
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
from config.paths import Paths
from src.core.run_manifest import RunManifestStore
from src.core import ArtifactReference, ArtifactStage, StockData
from src.preprocessing import ProcessedDataReader, ProcessedDataWriter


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


def test_writer_atomically_publishes_a_validated_processed_artifact(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    writer = ProcessedDataWriter(paths)
    stock = _stock("کگل")

    result = writer.write(
        stock,
        configuration_fingerprint="a" * 64,
        code_version="preprocessing-v1",
    )

    assert not result.reused
    assert result.manifest.stage is ArtifactStage.PROCESSED
    assert result.manifest.name == "کگل"
    assert result.manifest.rows == len(stock)
    assert result.manifest_path.is_file()
    loaded_manifest = result.reference.load(
        paths.data_dir,
        verify_partitions=True,
    )
    assert loaded_manifest == result.manifest
    payload = joblib.load(result.artifact_dir / "processed.joblib")
    pd.testing.assert_frame_equal(payload, stock.data)
    latest = ArtifactReference.from_json(
        (result.artifact_dir.parent / "LATEST.json").read_text(encoding="utf-8")
    )
    assert latest == result.reference
    assert not list(result.artifact_dir.parent.glob(".tmp-*"))


def test_writer_reuses_an_existing_immutable_generation(tmp_path) -> None:
    writer = ProcessedDataWriter(Paths(project_root=tmp_path))
    stock = _stock()
    kwargs = {
        "configuration_fingerprint": "a" * 64,
        "code_version": "preprocessing-v1",
    }

    first = writer.write(stock, **kwargs)
    second = writer.write(stock, **kwargs)

    assert not first.reused
    assert second.reused
    assert second.artifact_dir == first.artifact_dir
    assert second.reference == first.reference


def test_writer_identity_changes_with_pipeline_configuration(tmp_path) -> None:
    writer = ProcessedDataWriter(Paths(project_root=tmp_path))
    stock = _stock()

    first = writer.write(
        stock,
        configuration_fingerprint="a" * 64,
        code_version="preprocessing-v1",
    )
    second = writer.write(
        stock,
        configuration_fingerprint="b" * 64,
        code_version="preprocessing-v1",
    )

    assert first.manifest.artifact_id != second.manifest.artifact_id
    assert first.artifact_dir.is_dir()
    assert second.artifact_dir.is_dir()


def test_reader_discovers_and_loads_latest_processed_frames(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    writer = ProcessedDataWriter(paths)
    stocks = (_stock("A"), _stock("B"))
    for stock in stocks:
        writer.write(
            stock,
            configuration_fingerprint="a" * 64,
            code_version="preprocessing-v1",
        )
    reader = ProcessedDataReader(paths)

    RunManifestStore(paths.data_dir, paths.processed_data_dir / "runs").publish_collection(
        "preprocessing", {s.symbol: reader.latest(s.symbol) for s in stocks},
        expected_symbols=tuple(s.symbol for s in stocks), stage=ArtifactStage.PROCESSED,
        configuration_fingerprint="a" * 64, code_version="preprocessing-v1",
    )
    references = reader.latest_references()
    loaded = reader.read(reader.latest("A"))

    assert tuple(reference.name for reference in references) == ("A", "B")
    assert loaded.symbol == "A"
    pd.testing.assert_frame_equal(loaded.dataframe, _stock("A").data)
