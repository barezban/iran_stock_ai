"""Integration tests for processed-to-target disk orchestration."""

from __future__ import annotations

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
from src.core import ArtifactStage, StockData
from src.preprocessing import ProcessedDataWriter
from src.targets import (
    DiskBackedTargetUniverseCoordinator,
    DiskTargetCoordinatorConfig,
    PartitionedTargetDatasetWriter,
    TargetConfig,
    UniverseTargetConfig,
)


def _processed_reference(paths: Paths, symbol: str, offset: float):
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    close = pd.Series(range(10), dtype="float64") + 100.0 + offset
    frame = pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: [f"1402/10/{value + 1:02d}" for value in range(10)],
            WEEKDAY_COLUMN: dates.day_name(),
            VALUE: 1_000.0 + close,
            VOLUME: 100.0 + close,
            OPEN: close,
            HIGH: close + 2.0 + offset / 10.0,
            LOW: close - 1.0,
            CLOSE: close + 0.5,
            FINAL: close + 0.5,
        }
    )
    return ProcessedDataWriter(paths).write(
        StockData(symbol, frame),
        configuration_fingerprint="a" * 64,
        code_version="preprocessing-v1",
    ).reference


def test_disk_target_coordinator_reads_processed_and_publishes_lineage_manifest(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    references = (
        _processed_reference(paths, "A", 0.0),
        _processed_reference(paths, "B", 5.0),
        _processed_reference(paths, "C", 10.0),
    )
    coordinator = DiskBackedTargetUniverseCoordinator(
        TargetConfig(horizons=(2,)),
        paths=paths,
        universe_config=UniverseTargetConfig(
            max_workers=2,
            cache_enabled=True,
        ),
        config=DiskTargetCoordinatorConfig(),
    )

    result = coordinator.run(references)

    assert result.generation_report.success
    assert result.generation_report.completed_symbols == ("A", "B", "C")
    assert result.source_references == references
    assert result.write_result.manifest.source_artifacts == references
    assert all(value.stage is ArtifactStage.PROCESSED for value in references)
    assert paths.target_data_dir in result.write_result.dataset_dir.parents
    assert result.write_result.manifest_path.is_file()
    loaded = PartitionedTargetDatasetWriter(paths).read(
        result.write_result.manifest_path
    )
    assert loaded.symbols == ("A", "B", "C")
    assert loaded.horizons == (2,)
    assert result.write_result.manifest.available_only is False
    assert result.write_result.manifest.rows == result.generation_report.output_rows
    assert loaded.unavailable_rows == result.generation_report.unavailable_rows


def test_disk_target_coordinator_discovers_latest_processed_artifacts(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    artifacts = {"B": _processed_reference(paths, "B", 5.0),
                 "A": _processed_reference(paths, "A", 0.0)}
    RunManifestStore(paths.data_dir, paths.processed_data_dir / "runs").publish_collection(
        "preprocessing", artifacts, expected_symbols=("A", "B"),
        stage=ArtifactStage.PROCESSED, configuration_fingerprint="a" * 64,
        code_version="preprocessing-v1",
    )

    result = DiskBackedTargetUniverseCoordinator(
        TargetConfig(horizons=(2,)),
        paths=paths,
        universe_config=UniverseTargetConfig(max_workers=1, cache_enabled=False),
        config=DiskTargetCoordinatorConfig(),
    ).run()

    assert result.generation_report.requested_symbols == ("A", "B")
    assert result.write_result.manifest.source_artifacts == result.source_references
    assert result.write_result.manifest.rows > 0
