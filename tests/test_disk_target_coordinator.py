"""Integration tests for processed-to-target disk orchestration."""

from __future__ import annotations

import pandas as pd
import pytest
from types import SimpleNamespace
from src.utils.progress import ProgressStatus, NullProgressReporter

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
    events = []
    coordinator = DiskBackedTargetUniverseCoordinator(
        TargetConfig(horizons=(2,3)),
        paths=paths,
        progress=SimpleNamespace(report=events.append),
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
    assert loaded.horizons == (2,3)
    assert result.write_result.manifest.available_only is False
    assert result.write_result.manifest.rows == result.generation_report.output_rows
    assert loaded.unavailable_rows == result.generation_report.unavailable_rows
    assert events[-1].status is ProgressStatus.COMPLETED
    assert events[-1].completed == events[-1].total == 1
    generation = [e for e in events if e.task_id == 'generation']
    assert generation[-1].completed == generation[-1].total == 6
    assert [e.completed for e in generation] == sorted(e.completed for e in generation)
    assert len({e.run_id for e in events}) == 1
    for symbol in ('A','B','C'):
        local = [e for e in events if e.symbol == symbol]
        assert {e.horizon for e in local if e.horizon is not None} == {2,3}
        assert any(e.operation == 'calculating binary_outcomes' for e in local)
        assert any(e.operation == 'calculating relevance_score' for e in local)
        assert any(e.operation == 'validated stock targets ready' for e in local)
    assert any(e.task_id == 'grading' and e.completed == e.total and e.status is ProgressStatus.COMPLETED for e in events)
    assert any(e.task_id == 'partitions' and e.status is ProgressStatus.RUNNING for e in events)

    first_run = events[-1].run_id
    events.clear()
    reused = coordinator.run(references)
    assert reused.write_result.reused
    assert reused.write_result.manifest.dataset_id == result.write_result.manifest.dataset_id
    assert events[-1].run_id != first_run
    assert sum(e.status is ProgressStatus.REUSED and e.symbol is not None for e in events) == 3
    assert any(e.operation == 'market dataset published' and e.status is ProgressStatus.REUSED for e in events)
    coordinator.progress = NullProgressReporter()
    silent = coordinator.run(references)
    assert silent.write_result.manifest.dataset_id == result.write_result.manifest.dataset_id
    pd.testing.assert_frame_equal(PartitionedTargetDatasetWriter(paths).read(silent.write_result.manifest_path).dataframe,
                                  loaded.dataframe)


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


@pytest.mark.parametrize('error,status', [(OSError('disk full'),ProgressStatus.FAILED),
                                        (KeyboardInterrupt(),ProgressStatus.CANCELLED)])
def test_target_publication_failure_does_not_report_complete(tmp_path, monkeypatch, error, status):
    paths = Paths(project_root=tmp_path)
    references = tuple(_processed_reference(paths,s,float(i)) for i,s in enumerate(('A','B')))
    events = []
    coordinator = DiskBackedTargetUniverseCoordinator(TargetConfig(horizons=(2,)),paths=paths,
        universe_config=UniverseTargetConfig(max_workers=2,cache_enabled=False),
        progress=SimpleNamespace(report=events.append))
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(coordinator.target_writer,'_write_partitions',fail)
    with pytest.raises(type(error)) as caught:
        coordinator.run(references)
    assert caught.value is error
    assert events[-1].status is status and events[-1].completed == 0
    assert not any(e.task_id == 'publication' and e.status is ProgressStatus.COMPLETED for e in events)


@pytest.mark.parametrize('policy', ['raise','skip'])
def test_partial_target_failure_is_visible(tmp_path, monkeypatch, policy):
    from src.targets.generator import TargetGenerator
    from src.targets.disk_coordinator import DiskTargetGenerationError
    paths = Paths(project_root=tmp_path)
    references = tuple(_processed_reference(paths,s,float(i)) for i,s in enumerate(('A','B')))
    events = []
    original = TargetGenerator.generate_with_report
    def generate(self, data, *, symbol=None):
        if symbol == 'B':
            raise ValueError('bad stock')
        return original(self,data,symbol=symbol)
    monkeypatch.setattr(TargetGenerator,'generate_with_report',generate)
    coordinator = DiskBackedTargetUniverseCoordinator(TargetConfig(horizons=(2,)),paths=paths,
        universe_config=UniverseTargetConfig(max_workers=2,cache_enabled=False,error_policy=policy),
        progress=SimpleNamespace(report=events.append))
    if policy == 'raise':
        with pytest.raises(DiskTargetGenerationError):
            coordinator.run(references)
    else:
        result = coordinator.run(references)
        assert result.generation_report.completed_symbols == ('A',)
    assert events[-1].status is ProgressStatus.FAILED
    assert any(e.symbol == 'B' and e.status is ProgressStatus.FAILED for e in events)
    assert not any(e.task_id == 'publication' and e.status is ProgressStatus.COMPLETED for e in events)


def test_reporting_failure_does_not_abort_targets(tmp_path, caplog):
    paths = Paths(project_root=tmp_path)
    reference = _processed_reference(paths,'A',0.)
    def broken(event):
        raise OSError('display gone')
    coordinator = DiskBackedTargetUniverseCoordinator(TargetConfig(horizons=(2,)), paths=paths,
        universe_config=UniverseTargetConfig(cache_enabled=False),progress=SimpleNamespace(report=broken))
    result = coordinator.run((reference,))
    assert result.generation_report.success
    assert sum('Target progress output failed' in record.message for record in caplog.records) == 1
