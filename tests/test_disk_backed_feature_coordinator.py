"""Tests for all-universe processed-to-feature disk orchestration."""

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
from src.core import StockData
from src.core.artifacts import ArtifactStage
from src.core.run_manifest import RunManifestStore
from src.features import (
    BaseFeatureGenerator,
    DiskBackedFeatureCoordinator,
    DiskFeatureCoordinatorConfig,
    FeatureContext,
    FeatureDataReader,
    FeatureMetadata,
)
from src.preprocessing import ProcessedDataWriter


def _stock(symbol: str, offset: float = 0.0) -> StockData:
    frame = pd.DataFrame(
        {
            DATE_COLUMN: pd.date_range("2025-01-01", periods=4, freq="D"),
            JALALI_DATE_COLUMN: ["1403/10/12", "1403/10/13", "1403/10/14", "1403/10/15"],
            WEEKDAY_COLUMN: ["Wed", "Thu", "Fri", "Sat"],
            VALUE: [1_000.0, 1_200.0, 1_100.0, 1_300.0],
            VOLUME: [100.0, 120.0, 110.0, 130.0],
            OPEN: [10.0 + offset, 11.0 + offset, 12.0 + offset, 13.0 + offset],
            HIGH: [11.0 + offset, 12.0 + offset, 13.0 + offset, 14.0 + offset],
            LOW: [9.0 + offset, 10.0 + offset, 11.0 + offset, 12.0 + offset],
            CLOSE: [10.5 + offset, 11.5 + offset, 12.5 + offset, 13.5 + offset],
            FINAL: [10.4 + offset, 11.4 + offset, 12.4 + offset, 13.4 + offset],
        }
    )
    return StockData(symbol, frame)


class _DiskTestFeature(BaseFeatureGenerator):
    def __init__(self) -> None:
        super().__init__(
            FeatureMetadata(
                name="DiskTestFeature",
                category="price_action",
                version="1",
            )
        )

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        source_columns = tuple(df.columns)
        result = self.prepare_frame(df, context)
        self._add_feature(
            result,
            "DiskReturn",
            result[CLOSE].pct_change(),
        )
        return self.finalize_frame(result, source_columns)


def _publish_processed(paths: Paths) -> None:
    writer = ProcessedDataWriter(paths)
    artifacts = {}
    for index, symbol in enumerate(("A", "B", "C")):
        artifacts[symbol] = writer.write(
            _stock(symbol, float(index)),
            configuration_fingerprint="a" * 64,
            code_version="preprocessing-v1",
        ).reference
    RunManifestStore(paths.data_dir, paths.processed_data_dir / "runs").publish_collection(
        "preprocessing", artifacts, expected_symbols=tuple(artifacts),
        stage=ArtifactStage.PROCESSED, configuration_fingerprint="a" * 64,
        code_version="preprocessing-v1",
    )


def test_coordinator_discovers_processed_data_and_publishes_features(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    _publish_processed(paths)
    events = []
    coordinator = DiskBackedFeatureCoordinator(
        (_DiskTestFeature,),
        paths=paths,
        progress=SimpleNamespace(report=events.append),
        config=DiskFeatureCoordinatorConfig(max_workers=2),
    )

    result = coordinator.run()

    assert tuple(result.artifacts) == ("A", "B", "C")
    assert result.report.success
    assert events[-1].status is ProgressStatus.COMPLETED
    assert events[-1].completed == events[-1].total == 3
    assert len({e.run_id for e in events}) == 1
    counts = [e.completed for e in events if e.task_id == 'publication']
    assert counts == sorted(counts)
    for symbol in ('A','B','C'):
        local = [e for e in events if e.symbol == symbol]
        assert any(e.operation == 'running generator: DiskTestFeature' for e in local)
        assert any(e.operation == 'finished generator: DiskTestFeature' and e.completed == e.total == 1 for e in local)
        computed = next(i for i,e in enumerate(events) if e.symbol == symbol and e.operation == 'features computed; awaiting publication')
        published = next(i for i,e in enumerate(events) if e.symbol == symbol and e.operation == 'per-symbol artifact published')
        assert computed < published
    assert result.report.rows == 12
    assert result.report.generated_features == 3
    assert all(not hasattr(value, "dataframe") for value in result.symbols)
    reader = FeatureDataReader(paths)
    assert tuple(reference.name for reference in reader.latest_references()) == (
        "A",
        "B",
        "C",
    )
    loaded = reader.read(reader.latest("A"))
    assert loaded.feature_set.feature_columns == ["DiskReturn"]
    assert loaded.manifest.source_artifacts[0].stage.value == "processed"


def test_second_coordinator_run_reuses_feature_artifacts(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    _publish_processed(paths)
    coordinator = DiskBackedFeatureCoordinator(
        (_DiskTestFeature,),
        paths=paths,
    )

    first = coordinator.run()
    events = []
    coordinator.progress = SimpleNamespace(report=events.append)
    second = coordinator.run()

    assert first.report.artifacts_reused == 0
    assert second.report.artifacts_reused == 3
    assert second.artifacts == first.artifacts
    assert sum(e.status is ProgressStatus.REUSED for e in events) == 3
    assert events[-1].message == 'Verified reused artifacts: 3'


@pytest.mark.parametrize('policy', ['raise','skip'])
def test_generation_failure_never_reports_success(tmp_path, policy):
    from src.features.disk_coordinator import DiskFeatureGenerationError
    paths = Paths(project_root=tmp_path)
    _publish_processed(paths)
    events = []
    def context(symbol):
        if symbol == 'B':
            raise ValueError('invalid context')
        return FeatureContext()
    coordinator = DiskBackedFeatureCoordinator(
        (_DiskTestFeature,), paths=paths, context_factory=context,
        config=DiskFeatureCoordinatorConfig(max_workers=2,error_policy=policy),
        progress=SimpleNamespace(report=events.append))
    if policy == 'raise':
        with pytest.raises(DiskFeatureGenerationError):
            coordinator.run()
    else:
        result = coordinator.run()
        assert not result.report.success and result.run_reference is None
        assert len(result.artifacts) == 2
    assert events[-1].status is ProgressStatus.FAILED
    assert events[-1].completed == (0 if policy == 'raise' else 2)
    assert any(e.symbol == 'B' and e.status is ProgressStatus.FAILED for e in events)


@pytest.mark.parametrize('error,status', [(OSError('disk full'),ProgressStatus.FAILED),
                                        (KeyboardInterrupt(),ProgressStatus.CANCELLED)])
def test_publication_failure_preserves_count_and_exception(tmp_path, monkeypatch, error, status):
    paths = Paths(project_root=tmp_path)
    _publish_processed(paths)
    events = []
    coordinator = DiskBackedFeatureCoordinator((_DiskTestFeature,),paths=paths,
                    progress=SimpleNamespace(report=events.append))
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(coordinator.feature_writer,'write',fail)
    with pytest.raises(type(error)) as caught:
        coordinator.run()
    assert caught.value is error
    assert events[-1].status is status
    assert events[-1].completed == 0
