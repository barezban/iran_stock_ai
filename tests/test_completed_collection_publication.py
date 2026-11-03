"""Real preprocessing/feature publications must never expose a partial universe."""

from pathlib import Path

import pytest

from config.paths import Paths
from src.core.exceptions import ArtifactContractError
from src.core.run_manifest import RunManifestStore
from src.features import (
    DiskBackedFeatureCoordinator,
    FeatureDataReader,
    DiskFeatureCoordinatorConfig,
)
from src.preprocessing import (
    ProcessedDataReader,
    UniversePreprocessingConfig,
    ProcessedDataWriter,
    UniversePreprocessingCoordinator,
)
from test_disk_backed_feature_coordinator import _DiskTestFeature, _stock


def test_failed_preprocessing_publication_preserves_complete_collection(
    tmp_path, monkeypatch
):
    paths = Paths(project_root=tmp_path)
    coordinator = UniversePreprocessingCoordinator(paths, config=UniversePreprocessingConfig(min_processed_rows=1))
    first = coordinator.run([_stock("A"), _stock("B", 5.0)])
    reader = ProcessedDataReader(paths)
    assert first.run_reference is not None
    original = coordinator.writer.write

    def interrupted(stock, **kwargs):
        if stock.symbol == "B":
            raise OSError("disk full on second symbol")
        return original(stock, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(coordinator.writer, "write", interrupted)
        with pytest.raises(OSError, match="disk full"):
            coordinator.run([_stock("A", 10.0), _stock("B", 15.0)])
    # The individual pointer advanced, but universe discovery still pins run A.
    assert reader.latest("A") != first.artifacts["A"]
    assert reader.latest_references() == tuple(first.artifacts.values())
    store = RunManifestStore(paths.data_dir, paths.processed_data_dir / "runs")
    assert store.latest("preprocessing") == first.run_reference
    retried = coordinator.run([_stock("A", 10.0), _stock("B", 15.0)])
    assert retried.run_reference != first.run_reference
    assert reader.latest_references() == tuple(retried.artifacts.values())
    assert store.read(first.run_reference).symbols == ("A", "B")


def test_failed_feature_publication_preserves_universe_and_retry_reuses(
    tmp_path, monkeypatch
):
    paths = Paths(project_root=tmp_path)
    preprocessing = UniversePreprocessingCoordinator(paths, config=UniversePreprocessingConfig(min_processed_rows=1))
    preprocessing.run([_stock("A"), _stock("B", 5.0)])
    coordinator = DiskBackedFeatureCoordinator((_DiskTestFeature,), paths=paths)
    first = coordinator.run()
    preprocessing.run([_stock("A", 10.0), _stock("B", 15.0)])
    original = coordinator.feature_writer.write

    def interrupted(symbol, *args, **kwargs):
        if symbol == "B":
            raise OSError("interrupted second feature publication")
        return original(symbol, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(coordinator.feature_writer, "write", interrupted)
        with pytest.raises(OSError):
            coordinator.run()
    reader = FeatureDataReader(paths)
    assert reader.latest("A") != first.artifacts["A"]
    assert reader.latest_references() == tuple(first.artifacts.values())
    retried = coordinator.run()
    assert retried.report.artifacts_reused == 1
    assert reader.latest_references() == tuple(retried.artifacts.values())
    identical = coordinator.run()
    assert identical.run_reference == retried.run_reference
    assert identical.report.artifacts_reused == 2


def test_skip_failure_does_not_activate_a_smaller_feature_universe(
    tmp_path, monkeypatch
):
    paths = Paths(project_root=tmp_path)
    UniversePreprocessingCoordinator(paths, config=UniversePreprocessingConfig(min_processed_rows=1)).run([_stock("A"), _stock("B", 5.0)])
    coordinator = DiskBackedFeatureCoordinator(
        (_DiskTestFeature,),
        paths=paths,
        config=DiskFeatureCoordinatorConfig(error_policy="skip"),
    )
    first = coordinator.run()
    original = coordinator._generate_symbol

    def failed(reference, processed):
        if reference.name == "B":
            raise ValueError("cannot generate B")
        return original(reference, processed)

    monkeypatch.setattr(coordinator, "_generate_symbol", failed)
    partial = coordinator.run()
    assert partial.run_reference is None
    assert not partial.report.success
    assert tuple(partial.artifacts) == ("A",)
    assert FeatureDataReader(paths).latest_references() == tuple(
        first.artifacts.values()
    )


def test_legacy_artifacts_require_explicit_inputs(tmp_path):
    paths = Paths(project_root=tmp_path)
    reference = (
        ProcessedDataWriter(paths)
        .write(
            _stock("A"),
            configuration_fingerprint="a" * 64,
            code_version="legacy-v1",
        )
        .reference
    )
    coordinator = DiskBackedFeatureCoordinator((_DiskTestFeature,), paths=paths)
    with pytest.raises(ArtifactContractError, match="No completed preprocessing"):
        coordinator.run()
    explicit = coordinator.run((reference,))
    assert explicit.run_reference is not None
    assert FeatureDataReader(paths).latest_references() == (explicit.artifacts["A"],)


def test_intentionally_smaller_complete_universe_drops_old_symbols(tmp_path):
    paths = Paths(project_root=tmp_path)
    coordinator = UniversePreprocessingCoordinator(paths, config=UniversePreprocessingConfig(min_processed_rows=1))
    coordinator.run([_stock("A"), _stock("B", 5.0)])
    smaller = coordinator.run([_stock("A", 10.0)])
    assert ProcessedDataReader(paths).latest_references() == (smaller.artifacts["A"],)
    assert ProcessedDataReader(paths).latest("B").name == "B"
    assert Path(
        paths.processed_data_dir, "runs/preprocessing/LATEST_COMPLETED.json"
    ).is_file()
