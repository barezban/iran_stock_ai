"""Tests for content-addressed core caching and pipeline integration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd
import pytest

from config.paths import Paths
from src.core.cache import CacheIdentity, CacheManager, fingerprint
from src.core.exceptions import CacheCorruptionError, CacheMissError
from src.core.pipeline import Pipeline
from src.core.stage import PipelineStage


class AddValueStage(PipelineStage):
    def __init__(self, value: int = 1, *, version: str = "1") -> None:
        super().__init__(
            "add-value",
            cache=True,
            cache_version=version,
            cache_config={"value": value},
        )
        self.value = value
        self.calls = 0

    def fit(self, data):
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        self.calls += 1
        return data + self.value

def _identity(value: object = "input") -> CacheIdentity:
    return CacheIdentity.create(
        namespace="tests",
        name="example",
        version="1",
        input_data=value,
        config={"window": 20},
    )


def _close_pipeline_logger(pipeline: Pipeline) -> None:
    for handler in list(pipeline.logger.handlers):
        pipeline.logger.removeHandler(handler)
        handler.close()


def test_nested_cache_directory_is_created(tmp_path: Path) -> None:
    cache_dir = tmp_path / "nested" / "artifacts" / "cache"

    manager = CacheManager(cache_dir)

    assert manager.cache_dir == cache_dir.resolve()
    assert cache_dir.is_dir()


def test_fingerprint_is_stable_and_sensitive_to_dataframe_content() -> None:
    original = pd.DataFrame({"value": [1.0, 2.0]}, index=[10, 11])
    same = original.copy(deep=True)
    changed = original.copy(deep=True)
    changed.loc[11, "value"] = 3.0

    assert fingerprint(original) == fingerprint(same)
    assert fingerprint(original) != fingerprint(changed)


def test_identity_changes_with_input_config_and_version() -> None:
    base = CacheIdentity.create(
        namespace="features",
        name="momentum",
        version="1",
        input_data=[1, 2],
        config={"window": 10},
    )

    assert base.digest != CacheIdentity.create(
        namespace="features",
        name="momentum",
        version="1",
        input_data=[1, 3],
        config={"window": 10},
    ).digest
    assert base.digest != CacheIdentity.create(
        namespace="features",
        name="momentum",
        version="1",
        input_data=[1, 2],
        config={"window": 20},
    ).digest
    assert base.digest != CacheIdentity.create(
        namespace="features",
        name="momentum",
        version="2",
        input_data=[1, 2],
        config={"window": 10},
    ).digest


def test_round_trip_publishes_metadata_and_validates_checksum(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "cache")
    identity = _identity()
    value = pd.DataFrame({"value": [1, 2, 3]})

    metadata = manager.save(identity, value)

    assert metadata.identity == identity
    assert metadata.identity_digest == identity.digest
    assert metadata.artifact_sha256 in metadata.artifact_file
    assert manager.metadata(identity) == metadata
    assert manager.exists(identity)
    pd.testing.assert_frame_equal(manager.load(identity), value)


def test_hashed_paths_prevent_identity_path_traversal(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "cache")
    identity = CacheIdentity.create(
        namespace="../../outside",
        name="../artifact",
        version="1",
        input_data="safe",
    )

    manager.save(identity, {"safe": True})

    files = [path.resolve() for path in manager.cache_dir.rglob("*") if path.is_file()]
    assert files
    assert all(manager.cache_dir in path.parents for path in files)


def test_tampered_artifact_is_rejected(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "cache")
    identity = _identity()
    metadata = manager.save(identity, {"value": 1})
    artifact = manager.cache_dir / identity.digest[:2] / metadata.artifact_file
    artifact.write_bytes(b"tampered")

    assert not manager.exists(identity)
    with pytest.raises(CacheCorruptionError, match="checksum"):
        manager.load(identity)


def test_tampered_metadata_is_rejected(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "cache")
    identity = _identity()
    manager.save(identity, {"value": 1})
    metadata_path = manager.cache_dir / identity.digest[:2] / f"{identity.digest}.json"
    values = json.loads(metadata_path.read_text(encoding="utf-8"))
    values["serializer"] = "untrusted"
    metadata_path.write_text(json.dumps(values), encoding="utf-8")

    assert not manager.exists(identity)
    with pytest.raises(CacheCorruptionError, match="serializer"):
        manager.load(identity)


def test_missing_identity_raises_cache_miss(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "cache")

    with pytest.raises(CacheMissError, match="Cache miss"):
        manager.load(_identity())


def test_invalidate_removes_metadata_and_artifact(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "cache")
    identity = _identity()
    manager.save(identity, [1, 2, 3])

    assert manager.invalidate(identity)
    assert not manager.exists(identity)
    assert not manager.invalidate(identity)


def test_concurrent_publication_remains_complete_and_valid(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "cache")
    identity = _identity()

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: manager.save(identity, {"value": 42}), range(24)))

    metadata = manager.metadata(identity)
    artifacts = list(
        (manager.cache_dir / identity.digest[:2]).glob(
            f"{identity.digest}.*.joblib"
        )
    )
    assert manager.exists(identity)
    assert manager.load(identity) == {"value": 42}
    assert len(artifacts) == 1
    assert artifacts[0].name == metadata.artifact_file


def test_pipeline_does_not_reuse_cache_for_different_input(tmp_path: Path) -> None:
    pipeline = Pipeline(paths=Paths(project_root=tmp_path))
    stage = AddValueStage()
    pipeline.add_stage(stage)

    try:
        first = pipeline.run(pd.DataFrame({"value": [1]}))
        second = pipeline.run(pd.DataFrame({"value": [100]}))
    finally:
        _close_pipeline_logger(pipeline)

    assert first.iloc[0, 0] == 2
    assert second.iloc[0, 0] == 101
    assert stage.calls == 2
    assert not pipeline.history[-1].cached
    assert pipeline.history[-1].cache_status == "miss"
    assert pipeline.history[-1].cache_identity


def test_pipeline_reuses_cache_for_identical_input(tmp_path: Path) -> None:
    pipeline = Pipeline(paths=Paths(project_root=tmp_path))
    stage = AddValueStage(value=2)
    pipeline.add_stage(stage)
    data = pd.DataFrame({"value": [10]})

    try:
        first = pipeline.run(data)
        second = pipeline.run(data.copy())
    finally:
        _close_pipeline_logger(pipeline)

    pd.testing.assert_frame_equal(first, second)
    assert stage.calls == 1
    assert pipeline.history[-1].cached
    assert pipeline.history[-1].cache_status == "hit"
    assert pipeline.history[-1].cache_namespace == "pipeline_stage"
    assert pipeline.history[-1].cache_name == "add-value"
    assert pipeline.history[-1].cache_version == "1"


def test_pipeline_separates_stage_configurations(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    data = pd.DataFrame({"value": [10]})
    first_pipeline = Pipeline(paths=paths)
    second_pipeline = Pipeline(paths=paths)
    first_pipeline.add_stage(AddValueStage(value=1))
    second_stage = AddValueStage(value=5)
    second_pipeline.add_stage(second_stage)

    try:
        first_pipeline.run(data)
        result = second_pipeline.run(data)
    finally:
        _close_pipeline_logger(first_pipeline)
        _close_pipeline_logger(second_pipeline)

    assert result.iloc[0, 0] == 15
    assert second_stage.calls == 1
    assert not second_pipeline.history[-1].cached
    assert second_pipeline.history[-1].cache_status == "miss"


def test_pipeline_regenerates_corrupt_cache_with_metadata(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    pipeline = Pipeline(paths=paths)
    stage = AddValueStage(value=3)
    pipeline.add_stage(stage)
    data = pd.DataFrame({"value": [10]})
    identity = stage.cache_identity(data)
    cache_metadata = pipeline.cache.save(identity, pd.DataFrame({"value": [13]}))
    artifact = (
        pipeline.cache.cache_dir
        / identity.digest[:2]
        / cache_metadata.artifact_file
    )
    artifact.write_bytes(b"corrupt")

    try:
        result = pipeline.run(data)
    finally:
        _close_pipeline_logger(pipeline)

    assert result.iloc[0, 0] == 13
    assert stage.calls == 1
    assert pipeline.history[-1].success
    assert not pipeline.history[-1].cached
    assert pipeline.history[-1].cache_status == "regenerated"
    assert "checksum" in pipeline.history[-1].message
    assert pipeline.cache.exists(identity)
