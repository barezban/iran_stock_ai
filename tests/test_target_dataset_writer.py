"""Tests for atomic partitioned universe target dataset persistence."""

from __future__ import annotations

import json

import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN
from config.paths import Paths
from src.core.exceptions import TargetGenerationError
from src.targets import (
    TARGET_DATASET_FORMAT_VERSION,
    PartitionedTargetDatasetWriter,
    PartitionedTargetDatasetReader,
    PartitionedTargetWriterConfig,
    TargetConfig,
    TargetDatasetManifest,
    TargetDatasetFilter,
    TargetGenerator,
    UniverseTargetAssembler,
)


def _frame(boost: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: [92.0, 102.0, 110.0 + boost, 108.0 + boost, 112.0 + boost,
                   111.0 + boost, 113.0 + boost],
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=pd.date_range("2024-01-01", periods=7, freq="D", name=DATE_COLUMN),
    )


def _universe_targets(*, schema_version: str = "1"):
    config = TargetConfig(
        horizons=(2, 3),
        relevance_grade_count=8,
        schema_version=schema_version,
        relevance_formula_version="3" if schema_version == "3" else "2",
    )
    target_sets = {
        "A": TargetGenerator(config).generate(_frame(), symbol="A"),
        "B": TargetGenerator(config).generate(_frame(20.0), symbol="B"),
    }
    return UniverseTargetAssembler(config).assemble(target_sets)


def test_writer_publishes_horizon_date_partitions_and_manifest(tmp_path) -> None:
    target_set = _universe_targets()
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))

    result = writer.write(target_set)

    assert result.reused is False
    assert result.dataset_dir.is_dir()
    assert result.manifest_path.is_file()
    assert result.manifest.rows == len(target_set) == 28
    assert result.manifest.partition_by == ("Horizon", "Date")
    assert len(result.manifest.partitions) == 14
    assert all(partition.symbols == 2 for partition in result.manifest.partitions)
    assert all("Horizon=" in partition.relative_path for partition in result.manifest.partitions)
    assert all("Date=" in partition.relative_path for partition in result.manifest.partitions)
    assert writer.last_manifest == result.manifest
    latest = json.loads((writer.root / "LATEST.json").read_text(encoding="utf-8"))
    assert latest["dataset_id"] == result.manifest.dataset_id


def test_read_latest_round_trips_complete_target_audit_data(tmp_path) -> None:
    target_set = _universe_targets()
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    written = writer.write(target_set)

    loaded = writer.read()

    expected = target_set.dataframe.reset_index(drop=True)
    pdt.assert_frame_equal(loaded.dataframe, expected)
    assert loaded.available_rows == target_set.available_rows
    assert loaded.unavailable_rows == target_set.unavailable_rows
    assert loaded.data_fingerprint == written.manifest.data_fingerprint


def test_iterative_reader_prunes_and_filters_target_partitions(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    written = writer.write(_universe_targets())
    query = TargetDatasetFilter(
        symbols=("A",),
        horizons=(2,),
        date_start="2024-01-02",
        date_end="2024-01-04",
        columns=("Date", "Symbol", "Horizon", "Target_MaxReturn"),
    )

    reader = PartitionedTargetDatasetReader(Paths(project_root=tmp_path))
    parts = tuple(reader.iter_partitions(written.manifest_path, filter=query))
    frame = reader.read_filtered(written.manifest_path, filter=query)

    assert parts
    assert tuple(frame.columns) == query.columns
    assert frame["Symbol"].eq("A").all()
    assert frame["Horizon"].eq(2).all()
    assert frame["Date"].between(query.date_start, query.date_end).all()
    assert all(value.partition.partition_values["Horizon"] == 2 for value in parts)


def test_iterative_reader_does_not_touch_manifest_pruned_partitions(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    written = writer.write(_universe_targets())
    excluded = next(
        value
        for value in written.manifest.partitions
        if value.partition_values["Horizon"] == 3
    )
    (written.dataset_dir / excluded.relative_path).write_bytes(b"corrupted")

    parts = tuple(
        writer.iter_partitions(
            written.manifest_path,
            filter=TargetDatasetFilter(horizons=(2,)),
        )
    )

    assert parts
    assert all(value.dataframe["Horizon"].eq(2).all() for value in parts)


def test_content_addressed_write_is_idempotent(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    target_set = _universe_targets()

    first = writer.write(target_set)
    second = writer.write(target_set)

    assert first.dataset_dir == second.dataset_dir
    assert first.manifest == second.manifest
    assert first.reused is False
    assert second.reused is True


def test_v1_and_v2_publications_are_distinct_and_remain_readable(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    writer = PartitionedTargetDatasetWriter(paths)

    v1 = writer.write(_universe_targets(schema_version="1"))
    v2 = writer.write(_universe_targets(schema_version="2"))
    latest = json.loads((writer.root / "LATEST.json").read_text(encoding="utf-8"))
    reader = PartitionedTargetDatasetReader(paths)
    v1_reference = reader.reference(v1.manifest_path)
    v2_reference = reader.reference(v2.manifest_path)

    assert TARGET_DATASET_FORMAT_VERSION == "1"
    assert v1.manifest.format_version == v2.manifest.format_version == "1"
    assert v1.manifest.schema_version == v1_reference.schema_version == "1"
    assert v2.manifest.schema_version == v2_reference.schema_version == "2"
    assert v1.manifest.dataset_id != v2.manifest.dataset_id
    assert v1.dataset_dir.is_dir()
    assert v2.dataset_dir.is_dir()
    assert latest["dataset_id"] == v2.manifest.dataset_id
    assert "Target_MaxDrawdown" in v1.manifest.columns
    assert "Target_MaxDrawdown" not in v2.manifest.columns
    assert "Target_PrePeakDrawdown" in v2.manifest.columns
    assert "Target_MaxAdverseExcursion" in v2.manifest.columns
    assert reader.read_reference(v1_reference).validation.schema_version == "1"
    assert reader.read_reference(v2_reference).validation.schema_version == "2"


def test_v3_publication_persists_schema_and_formula_versions(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))

    result = writer.write(_universe_targets(schema_version="3"))
    reader = PartitionedTargetDatasetReader(Paths(project_root=tmp_path))
    reference = reader.reference(result.manifest_path)
    restored = reference.load(Paths(project_root=tmp_path).data_dir)

    assert result.manifest.schema_version == "3"
    assert result.manifest.relevance_formula_version == "3"
    assert result.manifest.target_config["schema_version"] == "3"
    assert result.manifest.target_config["relevance_formula_version"] == "3"
    assert restored.relevance_formula_version == "3"
    assert reader.read_reference(reference).validation.schema_version == "3"


def test_manifest_rejects_schema_version_inconsistent_with_target_config(
    tmp_path,
) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    written = writer.write(_universe_targets(schema_version="2"))
    payload = json.loads(written.manifest.to_json())
    payload["schema_version"] = "1"

    with pytest.raises(TargetGenerationError, match="schema is inconsistent"):
        TargetDatasetManifest.from_json(json.dumps(payload))


def test_manifest_without_formula_version_is_loaded_as_legacy(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    written = writer.write(_universe_targets(schema_version="2"))
    payload = json.loads(written.manifest.to_json())
    del payload["target_config"]["relevance_formula_version"]

    restored = TargetDatasetManifest.from_json(json.dumps(payload))

    assert restored.target_config["relevance_formula_version"] == "1"


def test_writer_can_publish_available_only_training_rows_when_requested(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(
        Paths(project_root=tmp_path),
        config=PartitionedTargetWriterConfig(available_only=True),
    )
    target_set = _universe_targets()

    result = writer.write(target_set)
    loaded = writer.read(result.manifest_path)

    assert result.manifest.rows == target_set.available_rows == 18
    assert loaded.unavailable_rows == 0
    pdt.assert_frame_equal(
        loaded.dataframe,
        target_set.available_frame().reset_index(drop=True),
    )


def test_custom_symbol_horizon_partitions_are_supported(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(
        Paths(project_root=tmp_path),
        config=PartitionedTargetWriterConfig(
            dataset_name="by_symbol",
            partition_by=("Symbol", "Horizon"),
        ),
    )

    result = writer.write(_universe_targets())

    assert len(result.manifest.partitions) == 4
    assert all(partition.symbols == 1 for partition in result.manifest.partitions)
    assert writer.read().symbols == ("A", "B")


def test_reader_uses_referenced_manifest_policy_not_current_defaults(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    writer = PartitionedTargetDatasetWriter(
        paths,
        config=PartitionedTargetWriterConfig(
            dataset_name="manifest_driven",
            partition_by=("Horizon",),
        ),
    )
    written = writer.write(_universe_targets())
    reader = PartitionedTargetDatasetReader(paths)

    reference = reader.latest_reference("manifest_driven")
    loaded = reader.read_reference(reference)
    projected = reader.read_filtered_reference(
        reference,
        filter=TargetDatasetFilter(
            horizons=(2,),
            available=True,
            columns=("Date", "Symbol", "Horizon", "Target_MaxReturn"),
        ),
    )

    assert reference.dataset_id == written.manifest.dataset_id
    assert reference.load(paths.data_dir, verify_partitions=True) == written.manifest
    assert loaded.data_fingerprint == written.manifest.data_fingerprint
    assert not projected.empty
    assert projected["Horizon"].eq(2).all()


def test_partition_checksum_corruption_is_rejected(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    result = writer.write(_universe_targets())
    first = result.manifest.partitions[0]
    partition_path = result.dataset_dir / first.relative_path
    partition_path.write_bytes(b"corrupted")

    with pytest.raises(TargetGenerationError, match="integrity"):
        writer.read(result.manifest_path)


def test_latest_pointer_integrity_is_validated(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))
    writer.write(_universe_targets())
    latest = writer.root / "LATEST.json"
    latest.write_text('{"dataset_id": "../escape"}', encoding="utf-8")

    with pytest.raises(TargetGenerationError, match="pointer"):
        writer.read()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dataset_name": "bad/name"},
        {"partition_by": ()},
        {"partition_by": ("Date", "Date")},
        {"partition_by": ("Unknown",)},
        {"available_only": 1},
        {"compression": -1},
        {"compression": 10},
    ],
)
def test_writer_config_rejects_invalid_values(kwargs) -> None:
    with pytest.raises((TypeError, ValueError)):
        PartitionedTargetWriterConfig(**kwargs)


def test_writer_rejects_wrong_public_input(tmp_path) -> None:
    writer = PartitionedTargetDatasetWriter(Paths(project_root=tmp_path))

    with pytest.raises(TypeError, match="UniverseTargetSet"):
        writer.write(pd.DataFrame())  # type: ignore[arg-type]
