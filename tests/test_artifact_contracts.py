"""Focused tests for canonical artifact manifest and reference contracts."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from src.core import (
    ArtifactColumn,
    ArtifactContractError,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)


_CONFIG_FINGERPRINT = "a" * 64
_DATA_FINGERPRINT = "b" * 64


def _partition(tmp_path, *, rows: int = 2) -> ArtifactPartition:
    path = tmp_path / "Horizon=5" / "part-000.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"validated artifact payload")
    return ArtifactPartition(
        relative_path="Horizon=5/part-000.joblib",
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        rows=rows,
        partition_values={"Horizon": 5},
    )


def _manifest(tmp_path) -> ArtifactManifest:
    return ArtifactManifest.create(
        stage=ArtifactStage.DATASETS,
        name="walk_forward",
        schema_version="1",
        storage_format="joblib",
        format_version="1",
        producer="WalkForwardDatasetWriter",
        configuration_fingerprint=_CONFIG_FINGERPRINT,
        data_fingerprint=_DATA_FINGERPRINT,
        code_version="test-code-v1",
        partitions=(_partition(tmp_path),),
        rows=2,
        columns=(
            ArtifactColumn("Date", "datetime64[ns]", False, "observation_key"),
            ArtifactColumn("Symbol", "string", False, "observation_key"),
        ),
        partition_by=("Horizon",),
        attributes={"horizons": "5,10", "folds": 3},
        created_at_utc=datetime(2026, 8, 27, tzinfo=UTC),
    )


def test_manifest_round_trip_is_deterministic_and_immutable(tmp_path) -> None:
    manifest = _manifest(tmp_path)

    restored = ArtifactManifest.from_json(manifest.to_json())

    assert restored == manifest
    assert restored.to_json() == manifest.to_json()
    assert restored.stage is ArtifactStage.DATASETS
    with pytest.raises(TypeError):
        restored.attributes["folds"] = 4  # type: ignore[index]


def test_manifest_verifies_partition_integrity(tmp_path) -> None:
    manifest = _manifest(tmp_path)

    manifest.verify_partitions(tmp_path)
    (tmp_path / manifest.partitions[0].relative_path).write_bytes(b"tampered")

    with pytest.raises(ArtifactContractError, match="size mismatch"):
        manifest.verify_partitions(tmp_path)


def test_reference_loads_and_validates_manifest_and_partitions(tmp_path) -> None:
    manifest = _manifest(tmp_path)
    manifest_path = tmp_path / "generations" / manifest.artifact_id / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    reference = manifest.reference(
        manifest_path=manifest_path.relative_to(tmp_path).as_posix(),
        manifest_sha256=sha256_file(manifest_path),
    )

    loaded = reference.load(tmp_path)

    assert loaded == manifest
    assert ArtifactReference.from_json(reference.to_json()) == reference


def test_reference_rejects_manifest_checksum_mismatch(tmp_path) -> None:
    manifest = _manifest(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    reference = ArtifactReference(
        artifact_id=manifest.artifact_id,
        stage=manifest.stage,
        name=manifest.name,
        manifest_path="manifest.json",
        manifest_sha256="c" * 64,
        schema_version=manifest.schema_version,
    )

    with pytest.raises(ArtifactContractError, match="checksum"):
        reference.load(tmp_path)


@pytest.mark.parametrize(
    "relative_path",
    ("../escape.joblib", "/absolute.joblib", r"windows\\path.joblib"),
)
def test_partition_rejects_unsafe_or_nonportable_paths(relative_path) -> None:
    with pytest.raises(ArtifactContractError):
        ArtifactPartition(
            relative_path=relative_path,
            sha256="a" * 64,
            size_bytes=1,
            rows=1,
        )


def test_manifest_rejects_partition_key_or_row_count_mismatch(tmp_path) -> None:
    partition = _partition(tmp_path)

    with pytest.raises(ArtifactContractError, match="partition_by"):
        ArtifactManifest.create(
            stage=ArtifactStage.FEATURES,
            name="market_features",
            schema_version="1",
            storage_format="joblib",
            format_version="1",
            producer="FeatureWriter",
            configuration_fingerprint=_CONFIG_FINGERPRINT,
            data_fingerprint=_DATA_FINGERPRINT,
            code_version="test-code-v1",
            partitions=(partition,),
            rows=2,
            partition_by=("Symbol",),
        )

    with pytest.raises(ArtifactContractError, match="sum of partition rows"):
        ArtifactManifest.create(
            stage=ArtifactStage.DATASETS,
            name="walk_forward",
            schema_version="1",
            storage_format="joblib",
            format_version="1",
            producer="DatasetWriter",
            configuration_fingerprint=_CONFIG_FINGERPRINT,
            data_fingerprint=_DATA_FINGERPRINT,
            code_version="test-code-v1",
            partitions=(partition,),
            rows=3,
            partition_by=("Horizon",),
        )


def test_manifest_rejects_semantic_tampering(tmp_path) -> None:
    manifest = _manifest(tmp_path)
    payload = json.loads(manifest.to_json())
    payload["name"] = "tampered"

    with pytest.raises(ArtifactContractError, match="semantic identity"):
        ArtifactManifest.from_json(json.dumps(payload))
