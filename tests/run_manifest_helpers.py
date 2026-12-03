"""Small real artifacts for orchestration tests with stubbed domain services."""

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from collections.abc import Sequence

from src.core.artifacts import (
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)


def publish_test_artifact(
    data_root: Path,
    stage: ArtifactStage,
    name: str,
    marker: str,
    *,
    prefix: str = "",
    source_artifacts: Sequence[ArtifactReference] = (),
) -> ArtifactReference:
    root = data_root / prefix / stage.value / sha256(name.encode()).hexdigest() / marker
    root.mkdir(parents=True, exist_ok=True)
    payload = root / "payload.json"
    payload.write_text('{"value": 1}', encoding="utf-8")
    manifest = ArtifactManifest.create(
        stage=stage,
        name=name,
        schema_version="1",
        storage_format="json",
        format_version="1",
        producer="test",
        configuration_fingerprint="a" * 64,
        data_fingerprint=sha256_file(payload),
        code_version="test-v1",
        columns=(ArtifactColumn("value", "int64", False, "source"),),
        partitions=(
            ArtifactPartition(
                "payload.json", sha256_file(payload), payload.stat().st_size, 1
            ),
        ),
        rows=1,
        created_at_utc=datetime(2020, 1, 1, tzinfo=UTC),
        source_artifacts=tuple(source_artifacts),
    )
    path = root / "manifest.json"
    path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest.reference(
        manifest_path=path.relative_to(data_root).as_posix(),
        manifest_sha256=sha256_file(path),
    )
