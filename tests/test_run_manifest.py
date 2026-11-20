"""Completion boundaries, interrupted publication, and immutable run integrity."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import pytest

from run_manifest_helpers import publish_test_artifact
from src.core.artifacts import ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.run_manifest import RunManifest, RunManifestStore, RunOutput, RunStage


def _manifest(root: Path, marker: str = "a") -> RunManifest:
    output = publish_test_artifact(root, ArtifactStage.PROCESSED, "A", marker)
    return RunManifest(
        "pipeline",
        ("ingestion", "preprocessing"),
        (
            RunStage("ingestion", details={"source": marker}),
            RunStage("preprocessing", {"A": RunOutput.artifact(output)}),
        ),
        ("A",),
        "a" * 64,
        "test-v1",
    )


def test_completed_manifest_roundtrip_and_identical_publication(tmp_path):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    manifest = _manifest(root)
    first = store.publish(manifest)
    before = (root / first.manifest_path).read_bytes()
    second = store.publish(manifest)
    assert first == second == store.latest("pipeline")
    assert replace(store.read(first), created_at_utc=None) == manifest
    assert (root / first.manifest_path).read_bytes() == before
    assert len(list((root / "runs/pipeline").glob("*/manifest.json"))) == 1


@pytest.mark.parametrize("boundary", ["manifest", "activation"])
def test_interrupted_publication_keeps_previous_completed_run(
    tmp_path, monkeypatch, boundary
):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    first = store.publish(_manifest(root))
    candidate = _manifest(root, "b")
    with monkeypatch.context() as patch:
        if boundary == "activation":
            patch.setattr(
                store,
                "_activate",
                lambda *_: (_ for _ in ()).throw(OSError("disk full")),
            )
        else:
            original = store._write

            def interrupt(path, payload):
                if path.name == "manifest.json":
                    path.write_text("partial", encoding="utf-8")
                    raise OSError("interrupted")
                original(path, payload)

            patch.setattr(store, "_write", interrupt)
        with pytest.raises(OSError):
            store.publish(candidate)
    assert store.latest("pipeline") == first
    assert not list((root / "runs/pipeline").glob(".tmp-*"))
    retried = store.publish(candidate)
    assert retried != first
    assert store.latest("pipeline") == retried
    assert store.read(first).run_id == first.run_id


def test_missing_or_corrupt_output_cannot_activate(tmp_path):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    first = store.publish(_manifest(root))
    candidate = _manifest(root, "b")
    output = candidate.stages[1].outputs["A"]
    payload = (root / output.reference["manifest_path"]).parent / "payload.json"
    payload.write_bytes(b"corrupt")
    with pytest.raises(ArtifactContractError):
        store.publish(candidate)
    assert store.latest("pipeline") == first
    assert not (root / "runs/pipeline" / candidate.run_id).exists()


def test_reader_rejects_corrupt_run_manifest_and_corrupt_payload(tmp_path):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    manifest = _manifest(root)
    reference = store.publish(manifest)
    path = root / reference.manifest_path
    before = path.read_bytes()
    path.write_bytes(b"{}")
    with pytest.raises(ArtifactContractError, match="checksum"):
        store.latest("pipeline")
    path.write_bytes(before)
    output = manifest.stages[1].outputs["A"]
    (root / output.reference["manifest_path"]).parent.joinpath("payload.json").unlink()
    with pytest.raises(ArtifactContractError):
        store.read(reference)


def test_incomplete_or_reordered_stages_cannot_be_declared_complete(tmp_path):
    manifest = _manifest(tmp_path / "data")
    for stages in (manifest.stages[:1], tuple(reversed(manifest.stages))):
        with pytest.raises(ArtifactContractError, match="incomplete or out of order"):
            replace(manifest, stages=stages)
    payload = manifest.to_dict()
    payload["stages"][0]["status"] = "failed"
    with pytest.raises(ArtifactContractError):
        RunManifest.from_json(json.dumps(payload))


def test_missing_complete_pointer_does_not_discover_orphan_manifest(
    tmp_path, monkeypatch
):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    with monkeypatch.context() as patch:
        patch.setattr(
            store, "_activate", lambda *_: (_ for _ in ()).throw(OSError("interrupted"))
        )
        with pytest.raises(OSError):
            store.publish(_manifest(root))
    assert list((root / "runs/pipeline").glob("*/manifest.json"))
    with pytest.raises(ArtifactContractError, match="No completed"):
        store.latest("pipeline")


def test_collection_requires_exact_universe_stage_and_code(tmp_path):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    reference = publish_test_artifact(root, ArtifactStage.PROCESSED, "A", "a")
    kwargs = dict(
        expected_symbols=("A",),
        stage=ArtifactStage.PROCESSED,
        configuration_fingerprint="a" * 64,
        code_version="test-v1",
    )
    for change in (
        {"expected_symbols": ("A", "B")},
        {"stage": ArtifactStage.FEATURES},
        {"code_version": "other-v2"},
    ):
        with pytest.raises(ArtifactContractError):
            store.publish_collection(
                "preprocessing", {"A": reference}, **(kwargs | change)
            )
    published = store.publish_collection("preprocessing", {"A": reference}, **kwargs)
    assert store.collection("preprocessing", ArtifactStage.PROCESSED) == (reference,)
    assert published == store.latest("preprocessing")


def test_run_store_and_reference_paths_cannot_escape(tmp_path):
    root = tmp_path / "data"
    with pytest.raises(ArtifactContractError):
        RunManifestStore(root, tmp_path / "elsewhere")
    store = RunManifestStore(root, root / "runs")
    reference = store.publish(_manifest(root))
    with pytest.raises(ArtifactContractError):
        replace(reference, manifest_path="../manifest.json")
    with pytest.raises(ArtifactContractError):
        store.latest("../pipeline")
    with pytest.raises(ArtifactContractError):
        RunManifestStore(root, root / "different").read(reference)


def test_concurrent_publishers_leave_one_complete_valid_pointer(tmp_path):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    manifests = tuple(_manifest(root, marker) for marker in ("a", "b", "c", "d"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        references = tuple(pool.map(store.publish, manifests))
    assert store.latest("pipeline") in references
    for reference, manifest in zip(references, manifests):
        assert replace(store.read(reference), created_at_utc=None) == manifest
    assert not list((root / "runs/pipeline").glob(".tmp-*"))


def test_manifest_rejects_missing_symbol_output_before_publication(tmp_path):
    root = tmp_path / "data"
    output = publish_test_artifact(root, ArtifactStage.PROCESSED, "A", "a")
    stage = RunStage(
        "preprocessing",
        {"A": RunOutput.artifact(output)},
        symbol_stage=ArtifactStage.PROCESSED,
    )
    with pytest.raises(ArtifactContractError, match="declared universe"):
        RunManifest(
            "pipeline", ("preprocessing",), (stage,), ("A", "B"), "a" * 64, "v1"
        )


def test_collection_rejects_disconnected_feature_source(tmp_path):
    root = tmp_path / "data"
    store = RunManifestStore(root, root / "runs")
    processed = publish_test_artifact(root, ArtifactStage.PROCESSED, "A", "a")
    feature = publish_test_artifact(root, ArtifactStage.FEATURES, "A", "a")
    with pytest.raises(ArtifactContractError, match="source lineage"):
        store.publish_collection(
            "per_symbol_features",
            {"A": feature},
            expected_symbols=("A",),
            stage=ArtifactStage.FEATURES,
            configuration_fingerprint="a" * 64,
            code_version="test-v1",
            sources={"A": processed},
        )


def test_publication_timestamp_is_utc_and_does_not_change_run_identity(tmp_path):
    from datetime import UTC, datetime
    root = tmp_path / 'data'
    store = RunManifestStore(root, root / 'runs')
    manifest = _manifest(root)
    before = datetime.now(UTC)
    reference = store.publish(manifest)
    saved = store.read(reference)
    after = datetime.now(UTC)
    assert before <= datetime.fromisoformat(saved.created_at_utc) <= after
    assert reference.run_id == manifest.run_id
    assert RunManifest.from_json(json.dumps(saved.to_dict())) == saved
    assert store.publish(replace(manifest, created_at_utc='2000-01-01T00:00:00+00:00')) == reference
    assert store.read(reference).created_at_utc == saved.created_at_utc


def test_legacy_run_republication_preserves_bytes_and_missing_timestamp(tmp_path):
    from src.core.run_manifest import RunReference
    from src.core.artifacts import sha256_file
    root = tmp_path / 'data'
    store = RunManifestStore(root, root / 'runs')
    manifest = _manifest(root)
    path = root / 'runs' / manifest.workflow / manifest.run_id / 'manifest.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest.to_dict()), encoding='utf-8')
    before = path.read_bytes()
    reference = RunReference(manifest.run_id, manifest.workflow, str(path.relative_to(root)), sha256_file(path))
    assert store.read(reference).created_at_utc is None
    assert store.publish(manifest) == reference
    assert path.read_bytes() == before


@pytest.mark.parametrize('value', ['bad', '2026-01-01T00:00:00', '2026-01-01T00:00:00+03:30', 123])
def test_run_timestamp_rejects_invalid_or_non_utc_values(tmp_path, value):
    with pytest.raises(ArtifactContractError, match='created_at_utc'):
        replace(_manifest(tmp_path / 'data'), created_at_utc=value)
