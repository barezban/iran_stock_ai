"""Notebook input-mode isolation and completed evaluation handoff contracts."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.artifacts import ArtifactReference
from src.core.exceptions import ArtifactContractError
from src.core.run_manifest import RunOutput
from src.utils.notebook_inputs import (
    pin_notebook_input,
    pin_symbol_collection,
    publish_training_handoff,
    read_training_handoff,
    snapshot_raw_inputs,
    validate_raw_snapshot,
)


def test_modes_are_explicit_and_discovery_is_called_once():
    calls = []
    def latest():
        calls.append(1)
        return ("new",)
    pinned = pin_notebook_input("latest_completed", latest=latest, explicit=("old",), name="refs")
    assert pinned == ("new",) and calls == [1]
    assert pin_notebook_input("explicit", latest=latest, explicit=("old",), name="refs") == ("old",)
    assert calls == [1]
    for mode in ("explicit", "latest", None):
        with pytest.raises(ValueError):
            pin_notebook_input(mode, latest=latest, explicit=None, name="refs")
    assert calls == [1]


def test_latest_failure_never_falls_back_to_explicit():
    def fail():
        raise FileNotFoundError("No completed run")
    with pytest.raises(FileNotFoundError):
        pin_notebook_input("latest_completed", latest=fail, explicit="old", name="refs")


def test_symbol_collection_can_pin_an_exact_run_id(tmp_path, monkeypatch):
    from config.paths import Paths
    from src.core.artifacts import ArtifactStage
    from src.core.run_manifest import RunManifestStore

    paths = Paths(project_root=tmp_path)
    run_id = "a" * 64
    root = paths.processed_data_dir / "runs"
    manifest_path = root / "preprocessing" / run_id / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text("exact completed run", encoding="utf-8")
    expected = (object(),)
    observed = []

    def collection(self, workflow, stage, *, reference=None):
        observed.append((workflow, stage, reference))
        return expected

    monkeypatch.setattr(RunManifestStore, "collection", collection)
    monkeypatch.setattr(
        RunManifestStore,
        "latest",
        lambda *args, **kwargs: pytest.fail("Explicit run ID consulted latest."),
    )

    reference, artifacts = pin_symbol_collection(
        paths,
        root=root,
        workflow="preprocessing",
        stage=ArtifactStage.PROCESSED,
        run_id=run_id,
    )

    assert reference.run_id == run_id
    assert reference.workflow == "preprocessing"
    assert reference.manifest_path == (
        f"processed/runs/preprocessing/{run_id}/manifest.json"
    )
    assert artifacts == expected
    assert observed == [("preprocessing", ArtifactStage.PROCESSED, reference)]


@pytest.mark.parametrize("run_id", ["", "A" * 64, "../" + "a" * 61, "a" * 63])
def test_symbol_collection_rejects_invalid_explicit_run_id(tmp_path, run_id):
    from config.paths import Paths
    from src.core.artifacts import ArtifactStage

    paths = Paths(project_root=tmp_path)
    with pytest.raises(ValueError, match="64-character lowercase hexadecimal"):
        pin_symbol_collection(
            paths,
            root=paths.processed_data_dir / "runs",
            workflow="preprocessing",
            stage=ArtifactStage.PROCESSED,
            run_id=run_id,
        )


def test_raw_snapshot_rejects_changed_bytes_and_membership(tmp_path):
    stock = tmp_path / "A.csv"
    stock.write_text("a\n1\n")
    snapshot = snapshot_raw_inputs(tmp_path)
    validate_raw_snapshot(tmp_path, snapshot)
    stock.write_text("a\n2\n")
    with pytest.raises(ValueError):
        validate_raw_snapshot(tmp_path, snapshot)
    stock.write_text("a\n1\n")
    (tmp_path / "B.csv").write_text("a\n1\n")
    with pytest.raises(ValueError):
        validate_raw_snapshot(tmp_path, snapshot)


def test_completed_training_handoff_pin_replay_and_integrity(tmp_path, monkeypatch):
    from test_evaluate_models_cli import _request

    request, paths, *_ = _request(tmp_path)
    # Domain artifacts are tested by their readers; exercise real run publication
    # here with stubbed payload verification and a real serialized request.
    verified = []
    monkeypatch.setattr(RunOutput, "verify", lambda self, root: verified.append(self))
    monkeypatch.setattr(ArtifactReference, "load", lambda *a, **k: SimpleNamespace(
        source_artifacts=(SimpleNamespace(name="A"),)))
    first = publish_training_handoff(paths, request)
    assert len(verified) >= 5
    assert read_training_handoff(paths) == request
    changed = replace(request, inputs=replace(request.inputs, configuration_fingerprint="f" * 64))
    second = publish_training_handoff(paths, changed)
    assert second != first
    assert read_training_handoff(paths) == changed
    assert read_training_handoff(paths, first) == request
    manifest = paths.data_dir / second.manifest_path
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(ArtifactContractError, match="checksum"):
        read_training_handoff(paths)
    assert read_training_handoff(paths, first) == request


def test_missing_training_handoff_fails_closed(tmp_path):
    from config.paths import Paths
    with pytest.raises(ArtifactContractError, match="No completed"):
        read_training_handoff(Paths(project_root=tmp_path))


PRODUCTION_NOTEBOOKS = {
    "raw_to_processed": "whole_market_raw_to_processed.ipynb",
    "processed_to_features": "feature_generator.ipynb",
    "processed_to_targets": "target_generator.ipynb",
    "feature_selection": "feature_selector.ipynb",
    "walk_forward_datasets": "walk_forward_datasets_builder.ipynb",
    "model_training": "model_training.ipynb",
    "model_evaluation": "model_evaluation.ipynb",
}


@pytest.mark.parametrize("name", PRODUCTION_NOTEBOOKS)
def test_production_notebooks_expose_both_modes_and_compile(name):
    path = Path(__file__).resolve().parents[1] / "notebooks" / PRODUCTION_NOTEBOOKS[name]
    notebook = json.loads(path.read_text())
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert any(
        "input_mode = 'latest_completed'" in source or "input_mode = 'explicit'" in source
        for source in sources
    )
    assert any("pin_notebook_input(" in source for source in sources)
    for source in sources:
        compile(source, str(path), "exec")
    if name in ("model_training", "walk_forward_datasets", "model_evaluation"):
        # Later summaries may check whether their own output variables exist.
        inputs = "\n".join(sources[:2])
        assert "globals().get('dataset_references')" not in inputs
        assert "globals().get('selection_references')" not in inputs
        assert "globals().get('training_run')" not in inputs


@pytest.mark.parametrize("mode", ["latest_completed", "explicit"])
@pytest.mark.parametrize("stage", ["model_training", "walk_forward_datasets"])
def test_notebook_pins_exact_collection_without_kernel_fallback(tmp_path, monkeypatch, mode, stage):
    from config.paths import Paths
    from src.core.run_manifest import RunManifestStore
    from src.dataset_builder import ModelDatasetArtifactReader
    from src.feature_selection import SupervisedSelectionArtifactReader
    from src.utils import notebook_inputs
    monkeypatch.setattr(notebook_inputs, "display_upstream_inputs", lambda **k: None)

    path = Path(__file__).resolve().parents[1] / "notebooks" / PRODUCTION_NOTEBOOKS[stage]
    codes = ["".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    training = stage == "model_training"
    variable = "explicit_dataset_run_reference" if training else "explicit_selection_run_reference"
    reader = ModelDatasetArtifactReader if training else SupervisedSelectionArtifactReader
    stop = "catalog =" if training else "schemas = {}"
    source = codes[1].split(stop)[0].replace("input_mode = 'latest_completed'", f"input_mode = '{mode}'")
    source = source.replace(f"{variable} = None", f"{variable} = supplied")
    pinned = SimpleNamespace(to_dict=lambda: {"run_id": "exact"})
    discovery, reads = [], []
    monkeypatch.setattr(RunManifestStore, "latest", lambda self, workflow: discovery.append(workflow) or pinned)
    def read(self, reference=None):
        reads.append(reference)
        return {"exact": "reference"} if training else ("reference",)
    monkeypatch.setattr(reader, "completed_references", read)
    namespace = dict(paths=Paths(project_root=tmp_path), supplied=pinned,
                     first_fold_only=False, SupervisedSelectionArtifactReader=reader,
                     dataset_references={"stale": "wrong"}, selection_references={"stale": "wrong"})
    exec(source, namespace)
    assert reads == [pinned]
    assert len(discovery) == (1 if mode == "latest_completed" else 0)
