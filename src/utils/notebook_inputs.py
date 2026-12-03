"""Explicit, fail-closed input selection for the production notebooks.

Discovery runs once, before expensive work. Compatibility and domain validation
remain the responsibility of the consuming stage. An incompatible latest run is
an error, never permission to silently substitute an older generation.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    import pandas as pd
    from config.paths import Paths
    from src.core.artifacts import ArtifactReference, ArtifactStage
    from src.core.run_manifest import RunManifestStore, RunOutput, RunReference
    from src.evaluation import ModelEvaluationRequest
    from src.targets import TargetDatasetReference

T = TypeVar("T")


def pin_symbol_collection(
    paths: Paths, *, root: Path, workflow: str, stage: ArtifactStage,
    run_id: str | None = None,
) -> tuple[RunReference, tuple[ArtifactReference, ...]]:
    """Retain the exact run identity used to resolve a symbol collection.

    Passing the pinned reference prevents a concurrent publication from making
    the displayed run ID differ from the artifacts actually consumed.
    When ``run_id`` is supplied, resolve that exact immutable collection without
    reading the latest-completed pointer.
    """
    from src.core.artifacts import sha256_file
    from src.core.run_manifest import RunManifestStore, RunReference

    store = RunManifestStore(paths.data_dir, root)
    if run_id is None:
        reference = store.latest(workflow)
    else:
        if (
            not isinstance(workflow, str)
            or re.fullmatch(r"[a-z][a-z0-9_]*", workflow) is None
        ):
            raise ValueError("workflow must be a safe lowercase identifier.")
        if (
            not isinstance(run_id, str)
            or re.fullmatch(r"[0-9a-f]{64}", run_id) is None
        ):
            raise ValueError(
                "run_id must be a full 64-character lowercase hexadecimal "
                "collection-run ID."
            )
        manifest_path = store.root / workflow / run_id / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Completed {workflow} collection-run manifest not found: "
                f"{manifest_path}"
            )
        reference = RunReference(
            run_id=run_id,
            workflow=workflow,
            manifest_path=manifest_path.relative_to(paths.data_dir).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        )
    return reference, store.collection(workflow, stage, reference=reference)


def display_upstream_inputs(
    *, stage: str, mode: str,
    runs: Mapping[str, RunReference | None] | None = None,
    artifacts: Mapping[str, ArtifactReference | TargetDatasetReference] | None = None,
    fingerprints: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Display exact pinned identities without discovery, reads, or hashing.

    Full IDs are never truncated. Large artifact inventories are expandable in
    Jupyter; all rows are also returned for inspection/export. Missing collection
    provenance is stated explicitly, not inferred from the current latest pointer.
    """
    from html import escape
    import pandas as pd
    from IPython.display import HTML, display

    rows = []
    for role, reference in (runs or {}).items():
        rows.append(dict(kind="run", input=role,
                         id=reference.run_id if reference is not None else "Not supplied (explicit artifact references)",
                         manifest=reference.manifest_path if reference is not None else ""))
    for role, reference in (artifacts or {}).items():
        identity = getattr(reference, "artifact_id", None) or getattr(reference, "dataset_id", None)
        if not identity:
            raise TypeError(f"{role} must be an artifact or target dataset reference.")
        rows.append(dict(kind="artifact", input=role, id=identity, manifest=reference.manifest_path))
    for role, identity in (fingerprints or {}).items():
        rows.append(dict(kind="fingerprint", input=role, id=identity, manifest=""))
    table = pd.DataFrame(rows, columns=["kind", "input", "id", "manifest"])
    def render(frame: pd.DataFrame) -> str:
        # Keep full hashes regardless of the notebook's pandas display options.
        with pd.option_context('display.max_colwidth', None):
            return frame.to_html(index=False, escape=True, max_rows=None, max_cols=None)
    heading = f"<h4>Pinned upstream inputs — {escape(stage)}</h4><p>Mode: <b>{escape(mode)}</b>. "
    heading += f"{len(artifacts or {}):,} artifact references. IDs below are the inputs for this execution.</p>"
    inventory_rows = (table['kind'] == 'artifact') | table['input'].str.startswith('CSV: ')
    meta = table[~inventory_rows]
    payload = table[inventory_rows]
    html = heading + render(meta)
    if len(payload) > 10:
        html += f"<details><summary>Show all {len(payload):,} input IDs, checksums and paths</summary>{render(payload)}</details>"
    else:
        html += render(payload)
    display(HTML('<div style="overflow-x:auto">' + html + '</div>'))
    return table


def pin_training_handoff(
    paths: Paths, reference: RunReference | None = None,
) -> tuple[RunReference, ModelEvaluationRequest]:
    """Retain the handoff ID alongside its request for truthful reporting."""
    pinned = reference if reference is not None else _handoff_store(paths).latest("model_training_handoff")
    return pinned, read_training_handoff(paths, pinned)


def snapshot_raw_inputs(directory: Path) -> dict[str, str]:
    """Pin unversioned CSV inputs by absolute path and content checksum."""
    from src.core.artifacts import sha256_file

    files = sorted(Path(directory).resolve().glob("*.csv"))
    if not files:
        raise ValueError("Raw input directory contains no CSV files.")
    return {str(path): sha256_file(path) for path in files}


def validate_raw_snapshot(directory: Path, snapshot: dict[str, str]) -> None:
    """Reject changed bytes or membership before/after directory ingestion."""
    if snapshot_raw_inputs(directory) != snapshot:
        raise ValueError("Raw CSV contents or membership differ from the pinned snapshot.")


def pin_notebook_input(
    mode: str, *, latest: Callable[[], T], explicit: T | None, name: str
) -> T:
    """Resolve one input without implicitly consulting notebook globals.

    Explicit values are never evaluated/discovered in latest mode, and latest
    discovery is never called in explicit mode. Missing explicit inputs fail.
    The returned references must be retained throughout the notebook execution.
    """
    if mode not in ("latest_completed", "explicit"):
        raise ValueError("input_mode must be 'latest_completed' or 'explicit'.")
    if mode == "latest_completed":
        return latest()
    if explicit is None:
        raise ValueError(f"Explicit mode requires {name}; no discovery was attempted.")
    return explicit


def _handoff_store(paths: Paths) -> RunManifestStore:
    from src.core.run_manifest import RunManifestStore

    return RunManifestStore(paths.data_dir, paths.evaluation_data_dir / "requests" / "runs")


def _handoff_outputs(request: ModelEvaluationRequest) -> dict[str, RunOutput]:
    from src.core.run_manifest import RunOutput

    outputs = {
        "features": RunOutput.artifact(request.diagnostic_context_reference),
        "targets": RunOutput(asdict(request.inputs.target_reference)),
    }
    for index, item in enumerate(request.inputs.training_run.references):
        for label in ("dataset", "model", "prediction"):
            outputs[f"{index}_{label}"] = RunOutput.artifact(getattr(item, f"{label}_reference"))
    return outputs


def publish_training_handoff(
    paths: Paths, request: ModelEvaluationRequest
) -> RunReference:
    """Activate a complete, checksum-verified training export for evaluation.

    Called only after the unified trainer completes. The request is embedded in
    an immutable run manifest; publication verifies every referenced payload.
    This does not retrain, evaluate, or change model promotion state.
    """
    from src.core.run_manifest import RunManifest, RunStage

    feature_manifest = request.diagnostic_context_reference.load(paths.data_dir)
    symbols = tuple(sorted(ref.name for ref in feature_manifest.source_artifacts))
    manifest = RunManifest(
        workflow="model_training_handoff",
        expected_stages=("training",),
        stages=(RunStage("training", outputs=_handoff_outputs(request)),),
        symbols=symbols,
        configuration_fingerprint=request.inputs.configuration_fingerprint,
        code_version=request.inputs.training_run.data_fingerprint,
        details={"evaluation_request_json": request.to_json()},
    )
    return _handoff_store(paths).publish(manifest)


def read_training_handoff(
    paths: Paths, reference: RunReference | None = None
) -> ModelEvaluationRequest:
    """Pin latest completed export, or replay an exact export, without scans."""
    from src.evaluation import ModelEvaluationRequest

    store = _handoff_store(paths)
    pinned = reference if reference is not None else store.latest("model_training_handoff")
    manifest = store.read(pinned)
    if manifest.workflow != "model_training_handoff" or manifest.expected_stages != ("training",):
        raise ValueError("Expected a completed model-training handoff.")
    request = ModelEvaluationRequest.from_json(manifest.details["evaluation_request_json"])
    if (dict(manifest.stages[0].outputs) != _handoff_outputs(request)
            or manifest.configuration_fingerprint != request.inputs.configuration_fingerprint
            or manifest.code_version != request.inputs.training_run.data_fingerprint):
        raise ValueError("Training handoff request does not match its pinned outputs.")
    return request
