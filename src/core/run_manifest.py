"""Atomic completion records for artifact collections and application workflows.

Individual artifacts may be published before a run succeeds. Only this store's
LATEST_COMPLETED.json activates a complete collection. Publication is serialized;
the last successful publisher wins, not the run with the newest market date.
Readers must still apply their domain's freshness and schema requirements.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

from .artifacts import ArtifactReference, ArtifactStage, sha256_file
from .exceptions import ArtifactContractError


def _json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    )


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ArtifactContractError("Run identity must be a lowercase SHA-256 digest.")


def _name(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[a-z][a-z0-9_]*", value) is None:
        raise ArtifactContractError("Workflow/stage names must be safe identifiers.")


def _resolve(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ArtifactContractError("Run paths must be nonempty relative paths.")
    if ".." in Path(relative).parts:
        raise ArtifactContractError("Run path contains traversal.")
    resolved = (root / relative).resolve()
    if root.resolve() not in resolved.parents:
        raise ArtifactContractError("Run path escapes its storage root.")
    return resolved


def _strings(values: Mapping[str, str]) -> Mapping[str, str]:
    result = dict(values)
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in result.items()):
        raise ArtifactContractError("Run metadata must contain string keys and values.")
    return MappingProxyType(result)


@dataclass(frozen=True, slots=True)
class RunOutput:
    """An exact artifact reference, including alternate manifest contracts.

    The neutral store understands file integrity, not target/model business policy.
    Domain coordinators validate those contracts before declaring completion.
    """

    reference: Mapping[str, str]

    def __post_init__(self) -> None:
        reference = _strings(self.reference)
        identity_fields = set(reference).intersection({"artifact_id", "dataset_id"})
        if len(identity_fields) != 1:
            raise ArtifactContractError(
                "Run output must identify exactly one artifact."
            )
        _sha(reference[next(iter(identity_fields))])
        _sha(reference.get("manifest_sha256", ""))
        _resolve(Path("/"), reference.get("manifest_path", ""))
        object.__setattr__(self, "reference", reference)

    @classmethod
    def artifact(cls, reference: ArtifactReference) -> RunOutput:
        return cls(reference.to_dict())

    def verify(self, data_root: Path) -> None:
        """Verify the manifest and all of its direct payload files."""
        if "artifact_id" in self.reference:
            ArtifactReference(**self.reference).load(data_root, verify_partitions=True)
            return
        path = _resolve(data_root, self.reference["manifest_path"])
        if not path.is_file() or sha256_file(path) != self.reference["manifest_sha256"]:
            raise ArtifactContractError("Run output manifest checksum mismatch.")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for key, value in self.reference.items():
            if (
                key not in {"manifest_path", "manifest_sha256"}
                and manifest.get(key) != value
            ):
                raise ArtifactContractError("Run output manifest identity mismatch.")
        partitions = manifest.get("partitions")
        if not isinstance(partitions, list) or not partitions:
            raise ArtifactContractError("Run output has no payload partitions.")
        for partition in partitions:
            payload = _resolve(path.parent, partition["relative_path"])
            if not payload.is_file() or sha256_file(payload) != partition["sha256"]:
                raise ArtifactContractError("Run output payload checksum mismatch.")


@dataclass(frozen=True, slots=True)
class RunStage:
    """One completed stage; in-memory stages may have only recorded details."""

    name: str
    outputs: Mapping[str, RunOutput] = field(default_factory=dict)
    details: Mapping[str, str] = field(default_factory=dict)
    symbol_stage: ArtifactStage | None = None

    def __post_init__(self) -> None:
        _name(self.name)
        if self.symbol_stage is not None:
            object.__setattr__(self, "symbol_stage", ArtifactStage(self.symbol_stage))
        outputs = dict(self.outputs)
        if any(
            not isinstance(k, str) or not k or not isinstance(v, RunOutput)
            for k, v in outputs.items()
        ):
            raise ArtifactContractError("Stage outputs require named RunOutput values.")
        object.__setattr__(self, "outputs", MappingProxyType(outputs))
        object.__setattr__(self, "details", _strings(self.details))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": "complete",
            "symbol_stage": self.symbol_stage.value
            if self.symbol_stage is not None
            else None,
            "outputs": {k: dict(v.reference) for k, v in self.outputs.items()},
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class RunManifest:
    """A deterministic declaration that every requested stage has completed."""

    workflow: str
    expected_stages: tuple[str, ...]
    stages: tuple[RunStage, ...]
    symbols: tuple[str, ...]
    configuration_fingerprint: str
    code_version: str
    details: Mapping[str, str] = field(default_factory=dict)
    # First publication time; excluded from deterministic run identity. Legacy runs omit it.
    created_at_utc: str | None = None

    def __post_init__(self) -> None:
        if self.created_at_utc is not None:
            try:
                created = datetime.fromisoformat(self.created_at_utc)
                if created.tzinfo is None or created.utcoffset() != timedelta(0):
                    raise ValueError('Expected an aware UTC timestamp.')
            except (TypeError, ValueError) as error:
                raise ArtifactContractError('created_at_utc must be an ISO UTC timestamp.') from error
        _name(self.workflow)
        expected = tuple(self.expected_stages)
        stages = tuple(self.stages)
        if not expected or len(set(expected)) != len(expected):
            raise ArtifactContractError("A run must declare unique required stages.")
        if tuple(stage.name for stage in stages) != expected:
            raise ArtifactContractError("Run stages are incomplete or out of order.")
        symbols = tuple(sorted(self.symbols))
        if not symbols or any(not isinstance(s, str) or not s.strip() for s in symbols):
            raise ArtifactContractError(
                "A run must declare its expected symbol universe."
            )
        normalized = {unicodedata.normalize("NFC", s).casefold() for s in symbols}
        if len(normalized) != len(symbols):
            raise ArtifactContractError("Run symbols must be unique.")
        for stage in stages:
            if stage.symbol_stage is not None:
                if set(stage.outputs) != set(symbols):
                    raise ArtifactContractError(
                        "Symbol stage does not cover the declared universe."
                    )
                for symbol, output in stage.outputs.items():
                    reference = output.reference
                    if (
                        reference.get("name") != symbol
                        or reference.get("stage") != stage.symbol_stage.value
                    ):
                        raise ArtifactContractError(
                            "Symbol stage contains inconsistent artifact identities."
                        )
        _sha(self.configuration_fingerprint)
        if not isinstance(self.code_version, str) or not self.code_version.strip():
            raise ArtifactContractError("Run code version must be nonempty.")
        object.__setattr__(self, "expected_stages", expected)
        object.__setattr__(self, "stages", stages)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "details", _strings(self.details))

    def _identity(self) -> dict[str, object]:
        return {
            "schema_version": "1",
            "status": "complete",
            "workflow": self.workflow,
            "expected_stages": list(self.expected_stages),
            "stages": [s.to_dict() for s in self.stages],
            "symbols": list(self.symbols),
            "configuration_fingerprint": self.configuration_fingerprint,
            "code_version": self.code_version,
            "details": dict(self.details),
        }

    def to_dict(self) -> dict[str, object]:
        payload = {**self._identity(), "run_id": self.run_id}
        if self.created_at_utc is not None:
            payload['created_at_utc'] = self.created_at_utc
        return payload

    @property
    def run_id(self) -> str:
        return _digest(_json(self._identity()))

    @classmethod
    def from_json(cls, payload: str) -> RunManifest:
        try:
            value = json.loads(payload)
            run_id = value.pop("run_id")
            if value.pop("schema_version") != "1" or value.pop("status") != "complete":
                raise ValueError("Unsupported or incomplete run manifest.")
            stages = []
            for stage in value.pop("stages"):
                if stage.pop("status") != "complete":
                    raise ValueError("Incomplete stage.")
                stage["outputs"] = {
                    k: RunOutput(v) for k, v in stage["outputs"].items()
                }
                stages.append(RunStage(**stage))
            manifest = cls(stages=tuple(stages), **value)
            if manifest.run_id != run_id:
                raise ValueError("Run identity does not match its contents.")
            return manifest
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ArtifactContractError("Invalid completed-run manifest.") from error


@dataclass(frozen=True, slots=True)
class RunReference:
    """Checksummed pointer to an immutable completed-run manifest."""

    run_id: str
    workflow: str
    manifest_path: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        _sha(self.run_id)
        _sha(self.manifest_sha256)
        _name(self.workflow)
        _resolve(Path("/"), self.manifest_path)

    def to_dict(self) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "workflow": self.workflow,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
        }


class RunManifestStore:
    """Validate complete runs, retain their immutable manifests, then activate.

    There is no fallback to per-symbol LATEST files or incomplete run directories.
    Use an explicit root within the daily path profile to isolate daily preparation.
    """

    def __init__(self, data_root: Path, root: Path) -> None:
        self.data_root = Path(data_root).resolve()
        self.root = Path(root).resolve()
        if self.data_root not in self.root.parents:
            raise ArtifactContractError("Run storage must be beneath the data root.")

    def publish(self, manifest: RunManifest) -> RunReference:
        """Publish only after every declared output passes integrity validation."""
        self._verify_outputs(manifest)
        root = self.root / manifest.workflow
        root.mkdir(parents=True, exist_ok=True)
        with self._lock(root):
            generation = root / manifest.run_id
            path = generation / "manifest.json"
            if generation.exists():
                # Preserve the first publication bytes, including legacy missing timestamps.
                payload = path.read_text(encoding='utf-8')
            else:
                published = replace(manifest, created_at_utc=datetime.now(UTC).isoformat())
                payload = _json(published.to_dict())
            reference = RunReference(
                manifest.run_id,
                manifest.workflow,
                path.relative_to(self.data_root).as_posix(),
                _digest(payload),
            )
            if generation.exists():
                self.read(reference)
            else:
                temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=root))
                try:
                    self._write(temporary / "manifest.json", payload)
                    self._sync_directory(temporary)
                    os.replace(temporary, generation)
                    self._sync_directory(root)
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)
            self._activate(root, reference)
            return reference

    def read(self, reference: RunReference) -> RunManifest:
        """Read an exact completed run and verify its output files."""
        expected = self.root / reference.workflow / reference.run_id / "manifest.json"
        path = _resolve(self.data_root, reference.manifest_path)
        if path != expected or not path.is_file():
            raise ArtifactContractError(
                "Completed run is absent or belongs to another store."
            )
        if sha256_file(path) != reference.manifest_sha256:
            raise ArtifactContractError("Completed-run manifest checksum mismatch.")
        manifest = RunManifest.from_json(path.read_text(encoding="utf-8"))
        if (
            manifest.run_id != reference.run_id
            or manifest.workflow != reference.workflow
        ):
            raise ArtifactContractError("Completed-run identity mismatch.")
        self._verify_outputs(manifest)
        return manifest

    def latest(self, workflow: str) -> RunReference:
        """Pin and validate the latest completed run; missing state fails closed."""
        reference = self._latest_reference(workflow)
        self.read(reference)
        return reference

    def _latest_reference(self, workflow: str) -> RunReference:
        """Read a pointer once; its consumer verifies the pinned manifest."""
        _name(workflow)
        path = self.root / workflow / "LATEST_COMPLETED.json"
        if not path.is_file():
            raise ArtifactContractError(
                f"No completed {workflow} run exists; supply explicit artifact references "
                "or run the upstream coordinator to publish a complete collection."
            )
        try:
            reference = RunReference(**json.loads(path.read_text(encoding="utf-8")))
        except (TypeError, ValueError) as error:
            raise ArtifactContractError("Invalid completed-run pointer.") from error
        if reference.workflow != workflow:
            raise ArtifactContractError(
                "Completed-run pointer selects another workflow."
            )
        return reference

    def publish_collection(
        self,
        workflow: str,
        artifacts: Mapping[str, ArtifactReference],
        *,
        expected_symbols: tuple[str, ...],
        stage: ArtifactStage,
        configuration_fingerprint: str,
        code_version: str,
        sources: Mapping[str, ArtifactReference] | None = None,
    ) -> RunReference:
        """Declare a complete per-symbol stage with exact source lineage."""
        if set(artifacts) != set(expected_symbols) or len(expected_symbols) != len(
            artifacts
        ):
            raise ArtifactContractError(
                "Collection does not cover its expected symbols."
            )
        if sources is not None and set(sources) != set(artifacts):
            raise ArtifactContractError("Collection sources do not cover its symbols.")
        for symbol, reference in artifacts.items():
            if reference.name != symbol or reference.stage is not stage:
                raise ArtifactContractError(
                    "Collection contains the wrong symbol or stage."
                )
            manifest = reference.load(self.data_root)
            if manifest.code_version != code_version:
                raise ArtifactContractError("Collection mixes implementation versions.")
            if (
                stage is ArtifactStage.PROCESSED
                and manifest.configuration_fingerprint != configuration_fingerprint
            ):
                raise ArtifactContractError(
                    "Collection mixes preprocessing configurations."
                )
            if sources is not None and manifest.source_artifacts != (sources[symbol],):
                raise ArtifactContractError(
                    "Collection source lineage is disconnected."
                )
        return self.publish(
            RunManifest(
                workflow,
                (workflow,),
                (
                    RunStage(
                        workflow,
                        {k: RunOutput.artifact(v) for k, v in artifacts.items()},
                        symbol_stage=stage,
                    ),
                ),
                expected_symbols,
                configuration_fingerprint,
                code_version,
            )
        )

    def collection(
        self, workflow: str, stage: ArtifactStage,
        *, reference: RunReference | None = None,
    ) -> tuple[ArtifactReference, ...]:
        """Resolve one complete universe, never a union of individual pointers."""
        pinned = reference if reference is not None else self._latest_reference(workflow)
        if pinned.workflow != workflow:
            raise ArtifactContractError("Collection reference selects another workflow.")
        manifest = self.read(pinned)
        if (
            manifest.expected_stages != (workflow,)
            or manifest.stages[0].symbol_stage is not stage
        ):
            raise ArtifactContractError(
                "Expected a single-stage collection manifest of the requested type."
            )
        outputs = manifest.stages[0].outputs
        if set(outputs) != set(manifest.symbols):
            raise ArtifactContractError("Completed collection has incomplete coverage.")
        references = tuple(
            ArtifactReference(**outputs[s].reference) for s in manifest.symbols
        )
        if any(
            r.name != s or r.stage is not stage
            for s, r in zip(manifest.symbols, references)
        ):
            raise ArtifactContractError(
                "Completed collection has inconsistent identities."
            )
        return references

    def _verify_outputs(self, manifest: RunManifest) -> None:
        seen: set[tuple[str, str]] = set()
        for stage in manifest.stages:
            for output in stage.outputs.values():
                key = (
                    output.reference["manifest_path"],
                    output.reference["manifest_sha256"],
                )
                if key not in seen:
                    output.verify(self.data_root)
                    seen.add(key)

    @staticmethod
    @contextmanager
    def _lock(root: Path) -> Iterator[None]:
        with (root / ".publish.lock").open("a+b") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _activate(self, root: Path, reference: RunReference) -> None:
        descriptor, name = tempfile.mkstemp(prefix=".pointer-", dir=root)
        os.close(descriptor)
        temporary = Path(name)
        try:
            self._write(temporary, _json(reference.to_dict()))
            os.replace(temporary, root / "LATEST_COMPLETED.json")
            self._sync_directory(root)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _write(path: Path, payload: str) -> None:
        with path.open("w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _sync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
