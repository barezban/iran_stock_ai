"""Immutable persistence for leakage-aware selected-feature schemas."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Sequence

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.targets.dataset_writer import TargetDatasetReference

if TYPE_CHECKING:
    from .feature_selector import (
        FeatureSelectionPipeline,
        SelectionResult,
        TrainingProvenance,
    )


SELECTED_FEATURE_SCHEMA_VERSION = "1"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True, slots=True)
class SelectedFeatureSchema:
    """Ordered feature projection and the training-only fit that produced it."""

    selection_name: str
    selected_features: tuple[str, ...]
    removed_features: tuple[str, ...]
    training_provenance: TrainingProvenance
    source_references: tuple[ArtifactReference, ...]
    reference: ArtifactReference
    target_reference: TargetDatasetReference | None = None


@dataclass(frozen=True, slots=True)
class SelectedFeatureWriteResult:
    """Published selected-feature schema."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    schema: SelectedFeatureSchema
    reused: bool


class SelectedFeatureArtifactWriter:
    """Persist feature names under ``data/features/selected_features``."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if paths.feature_data_dir is None or paths.data_dir is None:
            raise ValueError("Feature and root data directories must be configured.")
        self.paths = paths
        self.root = Path(paths.feature_data_dir) / "selected_features"

    def write_pipeline(
        self,
        pipeline: FeatureSelectionPipeline,
        *,
        source_references: Sequence[ArtifactReference],
        selection_name: str = "default",
        code_version: str = "feature-selection-v1",
        target_reference: TargetDatasetReference | None = None,
    ) -> SelectedFeatureWriteResult:
        """Publish the fitted result and selector configuration together."""
        from .feature_selector import FeatureSelectionPipeline

        if not isinstance(pipeline, FeatureSelectionPipeline):
            raise TypeError("pipeline must be FeatureSelectionPipeline.")
        return self.write(
            pipeline.get_result(),
            source_references=source_references,
            selection_name=selection_name,
            configuration_fingerprint=configuration_fingerprint(pipeline.config),
            code_version=code_version,
            target_reference=target_reference,
        )

    def write(
        self,
        result: SelectionResult,
        *,
        source_references: Sequence[ArtifactReference],
        selection_name: str = "default",
        configuration_fingerprint: str,
        code_version: str,
        target_reference: TargetDatasetReference | None = None,
    ) -> SelectedFeatureWriteResult:
        """Atomically publish one ordered selected-feature name set."""
        name = self._validate_name(selection_name)
        sources = self._validate(result, source_references)
        if target_reference is not None:
            if not isinstance(target_reference, TargetDatasetReference):
                raise TypeError("target_reference must be TargetDatasetReference or None.")
            target_reference.load(Path(self.paths.data_dir))
        provenance = result.training_provenance
        assert provenance is not None
        payload = {
            "schema_version": SELECTED_FEATURE_SCHEMA_VERSION,
            "selection_name": name,
            "selected_features": list(result.selected_features),
            "removed_features": list(result.removed_features),
            "training_provenance": asdict(provenance),
            "target_reference": (
                target_reference.to_dict() if target_reference is not None else None
            ),
        }
        root = self.root / name
        root.mkdir(parents=True, exist_ok=True)
        with self._publication_lock(root):
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=root))
            try:
                payload_path = temporary / "selection.json"
                payload_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                partition = ArtifactPartition(
                    relative_path=payload_path.name,
                    sha256=sha256_file(payload_path),
                    size_bytes=payload_path.stat().st_size,
                    rows=len(result.selected_features),
                )
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.FEATURES,
                    name=f"selected_features:{name}",
                    schema_version=SELECTED_FEATURE_SCHEMA_VERSION,
                    storage_format="json",
                    format_version="1",
                    producer="SelectedFeatureArtifactWriter",
                    configuration_fingerprint=configuration_fingerprint,
                    data_fingerprint=fingerprint(payload),
                    code_version=code_version,
                    source_artifacts=sources,
                    partitions=(partition,),
                    rows=len(result.selected_features),
                    attributes={
                        "artifact_kind": "selected_features",
                        "selection_name": name,
                        "selected_feature_count": len(result.selected_features),
                        "fold_id": provenance.fold_id,
                        "partition": provenance.partition,
                        "training_feature_fingerprint": provenance.feature_fingerprint,
                        "training_target_fingerprint": provenance.target_fingerprint,
                        "target_dataset_id": (
                            target_reference.dataset_id if target_reference is not None else ""
                        ),
                    },
                )
                generation = root / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    existing = ArtifactManifest.from_json(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    existing.verify_partitions(generation)
                    reference = self._reference(existing, manifest_path)
                    self._publish_latest(root, reference)
                    schema = SelectedFeatureArtifactReader(self.paths).read(reference)
                    return SelectedFeatureWriteResult(
                        generation, manifest_path, existing, schema, True
                    )
                (temporary / "manifest.json").write_text(
                    manifest.to_json(), encoding="utf-8"
                )
                os.replace(temporary, generation)
                reference = self._reference(manifest, manifest_path)
                self._publish_latest(root, reference)
                schema = SelectedFeatureArtifactReader(self.paths).read(reference)
                return SelectedFeatureWriteResult(
                    generation, manifest_path, manifest, schema, False
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    def _validate(
        self,
        result: SelectionResult,
        references: Sequence[ArtifactReference],
    ) -> tuple[ArtifactReference, ...]:
        from .feature_selector import SelectionResult

        if not isinstance(result, SelectionResult):
            raise TypeError("result must be SelectionResult.")
        if result.training_provenance is None:
            raise ArtifactContractError("Selection result has no training provenance.")
        selected = tuple(result.selected_features)
        if not selected or len(set(selected)) != len(selected):
            raise ArtifactContractError("Selected feature names must be non-empty and unique.")
        if any(value not in result.training_provenance.columns for value in selected):
            raise ArtifactContractError("Selected features are absent from fitted columns.")
        sources = tuple(references)
        if not sources or any(
            not isinstance(value, ArtifactReference)
            or value.stage is not ArtifactStage.FEATURES
            or value.name.startswith("selected_features:")
            for value in sources
        ):
            raise ArtifactContractError(
                "Selection lineage must contain source feature artifacts."
            )
        if len({value.artifact_id for value in sources}) != len(sources):
            raise ArtifactContractError("Selection source references must be unique.")
        for reference in sources:
            reference.load(Path(self.paths.data_dir))
        return tuple(sorted(sources, key=lambda value: value.name))

    @staticmethod
    def _validate_name(value: str) -> str:
        if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value.strip()):
            raise ValueError("selection_name must contain only letters, digits, ._-.")
        return value.strip()

    def _reference(
        self, manifest: ArtifactManifest, manifest_path: Path
    ) -> ArtifactReference:
        return manifest.reference(
            manifest_path=manifest_path.relative_to(Path(self.paths.data_dir)).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        )

    @staticmethod
    @contextmanager
    def _publication_lock(root: Path) -> Iterator[None]:
        with (root / ".publish.lock").open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _publish_latest(root: Path, reference: ArtifactReference) -> None:
        descriptor, name = tempfile.mkstemp(prefix=".latest-", suffix=".json", dir=root)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(reference.to_json())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, root / "LATEST.json")
        finally:
            if temporary.exists():
                temporary.unlink()


class SelectedFeatureArtifactReader:
    """Resolve and validate persisted selected-feature names."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.root = Path(paths.feature_data_dir) / "selected_features"

    def latest(self, selection_name: str = "default") -> ArtifactReference:
        name = SelectedFeatureArtifactWriter._validate_name(selection_name)
        path = self.root / name / "LATEST.json"
        if not path.is_file():
            raise ArtifactContractError(f"No selected-feature schema exists for {name!r}.")
        return ArtifactReference.from_json(path.read_text(encoding="utf-8"))

    def read(self, reference: ArtifactReference) -> SelectedFeatureSchema:
        from .feature_selector import TrainingProvenance

        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        manifest = reference.load(Path(self.paths.data_dir), verify_partitions=True)
        if manifest.attributes.get("artifact_kind") != "selected_features":
            raise ArtifactContractError("Reference is not a selected-feature schema.")
        manifest_path = reference.resolve(Path(self.paths.data_dir))
        payload_path = manifest.partitions[0].resolve(manifest_path.parent)
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            selected = tuple(payload["selected_features"])
            removed = tuple(payload["removed_features"])
            provenance = TrainingProvenance(**payload["training_provenance"])
            name = str(payload["selection_name"])
            target_payload = payload.get("target_reference")
            target_reference = (
                TargetDatasetReference(**target_payload)
                if target_payload is not None
                else None
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Selected-feature payload is invalid.") from error
        if (
            fingerprint(payload) != manifest.data_fingerprint
            or len(selected) != manifest.rows
            or not selected
            or len(set(selected)) != len(selected)
            or any(value not in provenance.columns for value in selected)
            or reference.name != f"selected_features:{name}"
            or manifest.attributes.get("selection_name") != name
            or manifest.attributes.get("selected_feature_count") != len(selected)
            or manifest.attributes.get("fold_id") != provenance.fold_id
            or manifest.attributes.get("target_dataset_id", "")
            != (target_reference.dataset_id if target_reference is not None else "")
        ):
            raise ArtifactContractError("Selected-feature payload identity is invalid.")
        if target_reference is not None:
            target_reference.load(Path(self.paths.data_dir))
        return SelectedFeatureSchema(
            selection_name=name,
            selected_features=selected,
            removed_features=removed,
            training_provenance=provenance,
            source_references=manifest.source_artifacts,
            reference=reference,
            target_reference=target_reference,
        )
