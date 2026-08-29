"""Atomic persistence for materialized walk-forward fold artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator

import joblib

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import (
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.exceptions import ArtifactContractError
from src.core.dataset import Dataset

from .contracts import HorizonFoldDataset


FOLD_DATASET_SCHEMA_VERSION = "1"


def _fsync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


@dataclass(frozen=True, slots=True)
class FoldDatasetWriterConfig:
    """Physical policy for immutable fold bundles."""

    compression: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.compression, int) or isinstance(self.compression, bool):
            raise TypeError("compression must be an integer.")
        if not 0 <= self.compression <= 9:
            raise ValueError("compression must be between zero and nine.")


@dataclass(frozen=True, slots=True)
class FoldDatasetWriteResult:
    """Published fold bundle and lightweight reference."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    reused: bool


class FoldDatasetArtifactWriter:
    """Publish one complete Stage-A/Stage-B fold under ``data/datasets``."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: FoldDatasetWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        if paths.dataset_data_dir is None or paths.data_dir is None:
            raise ValueError("Dataset and root data directories must be configured.")
        self.paths = paths
        self.config = config or FoldDatasetWriterConfig()
        self.root = Path(paths.dataset_data_dir) / "walk_forward"

    def write(
        self,
        dataset: HorizonFoldDataset,
        *,
        configuration_fingerprint: str,
        code_version: str,
        source_references: tuple[ArtifactReference, ...] = (),
        observation_fingerprint: str,
        target_fingerprint: str,
    ) -> FoldDatasetWriteResult:
        """Validate and atomically publish one fold bundle."""
        if not isinstance(dataset, HorizonFoldDataset):
            raise TypeError("dataset must be HorizonFoldDataset.")
        if any(not isinstance(value, ArtifactReference) for value in source_references):
            raise TypeError("source_references must contain ArtifactReference values.")
        if len({value.artifact_id for value in source_references}) != len(source_references):
            raise ArtifactContractError("Dataset source references must be unique.")
        for reference in source_references:
            reference.load(Path(self.paths.data_dir))
        fold = dataset.fold
        fold_root = self.root / f"horizon={fold.horizon}" / f"fold={fold.fold_id}"
        fold_root.mkdir(parents=True, exist_ok=True)
        with self._publication_lock(fold_root):
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=fold_root))
            try:
                payload_path = temporary / "dataset.joblib"
                payload = self._stable_payload(dataset)
                joblib.dump(payload, payload_path, compress=self.config.compression)
                _fsync_file(payload_path)
                partition = ArtifactPartition(
                    relative_path=payload_path.name,
                    sha256=sha256_file(payload_path),
                    size_bytes=payload_path.stat().st_size,
                    rows=sum(
                        len(getattr(dataset.stage_b, split).X)
                        for split in ("train", "validation", "test")
                    ),
                    partition_values={
                        "Horizon": fold.horizon,
                        "Fold": fold.fold_id,
                    },
                )
                feature_columns = dataset.stage_b.schema.feature_columns
                target_columns = tuple(
                    dict.fromkeys(
                        (
                            *(
                                name
                                for value in dataset.stage_a.values()
                                for name in value.schema.target_columns
                            ),
                            *dataset.stage_b.schema.target_columns,
                        )
                    )
                )
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.DATASETS,
                    name=f"walk_forward_h{fold.horizon}_f{fold.fold_id}",
                    schema_version=FOLD_DATASET_SCHEMA_VERSION,
                    storage_format="joblib",
                    format_version="1",
                    producer="FoldDatasetArtifactWriter",
                    configuration_fingerprint=configuration_fingerprint,
                    data_fingerprint=dataset.data_fingerprint,
                    code_version=code_version,
                    source_artifacts=source_references,
                    columns=(
                        *(ArtifactColumn(name, "feature", True, "feature") for name in feature_columns),
                        *(ArtifactColumn(name, "target", False, "target") for name in target_columns),
                    ),
                    partition_by=("Horizon", "Fold"),
                    partitions=(partition,),
                    rows=partition.rows,
                    attributes={
                        "artifact_kind": "walk_forward_fold",
                        "horizon": fold.horizon,
                        "fold_id": fold.fold_id,
                        "fold_fingerprint": fold.data_fingerprint,
                        "observation_fingerprint": observation_fingerprint,
                        "target_fingerprint": target_fingerprint,
                        "feature_columns_json": json.dumps(feature_columns),
                        "stage_a_targets_json": json.dumps(tuple(dataset.stage_a)),
                        "stage_b_target_json": json.dumps(target_columns[-1]),
                    },
                )
                generation = fold_root / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    existing = ArtifactManifest.from_json(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    if existing.artifact_id != manifest.artifact_id:
                        raise ArtifactContractError(
                            "Existing fold generation identity is inconsistent."
                        )
                    existing.verify_partitions(generation)
                    reference = self._reference(existing, manifest_path)
                    self._publish_latest(fold_root, reference)
                    return FoldDatasetWriteResult(
                        generation, manifest_path, existing, reference, True
                    )
                temporary_manifest = temporary / "manifest.json"
                temporary_manifest.write_text(
                    manifest.to_json(), encoding="utf-8"
                )
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary)
                os.replace(temporary, generation)
                _fsync_directory(fold_root)
                reference = self._reference(manifest, manifest_path)
                self._publish_latest(fold_root, reference)
                return FoldDatasetWriteResult(
                    generation, manifest_path, manifest, reference, False
                )
            finally:
                if "payload" in locals():
                    del payload
                if temporary.exists():
                    shutil.rmtree(temporary)

    @staticmethod
    def _stable_payload(dataset: HorizonFoldDataset) -> dict[str, object]:
        """Replace observational timestamps and mapping proxies before pickling."""

        def stable(value: Dataset) -> Dataset:
            metadata = replace(
                value.metadata,
                created_at_utc="1970-01-01T00:00:00+00:00",
            )
            return Dataset(
                train=value.train,
                validation=value.validation,
                test=value.test,
                metadata=metadata,
            )

        return {
            "fold": dataset.fold,
            "stage_a": {
                name: stable(value) for name, value in dataset.stage_a.items()
            },
            "stage_b": stable(dataset.stage_b),
            "ranking_groups": dataset.ranking_groups,
        }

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
            _fsync_directory(root)
        finally:
            if temporary.exists():
                temporary.unlink()


class FoldDatasetArtifactReader:
    """Load and semantically revalidate one persisted fold bundle."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        self.paths = paths

    def read(self, reference: ArtifactReference) -> HorizonFoldDataset:
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        if reference.stage is not ArtifactStage.DATASETS:
            raise ArtifactContractError("Reference is not a dataset artifact.")
        manifest = reference.load(Path(self.paths.data_dir), verify_partitions=True)
        if manifest.attributes.get("artifact_kind") != "walk_forward_fold":
            raise ArtifactContractError("Reference is not a walk-forward fold.")
        if len(manifest.partitions) != 1:
            raise ArtifactContractError("A fold artifact must contain one partition.")
        path = manifest.partitions[0].resolve(reference.resolve(Path(self.paths.data_dir)).parent)
        payload = joblib.load(path)
        if not isinstance(payload, dict):
            raise ArtifactContractError("Fold dataset payload type is invalid.")
        try:
            value = HorizonFoldDataset(
                fold=payload["fold"],
                stage_a=payload["stage_a"],
                stage_b=payload["stage_b"],
                ranking_groups=payload["ranking_groups"],
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Fold dataset payload is invalid.") from error
        if value.data_fingerprint != manifest.data_fingerprint:
            raise ArtifactContractError("Fold dataset fingerprint is invalid.")
        if (
            value.fold.horizon != manifest.attributes["horizon"]
            or value.fold.fold_id != manifest.attributes["fold_id"]
        ):
            raise ArtifactContractError("Fold dataset identity is invalid.")
        return value
