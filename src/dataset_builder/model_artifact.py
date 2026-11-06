"""Atomic persistence for target/horizon/fold-specific model datasets."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterator

import joblib

from config.paths import DEFAULT_PATHS, Paths
from config.constants import TARGET_RELEVANCE
from src.targets import TARGET_RELEVANCE_GRADE
from src.core.artifacts import (
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.dataset import Dataset
from src.core.run_manifest import RunManifestStore, RunReference
from src.core.exceptions import ArtifactContractError
from src.feature_selection import (
    SupervisedSelectionArtifactReader,
    SupervisedSelectionSchema,
)

from .model_contracts import ModelDatasetKey, TargetFoldDataset
from .leakage import LeakageAuditReport
from .model_materializer import TargetFoldMaterializationReport
from src.validation import FeatureTargetJoinReport


MODEL_DATASET_SCHEMA_VERSION = "1"
_SAFE_TARGET = re.compile(r"^[A-Za-z0-9._-]+$")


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
class ModelDatasetWriteResult:
    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    reused: bool


class ModelDatasetArtifactWriter:
    """Publish one immutable dataset under its complete model key."""

    def __init__(self, paths: Paths = DEFAULT_PATHS, *, compression: int = 3) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        if not isinstance(compression, int) or isinstance(compression, bool):
            raise TypeError("compression must be an integer.")
        if not 0 <= compression <= 9:
            raise ValueError("compression must be between zero and nine.")
        self.paths = paths
        self.compression = compression
        self.root = Path(paths.dataset_data_dir) / "model_specific"
        self.selection_reader = SupervisedSelectionArtifactReader(paths)

    def write(
        self,
        value: TargetFoldDataset,
        *,
        selection_schema: SupervisedSelectionSchema,
        configuration_fingerprint: str,
        code_version: str,
        observation_fingerprint: str,
        build_reports: tuple[FeatureTargetJoinReport, LeakageAuditReport,
                             TargetFoldMaterializationReport] | None = None,
    ) -> ModelDatasetWriteResult:
        if not isinstance(value, TargetFoldDataset):
            raise TypeError("value must be TargetFoldDataset.")
        if not isinstance(selection_schema, SupervisedSelectionSchema):
            raise TypeError("selection_schema must be SupervisedSelectionSchema.")
        self._validate_lineage(value, selection_schema)
        key = value.key
        target = self._safe_target(key.target_name)
        output = (
            self.root
            / f"target={target}"
            / f"horizon={key.horizon}"
            / f"fold={key.fold_id}"
        )
        output.mkdir(parents=True, exist_ok=True)
        with self._publication_lock(output):
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=output))
            try:
                payload_path = temporary / "dataset.joblib"
                joblib.dump(self._stable(value), payload_path, compress=self.compression)
                _fsync_file(payload_path)
                partition = ArtifactPartition(
                    relative_path=payload_path.name,
                    sha256=sha256_file(payload_path),
                    size_bytes=payload_path.stat().st_size,
                    rows=sum(
                        len(getattr(value.dataset, name).X)
                        for name in ("train", "validation", "test")
                    ),
                    partition_values={
                        "Target": key.target_name,
                        "Horizon": key.horizon,
                        "Fold": key.fold_id,
                    },
                )
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.DATASETS,
                    name=(
                        f"model_dataset:{key.target_name}:"
                        f"h{key.horizon}:f{key.fold_id}"
                    ),
                    schema_version=MODEL_DATASET_SCHEMA_VERSION,
                    storage_format="joblib",
                    format_version="1",
                    producer=type(self).__name__,
                    configuration_fingerprint=configuration_fingerprint,
                    data_fingerprint=value.data_fingerprint,
                    code_version=code_version,
                    source_artifacts=(selection_schema.reference,),
                    columns=(
                        *(
                            ArtifactColumn(name, "feature", True, "feature")
                            for name in value.selected_features
                        ),
                        ArtifactColumn(
                            value.model_target_name, "target", False, "target"
                        ),
                    ),
                    partition_by=("Target", "Horizon", "Fold"),
                    partitions=(partition,),
                    rows=partition.rows,
                    attributes={
                        "artifact_kind": "target_fold_model_dataset",
                        "target_name": key.target_name,
                        "model_target_name": value.model_target_name,
                        "prediction_task": value.dataset.metadata.task,
                        "horizon": key.horizon,
                        "fold_id": key.fold_id,
                        "fold_fingerprint": value.fold.data_fingerprint,
                        "selection_artifact_id": selection_schema.reference.artifact_id,
                        "candidate_artifact_id": selection_schema.candidate_reference.artifact_id,
                        "target_dataset_id": selection_schema.target_reference.dataset_id,
                        "observation_fingerprint": observation_fingerprint,
                        "feature_columns_json": json.dumps(value.selected_features),
                        **({"build_reports_json": json.dumps(
                            [asdict(report) for report in build_reports], default=str,
                            sort_keys=True,
                        )} if build_reports is not None else {}),
                    },
                )
                generation = output / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    existing = ArtifactManifest.from_json(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    existing.verify_partitions(generation)
                    reference = self._reference(existing, manifest_path)
                    self._publish_latest(output, reference)
                    return ModelDatasetWriteResult(
                        generation, manifest_path, existing, reference, True
                    )
                temporary_manifest = temporary / "manifest.json"
                temporary_manifest.write_text(
                    manifest.to_json(), encoding="utf-8"
                )
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary)
                os.replace(temporary, generation)
                _fsync_directory(output)
                reference = self._reference(manifest, manifest_path)
                self._publish_latest(output, reference)
                return ModelDatasetWriteResult(
                    generation, manifest_path, manifest, reference, False
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    def _validate_lineage(
        self, value: TargetFoldDataset, schema: SupervisedSelectionSchema
    ) -> None:
        loaded = self.selection_reader.read(schema.reference)
        if (
            loaded.reference != schema.reference
            or loaded.target_name != schema.target_name
            or loaded.fold.data_fingerprint != schema.fold.data_fingerprint
            or loaded.selected_features != schema.selected_features
        ):
            raise ArtifactContractError("Selection schema does not match persisted lineage.")
        if (
            value.selection_reference != schema.reference
            or value.key
            != ModelDatasetKey(schema.target_name, schema.horizon, schema.fold_id)
            or value.fold.data_fingerprint != schema.fold.data_fingerprint
            or value.selected_features != schema.selected_features
        ):
            raise ArtifactContractError(
                "Model dataset identity differs from its supervised selection schema."
            )

    @staticmethod
    def _stable(value: TargetFoldDataset) -> TargetFoldDataset:
        metadata = replace(
            value.dataset.metadata,
            created_at_utc="1970-01-01T00:00:00+00:00",
        )
        dataset = Dataset(
            train=value.dataset.train,
            validation=value.dataset.validation,
            test=value.dataset.test,
            metadata=metadata,
        )
        return TargetFoldDataset(
            key=value.key,
            fold=value.fold,
            dataset=dataset,
            selected_features=value.selected_features,
            selection_reference=value.selection_reference,
            ranking_groups=value.ranking_groups,
        )

    @staticmethod
    def _safe_target(value: str) -> str:
        if not isinstance(value, str) or not _SAFE_TARGET.fullmatch(value):
            raise ValueError("target_name is unsafe for artifact paths.")
        return value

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


class ModelDatasetArtifactReader:
    """Load and revalidate one target/horizon/fold dataset artifact."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        self.paths = paths
        self.selection_reader = SupervisedSelectionArtifactReader(paths)

    def completed_references(self, run_reference: RunReference | None = None) -> dict[ModelDatasetKey, ArtifactReference]:
        """Pin one complete dataset collection, never a union of per-key pointers."""
        store = RunManifestStore(self.paths.data_dir, Path(self.paths.dataset_data_dir) / "runs")
        run = store.read(run_reference or store.latest("dataset_building"))
        if run.workflow != "dataset_building" or run.expected_stages != ("inputs", "selections", "datasets"):
            raise ArtifactContractError("Unexpected completed dataset-run structure.")
        inputs, selections, datasets = run.stages
        try:
            expected = {ModelDatasetKey(*key) for key in json.loads(run.details["dataset_keys_json"])}
            result = {}
            if set(selections.outputs) != set(datasets.outputs):
                raise ArtifactContractError("Dataset collection selection coverage differs.")
            for label, output in datasets.outputs.items():
                key = ModelDatasetKey(*json.loads(label))
                reference = ArtifactReference(**output.reference)
                manifest = reference.load(self.paths.data_dir)
                selection_ref = ArtifactReference(**selections.outputs[label].reference)
                schema = self.selection_reader.read(selection_ref)
                attrs = manifest.attributes
                if (key in result or reference.stage != ArtifactStage.DATASETS
                        or attrs.get("artifact_kind") != "target_fold_model_dataset"
                        or manifest.source_artifacts != (selection_ref,)
                        or key != ModelDatasetKey(schema.target_name, schema.horizon, schema.fold_id)
                        or key != ModelDatasetKey(attrs["target_name"], attrs["horizon"], attrs["fold_id"])
                        or attrs.get("fold_fingerprint") != schema.fold.data_fingerprint
                        or attrs.get("feature_columns_json") != json.dumps(schema.selected_features)
                        or schema.source_feature_reference.to_dict() != dict(inputs.outputs["features"].reference)
                        or asdict(schema.target_reference) != dict(inputs.outputs["targets"].reference)):
                    raise ArtifactContractError("Completed dataset lineage is inconsistent.")
                result[key] = reference
            if not expected or set(result) != expected or len(result) != int(run.details["dataset_count"]):
                raise ArtifactContractError("Completed dataset coverage is inconsistent.")
            return dict(sorted(result.items()))
        except ArtifactContractError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Invalid completed dataset-run metadata.") from error

    def reusable(
        self, schema: SupervisedSelectionSchema, *,
        configuration_fingerprint: str, code_version: str,
    ) -> tuple[ArtifactReference, ArtifactManifest] | None:
        """Resolve only an exact, checksum-valid publication; never load matrices.

        Missing/incompatible/legacy publications are misses. Corruption is an
        error, not permission to overwrite an immutable generation.
        """
        target = ModelDatasetArtifactWriter._safe_target(schema.target_name)
        latest = (Path(self.paths.dataset_data_dir) / "model_specific"
                  / f"target={target}" / f"horizon={schema.horizon}"
                  / f"fold={schema.fold_id}" / "LATEST.json")
        if not latest.exists():
            return None
        reference = ArtifactReference.from_json(latest.read_text(encoding="utf-8"))
        manifest = reference.load(Path(self.paths.data_dir))
        attributes = manifest.attributes
        model_target = (TARGET_RELEVANCE_GRADE if schema.target_name == TARGET_RELEVANCE
                        else schema.target_name)
        if (
            manifest.stage != ArtifactStage.DATASETS
            or manifest.schema_version != MODEL_DATASET_SCHEMA_VERSION
            or manifest.storage_format != "joblib"
            or manifest.format_version != "1"
            or manifest.configuration_fingerprint != configuration_fingerprint
            or manifest.code_version != code_version
            or manifest.source_artifacts != (schema.reference,)
            or attributes.get("artifact_kind") != "target_fold_model_dataset"
            or attributes.get("target_name") != schema.target_name
            or attributes.get("model_target_name") != model_target
            or attributes.get("prediction_task") != (
                "ranking" if schema.prediction_task == "ranking" else "forecasting"
            )
            or attributes.get("horizon") != schema.horizon
            or attributes.get("fold_id") != schema.fold_id
            or attributes.get("fold_fingerprint") != schema.fold.data_fingerprint
            or attributes.get("selection_artifact_id") != schema.reference.artifact_id
            or attributes.get("candidate_artifact_id") != schema.candidate_reference.artifact_id
            or attributes.get("target_dataset_id") != schema.target_reference.dataset_id
            or attributes.get("feature_columns_json") != json.dumps(schema.selected_features)
            or "build_reports_json" not in attributes
        ):
            return None
        if len(manifest.partitions) != 1:
            raise ArtifactContractError("Reusable dataset partitions are invalid.")
        expected_columns = (
            *(ArtifactColumn(name, "feature", True, "feature") for name in schema.selected_features),
            ArtifactColumn(model_target, "target", False, "target"),
        )
        if manifest.columns != expected_columns:
            raise ArtifactContractError("Reusable dataset feature schema is invalid.")
        manifest.verify_partitions(reference.resolve(Path(self.paths.data_dir)).parent)
        # Candidate lineage must still exist and verify even though fitting is skipped.
        schema.candidate_reference.load(Path(self.paths.data_dir), verify_partitions=True)
        return reference, manifest

    def read(self, reference: ArtifactReference) -> TargetFoldDataset:
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        manifest = reference.load(Path(self.paths.data_dir), verify_partitions=True)
        if manifest.attributes.get("artifact_kind") != "target_fold_model_dataset":
            raise ArtifactContractError("Reference is not a model-specific dataset.")
        if len(manifest.source_artifacts) != 1 or len(manifest.partitions) != 1:
            raise ArtifactContractError("Model dataset lineage is incomplete.")
        schema = self.selection_reader.read(manifest.source_artifacts[0])
        path = manifest.partitions[0].resolve(reference.resolve(Path(self.paths.data_dir)).parent)
        value = joblib.load(path)
        if not isinstance(value, TargetFoldDataset):
            raise ArtifactContractError("Model dataset payload has an invalid type.")
        if (
            value.data_fingerprint != manifest.data_fingerprint
            or value.selection_reference != schema.reference
            or value.key != ModelDatasetKey(schema.target_name, schema.horizon, schema.fold_id)
            or value.fold.data_fingerprint != schema.fold.data_fingerprint
            or value.selected_features != schema.selected_features
            or manifest.attributes.get("target_name") != value.key.target_name
            or manifest.attributes.get("horizon") != value.key.horizon
            or manifest.attributes.get("fold_id") != value.key.fold_id
            or manifest.attributes.get("fold_fingerprint") != value.fold.data_fingerprint
            or manifest.attributes.get("model_target_name") != value.model_target_name
            or manifest.attributes.get("prediction_task") != value.dataset.metadata.task
            or manifest.attributes.get("selection_artifact_id") != schema.reference.artifact_id
            or manifest.attributes.get("candidate_artifact_id") != schema.candidate_reference.artifact_id
            or manifest.attributes.get("target_dataset_id") != schema.target_reference.dataset_id
        ):
            raise ArtifactContractError("Model dataset identity is invalid.")
        return value
