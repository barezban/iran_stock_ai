"""Atomic, lineage-complete persistence for model prediction tables."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import joblib
import pandas as pd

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
from src.core.provenance import configuration_fingerprint

from ..contracts import ModelBackend, ModelFamily, ModelKey, ModelStage
from ..persistence import ModelArtifactWriter
from .contracts import (
    DATE_COLUMN,
    FAMILY_COLUMN,
    FOLD_COLUMN,
    HORIZON_COLUMN,
    PARTITION_COLUMN,
    PREDICTION_ARTIFACT_FORMAT_VERSION,
    PREDICTION_ARTIFACT_SCHEMA_VERSION,
    PREDICTION_PAYLOAD,
    SYMBOL_COLUMN,
    TARGET_COLUMN,
    ModelPredictionSet,
    PredictionArtifactBundle,
    PredictionArtifactWriteResult,
    prediction_columns_json,
)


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
class PredictionArtifactWriterConfig:
    """Physical publication policy for prediction tables."""

    compression: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.compression, int) or isinstance(self.compression, bool):
            raise TypeError("compression must be an integer.")
        if not 0 <= self.compression <= 9:
            raise ValueError("compression must be between zero and nine.")


class PredictionArtifactWriter:
    """Publish one immutable validation/test prediction artifact per model key."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: PredictionArtifactWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or PredictionArtifactWriterConfig()
        if not isinstance(self.config, PredictionArtifactWriterConfig):
            raise TypeError("config must be PredictionArtifactWriterConfig.")
        self.root = Path(paths.prediction_data_dir) / "model_predictions"

    def write(
        self,
        prediction_set: ModelPredictionSet,
        *,
        code_version: str,
    ) -> PredictionArtifactWriteResult:
        """Validate all upstream manifests and atomically publish predictions."""
        if not isinstance(prediction_set, ModelPredictionSet):
            raise TypeError("prediction_set must be ModelPredictionSet.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version cannot be blank.")
        model_manifest, dataset_manifest = self._validate_lineage(prediction_set)
        output = self.key_root(prediction_set.key)
        output.mkdir(parents=True, exist_ok=True)
        with self._publication_lock(output):
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=output))
            try:
                payload = temporary / PREDICTION_PAYLOAD
                joblib.dump(
                    prediction_set.values,
                    payload,
                    compress=self.config.compression,
                )
                _fsync_file(payload)
                partition = ArtifactPartition(
                    relative_path=payload.name,
                    sha256=sha256_file(payload),
                    size_bytes=payload.stat().st_size,
                    rows=len(prediction_set.values),
                    partition_values={
                        "Target": prediction_set.key.target_name,
                        "Horizon": prediction_set.key.horizon,
                        "Fold": prediction_set.key.fold_id,
                    },
                )
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.PREDICTIONS,
                    name=f"model_predictions:{prediction_set.key.name}",
                    schema_version=PREDICTION_ARTIFACT_SCHEMA_VERSION,
                    storage_format="joblib",
                    format_version=PREDICTION_ARTIFACT_FORMAT_VERSION,
                    producer=type(self).__name__,
                    configuration_fingerprint=configuration_fingerprint(self.config),
                    data_fingerprint=prediction_set.data_fingerprint,
                    code_version=code_version.strip(),
                    source_artifacts=(
                        prediction_set.model_reference,
                        prediction_set.dataset_reference,
                    ),
                    columns=tuple(
                        ArtifactColumn(
                            str(column),
                            str(prediction_set.values[column].dtype),
                            bool(prediction_set.values[column].isna().any()),
                            (
                                "identity"
                                if column
                                in {
                                    DATE_COLUMN,
                                    SYMBOL_COLUMN,
                                    HORIZON_COLUMN,
                                    FOLD_COLUMN,
                                    PARTITION_COLUMN,
                                    TARGET_COLUMN,
                                    FAMILY_COLUMN,
                                }
                                else "prediction"
                            ),
                        )
                        for column in prediction_set.values
                    ),
                    partition_by=("Target", "Horizon", "Fold"),
                    partitions=(partition,),
                    rows=len(prediction_set.values),
                    attributes={
                        "artifact_kind": "model_predictions",
                        "model_key_fingerprint": prediction_set.key.data_fingerprint,
                        "stage": prediction_set.key.stage.value,
                        "family": prediction_set.key.family.value,
                        "target_name": prediction_set.key.target_name,
                        "horizon": prediction_set.key.horizon,
                        "fold_id": prediction_set.key.fold_id,
                        "backend": prediction_set.key.backend.value,
                        "quantiles_json": json.dumps(prediction_set.key.quantiles),
                        "prediction_columns_json": prediction_columns_json(
                            prediction_set.key
                        ),
                        "partitions_json": json.dumps(
                            [value.value for value in prediction_set.partitions]
                        ),
                        "model_artifact_id": prediction_set.model_reference.artifact_id,
                        "model_data_fingerprint": model_manifest.data_fingerprint,
                        "dataset_artifact_id": (
                            prediction_set.dataset_reference.artifact_id
                        ),
                        "dataset_fingerprint": prediction_set.dataset_fingerprint,
                        "selection_artifact_id": (
                            dataset_manifest.source_artifacts[0].artifact_id
                        ),
                        "payload": PREDICTION_PAYLOAD,
                    },
                )
                generation = output / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    result = self._reuse_existing(
                        generation,
                        manifest,
                        prediction_set,
                    )
                    self._publish_latest(output, result.reference)
                    return result
                temporary_manifest = temporary / "manifest.json"
                temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary)
                os.replace(temporary, generation)
                _fsync_directory(output)
                reference = self._reference(manifest, manifest_path)
                self._publish_latest(output, reference)
                return PredictionArtifactWriteResult(
                    generation,
                    manifest_path,
                    manifest,
                    reference,
                    prediction_set,
                    False,
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    def key_root(self, key: ModelKey) -> Path:
        if not isinstance(key, ModelKey):
            raise TypeError("key must be ModelKey.")
        quantiles = (
            "-".join(f"{value:g}" for value in key.quantiles)
            if key.quantiles
            else "none"
        )
        return (
            self.root
            / key.stage.value
            / key.family.value
            / f"target={key.target_name}"
            / f"horizon={key.horizon}"
            / f"fold={key.fold_id}"
            / f"backend={key.backend.value}"
            / f"quantiles={quantiles}"
        )

    def _validate_lineage(
        self,
        value: ModelPredictionSet,
    ) -> tuple[ArtifactManifest, ArtifactManifest]:
        data_root = Path(self.paths.data_dir)
        model = value.model_reference.load(data_root, verify_partitions=True)
        dataset = value.dataset_reference.load(data_root, verify_partitions=True)
        model_attributes = model.attributes
        dataset_attributes = dataset.attributes
        expected_model_path = (
            ModelArtifactWriter(self.paths).key_root(value.key)
            / value.model_reference.artifact_id
            / "manifest.json"
        )
        expected_dataset_path = (
            Path(self.paths.dataset_data_dir)
            / "model_specific"
            / f"target={value.key.target_name}"
            / f"horizon={value.key.horizon}"
            / f"fold={value.key.fold_id}"
            / value.dataset_reference.artifact_id
            / "manifest.json"
        )
        if (
            value.model_reference.resolve(data_root) != expected_model_path
            or value.dataset_reference.resolve(data_root) != expected_dataset_path
            or model.stage is not ArtifactStage.MODELS
            or model_attributes.get("artifact_kind") != "trained_model"
            or len(model.source_artifacts) != 2
            or model.source_artifacts[0] != value.dataset_reference
            or dataset.stage is not ArtifactStage.DATASETS
            or dataset_attributes.get("artifact_kind") != "target_fold_model_dataset"
            or len(dataset.source_artifacts) != 1
            or model.source_artifacts[1] != dataset.source_artifacts[0]
            or dataset.data_fingerprint != value.dataset_fingerprint
            or model_attributes.get("model_key_fingerprint")
            != value.key.data_fingerprint
            or model_attributes.get("dataset_artifact_id")
            != value.dataset_reference.artifact_id
            or model_attributes.get("dataset_fingerprint") != value.dataset_fingerprint
            or model_attributes.get("stage") != value.key.stage.value
            or model_attributes.get("family") != value.key.family.value
            or model_attributes.get("target_name") != value.key.target_name
            or model_attributes.get("horizon") != value.key.horizon
            or model_attributes.get("fold_id") != value.key.fold_id
            or model_attributes.get("backend") != value.key.backend.value
            or model_attributes.get("quantiles_json") != json.dumps(value.key.quantiles)
            or dataset_attributes.get("target_name") != value.key.target_name
            or dataset_attributes.get("horizon") != value.key.horizon
            or dataset_attributes.get("fold_id") != value.key.fold_id
        ):
            raise ArtifactContractError(
                "Prediction model and dataset lineage is incomplete or inconsistent."
            )
        return model, dataset

    def _reuse_existing(
        self,
        generation: Path,
        expected: ArtifactManifest,
        prediction_set: ModelPredictionSet,
    ) -> PredictionArtifactWriteResult:
        manifest_path = generation / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactContractError(
                "Existing prediction generation contains no manifest."
            )
        existing = ArtifactManifest.from_json(manifest_path.read_text(encoding="utf-8"))
        existing.verify_partitions(generation)
        existing_identity = existing.to_dict()
        expected_identity = expected.to_dict()
        existing_identity.pop("created_at_utc")
        expected_identity.pop("created_at_utc")
        if existing_identity != expected_identity:
            raise ArtifactContractError("Prediction artifact generation collision.")
        return PredictionArtifactWriteResult(
            generation,
            manifest_path,
            existing,
            self._reference(existing, manifest_path),
            prediction_set,
            True,
        )

    def _reference(
        self,
        manifest: ArtifactManifest,
        manifest_path: Path,
    ) -> ArtifactReference:
        return manifest.reference(
            manifest_path=manifest_path.relative_to(
                Path(self.paths.data_dir)
            ).as_posix(),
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
        descriptor, name = tempfile.mkstemp(
            prefix=".latest-",
            suffix=".json",
            dir=root,
        )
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


class PredictionArtifactReader:
    """Load and revalidate one prediction artifact and all direct lineage."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths

    def latest(self, key: ModelKey) -> ArtifactReference:
        root = PredictionArtifactWriter(self.paths).key_root(key)
        path = root / "LATEST.json"
        if not path.is_file():
            raise ArtifactContractError(
                f"No latest prediction artifact exists for {key.name}."
            )
        reference = ArtifactReference.from_json(path.read_text(encoding="utf-8"))
        self._validate_reference(reference, key)
        return reference

    def read(self, reference: ArtifactReference) -> PredictionArtifactBundle:
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        manifest = reference.load(Path(self.paths.data_dir), verify_partitions=True)
        attributes = manifest.attributes
        if (
            manifest.stage is not ArtifactStage.PREDICTIONS
            or manifest.schema_version != PREDICTION_ARTIFACT_SCHEMA_VERSION
            or manifest.storage_format != "joblib"
            or manifest.format_version != PREDICTION_ARTIFACT_FORMAT_VERSION
            or attributes.get("artifact_kind") != "model_predictions"
            or attributes.get("payload") != PREDICTION_PAYLOAD
            or len(manifest.source_artifacts) != 2
            or len(manifest.partitions) != 1
            or manifest.partitions[0].relative_path != PREDICTION_PAYLOAD
        ):
            raise ArtifactContractError(
                "Reference is not a supported prediction artifact."
            )
        key = self._key(attributes)
        self._validate_reference(reference, key)
        expected_path = (
            PredictionArtifactWriter(self.paths).key_root(key)
            / reference.artifact_id
            / "manifest.json"
        )
        if reference.resolve(Path(self.paths.data_dir)) != expected_path:
            raise ArtifactContractError(
                "Prediction artifact is outside its canonical full-key location."
            )
        model_reference, dataset_reference = manifest.source_artifacts
        path = manifest.partitions[0].resolve(expected_path.parent)
        frame = joblib.load(path)
        if not isinstance(frame, pd.DataFrame):
            raise ArtifactContractError("Prediction payload is not a DataFrame.")
        try:
            value = ModelPredictionSet(
                key=key,
                values=frame,
                model_reference=model_reference,
                dataset_reference=dataset_reference,
                dataset_fingerprint=str(attributes.get("dataset_fingerprint")),
            )
            PredictionArtifactWriter(self.paths)._validate_lineage(value)
        except (TypeError, ValueError, ArtifactContractError) as error:
            raise ArtifactContractError(
                "Prediction payload or lineage failed validation."
            ) from error
        schema = tuple(
            (column.name, column.dtype, column.nullable) for column in manifest.columns
        )
        expected_schema = tuple(
            (
                str(column),
                str(value.values[column].dtype),
                bool(value.values[column].isna().any()),
            )
            for column in value.values
        )
        model_manifest = model_reference.load(Path(self.paths.data_dir))
        dataset_manifest = dataset_reference.load(Path(self.paths.data_dir))
        if (
            value.data_fingerprint != manifest.data_fingerprint
            or manifest.rows != len(value.values)
            or manifest.partitions[0].rows != len(value.values)
            or attributes.get("prediction_columns_json") != prediction_columns_json(key)
            or attributes.get("model_artifact_id") != model_reference.artifact_id
            or attributes.get("dataset_artifact_id") != dataset_reference.artifact_id
            or attributes.get("model_data_fingerprint")
            != model_manifest.data_fingerprint
            or attributes.get("selection_artifact_id")
            != dataset_manifest.source_artifacts[0].artifact_id
            or attributes.get("partitions_json")
            != json.dumps([partition.value for partition in value.partitions])
            or schema != expected_schema
        ):
            raise ArtifactContractError(
                "Prediction payload differs from its manifest identity."
            )
        return PredictionArtifactBundle(value, manifest, reference)

    @staticmethod
    def _key(attributes: Mapping[str, object]) -> ModelKey:
        try:
            quantiles = tuple(json.loads(str(attributes.get("quantiles_json"))))
            key = ModelKey(
                stage=ModelStage(str(attributes.get("stage"))),
                family=ModelFamily(str(attributes.get("family"))),
                target_name=str(attributes.get("target_name")),
                horizon=int(attributes.get("horizon")),
                fold_id=int(attributes.get("fold_id")),
                backend=ModelBackend(str(attributes.get("backend"))),
                quantiles=quantiles,
            )
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Persisted prediction model key is invalid."
            ) from error
        if attributes.get("model_key_fingerprint") != key.data_fingerprint:
            raise ArtifactContractError(
                "Persisted prediction model-key fingerprint is invalid."
            )
        return key

    @staticmethod
    def _validate_reference(reference: ArtifactReference, key: ModelKey) -> None:
        if (
            reference.stage is not ArtifactStage.PREDICTIONS
            or reference.name != f"model_predictions:{key.name}"
        ):
            raise ArtifactContractError(
                "Prediction reference differs from its model key."
            )
