"""Distinct immutable artifacts for both feature-selection stages."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, cast

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.cache import fingerprint
from src.core.run_manifest import RunManifestStore, RunReference
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.targets.configuration import TargetConfig
from src.targets.dataset_writer import TargetDatasetReference
from src.targets.schema import TargetNameSchema
from src.validation import WalkForwardFold

import pandas as pd

from .feature_selector import SelectionResult, TrainingProvenance
from .supervised import SupervisedFeatureSelectionPipeline
from .unsupervised import UnsupervisedFeatureSelectionPipeline


UNSUPERVISED_SELECTION_SCHEMA_VERSION = "1"
SUPERVISED_SELECTION_SCHEMA_VERSION = "3"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True, slots=True)
class UnsupervisedSelectionSchema:
    """Target-independent candidate schema and its feature lineage."""

    selection_name: str
    selected_features: tuple[str, ...]
    removed_features: tuple[str, ...]
    training_provenance: TrainingProvenance
    source_feature_reference: ArtifactReference
    reference: ArtifactReference


@dataclass(frozen=True, slots=True)
class SupervisedSelectionSchema:
    """Target/horizon/fold-specific schema derived from candidate features."""

    selection_name: str
    target_name: str
    fold: WalkForwardFold
    prediction_task: str
    selected_features: tuple[str, ...]
    removed_features: tuple[str, ...]
    training_provenance: TrainingProvenance
    source_feature_reference: ArtifactReference
    candidate_reference: ArtifactReference
    target_reference: TargetDatasetReference
    reference: ArtifactReference

    @property
    def horizon(self) -> int:
        return self.fold.horizon

    @property
    def fold_id(self) -> int:
        return self.fold.fold_id


@dataclass(frozen=True, slots=True)
class UnsupervisedSelectionWriteResult:
    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    schema: UnsupervisedSelectionSchema
    reused: bool


@dataclass(frozen=True, slots=True)
class SupervisedSelectionWriteResult:
    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    schema: SupervisedSelectionSchema
    reused: bool


def _validated_name(value: str) -> str:
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value.strip()):
        raise ValueError("selection_name must contain only letters, digits, ._-. ")
    return value.strip()


def _validate_result(result: SelectionResult, *, supervised: bool) -> TrainingProvenance:
    if not isinstance(result, SelectionResult):
        raise TypeError("result must be SelectionResult.")
    provenance = result.training_provenance
    if provenance is None or provenance.partition != "train":
        raise ArtifactContractError("Selection requires training-only provenance.")
    selected = tuple(result.selected_features)
    if not selected or len(selected) != len(set(selected)):
        raise ArtifactContractError("Selected features must be non-empty and unique.")
    if any(name not in provenance.columns for name in selected):
        raise ArtifactContractError("Selected features are absent from fitted columns.")
    if supervised != bool(provenance.target_fingerprint):
        expected = "non-empty" if supervised else "empty"
        raise ArtifactContractError(
            f"Training target fingerprint must be {expected} for this stage."
        )
    return provenance


def _fold_payload(fold: WalkForwardFold) -> dict[str, object]:
    if not isinstance(fold, WalkForwardFold):
        raise TypeError("fold must be WalkForwardFold.")
    return {
        "fold_id": fold.fold_id,
        "horizon": fold.horizon,
        "train_dates": [value.isoformat() for value in fold.train_dates],
        "validation_dates": [value.isoformat() for value in fold.validation_dates],
        "test_dates": [value.isoformat() for value in fold.test_dates],
        "embargo_sessions": fold.embargo_sessions,
        "data_fingerprint": fold.data_fingerprint,
    }


def _fold_from_payload(payload: object) -> WalkForwardFold:
    if not isinstance(payload, dict):
        raise ArtifactContractError("Supervised fold payload is invalid.")
    try:
        expected_fingerprint = str(payload["data_fingerprint"])
        fold = WalkForwardFold(
            fold_id=int(payload["fold_id"]),
            horizon=int(payload["horizon"]),
            train_dates=pd.DatetimeIndex(payload["train_dates"]),
            validation_dates=pd.DatetimeIndex(payload["validation_dates"]),
            test_dates=pd.DatetimeIndex(payload["test_dates"]),
            embargo_sessions=int(payload["embargo_sessions"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Supervised fold payload is invalid.") from error
    if fold.data_fingerprint != expected_fingerprint:
        raise ArtifactContractError("Supervised fold fingerprint is invalid.")
    return fold


class _SelectionArtifactStore:
    def __init__(self, paths: Paths, stage_name: str) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        if paths.feature_data_dir is None or paths.data_dir is None:
            raise ValueError("Feature and data directories must be configured.")
        self.paths = paths
        self.root = Path(paths.feature_data_dir) / "selected_features" / stage_name

    def latest(self, selection_name: str) -> ArtifactReference:
        path = self.root / _validated_name(selection_name) / "LATEST.json"
        if not path.is_file():
            raise ArtifactContractError(
                f"No {self.root.name} selection exists for {selection_name!r}."
            )
        return ArtifactReference.from_json(path.read_text(encoding="utf-8"))

    def publish(
        self,
        *,
        selection_name: str,
        payload: dict[str, object],
        schema_version: str,
        producer: str,
        configuration_fingerprint_value: str,
        code_version: str,
        source_artifacts: tuple[ArtifactReference, ...],
        attributes: dict[str, object],
    ) -> tuple[Path, Path, ArtifactManifest, ArtifactReference, bool]:
        name = _validated_name(selection_name)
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
                    rows=len(payload["selected_features"]),  # type: ignore[arg-type]
                )
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.FEATURES,
                    name=f"{self.root.name}_selection:{name}",
                    schema_version=schema_version,
                    storage_format="json",
                    format_version="1",
                    producer=producer,
                    configuration_fingerprint=configuration_fingerprint_value,
                    data_fingerprint=fingerprint(payload),
                    code_version=code_version,
                    source_artifacts=source_artifacts,
                    partitions=(partition,),
                    rows=partition.rows,
                    attributes=attributes,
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
                    return generation, manifest_path, existing, reference, True
                (temporary / "manifest.json").write_text(
                    manifest.to_json(), encoding="utf-8"
                )
                os.replace(temporary, generation)
                reference = self._reference(manifest, manifest_path)
                self._publish_latest(root, reference)
                return generation, manifest_path, manifest, reference, False
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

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

    def load_payload(
        self, reference: ArtifactReference, *, expected_kind: str
    ) -> tuple[ArtifactManifest, dict[str, object]]:
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        manifest = reference.load(Path(self.paths.data_dir), verify_partitions=True)
        if manifest.attributes.get("artifact_kind") != expected_kind:
            raise ArtifactContractError(f"Reference is not {expected_kind!r}.")
        if len(manifest.partitions) != 1:
            raise ArtifactContractError("Selection artifact must contain one payload.")
        payload_path = manifest.partitions[0].resolve(
            reference.resolve(Path(self.paths.data_dir)).parent
        )
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Selection payload is invalid.") from error
        if not isinstance(payload, dict) or fingerprint(payload) != manifest.data_fingerprint:
            raise ArtifactContractError("Selection payload fingerprint is invalid.")
        return manifest, payload


class UnsupervisedSelectionArtifactWriter:
    """Persist one target-independent candidate feature schema."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        self.paths = paths
        self.store = _SelectionArtifactStore(paths, "unsupervised")

    def write_pipeline(
        self,
        pipeline: UnsupervisedFeatureSelectionPipeline,
        *,
        source_feature_reference: ArtifactReference,
        selection_name: str,
        code_version: str,
    ) -> UnsupervisedSelectionWriteResult:
        if not isinstance(pipeline, UnsupervisedFeatureSelectionPipeline):
            raise TypeError("pipeline must be UnsupervisedFeatureSelectionPipeline.")
        result = pipeline.get_result()
        provenance = _validate_result(result, supervised=False)
        source_manifest = source_feature_reference.load(Path(self.paths.data_dir))
        if source_manifest.attributes.get("artifact_kind") != "cross_sectional":
            raise ArtifactContractError("Unsupervised source must be cross-sectional features.")
        name = _validated_name(selection_name)
        payload: dict[str, object] = {
            "schema_version": UNSUPERVISED_SELECTION_SCHEMA_VERSION,
            "selection_name": name,
            "selected_features": list(result.selected_features),
            "removed_features": list(result.removed_features),
            "training_provenance": asdict(provenance),
            "source_feature_reference": source_feature_reference.to_dict(),
        }
        values = self.store.publish(
            selection_name=name,
            payload=payload,
            schema_version=UNSUPERVISED_SELECTION_SCHEMA_VERSION,
            producer=type(self).__name__,
            configuration_fingerprint_value=configuration_fingerprint(pipeline.config),
            code_version=code_version,
            source_artifacts=(source_feature_reference,),
            attributes={
                "artifact_kind": "unsupervised_feature_selection",
                "selection_name": name,
                "fold_id": provenance.fold_id,
                "selected_feature_count": len(result.selected_features),
                "training_feature_fingerprint": provenance.feature_fingerprint,
            },
        )
        artifact_dir, manifest_path, manifest, reference, reused = values
        schema = UnsupervisedSelectionArtifactReader(self.paths).read(reference)
        return UnsupervisedSelectionWriteResult(
            artifact_dir, manifest_path, manifest, schema, reused
        )


class UnsupervisedSelectionArtifactReader:
    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        self.paths = paths
        self.store = _SelectionArtifactStore(paths, "unsupervised")

    def latest(self, selection_name: str) -> ArtifactReference:
        return self.store.latest(selection_name)

    def read(self, reference: ArtifactReference) -> UnsupervisedSelectionSchema:
        manifest, payload = self.store.load_payload(
            reference, expected_kind="unsupervised_feature_selection"
        )
        if (
            manifest.schema_version != UNSUPERVISED_SELECTION_SCHEMA_VERSION
            or payload.get("schema_version") != UNSUPERVISED_SELECTION_SCHEMA_VERSION
        ):
            raise ArtifactContractError(
                "Unsupported unsupervised-selection schema version."
            )
        try:
            provenance = TrainingProvenance(**payload["training_provenance"])  # type: ignore[arg-type]
            source = ArtifactReference(**payload["source_feature_reference"])  # type: ignore[arg-type]
            selected = tuple(payload["selected_features"])  # type: ignore[arg-type]
            removed = tuple(payload["removed_features"])  # type: ignore[arg-type]
            name = str(payload["selection_name"])
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Unsupervised selection payload is invalid.") from error
        if (
            reference.name != f"unsupervised_selection:{name}"
            or manifest.source_artifacts != (source,)
            or not selected
            or len(selected) != len(set(selected))
            or provenance.target_fingerprint
            or provenance.partition != "train"
            or any(value not in provenance.columns for value in selected)
            or manifest.rows != len(selected)
            or manifest.attributes.get("selection_name") != name
            or manifest.attributes.get("selected_feature_count") != len(selected)
        ):
            raise ArtifactContractError("Unsupervised selection identity is invalid.")
        source_manifest = source.load(Path(self.paths.data_dir))
        if source_manifest.attributes.get("artifact_kind") != "cross_sectional":
            raise ArtifactContractError("Unsupervised source is not cross-sectional.")
        return UnsupervisedSelectionSchema(
            name, selected, removed, provenance, source, reference
        )


class SupervisedSelectionArtifactWriter:
    """Persist one target/horizon/fold-specific final feature schema."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        self.paths = paths
        self.store = _SelectionArtifactStore(paths, "supervised")

    def write_pipeline(
        self,
        pipeline: SupervisedFeatureSelectionPipeline,
        *,
        candidate_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
        target_name: str,
        fold: WalkForwardFold,
        prediction_task: str,
        selection_name: str,
        code_version: str,
        configuration_identity: object | None = None,
    ) -> SupervisedSelectionWriteResult:
        if not isinstance(pipeline, SupervisedFeatureSelectionPipeline):
            raise TypeError("pipeline must be SupervisedFeatureSelectionPipeline.")
        if prediction_task not in ("regression", "classification", "ranking"):
            raise ValueError(
                "prediction_task must be regression, classification, or ranking."
            )
        if pipeline.config.prediction_task != prediction_task:
            raise ArtifactContractError(
                "Persisted prediction_task must equal the fitted pipeline task."
            )
        if not isinstance(fold, WalkForwardFold):
            raise TypeError("fold must be WalkForwardFold.")
        result = pipeline.get_result()
        provenance = _validate_result(result, supervised=True)
        candidate = UnsupervisedSelectionArtifactReader(self.paths).read(
            candidate_reference
        )
        target_manifest = target_reference.load(Path(self.paths.data_dir))
        target_config = TargetConfig(
            **cast(dict[str, Any], target_manifest.target_config)
        )
        expected_task = TargetNameSchema(target_config).prediction_task(
            fold.horizon, target_name
        )
        if prediction_task != expected_task:
            raise ArtifactContractError(
                f"Target {target_name!r} requires the {expected_task} "
                "feature-selection task."
            )
        if tuple(provenance.columns) != candidate.selected_features:
            raise ArtifactContractError(
                "Supervised fitted columns must exactly equal the candidate schema."
            )
        if provenance.metadata.get("fold_fingerprint") != fold.data_fingerprint:
            raise ArtifactContractError(
                "Selection provenance must identify the exact persisted fold."
            )
        self._validate_sampling_provenance(provenance)
        self._validate_ranking_provenance(provenance, prediction_task)
        name = _validated_name(selection_name)
        payload: dict[str, object] = {
            "schema_version": SUPERVISED_SELECTION_SCHEMA_VERSION,
            "selection_name": name,
            "target_name": target_name,
            "fold": _fold_payload(fold),
            "prediction_task": prediction_task,
            "selected_features": list(result.selected_features),
            "removed_features": list(result.removed_features),
            "training_provenance": asdict(provenance),
            "source_feature_reference": candidate.source_feature_reference.to_dict(),
            "candidate_reference": candidate_reference.to_dict(),
            "target_reference": target_reference.to_dict(),
        }
        values = self.store.publish(
            selection_name=name,
            payload=payload,
            schema_version=SUPERVISED_SELECTION_SCHEMA_VERSION,
            producer=type(self).__name__,
            configuration_fingerprint_value=configuration_fingerprint(
                pipeline.config
                if configuration_identity is None
                else configuration_identity
            ),
            code_version=code_version,
            source_artifacts=(candidate.source_feature_reference, candidate_reference),
            attributes={
                "artifact_kind": "supervised_feature_selection",
                "selection_name": name,
                "target_name": target_name,
                "horizon": fold.horizon,
                "fold_id": fold.fold_id,
                "fold_fingerprint": fold.data_fingerprint,
                "prediction_task": prediction_task,
                "selected_feature_count": len(result.selected_features),
                "candidate_artifact_id": candidate_reference.artifact_id,
                "target_dataset_id": target_reference.dataset_id,
                "selection_sampling_strategy": provenance.metadata.get(
                    "selection_sampling_strategy", "unrecorded"
                ),
                "selection_training_rows": provenance.rows,
            },
        )
        artifact_dir, manifest_path, manifest, reference, reused = values
        schema = SupervisedSelectionArtifactReader(self.paths).read(reference)
        return SupervisedSelectionWriteResult(
            artifact_dir, manifest_path, manifest, schema, reused
        )

    @staticmethod
    def _validate_sampling_provenance(provenance: TrainingProvenance) -> None:
        metadata = provenance.metadata
        fields = (
            "selection_sampling_strategy",
            "selection_sampling_input_rows",
            "selection_sampling_rows",
            "selection_sampling_dates",
            "selection_sampling_applied",
            "selection_sampling_fingerprint",
            "selection_sampling_class_counts",
            "selection_sampling_configuration_fingerprint",
        )
        present = tuple(name in metadata for name in fields)
        if not any(present):
            return
        if not all(present):
            raise ArtifactContractError("Selection sampling provenance is incomplete.")
        strategy = metadata["selection_sampling_strategy"]
        input_rows = metadata["selection_sampling_input_rows"]
        sampled_rows = metadata["selection_sampling_rows"]
        sampled_dates = metadata["selection_sampling_dates"]
        applied = metadata["selection_sampling_applied"]
        sample_fingerprint = metadata["selection_sampling_fingerprint"]
        config_fingerprint = metadata[
            "selection_sampling_configuration_fingerprint"
        ]
        class_counts = metadata["selection_sampling_class_counts"]
        if strategy not in {
            "all_rows",
            "date_balanced",
            "class_and_date_balanced",
            "complete_date_groups",
        }:
            raise ArtifactContractError("Selection sampling strategy is invalid.")
        if (
            not isinstance(input_rows, int)
            or isinstance(input_rows, bool)
            or not isinstance(sampled_rows, int)
            or isinstance(sampled_rows, bool)
            or input_rows < sampled_rows
            or sampled_rows != provenance.rows
            or not isinstance(sampled_dates, int)
            or isinstance(sampled_dates, bool)
            or sampled_dates <= 0
            or not isinstance(applied, bool)
            or applied != (sampled_rows < input_rows)
            or not isinstance(class_counts, dict)
        ):
            raise ArtifactContractError("Selection sampling counts are invalid.")
        for value in (sample_fingerprint, config_fingerprint):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ArtifactContractError(
                    "Selection sampling fingerprints must be SHA-256 digests."
                )

    @staticmethod
    def _validate_ranking_provenance(
        provenance: TrainingProvenance, prediction_task: str
    ) -> None:
        metadata = provenance.metadata
        ranking_fields = (
            "minimum_ranking_group_size",
            "ranking_target_fingerprint",
            "ranking_group_fingerprint",
        )
        if prediction_task == "ranking":
            minimum_size = metadata.get("minimum_ranking_group_size")
            if (
                not isinstance(minimum_size, int)
                or isinstance(minimum_size, bool)
                or minimum_size < 2
                or any(
                    not isinstance(metadata.get(name), str)
                    or len(str(metadata.get(name))) != 64
                    for name in ranking_fields[1:]
                )
            ):
                raise ArtifactContractError(
                    "Ranking selection provenance must identify its grade, qid, "
                    "and minimum group-size contracts."
                )
        elif any(metadata.get(name) is not None for name in ranking_fields):
            raise ArtifactContractError(
                "Non-ranking selection provenance cannot contain ranking contracts."
            )


class SupervisedSelectionArtifactReader:
    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        self.paths = paths
        self.store = _SelectionArtifactStore(paths, "supervised")

    def latest(self, selection_name: str) -> ArtifactReference:
        return self.store.latest(selection_name)

    def completed_references(self, run_reference: RunReference | None = None) -> tuple[ArtifactReference, ...]:
        """Read exactly one verified completed selection run; never merge pointers.

        Missing/corrupt completed state fails closed. Explicit historical schema
        references remain usable by the dataset builder independently of this API.
        """
        store = RunManifestStore(self.paths.data_dir,
                                 Path(self.paths.feature_data_dir) / "selected_features" / "runs")
        run = store.read(run_reference or store.latest("feature_selection"))
        if (run.workflow != "feature_selection" or run.expected_stages != (
                "inputs", "unsupervised_selection", "supervised_selection")):
            raise ArtifactContractError("Unexpected completed selection-run structure.")
        inputs, candidates, outputs = run.stages
        try:
            expected = {tuple(key) for key in json.loads(run.details["schema_keys_json"])}
            references = []
            observed = set()
            for encoded_key, output in outputs.outputs.items():
                reference = ArtifactReference(**output.reference)
                schema = self.read(reference)
                key = (schema.target_name, schema.horizon, schema.fold_id)
                if (tuple(json.loads(encoded_key)) != key or key in observed
                        or schema.source_feature_reference.to_dict() != dict(inputs.outputs["features"].reference)
                        or asdict(schema.target_reference) != dict(inputs.outputs["targets"].reference)
                        or not any(schema.candidate_reference.to_dict() == dict(c.reference)
                                   for c in candidates.outputs.values())):
                    raise ArtifactContractError("Completed selection schema lineage is inconsistent.")
                observed.add(key)
                references.append((key, reference))
            if not expected or observed != expected or len(observed) != int(run.details["schema_count"]):
                raise ArtifactContractError("Completed selection schema coverage is inconsistent.")
        except ArtifactContractError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Invalid completed selection-run metadata.") from error
        return tuple(ref for _, ref in sorted(references))

    def latest_all(self) -> tuple[ArtifactReference, ...]:
        """Return every latest supervised schema in deterministic key order."""
        if not self.store.root.is_dir():
            raise ArtifactContractError("No supervised selection artifacts exist.")
        references: list[tuple[tuple[str, int, int], ArtifactReference]] = []
        for path in sorted(self.store.root.glob("*/LATEST.json")):
            reference = ArtifactReference.from_json(path.read_text(encoding="utf-8"))
            schema = self.read(reference)
            references.append(
                ((schema.target_name, schema.horizon, schema.fold_id), reference)
            )
        if not references:
            raise ArtifactContractError("No supervised selection artifacts exist.")
        keys = [key for key, _ in references]
        if len(keys) != len(set(keys)):
            raise ArtifactContractError(
                "Latest supervised selections contain duplicate model keys; "
                "provide explicit references."
            )
        return tuple(reference for _, reference in sorted(references))

    def read(self, reference: ArtifactReference) -> SupervisedSelectionSchema:
        manifest, payload = self.store.load_payload(
            reference, expected_kind="supervised_feature_selection"
        )
        if (
            manifest.schema_version != SUPERVISED_SELECTION_SCHEMA_VERSION
            or payload.get("schema_version") != SUPERVISED_SELECTION_SCHEMA_VERSION
        ):
            raise ArtifactContractError(
                "Unsupported supervised-selection schema version."
            )
        try:
            provenance = TrainingProvenance(**payload["training_provenance"])  # type: ignore[arg-type]
            source = ArtifactReference(**payload["source_feature_reference"])  # type: ignore[arg-type]
            candidate = ArtifactReference(**payload["candidate_reference"])  # type: ignore[arg-type]
            target = TargetDatasetReference(**payload["target_reference"])  # type: ignore[arg-type]
            selected = tuple(payload["selected_features"])  # type: ignore[arg-type]
            removed = tuple(payload["removed_features"])  # type: ignore[arg-type]
            name = str(payload["selection_name"])
            target_name = str(payload["target_name"])
            fold = _fold_from_payload(payload["fold"])
            task = str(payload["prediction_task"])
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Supervised selection payload is invalid.") from error
        if (
            reference.name != f"supervised_selection:{name}"
            or manifest.source_artifacts != (source, candidate)
            or not selected
            or len(selected) != len(set(selected))
            or not provenance.target_fingerprint
            or provenance.partition != "train"
            or manifest.rows != len(selected)
            or manifest.attributes.get("target_name") != target_name
            or manifest.attributes.get("horizon") != fold.horizon
            or manifest.attributes.get("fold_id") != fold.fold_id
            or manifest.attributes.get("fold_fingerprint") != fold.data_fingerprint
            or manifest.attributes.get("prediction_task") != task
            or task not in ("regression", "classification", "ranking")
            or provenance.metadata.get("fold_fingerprint") != fold.data_fingerprint
        ):
            raise ArtifactContractError("Supervised selection identity is invalid.")
        SupervisedSelectionArtifactWriter._validate_ranking_provenance(
            provenance, task
        )
        SupervisedSelectionArtifactWriter._validate_sampling_provenance(provenance)
        if "selection_sampling_strategy" in provenance.metadata and (
            manifest.attributes.get("selection_sampling_strategy")
            != provenance.metadata["selection_sampling_strategy"]
            or manifest.attributes.get("selection_training_rows") != provenance.rows
        ):
            raise ArtifactContractError(
                "Selection sampling manifest attributes do not match provenance."
            )
        candidate_schema = UnsupervisedSelectionArtifactReader(self.paths).read(candidate)
        if candidate_schema.source_feature_reference != source:
            raise ArtifactContractError("Candidate and feature lineage do not match.")
        if tuple(provenance.columns) != candidate_schema.selected_features:
            raise ArtifactContractError("Supervised provenance does not match candidates.")
        if any(name not in candidate_schema.selected_features for name in selected):
            raise ArtifactContractError("Final features are absent from candidate schema.")
        target_manifest = target.load(Path(self.paths.data_dir))
        target_config = TargetConfig(
            **cast(dict[str, Any], target_manifest.target_config)
        )
        try:
            expected_task = TargetNameSchema(target_config).prediction_task(
                fold.horizon, target_name
            )
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Supervised selection target is absent from its target schema."
            ) from error
        if task != expected_task:
            raise ArtifactContractError(
                "Supervised selection task disagrees with its target schema."
            )
        return SupervisedSelectionSchema(
            name,
            target_name,
            fold,
            task,
            selected,
            removed,
            provenance,
            source,
            candidate,
            target,
            reference,
        )
