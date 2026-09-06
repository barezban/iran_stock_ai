"""Atomic, content-addressed persistence for fitted model adapters."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar, cast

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
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, ModelTrainingError

from ..contracts import (
    ModelBackend,
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingSpec,
)
from ..estimators import XGBoostEstimatorAdapter
from ..search.contracts import TemporalSearchResult
from .contracts import (
    MODEL_ARTIFACT_FORMAT_VERSION,
    MODEL_ARTIFACT_SCHEMA_VERSION,
    MODEL_NATIVE_PAYLOAD,
    MODEL_TRAINING_EVIDENCE_PAYLOAD,
    FoldTrainingEvidence,
    ModelArtifactAttachment,
    ModelArtifactBundle,
    ModelArtifactWriteResult,
    ParameterSelectionSource,
)


_AdapterT = TypeVar("_AdapterT", bound=XGBoostEstimatorAdapter)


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


def _adapter_class_name(value: type[XGBoostEstimatorAdapter]) -> str:
    return f"{value.__module__}.{value.__qualname__}"


def _model_data_fingerprint(
    training_spec_fingerprint: str,
    training_fingerprint: str,
    validation_fingerprint: str | None,
    training_evidence_fingerprint: str,
) -> str:
    return fingerprint(
        {
            "training_spec": training_spec_fingerprint,
            "training": training_fingerprint,
            "validation": validation_fingerprint,
            "training_evidence": training_evidence_fingerprint,
        }
    )


class ModelArtifactWriter:
    """Publish one fitted adapter under its complete immutable model key."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.model_data_dir) / "trained"

    def write(
        self,
        adapter: XGBoostEstimatorAdapter,
        specification: ModelTrainingSpec,
        *,
        code_version: str,
        attachments: Iterable[ModelArtifactAttachment] = (),
        search_result: TemporalSearchResult | None = None,
    ) -> ModelArtifactWriteResult:
        """Validate lineage, then atomically publish a model generation."""
        self._validate_adapter(adapter, specification)
        evidence = self._training_evidence(
            adapter,
            specification,
            search_result,
        )
        normalized_attachments = self._attachments(attachments)
        self._validate_source_lineage(specification)
        output = self.key_root(specification.key)
        output.mkdir(parents=True, exist_ok=True)
        with self._publication_lock(output):
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=output))
            try:
                native_path = adapter.save(temporary / MODEL_NATIVE_PAYLOAD)
                partitions = [self._partition(native_path)]
                evidence_path = temporary / MODEL_TRAINING_EVIDENCE_PAYLOAD
                evidence_path.write_text(evidence.to_json(), encoding="utf-8")
                _fsync_file(evidence_path)
                partitions.append(self._partition(evidence_path))
                media_types: dict[str, str] = {}
                for attachment in normalized_attachments:
                    path = temporary / attachment.name
                    with path.open("xb") as stream:
                        stream.write(attachment.payload)
                        stream.flush()
                        os.fsync(stream.fileno())
                    partitions.append(self._partition(path))
                    media_types[attachment.name] = attachment.media_type

                report = adapter.last_fit_report
                assert report is not None
                data_fingerprint = _model_data_fingerprint(
                    specification.data_fingerprint,
                    adapter.training_fingerprint,
                    report.validation_fingerprint,
                    evidence.data_fingerprint,
                )
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.MODELS,
                    name=f"trained_model:{specification.key.name}",
                    schema_version=MODEL_ARTIFACT_SCHEMA_VERSION,
                    storage_format="xgboost-native",
                    format_version=MODEL_ARTIFACT_FORMAT_VERSION,
                    producer=type(self).__name__,
                    configuration_fingerprint=(specification.configuration_fingerprint),
                    data_fingerprint=data_fingerprint,
                    code_version=code_version,
                    source_artifacts=(
                        specification.dataset_reference,
                        specification.selection_reference,
                    ),
                    columns=(
                        *(
                            ArtifactColumn(name, "numeric", True, "feature")
                            for name in specification.feature_columns
                        ),
                        ArtifactColumn(
                            specification.model_target_name,
                            "numeric",
                            False,
                            "target",
                        ),
                    ),
                    partitions=tuple(partitions),
                    rows=0,
                    attributes=self._attributes(
                        adapter,
                        specification,
                        media_types,
                        evidence,
                    ),
                )
                generation = output / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    result = self._reuse_existing(generation, manifest, evidence)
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
                return ModelArtifactWriteResult(
                    generation,
                    manifest_path,
                    manifest,
                    reference,
                    False,
                    evidence,
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    def key_root(self, key: ModelKey) -> Path:
        """Return the canonical root for all generations of one model key."""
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

    def _validate_adapter(
        self,
        adapter: XGBoostEstimatorAdapter,
        specification: ModelTrainingSpec,
    ) -> None:
        if not isinstance(adapter, XGBoostEstimatorAdapter):
            raise TypeError("adapter must be XGBoostEstimatorAdapter.")
        if not isinstance(specification, ModelTrainingSpec):
            raise TypeError("specification must be ModelTrainingSpec.")
        if not adapter.is_fitted:
            raise ModelTrainingError("Only a fitted estimator can be persisted.")
        if adapter.model_key != specification.key:
            raise ArtifactContractError(
                "Fitted adapter identity differs from its training specification."
            )
        if adapter.feature_columns != specification.feature_columns:
            raise ArtifactContractError(
                "Fitted adapter feature schema differs from its training specification."
            )
        if adapter.last_fit_report is None:
            raise ModelTrainingError("Fitted adapter has no fit report.")

    def _validate_source_lineage(self, specification: ModelTrainingSpec) -> None:
        root = Path(self.paths.data_dir)
        dataset = specification.dataset_reference.load(
            root,
            verify_partitions=True,
        )
        selection = specification.selection_reference.load(
            root,
            verify_partitions=True,
        )
        try:
            feature_columns = tuple(
                json.loads(str(dataset.attributes["feature_columns_json"]))
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Dataset artifact contains no valid feature schema."
            ) from error
        if (
            dataset.stage is not ArtifactStage.DATASETS
            or dataset.name != specification.dataset_reference.name
            or dataset.data_fingerprint != specification.dataset_fingerprint
            or dataset.source_artifacts != (specification.selection_reference,)
            or dataset.attributes.get("artifact_kind") != "target_fold_model_dataset"
            or dataset.attributes.get("target_name") != specification.key.target_name
            or dataset.attributes.get("model_target_name")
            != specification.model_target_name
            or dataset.attributes.get("horizon") != specification.key.horizon
            or dataset.attributes.get("fold_id") != specification.key.fold_id
            or dataset.attributes.get("selection_artifact_id")
            != specification.selection_reference.artifact_id
            or feature_columns != specification.feature_columns
        ):
            raise ArtifactContractError(
                "Training specification differs from its persisted dataset lineage."
            )
        if (
            selection.stage is not ArtifactStage.FEATURES
            or selection.name != specification.selection_reference.name
            or selection.attributes.get("artifact_kind")
            != "supervised_feature_selection"
            or selection.attributes.get("target_name") != specification.key.target_name
            or selection.attributes.get("horizon") != specification.key.horizon
            or selection.attributes.get("fold_id") != specification.key.fold_id
        ):
            raise ArtifactContractError(
                "Training specification differs from its selection lineage."
            )

    @staticmethod
    def _training_evidence(
        adapter: XGBoostEstimatorAdapter,
        specification: ModelTrainingSpec,
        search_result: TemporalSearchResult | None,
    ) -> FoldTrainingEvidence:
        report = adapter.last_fit_report
        assert report is not None
        if search_result is not None and not isinstance(
            search_result, TemporalSearchResult
        ):
            raise TypeError("search_result must be TemporalSearchResult or None.")
        return FoldTrainingEvidence(
            key=specification.key,
            training_spec_fingerprint=specification.data_fingerprint,
            dataset_fingerprint=specification.dataset_fingerprint,
            configuration_fingerprint=specification.configuration_fingerprint,
            selected_parameters=dict(adapter.parameters),
            fit_report=report,
            selection_source=(
                ParameterSelectionSource.TEMPORAL_SEARCH
                if search_result is not None
                else ParameterSelectionSource.FAMILY_DEFAULTS
            ),
            temporal_search=search_result,
        )

    @staticmethod
    def _attachments(
        values: Iterable[ModelArtifactAttachment],
    ) -> tuple[ModelArtifactAttachment, ...]:
        try:
            normalized = tuple(values)
        except TypeError as error:
            raise TypeError("attachments must be iterable.") from error
        if any(not isinstance(value, ModelArtifactAttachment) for value in normalized):
            raise TypeError("attachments must contain ModelArtifactAttachment values.")
        names = tuple(value.name for value in normalized)
        if len(names) != len(set(names)):
            raise ValueError("attachment names must be unique.")
        return tuple(sorted(normalized, key=lambda value: value.name))

    @staticmethod
    def _partition(path: Path) -> ArtifactPartition:
        return ArtifactPartition(
            relative_path=path.name,
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
            rows=0,
            partition_values={},
        )

    @staticmethod
    def _attributes(
        adapter: XGBoostEstimatorAdapter,
        specification: ModelTrainingSpec,
        media_types: dict[str, str],
        evidence: FoldTrainingEvidence,
    ) -> dict[str, object]:
        report = adapter.last_fit_report
        assert report is not None
        return {
            "artifact_kind": "trained_model",
            "adapter_class": _adapter_class_name(type(adapter)),
            "model_key_fingerprint": specification.key.data_fingerprint,
            "training_spec_fingerprint": specification.data_fingerprint,
            "stage": specification.key.stage.value,
            "family": specification.key.family.value,
            "target_name": specification.key.target_name,
            "horizon": specification.key.horizon,
            "fold_id": specification.key.fold_id,
            "backend": specification.key.backend.value,
            "quantiles_json": json.dumps(specification.key.quantiles),
            "feature_columns_json": json.dumps(specification.feature_columns),
            "model_target_name": specification.model_target_name,
            "training_cutoff": specification.training_cutoff.isoformat(),
            "dataset_artifact_id": specification.dataset_reference.artifact_id,
            "selection_artifact_id": specification.selection_reference.artifact_id,
            "dataset_fingerprint": specification.dataset_fingerprint,
            "training_fingerprint": adapter.training_fingerprint,
            "validation_fingerprint": report.validation_fingerprint,
            "training_rows": report.training_rows,
            "validation_rows": report.validation_rows,
            "best_iteration": report.best_iteration,
            "estimator_parameters_fingerprint": (
                evidence.selected_parameters_fingerprint
            ),
            "training_evidence_payload": MODEL_TRAINING_EVIDENCE_PAYLOAD,
            "training_evidence_fingerprint": evidence.data_fingerprint,
            "parameter_selection_source": evidence.selection_source.value,
            "search_result_fingerprint": evidence.search_result_fingerprint,
            "native_payload": MODEL_NATIVE_PAYLOAD,
            "attachment_media_types_json": json.dumps(media_types, sort_keys=True),
        }

    def _reuse_existing(
        self,
        generation: Path,
        expected: ArtifactManifest,
        evidence: FoldTrainingEvidence,
    ) -> ModelArtifactWriteResult:
        manifest_path = generation / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactContractError(
                "Existing model generation contains no manifest."
            )
        existing = ArtifactManifest.from_json(manifest_path.read_text(encoding="utf-8"))
        existing.verify_partitions(generation)
        existing_identity = existing.to_dict()
        expected_identity = expected.to_dict()
        existing_identity.pop("created_at_utc")
        expected_identity.pop("created_at_utc")
        if existing_identity != expected_identity:
            raise ArtifactContractError("Model artifact generation collision.")
        reference = self._reference(existing, manifest_path)
        return ModelArtifactWriteResult(
            generation,
            manifest_path,
            existing,
            reference,
            True,
            evidence,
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


class ModelArtifactReader:
    """Load a checksum-verified model without dynamically importing code."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.model_data_dir) / "trained"

    def latest(self, key: ModelKey) -> ArtifactReference:
        """Return the explicitly activated generation for one model key."""
        root = ModelArtifactWriter(self.paths).key_root(key)
        path = root / "LATEST.json"
        if not path.is_file():
            raise ArtifactContractError(
                f"No latest trained model exists for {key.name}."
            )
        reference = ArtifactReference.from_json(path.read_text(encoding="utf-8"))
        self._validate_reference_name(reference, key)
        return reference

    def read_training_evidence(
        self,
        reference: ArtifactReference,
    ) -> FoldTrainingEvidence:
        """Read checksum-verified fold evidence without loading XGBoost state."""
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        manifest = reference.load(
            Path(self.paths.data_dir),
            verify_partitions=True,
        )
        attributes = manifest.attributes
        if (
            manifest.stage is not ArtifactStage.MODELS
            or manifest.schema_version != MODEL_ARTIFACT_SCHEMA_VERSION
            or manifest.storage_format != "xgboost-native"
            or manifest.format_version != MODEL_ARTIFACT_FORMAT_VERSION
            or attributes.get("artifact_kind") != "trained_model"
            or attributes.get("training_evidence_payload")
            != MODEL_TRAINING_EVIDENCE_PAYLOAD
        ):
            raise ArtifactContractError(
                "Reference contains no supported fold-training evidence."
            )
        key = self._key(attributes)
        self._validate_reference_name(reference, key)
        resolved_manifest = reference.resolve(Path(self.paths.data_dir))
        expected_manifest = (
            ModelArtifactWriter(self.paths).key_root(key)
            / reference.artifact_id
            / "manifest.json"
        )
        partition_paths = {value.relative_path for value in manifest.partitions}
        source_ids = tuple(value.artifact_id for value in manifest.source_artifacts)
        if (
            resolved_manifest != expected_manifest
            or MODEL_TRAINING_EVIDENCE_PAYLOAD not in partition_paths
            or len(manifest.source_artifacts) != 2
            or manifest.source_artifacts[0].stage is not ArtifactStage.DATASETS
            or manifest.source_artifacts[1].stage is not ArtifactStage.FEATURES
            or source_ids
            != (
                attributes.get("dataset_artifact_id"),
                attributes.get("selection_artifact_id"),
            )
        ):
            raise ArtifactContractError(
                "Training evidence is outside the canonical model generation."
            )
        evidence = FoldTrainingEvidence.from_json(
            (resolved_manifest.parent / MODEL_TRAINING_EVIDENCE_PAYLOAD).read_text(
                encoding="utf-8"
            )
        )
        if (
            evidence.key != key
            or evidence.training_spec_fingerprint
            != attributes.get("training_spec_fingerprint")
            or evidence.dataset_fingerprint
            != attributes.get("dataset_fingerprint")
            or evidence.configuration_fingerprint
            != manifest.configuration_fingerprint
            or evidence.selected_parameters_fingerprint
            != attributes.get("estimator_parameters_fingerprint")
            or evidence.data_fingerprint
            != attributes.get("training_evidence_fingerprint")
            or evidence.selection_source.value
            != attributes.get("parameter_selection_source")
            or evidence.search_result_fingerprint
            != attributes.get("search_result_fingerprint")
        ):
            raise ArtifactContractError(
                "Training evidence differs from its model manifest identity."
            )
        return evidence

    def read(
        self,
        reference: ArtifactReference,
        adapter_class: type[_AdapterT],
    ) -> ModelArtifactBundle:
        """Verify all bytes, load through an allow-listed adapter class, and audit identity."""
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        if not isinstance(adapter_class, type) or not issubclass(
            adapter_class, XGBoostEstimatorAdapter
        ):
            raise TypeError(
                "adapter_class must be an XGBoostEstimatorAdapter subclass."
            )
        manifest = reference.load(
            Path(self.paths.data_dir),
            verify_partitions=True,
        )
        attributes = manifest.attributes
        if (
            manifest.stage is not ArtifactStage.MODELS
            or manifest.schema_version != MODEL_ARTIFACT_SCHEMA_VERSION
            or manifest.storage_format != "xgboost-native"
            or manifest.format_version != MODEL_ARTIFACT_FORMAT_VERSION
            or attributes.get("artifact_kind") != "trained_model"
            or attributes.get("native_payload") != MODEL_NATIVE_PAYLOAD
            or attributes.get("training_evidence_payload")
            != MODEL_TRAINING_EVIDENCE_PAYLOAD
            or len(manifest.source_artifacts) != 2
        ):
            raise ArtifactContractError("Reference is not a supported trained model.")
        key = self._key(attributes)
        self._validate_reference_name(reference, key)
        resolved_manifest = reference.resolve(Path(self.paths.data_dir))
        expected_manifest = (
            ModelArtifactWriter(self.paths).key_root(key)
            / reference.artifact_id
            / "manifest.json"
        )
        if resolved_manifest != expected_manifest:
            raise ArtifactContractError(
                "Model artifact is outside its canonical full-key location."
            )
        dataset_reference, selection_reference = manifest.source_artifacts
        if (
            dataset_reference.stage is not ArtifactStage.DATASETS
            or dataset_reference.name
            != (f"model_dataset:{key.target_name}:h{key.horizon}:f{key.fold_id}")
            or selection_reference.stage is not ArtifactStage.FEATURES
            or not selection_reference.name.startswith("supervised_selection:")
        ):
            raise ArtifactContractError("Persisted model lineage is invalid.")
        if attributes.get("adapter_class") != _adapter_class_name(adapter_class):
            raise ArtifactContractError(
                "Requested adapter class differs from the persisted allow-listed class."
            )
        artifact_dir = resolved_manifest.parent
        partition_paths = {value.relative_path for value in manifest.partitions}
        if MODEL_NATIVE_PAYLOAD not in partition_paths:
            raise ArtifactContractError(
                "Model artifact has no native estimator payload."
            )
        try:
            media_types_raw = json.loads(str(attributes["attachment_media_types_json"]))
            if not isinstance(media_types_raw, dict) or any(
                not isinstance(name, str) or not isinstance(media, str)
                for name, media in media_types_raw.items()
            ):
                raise TypeError
            media_types = dict(media_types_raw)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Model attachment metadata is invalid."
            ) from error
        try:
            for name, media_type in media_types.items():
                ModelArtifactAttachment(name, b"validation", media_type)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Model attachment metadata contains an unsafe entry."
            ) from error
        expected_paths = {
            MODEL_NATIVE_PAYLOAD,
            MODEL_TRAINING_EVIDENCE_PAYLOAD,
            *media_types,
        }
        if partition_paths != expected_paths:
            raise ArtifactContractError(
                "Model partitions differ from declared native and attachment payloads."
            )
        try:
            adapter = adapter_class.load(artifact_dir / MODEL_NATIVE_PAYLOAD)
            evidence = FoldTrainingEvidence.from_json(
                (artifact_dir / MODEL_TRAINING_EVIDENCE_PAYLOAD).read_text(
                    encoding="utf-8"
                )
            )
        except (
            ArtifactContractError,
            FileNotFoundError,
            ModelTrainingError,
            ValueError,
        ) as error:
            raise ArtifactContractError(
                "Model or training-evidence payload failed validation."
            ) from error
        self._validate_loaded(adapter, evidence, key, manifest)
        attachments = {
            name: (artifact_dir / name).read_bytes() for name in sorted(media_types)
        }
        return ModelArtifactBundle(
            adapter=adapter,
            reference=reference,
            manifest=manifest,
            training_evidence=evidence,
            attachments=attachments,
            attachment_media_types=media_types,
        )

    @staticmethod
    def _key(attributes: Mapping[str, object]) -> ModelKey:
        if not isinstance(attributes, Mapping):
            raise ArtifactContractError("Model attributes are invalid.")
        try:
            quantiles = tuple(json.loads(str(attributes.get("quantiles_json"))))
            key = ModelKey(
                stage=ModelStage(str(attributes.get("stage"))),
                family=ModelFamily(str(attributes.get("family"))),
                target_name=str(attributes.get("target_name")),
                horizon=int(cast(int, attributes.get("horizon"))),
                fold_id=int(cast(int, attributes.get("fold_id"))),
                backend=ModelBackend(str(attributes.get("backend"))),
                quantiles=quantiles,
            )
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Persisted model key is invalid.") from error
        if attributes.get("model_key_fingerprint") != key.data_fingerprint:
            raise ArtifactContractError("Persisted model-key fingerprint is invalid.")
        return key

    @staticmethod
    def _validate_reference_name(
        reference: ArtifactReference,
        key: ModelKey,
    ) -> None:
        if (
            reference.stage is not ArtifactStage.MODELS
            or reference.name != f"trained_model:{key.name}"
        ):
            raise ArtifactContractError(
                "Model artifact reference differs from its model key."
            )

    @staticmethod
    def _validate_loaded(
        adapter: XGBoostEstimatorAdapter,
        evidence: FoldTrainingEvidence,
        key: ModelKey,
        manifest: ArtifactManifest,
    ) -> None:
        attributes = manifest.attributes
        try:
            features = tuple(json.loads(str(attributes["feature_columns_json"])))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Persisted feature schema is invalid."
            ) from error
        model_target = attributes.get("model_target_name")
        try:
            training_cutoff = pd.Timestamp(attributes.get("training_cutoff"))
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Persisted training cutoff is invalid."
            ) from error
        source_ids = tuple(value.artifact_id for value in manifest.source_artifacts)
        expected_data_fingerprint = _model_data_fingerprint(
            str(attributes.get("training_spec_fingerprint")),
            str(attributes.get("training_fingerprint")),
            (
                str(attributes["validation_fingerprint"])
                if attributes.get("validation_fingerprint") is not None
                else None
            ),
            str(attributes.get("training_evidence_fingerprint")),
        )
        report = adapter.last_fit_report
        fingerprints = (
            attributes.get("training_spec_fingerprint"),
            attributes.get("dataset_fingerprint"),
            attributes.get("training_fingerprint"),
            attributes.get("estimator_parameters_fingerprint"),
            attributes.get("training_evidence_fingerprint"),
        )
        validation_fingerprint = attributes.get("validation_fingerprint")
        schema = tuple(
            (value.name, value.dtype, value.nullable, value.role)
            for value in manifest.columns
        )
        expected_schema = (
            *((name, "numeric", True, "feature") for name in features),
            (model_target, "numeric", False, "target"),
        )
        if (
            adapter.model_key != key
            or adapter.feature_columns != features
            or not features
            or any(not isinstance(name, str) or not name.strip() for name in features)
            or len(features) != len(set(features))
            or not isinstance(model_target, str)
            or not model_target.strip()
            or schema != expected_schema
            or pd.isna(training_cutoff)
            or training_cutoff.tz is not None
            or training_cutoff != training_cutoff.normalize()
            or adapter.training_fingerprint != attributes.get("training_fingerprint")
            or report is None
            or report.training_rows != attributes.get("training_rows")
            or report.validation_rows != attributes.get("validation_rows")
            or report.validation_fingerprint != attributes.get("validation_fingerprint")
            or report.best_iteration != attributes.get("best_iteration")
            or evidence.key != key
            or evidence.training_spec_fingerprint
            != attributes.get("training_spec_fingerprint")
            or evidence.dataset_fingerprint
            != attributes.get("dataset_fingerprint")
            or evidence.configuration_fingerprint
            != manifest.configuration_fingerprint
            or evidence.fit_report != report
            or evidence.selected_parameters != adapter.parameters
            or evidence.selected_parameters_fingerprint
            != attributes.get("estimator_parameters_fingerprint")
            or evidence.data_fingerprint
            != attributes.get("training_evidence_fingerprint")
            or evidence.selection_source.value
            != attributes.get("parameter_selection_source")
            or evidence.search_result_fingerprint
            != attributes.get("search_result_fingerprint")
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in fingerprints
            )
            or (
                validation_fingerprint is not None
                and (
                    not isinstance(validation_fingerprint, str)
                    or len(validation_fingerprint) != 64
                    or any(
                        character not in "0123456789abcdef"
                        for character in validation_fingerprint
                    )
                )
            )
            or manifest.data_fingerprint != expected_data_fingerprint
            or source_ids
            != (
                attributes.get("dataset_artifact_id"),
                attributes.get("selection_artifact_id"),
            )
        ):
            raise ArtifactContractError(
                "Loaded model state differs from its persisted manifest identity."
            )
