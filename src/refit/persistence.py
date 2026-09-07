"""Atomic production-model persistence separate from historical fold artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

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
from src.models.classification import (
    ISOTONIC_CALIBRATOR_ATTACHMENT,
    BinaryXGBoostClassifierAdapter,
    CalibratedBinaryClassifier,
    IsotonicCalibrationModel,
)
from src.models.estimators import XGBoostEstimatorAdapter
from src.models.quantile import JointQuantileXGBoostAdapter
from src.models.ranking import XGBoostNDCGRankerAdapter

from src.models.contracts import ModelFamily
from .contracts import (
    ProductionModelReference,
    ProductionTrainingSpec,
)
from .training_contracts import (
    ProductionModelFitReport,
    ProductionModelFitResult,
)


PRODUCTION_MODEL_SCHEMA_VERSION = "2"
PRODUCTION_MODEL_FORMAT_VERSION = "1"
PRODUCTION_NATIVE_PAYLOAD = "model.ubj"
PRODUCTION_EVIDENCE_PAYLOAD = "production_fit_evidence.json"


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
class ProductionModelArtifactWriterConfig:
    """Physical policy for immutable refitted estimator generations."""

    schema_version: str = PRODUCTION_MODEL_SCHEMA_VERSION
    format_version: str = PRODUCTION_MODEL_FORMAT_VERSION
    producer: str = "ProductionModelArtifactWriter"

    def __post_init__(self) -> None:
        for name in ("schema_version", "format_version", "producer"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")
            object.__setattr__(self, name, value.strip())


@dataclass(frozen=True, slots=True)
class LoadedProductionModel:
    """Checksum-verified production inference object and fit evidence."""

    reference: ProductionModelReference
    adapter: XGBoostEstimatorAdapter
    report: ProductionModelFitReport
    manifest: ArtifactManifest
    calibrated_classifier: CalibratedBinaryClassifier | None = None

    def __post_init__(self) -> None:
        if self.adapter.model_key != self.reference.key:
            raise ArtifactContractError(
                "Loaded adapter identity differs from its reference."
            )
        if self.report.key != self.reference.key:
            raise ArtifactContractError(
                "Loaded fit evidence differs from its reference."
            )
        if self.reference.key.family is ModelFamily.CLASSIFICATION:
            if not isinstance(self.calibrated_classifier, CalibratedBinaryClassifier):
                raise ArtifactContractError(
                    "Production classifier lacks its calibrator."
                )
        elif self.calibrated_classifier is not None:
            raise ArtifactContractError(
                "Only production classifiers may have calibrators."
            )


class ProductionModelArtifactWriter:
    """Publish one native production model with immutable fit/calibration evidence."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: ProductionModelArtifactWriterConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        if paths.model_data_dir is None or paths.data_dir is None:
            raise ValueError("Model and data roots must be configured.")
        self.paths = paths
        self.config = config or ProductionModelArtifactWriterConfig()
        if not isinstance(self.config, ProductionModelArtifactWriterConfig):
            raise TypeError("config must be ProductionModelArtifactWriterConfig.")
        self.root = Path(paths.model_data_dir) / "production"

    def write(
        self,
        adapter: XGBoostEstimatorAdapter,
        specification: ProductionTrainingSpec,
        report: ProductionModelFitReport,
        *,
        code_version: str,
        calibrator: IsotonicCalibrationModel | None = None,
    ) -> ProductionModelFitResult:
        """Validate, atomically publish, and return a lightweight reference."""
        self._validate_input(adapter, specification, report, calibrator, code_version)
        model_root = self.root / specification.refit_key.name / specification.key.name
        model_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=model_root))
        try:
            model_path = adapter.save(temporary / PRODUCTION_NATIVE_PAYLOAD)
            evidence_path = temporary / PRODUCTION_EVIDENCE_PAYLOAD
            evidence_path.write_text(
                json.dumps(
                    report.to_dict(),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            _fsync_file(evidence_path)
            paths = [model_path, evidence_path]
            if calibrator is not None:
                calibration_path = temporary / ISOTONIC_CALIBRATOR_ATTACHMENT
                calibration_path.write_bytes(calibrator.to_bytes())
                _fsync_file(calibration_path)
                paths.append(calibration_path)
            partitions = tuple(
                ArtifactPartition(
                    relative_path=path.name,
                    sha256=sha256_file(path),
                    size_bytes=path.stat().st_size,
                    rows=0,
                )
                for path in paths
            )
            manifest = self._manifest(
                specification,
                report,
                partitions,
                code_version=code_version.strip(),
                has_calibrator=calibrator is not None,
            )
            return self._publish(
                temporary,
                model_root,
                manifest,
                specification,
                report,
            )
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    @staticmethod
    def _validate_input(
        adapter: XGBoostEstimatorAdapter,
        specification: ProductionTrainingSpec,
        report: ProductionModelFitReport,
        calibrator: IsotonicCalibrationModel | None,
        code_version: str,
    ) -> None:
        if not isinstance(adapter, XGBoostEstimatorAdapter) or not adapter.is_fitted:
            raise TypeError("adapter must be a fitted XGBoostEstimatorAdapter.")
        if not isinstance(specification, ProductionTrainingSpec):
            raise TypeError("specification must be ProductionTrainingSpec.")
        if not isinstance(report, ProductionModelFitReport):
            raise TypeError("report must be ProductionModelFitReport.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version must be non-blank.")
        if (
            adapter.model_key != specification.key
            or report.key != specification.key
            or tuple(adapter.feature_columns)
            != specification.feature_schema.feature_columns
            or dict(adapter.parameters) != dict(specification.parameter_set.parameters)
            or dict(report.selected_parameters)
            != dict(specification.parameter_set.parameters)
            or report.training_spec_fingerprint != specification.data_fingerprint
            or report.parameter_fingerprint
            != specification.parameter_set.data_fingerprint
            or report.feature_schema_fingerprint
            != specification.feature_schema.data_fingerprint
        ):
            raise ArtifactContractError(
                "Production adapter, specification, and fit evidence are disconnected."
            )
        if specification.key.family is ModelFamily.CLASSIFICATION:
            if (
                not isinstance(calibrator, IsotonicCalibrationModel)
                or calibrator.data_fingerprint != report.calibrator_fingerprint
            ):
                raise ArtifactContractError(
                    "Production classifier requires its exact isotonic calibrator."
                )
            CalibratedBinaryClassifier(adapter, calibrator)  # identity validation
        elif calibrator is not None:
            raise ValueError("Only classifiers may persist an isotonic calibrator.")

    def _publish(
        self,
        temporary: Path,
        model_root: Path,
        manifest: ArtifactManifest,
        specification: ProductionTrainingSpec,
        report: ProductionModelFitReport,
    ) -> ProductionModelFitResult:
        generation = model_root / manifest.artifact_id
        manifest_path = generation / "manifest.json"
        with self._publication_lock(model_root):
            if generation.exists():
                if not manifest_path.is_file():
                    raise ArtifactContractError(
                        "Existing production generation is incomplete."
                    )
                existing = ArtifactManifest.from_json(
                    manifest_path.read_text(encoding="utf-8")
                )
                if existing.artifact_id != manifest.artifact_id:
                    raise ArtifactContractError(
                        "Existing production generation identity is inconsistent."
                    )
                existing.verify_partitions(generation)
                reference = self._model_reference(
                    specification,
                    report,
                    existing.reference(
                        manifest_path=manifest_path.relative_to(
                            Path(self.paths.data_dir)
                        ).as_posix(),
                        manifest_sha256=sha256_file(manifest_path),
                    ),
                )
                return ProductionModelFitResult(reference, report, True)
            manifest_file = temporary / "manifest.json"
            manifest_file.write_text(manifest.to_json(), encoding="utf-8")
            _fsync_file(manifest_file)
            _fsync_directory(temporary)
            os.replace(temporary, generation)
            _fsync_directory(model_root)
        reference = self._model_reference(
            specification,
            report,
            manifest.reference(
                manifest_path=manifest_path.relative_to(
                    Path(self.paths.data_dir)
                ).as_posix(),
                manifest_sha256=sha256_file(manifest_path),
            ),
        )
        return ProductionModelFitResult(reference, report, False)

    @staticmethod
    @contextmanager
    def _publication_lock(root: Path):
        with (root / ".publish.lock").open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _manifest(
        self,
        specification: ProductionTrainingSpec,
        report: ProductionModelFitReport,
        partitions: tuple[ArtifactPartition, ...],
        *,
        code_version: str,
        has_calibrator: bool,
    ) -> ArtifactManifest:
        sources = {
            value.artifact_id: value
            for value in (
                specification.feature_reference,
                *specification.parameter_set.source_model_references,
                *specification.feature_schema.source_selection_references,
            )
        }
        return ArtifactManifest.create(
            stage=ArtifactStage.MODELS,
            name=f"production_model:{specification.key.name}",
            schema_version=self.config.schema_version,
            storage_format="xgboost-native+json",
            format_version=self.config.format_version,
            producer=self.config.producer,
            configuration_fingerprint=specification.configuration_fingerprint,
            data_fingerprint=report.data_fingerprint,
            code_version=code_version,
            source_artifacts=tuple(
                sorted(sources.values(), key=lambda value: value.artifact_id)
            ),
            columns=tuple(
                ArtifactColumn(name, dtype, True, "feature")
                for name, dtype in zip(
                    specification.feature_schema.feature_columns,
                    specification.feature_schema.feature_dtypes,
                    strict=True,
                )
            ),
            partitions=partitions,
            rows=0,
            attributes={
                "artifact_kind": "production_model",
                "refit_fingerprint": specification.refit_key.data_fingerprint,
                "model_key_fingerprint": specification.key.data_fingerprint,
                "training_spec_fingerprint": specification.data_fingerprint,
                "parameter_fingerprint": specification.parameter_set.data_fingerprint,
                "selected_parameters_fingerprint": report.selected_parameters_fingerprint,
                "feature_schema_fingerprint": specification.feature_schema.data_fingerprint,
                "target_dataset_id": specification.target_reference.dataset_id,
                "observation_fingerprint": report.observation_fingerprint,
                "training_cutoff": pd.Timestamp(report.training_cutoff).isoformat(),
                "mature_rows": report.mature_rows,
                "has_calibrator": has_calibrator,
            },
        )

    @staticmethod
    def _model_reference(
        specification: ProductionTrainingSpec,
        report: ProductionModelFitReport,
        reference: ArtifactReference,
    ) -> ProductionModelReference:
        return ProductionModelReference(
            refit_key=specification.refit_key,
            key=specification.key,
            reference=reference,
            training_spec_fingerprint=specification.data_fingerprint,
            parameter_fingerprint=specification.parameter_set.data_fingerprint,
            feature_schema_fingerprint=specification.feature_schema.data_fingerprint,
            training_cutoff=report.training_cutoff,
        )


class ProductionModelArtifactReader:
    """Reload and cross-validate one explicit immutable production reference."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        if paths.data_dir is None or paths.model_data_dir is None:
            raise ValueError("Data and model roots must be configured.")
        self.paths = paths

    def read(self, reference: ProductionModelReference) -> LoadedProductionModel:
        if not isinstance(reference, ProductionModelReference):
            raise TypeError("reference must be ProductionModelReference.")
        data_root = Path(self.paths.data_dir)
        manifest_path = reference.reference.resolve(data_root)
        production_root = (Path(self.paths.model_data_dir) / "production").resolve()
        if production_root not in manifest_path.resolve().parents:
            raise ArtifactContractError(
                "Production reference is outside the production model root."
            )
        manifest = reference.reference.load(data_root, verify_partitions=True)
        expected_calibrator = reference.key.family is ModelFamily.CLASSIFICATION
        if (
            manifest.attributes.get("artifact_kind") != "production_model"
            or manifest.name != f"production_model:{reference.key.name}"
            or manifest.schema_version != PRODUCTION_MODEL_SCHEMA_VERSION
            or manifest.format_version != PRODUCTION_MODEL_FORMAT_VERSION
            or manifest.storage_format != "xgboost-native+json"
            or manifest.configuration_fingerprint
            != reference.refit_key.configuration_fingerprint
            or manifest.attributes.get("refit_fingerprint")
            != reference.refit_key.data_fingerprint
            or manifest.attributes.get("model_key_fingerprint")
            != reference.key.data_fingerprint
            or manifest.attributes.get("training_spec_fingerprint")
            != reference.training_spec_fingerprint
            or manifest.attributes.get("parameter_fingerprint")
            != reference.parameter_fingerprint
            or manifest.attributes.get("feature_schema_fingerprint")
            != reference.feature_schema_fingerprint
            or manifest.attributes.get("training_cutoff")
            != reference.training_cutoff.isoformat()
            or manifest.attributes.get("target_dataset_id")
            != reference.refit_key.target_dataset_id
            or manifest.attributes.get("has_calibrator") is not expected_calibrator
        ):
            raise ArtifactContractError("Reference is not a production model artifact.")
        root = reference.reference.resolve(data_root).parent
        partitions = {value.relative_path: value for value in manifest.partitions}
        required = {PRODUCTION_NATIVE_PAYLOAD, PRODUCTION_EVIDENCE_PAYLOAD}
        if expected_calibrator:
            required.add(ISOTONIC_CALIBRATOR_ATTACHMENT)
        if set(partitions) != required:
            raise ArtifactContractError("Production model payloads are incomplete.")
        evidence_path = partitions[PRODUCTION_EVIDENCE_PAYLOAD].resolve(root)
        try:
            payload = json.loads(evidence_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise TypeError
            report = ProductionModelFitReport.from_dict(payload, key=reference.key)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Production fit evidence cannot be read."
            ) from error
        adapter_class = {
            ModelFamily.QUANTILE: JointQuantileXGBoostAdapter,
            ModelFamily.CLASSIFICATION: BinaryXGBoostClassifierAdapter,
            ModelFamily.RANKING: XGBoostNDCGRankerAdapter,
        }[reference.key.family]
        adapter = adapter_class.load(
            partitions[PRODUCTION_NATIVE_PAYLOAD].resolve(root)
        )
        if (
            adapter.model_key != reference.key
            or tuple(adapter.feature_columns)
            != tuple(value.name for value in manifest.columns)
            or dict(adapter.parameters) != dict(report.selected_parameters)
            or report.data_fingerprint != manifest.data_fingerprint
            or report.training_spec_fingerprint != reference.training_spec_fingerprint
            or report.parameter_fingerprint != reference.parameter_fingerprint
            or report.feature_schema_fingerprint != reference.feature_schema_fingerprint
            or report.training_cutoff != reference.training_cutoff
            or manifest.attributes.get("selected_parameters_fingerprint")
            != report.selected_parameters_fingerprint
        ):
            raise ArtifactContractError(
                "Production model payload, evidence, and reference are disconnected."
            )
        calibrated = None
        calibration_partition = partitions.get(ISOTONIC_CALIBRATOR_ATTACHMENT)
        if reference.key.family is ModelFamily.CLASSIFICATION:
            if calibration_partition is None:
                raise ArtifactContractError(
                    "Production classifier calibrator is missing."
                )
            try:
                calibrator = IsotonicCalibrationModel.from_bytes(
                    calibration_partition.resolve(root).read_bytes()
                )
                calibrated = CalibratedBinaryClassifier(adapter, calibrator)
            except (TypeError, ValueError) as error:
                raise ArtifactContractError(
                    "Production classifier calibrator is invalid."
                ) from error
            if calibrator.data_fingerprint != report.calibrator_fingerprint:
                raise ArtifactContractError("Production calibrator evidence differs.")
        elif calibration_partition is not None:
            raise ArtifactContractError("Non-classifier artifact has a calibrator.")
        return LoadedProductionModel(reference, adapter, report, manifest, calibrated)


__all__ = [
    "LoadedProductionModel",
    "PRODUCTION_EVIDENCE_PAYLOAD",
    "PRODUCTION_MODEL_FORMAT_VERSION",
    "PRODUCTION_MODEL_SCHEMA_VERSION",
    "PRODUCTION_NATIVE_PAYLOAD",
    "ProductionModelArtifactReader",
    "ProductionModelArtifactWriter",
    "ProductionModelArtifactWriterConfig",
]
