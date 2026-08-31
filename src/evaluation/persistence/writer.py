"""Atomic, content-addressed publication of complete evaluation runs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, TargetGenerationError
from src.models import ModelArtifactWriter, PredictionArtifactWriter

from ..contracts import EvaluationRun, EvaluationRunReference
from .codec import encode_run_parts
from .contracts import (
    ACCEPTANCE_PAYLOAD,
    EVALUATION_ARTIFACT_FORMAT_VERSION,
    EVALUATION_ARTIFACT_NAME,
    EVALUATION_ARTIFACT_SCHEMA_VERSION,
    FOLD_METRICS_PAYLOAD,
    POOLED_METRICS_PAYLOAD,
    RUN_METADATA_PAYLOAD,
    EvaluationArtifactWriteResult,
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


class EvaluationArtifactWriter:
    """Publish one immutable, lineage-complete model-evaluation generation."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.evaluation_data_dir) / "runs"

    def write(
        self,
        run: EvaluationRun,
        *,
        code_version: str,
    ) -> EvaluationArtifactWriteResult:
        """Validate all lineage and atomically publish one complete run."""
        if not isinstance(run, EvaluationRun):
            raise TypeError("run must be EvaluationRun.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version cannot be blank.")
        code_version = code_version.strip()
        self._validate_source_lineage(run)
        self.root.mkdir(parents=True, exist_ok=True)
        with self._publication_lock(self.root):
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
            try:
                parts = encode_run_parts(run)
                payloads = {
                    RUN_METADATA_PAYLOAD: parts["metadata"],
                    FOLD_METRICS_PAYLOAD: parts["fold_metrics"],
                    POOLED_METRICS_PAYLOAD: parts["pooled_metrics"],
                    ACCEPTANCE_PAYLOAD: parts["acceptance"],
                }
                row_counts = {
                    RUN_METADATA_PAYLOAD: len(run.failures),
                    FOLD_METRICS_PAYLOAD: len(run.model_results),
                    POOLED_METRICS_PAYLOAD: len(run.pooled_results),
                    ACCEPTANCE_PAYLOAD: len(run.acceptance.rules),
                }
                partitions = tuple(
                    self._write_payload(
                        temporary, name, payloads[name], row_counts[name]
                    )
                    for name in payloads
                )
                source_artifacts = self._source_references(run)
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.EVALUATION,
                    name=EVALUATION_ARTIFACT_NAME,
                    schema_version=EVALUATION_ARTIFACT_SCHEMA_VERSION,
                    storage_format="json",
                    format_version=EVALUATION_ARTIFACT_FORMAT_VERSION,
                    producer=type(self).__name__,
                    configuration_fingerprint=run.inputs.configuration_fingerprint,
                    data_fingerprint=run.data_fingerprint,
                    code_version=code_version,
                    source_artifacts=source_artifacts,
                    partitions=partitions,
                    rows=sum(row_counts.values()),
                    attributes=self._attributes(run, code_version, source_artifacts),
                )
                generation = self.root / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    result = self._reuse_existing(generation, manifest, run)
                    self._publish_latest(result.reference)
                    return result
                temporary_manifest = temporary / "manifest.json"
                temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary)
                os.replace(temporary, generation)
                _fsync_directory(self.root)
                reference = self._run_reference(manifest, manifest_path, run)
                self._publish_latest(reference)
                return EvaluationArtifactWriteResult(
                    generation,
                    manifest_path,
                    manifest,
                    reference,
                    run,
                    False,
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    def _validate_source_lineage(self, run: EvaluationRun) -> None:
        """Verify every direct model, prediction, dataset, and target source."""
        data_root = Path(self.paths.data_dir)
        try:
            run.inputs.target_reference.load(data_root, verify_partitions=True)
        except TargetGenerationError as error:
            raise ArtifactContractError(
                "Evaluation target lineage failed integrity validation."
            ) from error
        if run.context_reference is not None:
            context = run.context_reference.load(data_root, verify_partitions=True)
            if context.stage is not ArtifactStage.FEATURES:
                raise ArtifactContractError(
                    "Evaluation diagnostic context is not a feature artifact."
                )
        for source in run.inputs.trained_references:
            model = source.model_reference.load(data_root, verify_partitions=True)
            prediction = source.prediction_reference.load(
                data_root,
                verify_partitions=True,
            )
            dataset = source.dataset_reference.load(data_root, verify_partitions=True)
            key = source.key
            expected_model_path = (
                ModelArtifactWriter(self.paths).key_root(key)
                / source.model_reference.artifact_id
                / "manifest.json"
            )
            expected_prediction_path = (
                PredictionArtifactWriter(self.paths).key_root(key)
                / source.prediction_reference.artifact_id
                / "manifest.json"
            )
            expected_dataset_path = (
                Path(self.paths.dataset_data_dir)
                / "model_specific"
                / f"target={key.target_name}"
                / f"horizon={key.horizon}"
                / f"fold={key.fold_id}"
                / source.dataset_reference.artifact_id
                / "manifest.json"
            )
            if (
                source.model_reference.resolve(data_root) != expected_model_path
                or source.prediction_reference.resolve(data_root)
                != expected_prediction_path
                or source.dataset_reference.resolve(data_root) != expected_dataset_path
                or model.stage is not ArtifactStage.MODELS
                or prediction.stage is not ArtifactStage.PREDICTIONS
                or dataset.stage is not ArtifactStage.DATASETS
                or model.attributes.get("artifact_kind") != "trained_model"
                or prediction.attributes.get("artifact_kind") != "model_predictions"
                or dataset.attributes.get("artifact_kind")
                != "target_fold_model_dataset"
                or len(dataset.source_artifacts) != 1
                or len(model.source_artifacts) != 2
                or model.source_artifacts[0] != source.dataset_reference
                or model.source_artifacts[1] != dataset.source_artifacts[0]
                or prediction.source_artifacts
                != (source.model_reference, source.dataset_reference)
                or model.attributes.get("model_key_fingerprint") != key.data_fingerprint
                or prediction.attributes.get("model_key_fingerprint")
                != key.data_fingerprint
                or model.attributes.get("dataset_artifact_id")
                != source.dataset_reference.artifact_id
                or prediction.attributes.get("dataset_artifact_id")
                != source.dataset_reference.artifact_id
                or dataset.attributes.get("target_name") != key.target_name
                or dataset.attributes.get("horizon") != key.horizon
                or dataset.attributes.get("fold_id") != key.fold_id
                or model.attributes.get("target_name") != key.target_name
                or model.attributes.get("horizon") != key.horizon
                or model.attributes.get("fold_id") != key.fold_id
                or prediction.attributes.get("target_name") != key.target_name
                or prediction.attributes.get("horizon") != key.horizon
                or prediction.attributes.get("fold_id") != key.fold_id
            ):
                raise ArtifactContractError(
                    "Evaluation model, prediction, and dataset lineage is inconsistent."
                )

    @staticmethod
    def _source_references(run: EvaluationRun) -> tuple[ArtifactReference, ...]:
        by_id: dict[str, ArtifactReference] = {}
        for source in run.inputs.trained_references:
            for reference in (
                source.model_reference,
                source.prediction_reference,
                source.dataset_reference,
            ):
                existing = by_id.setdefault(reference.artifact_id, reference)
                if existing != reference:
                    raise ArtifactContractError(
                        "One source artifact ID resolves to conflicting references."
                    )
        if run.context_reference is not None:
            existing = by_id.setdefault(
                run.context_reference.artifact_id,
                run.context_reference,
            )
            if existing != run.context_reference:
                raise ArtifactContractError(
                    "Diagnostic context conflicts with another source reference."
                )
        return tuple(
            sorted(
                by_id.values(),
                key=lambda value: (value.stage.value, value.name, value.artifact_id),
            )
        )

    @staticmethod
    def _write_payload(
        root: Path,
        name: str,
        value: object,
        rows: int,
    ) -> ArtifactPartition:
        path = root / name
        path.write_text(
            json.dumps(
                value,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        _fsync_file(path)
        return ArtifactPartition(
            relative_path=name,
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
            rows=rows,
            partition_values={},
        )

    @staticmethod
    def _attributes(
        run: EvaluationRun,
        code_version: str,
        source_artifacts: tuple[ArtifactReference, ...],
    ) -> dict[str, object]:
        metric_sets = (
            *(value.metrics for value in run.model_results),
            *(value.metrics for value in run.pooled_results),
        )
        dates = tuple(
            date
            for metrics in metric_sets
            for date in (metrics.start_date, metrics.end_date)
        )
        return {
            "artifact_kind": "model_evaluation_run",
            "evaluation_fingerprint": run.data_fingerprint,
            "input_fingerprint": run.inputs.data_fingerprint,
            "training_run_fingerprint": run.inputs.training_run.data_fingerprint,
            "target_dataset_id": run.inputs.target_reference.dataset_id,
            "target_data_fingerprint": run.inputs.target_reference.data_fingerprint,
            "target_reference_json": json.dumps(
                run.inputs.target_reference.to_dict(),
                sort_keys=True,
            ),
            "acceptance_phase": run.acceptance.phase.value,
            "acceptance_status": run.acceptance.status.value,
            "candidate_acceptance_status": (
                run.candidate_acceptance.status.value
                if run.candidate_acceptance is not None
                else None
            ),
            "model_result_count": len(run.model_results),
            "pooled_result_count": len(run.pooled_results),
            "failure_count": len(run.failures),
            "baseline_count": len(run.baseline_fingerprints),
            "diagnostic_count": len(run.diagnostic_fingerprints),
            "top_k_result_count": len(run.top_k_fingerprints),
            "acceptance_evidence_fingerprint": (run.acceptance_evidence_fingerprint),
            "context_artifact_id": (
                run.context_reference.artifact_id
                if run.context_reference is not None
                else None
            ),
            "fold_observation_rows": sum(
                value.metrics.rows for value in run.model_results
            ),
            "fold_observation_dates": sum(
                value.metrics.dates for value in run.model_results
            ),
            "pooled_observation_rows": sum(
                value.metrics.rows for value in run.pooled_results
            ),
            "pooled_observation_dates": sum(
                value.metrics.dates for value in run.pooled_results
            ),
            "metric_count": sum(len(value.metrics) for value in metric_sets),
            "acceptance_rule_count": len(run.acceptance.rules),
            "source_artifact_count": len(source_artifacts),
            "start_date": min(dates).date().isoformat() if dates else None,
            "end_date": max(dates).date().isoformat() if dates else None,
            "code_fingerprint": fingerprint(code_version),
            "run_payload": RUN_METADATA_PAYLOAD,
            "fold_metrics_payload": FOLD_METRICS_PAYLOAD,
            "pooled_metrics_payload": POOLED_METRICS_PAYLOAD,
            "acceptance_payload": ACCEPTANCE_PAYLOAD,
        }

    def _reuse_existing(
        self,
        generation: Path,
        expected: ArtifactManifest,
        run: EvaluationRun,
    ) -> EvaluationArtifactWriteResult:
        manifest_path = generation / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactContractError(
                "Existing evaluation generation contains no manifest."
            )
        existing = ArtifactManifest.from_json(manifest_path.read_text(encoding="utf-8"))
        existing.verify_partitions(generation)
        existing_identity = existing.to_dict()
        expected_identity = expected.to_dict()
        existing_identity.pop("created_at_utc")
        expected_identity.pop("created_at_utc")
        if existing_identity != expected_identity:
            raise ArtifactContractError("Evaluation artifact generation collision.")
        return EvaluationArtifactWriteResult(
            generation,
            manifest_path,
            existing,
            self._run_reference(existing, manifest_path, run),
            run,
            True,
        )

    def _run_reference(
        self,
        manifest: ArtifactManifest,
        manifest_path: Path,
        run: EvaluationRun,
    ) -> EvaluationRunReference:
        reference = manifest.reference(
            manifest_path=manifest_path.relative_to(
                Path(self.paths.data_dir)
            ).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        )
        return EvaluationRunReference(
            reference,
            run.data_fingerprint,
            run.acceptance.status,
        )

    @contextmanager
    def _publication_lock(self, root: Path) -> Iterator[None]:
        with (root / ".publish.lock").open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _publish_latest(self, reference: EvaluationRunReference) -> None:
        descriptor, name = tempfile.mkstemp(
            prefix=".latest-",
            suffix=".json",
            dir=self.root,
        )
        temporary = Path(name)
        try:
            payload = {
                "reference": reference.reference.to_dict(),
                "evaluation_fingerprint": reference.evaluation_fingerprint,
                "acceptance_status": reference.acceptance_status.value,
            }
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.root / "LATEST.json")
            _fsync_directory(self.root)
        finally:
            if temporary.exists():
                temporary.unlink()


__all__ = ["EvaluationArtifactWriter"]
