"""Checksum-verifying reader for immutable evaluation-run artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError

from ..contracts import AcceptanceStatus, EvaluationRunReference
from .codec import decode_run_parts
from .contracts import (
    ACCEPTANCE_PAYLOAD,
    EVALUATION_ARTIFACT_FORMAT_VERSION,
    EVALUATION_ARTIFACT_NAME,
    EVALUATION_ARTIFACT_SCHEMA_VERSION,
    EVALUATION_PAYLOADS,
    FOLD_METRICS_PAYLOAD,
    POOLED_METRICS_PAYLOAD,
    RUN_METADATA_PAYLOAD,
    EvaluationArtifactBundle,
)
from .writer import EvaluationArtifactWriter


class EvaluationArtifactReader:
    """Load, reconstruct, and fully revalidate one evaluation generation."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.evaluation_data_dir) / "runs"

    def latest(self) -> EvaluationRunReference:
        """Return the atomically activated evaluation generation."""
        path = self.root / "LATEST.json"
        if not path.is_file():
            raise ArtifactContractError("No latest evaluation artifact exists.")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            reference = EvaluationRunReference(
                reference=ArtifactReference(
                    **cast(dict[str, Any], payload["reference"])
                ),
                evaluation_fingerprint=str(payload["evaluation_fingerprint"]),
                acceptance_status=AcceptanceStatus(str(payload["acceptance_status"])),
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Latest evaluation reference is invalid."
            ) from error
        self._validate_reference(reference)
        return reference

    def read(self, reference: EvaluationRunReference) -> EvaluationArtifactBundle:
        """Verify manifest, payloads, lineage, and all reconstructed identities."""
        if not isinstance(reference, EvaluationRunReference):
            raise TypeError("reference must be EvaluationRunReference.")
        self._validate_reference(reference)
        data_root = Path(self.paths.data_dir)
        manifest = reference.reference.load(data_root, verify_partitions=True)
        attributes = manifest.attributes
        expected_path = self.root / manifest.artifact_id / "manifest.json"
        if (
            reference.reference.resolve(data_root) != expected_path
            or manifest.stage is not ArtifactStage.EVALUATION
            or manifest.name != EVALUATION_ARTIFACT_NAME
            or manifest.schema_version != EVALUATION_ARTIFACT_SCHEMA_VERSION
            or manifest.storage_format != "json"
            or manifest.format_version != EVALUATION_ARTIFACT_FORMAT_VERSION
            or attributes.get("artifact_kind") != "model_evaluation_run"
            or {value.relative_path for value in manifest.partitions}
            != set(EVALUATION_PAYLOADS)
        ):
            raise ArtifactContractError(
                "Reference is not a supported canonical evaluation artifact."
            )
        payloads = {
            partition.relative_path: self._read_json(
                partition.resolve(expected_path.parent)
            )
            for partition in manifest.partitions
        }
        run = decode_run_parts(
            payloads[RUN_METADATA_PAYLOAD],
            payloads[FOLD_METRICS_PAYLOAD],
            payloads[POOLED_METRICS_PAYLOAD],
            payloads[ACCEPTANCE_PAYLOAD],
        )
        expected_sources = EvaluationArtifactWriter._source_references(run)
        metric_sets = (
            *(value.metrics for value in run.model_results),
            *(value.metrics for value in run.pooled_results),
        )
        dates = tuple(
            date
            for metrics in metric_sets
            for date in (metrics.start_date, metrics.end_date)
        )
        partition_rows = {
            value.relative_path: value.rows for value in manifest.partitions
        }
        if (
            manifest.data_fingerprint != run.data_fingerprint
            or manifest.configuration_fingerprint
            != run.inputs.configuration_fingerprint
            or manifest.source_artifacts != expected_sources
            or reference.evaluation_fingerprint != run.data_fingerprint
            or reference.acceptance_status is not run.acceptance.status
            or attributes.get("evaluation_fingerprint") != run.data_fingerprint
            or attributes.get("input_fingerprint") != run.inputs.data_fingerprint
            or attributes.get("training_run_fingerprint")
            != run.inputs.training_run.data_fingerprint
            or attributes.get("target_dataset_id")
            != run.inputs.target_reference.dataset_id
            or attributes.get("target_data_fingerprint")
            != run.inputs.target_reference.data_fingerprint
            or attributes.get("target_reference_json")
            != json.dumps(run.inputs.target_reference.to_dict(), sort_keys=True)
            or attributes.get("acceptance_phase") != run.acceptance.phase.value
            or attributes.get("acceptance_status") != run.acceptance.status.value
            or attributes.get("candidate_acceptance_status")
            != (
                run.candidate_acceptance.status.value
                if run.candidate_acceptance is not None
                else None
            )
            or attributes.get("model_result_count") != len(run.model_results)
            or attributes.get("pooled_result_count") != len(run.pooled_results)
            or attributes.get("failure_count") != len(run.failures)
            or attributes.get("baseline_count") != len(run.baseline_fingerprints)
            or attributes.get("diagnostic_count") != len(run.diagnostic_fingerprints)
            or attributes.get("top_k_result_count") != len(run.top_k_fingerprints)
            or attributes.get("acceptance_evidence_fingerprint")
            != run.acceptance_evidence_fingerprint
            or attributes.get("context_artifact_id")
            != (
                run.context_reference.artifact_id
                if run.context_reference is not None
                else None
            )
            or attributes.get("fold_observation_rows")
            != sum(value.metrics.rows for value in run.model_results)
            or attributes.get("fold_observation_dates")
            != sum(value.metrics.dates for value in run.model_results)
            or attributes.get("pooled_observation_rows")
            != sum(value.metrics.rows for value in run.pooled_results)
            or attributes.get("pooled_observation_dates")
            != sum(value.metrics.dates for value in run.pooled_results)
            or attributes.get("acceptance_rule_count") != len(run.acceptance.rules)
            or attributes.get("metric_count")
            != sum(len(value.metrics) for value in metric_sets)
            or attributes.get("source_artifact_count") != len(expected_sources)
            or attributes.get("start_date")
            != (min(dates).date().isoformat() if dates else None)
            or attributes.get("end_date")
            != (max(dates).date().isoformat() if dates else None)
            or attributes.get("code_fingerprint") != fingerprint(manifest.code_version)
            or attributes.get("run_payload") != RUN_METADATA_PAYLOAD
            or attributes.get("fold_metrics_payload") != FOLD_METRICS_PAYLOAD
            or attributes.get("pooled_metrics_payload") != POOLED_METRICS_PAYLOAD
            or attributes.get("acceptance_payload") != ACCEPTANCE_PAYLOAD
            or partition_rows
            != {
                RUN_METADATA_PAYLOAD: len(run.failures),
                FOLD_METRICS_PAYLOAD: len(run.model_results),
                POOLED_METRICS_PAYLOAD: len(run.pooled_results),
                ACCEPTANCE_PAYLOAD: len(run.acceptance.rules),
            }
            or manifest.rows
            != len(run.failures)
            + len(run.model_results)
            + len(run.pooled_results)
            + len(run.acceptance.rules)
        ):
            raise ArtifactContractError(
                "Evaluation payload differs from its manifest identity."
            )
        EvaluationArtifactWriter(self.paths)._validate_source_lineage(run)
        return EvaluationArtifactBundle(run, manifest, reference)

    @staticmethod
    def _read_json(path: Path) -> object:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                f"Evaluation payload {path.name!r} is invalid."
            ) from error

    @staticmethod
    def _validate_reference(reference: EvaluationRunReference) -> None:
        if (
            reference.reference.stage is not ArtifactStage.EVALUATION
            or reference.reference.name != EVALUATION_ARTIFACT_NAME
        ):
            raise ArtifactContractError(
                "Evaluation reference differs from the canonical run identity."
            )


__all__ = ["EvaluationArtifactReader"]
