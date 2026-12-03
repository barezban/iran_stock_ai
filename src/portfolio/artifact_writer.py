"""Atomic persistence for one complete portfolio-decision generation."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import joblib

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

from .configuration import PortfolioConfig
from .contracts import OrderIntentResult, PortfolioOptimizationResult


PORTFOLIO_ARTIFACT_FORMAT_VERSION = "1"
PORTFOLIO_DECISION_PAYLOAD = "decisions.joblib"
PORTFOLIO_ORDER_INTENT_PAYLOAD = "order_intents.joblib"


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


def _code_version(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("code_version must be non-blank.")
    return value.strip()


def _relative_manifest_path(paths: Paths, manifest_path: Path) -> str:
    try:
        return manifest_path.relative_to(Path(paths.data_dir)).as_posix()
    except ValueError as error:
        raise ArtifactContractError(
            "Portfolio storage must be beneath the configured data directory."
        ) from error


def _unique_sources(
    values: tuple[ArtifactReference, ...],
) -> tuple[ArtifactReference, ...]:
    sources: dict[str, ArtifactReference] = {}
    for value in values:
        existing = sources.setdefault(value.artifact_id, value)
        if existing != value:
            raise ArtifactContractError(
                "Portfolio lineage contains conflicting artifact references."
            )
    return tuple(sorted(sources.values(), key=lambda value: value.artifact_id))


@dataclass(frozen=True, slots=True)
class LoadedPortfolioGeneration:
    """Checksum-verified portfolio decisions and intents from one generation."""

    reference: ArtifactReference
    optimization: PortfolioOptimizationResult
    order_intents: OrderIntentResult
    manifest: ArtifactManifest


class PortfolioArtifactWriter:
    """Publish decisions and order intents with one atomic directory rename."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: PortfolioConfig | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")
        self.root = Path(paths.prediction_data_dir) / "portfolio"

    def publish(
        self,
        decisions: PortfolioOptimizationResult,
        order_intents: OrderIntentResult,
        *,
        code_version: str,
    ) -> ArtifactReference:
        """Atomically publish both payloads and return their shared reference."""
        self._validate(decisions, order_intents)
        code_version = _code_version(code_version)
        lineage = decisions.lineage
        date_label = lineage.trading_date.date().isoformat()
        staging_root = self.root / ".staging"
        locks_root = self.root / ".locks"
        staging_root.mkdir(parents=True, exist_ok=True)
        locks_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f"{date_label}-", dir=staging_root)
        )
        try:
            decision_path = temporary / PORTFOLIO_DECISION_PAYLOAD
            intent_path = temporary / PORTFOLIO_ORDER_INTENT_PAYLOAD
            joblib.dump(decisions, decision_path)
            _fsync_file(decision_path)
            joblib.dump(order_intents, intent_path)
            _fsync_file(intent_path)
            partitions = (
                ArtifactPartition(
                    relative_path=PORTFOLIO_DECISION_PAYLOAD,
                    sha256=sha256_file(decision_path),
                    size_bytes=decision_path.stat().st_size,
                    rows=len(decisions.allocations),
                ),
                ArtifactPartition(
                    relative_path=PORTFOLIO_ORDER_INTENT_PAYLOAD,
                    sha256=sha256_file(intent_path),
                    size_bytes=intent_path.stat().st_size,
                    rows=len(order_intents.intents),
                ),
            )
            data_fingerprint = fingerprint(
                {
                    "optimization": decisions.data_fingerprint,
                    "order_intents": order_intents.data_fingerprint,
                }
            )
            assert self.config.output is not None
            manifest = ArtifactManifest.create(
                stage=ArtifactStage.PREDICTIONS,
                name=f"daily_portfolio:{date_label}",
                schema_version=self.config.output.schema_version,
                storage_format="joblib",
                format_version=PORTFOLIO_ARTIFACT_FORMAT_VERSION,
                producer=type(self).__name__,
                configuration_fingerprint=self.config.configuration_fingerprint,
                data_fingerprint=data_fingerprint,
                code_version=code_version,
                source_artifacts=_unique_sources(
                    (
                        lineage.prediction_reference,
                        lineage.feature_reference,
                    )
                ),
                partitions=partitions,
                rows=sum(value.rows for value in partitions),
                attributes={
                    "artifact_kind": "daily_portfolio_generation",
                    "selected_trading_date": date_label,
                    "prediction_artifact_id": (
                        lineage.prediction_reference.artifact_id
                    ),
                    "prediction_data_fingerprint": (
                        lineage.prediction_data_fingerprint
                    ),
                    "champion_bundle_id": lineage.champion_bundle_id,
                    "champion_generation": lineage.champion_generation,
                    "champion_event_id": lineage.champion_event_id,
                    "feature_artifact_id": lineage.feature_reference.artifact_id,
                    "feature_data_fingerprint": lineage.feature_data_fingerprint,
                    "holdings_snapshot_id": lineage.holdings_snapshot_id,
                    "holdings_data_fingerprint": (
                        lineage.holdings_data_fingerprint
                    ),
                    "requested_position_count": (
                        lineage.requested_position_count
                    ),
                    "target_schema_version": lineage.target_schema_version,
                    "portfolio_configuration_fingerprint": (
                        lineage.configuration_fingerprint
                    ),
                    "portfolio_output_schema_fingerprint": (
                        lineage.output_schema_fingerprint
                    ),
                    "optimization_fingerprint": decisions.data_fingerprint,
                    "order_intent_fingerprint": order_intents.data_fingerprint,
                    "covariance_fingerprint": decisions.covariance_fingerprint,
                    "solver": decisions.solver,
                    "solver_fallback_used": decisions.fallback_used,
                    "allocation_count": len(decisions.allocations),
                    "selected_count": len(decisions.selected_symbols),
                    "order_intent_count": len(order_intents.intents),
                },
            )
            # The manifest is deliberately last: a staged directory without it is
            # never a complete generation, even before the atomic rename.
            temporary_manifest = temporary / "manifest.json"
            temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
            _fsync_file(temporary_manifest)
            _fsync_directory(temporary)

            date_root = self.root / date_label
            final_directory = date_root / manifest.artifact_id
            with self._lock(locks_root / f"{date_label}.lock"):
                date_root.mkdir(parents=True, exist_ok=True)
                if final_directory.exists():
                    self._verify_existing(final_directory, manifest)
                else:
                    os.replace(temporary, final_directory)
                    _fsync_directory(date_root)
                    _fsync_directory(self.root)
            manifest_path = final_directory / "manifest.json"
            return manifest.reference(
                manifest_path=_relative_manifest_path(self.paths, manifest_path),
                manifest_sha256=sha256_file(manifest_path),
            )
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def write(
        self,
        decisions: PortfolioOptimizationResult,
        order_intents: OrderIntentResult,
        *,
        code_version: str,
    ) -> ArtifactReference:
        """Compatibility alias for :meth:`publish`."""
        return self.publish(
            decisions,
            order_intents,
            code_version=code_version,
        )

    @staticmethod
    def _verify_existing(
        final_directory: Path,
        expected: ArtifactManifest,
    ) -> None:
        manifest_path = final_directory / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactContractError(
                "Existing portfolio generation is incomplete."
            )
        existing = ArtifactManifest.from_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing.artifact_id != expected.artifact_id:
            raise ArtifactContractError(
                "Existing portfolio generation has a conflicting identity."
            )
        existing.verify_partitions(final_directory)

    def _validate(
        self,
        decisions: PortfolioOptimizationResult,
        order_intents: OrderIntentResult,
    ) -> None:
        if not isinstance(decisions, PortfolioOptimizationResult):
            raise TypeError("decisions must be PortfolioOptimizationResult.")
        if not isinstance(order_intents, OrderIntentResult):
            raise TypeError("order_intents must be OrderIntentResult.")
        lineage = decisions.lineage
        if order_intents.lineage != lineage:
            raise ArtifactContractError(
                "Decisions and order intents must have identical lineage."
            )
        if order_intents.optimization_fingerprint != decisions.data_fingerprint:
            raise ArtifactContractError(
                "Order intents were not generated from the supplied decisions."
            )
        if any(
            value.optimization_fingerprint != decisions.data_fingerprint
            for value in order_intents.intents
        ):
            raise ArtifactContractError(
                "An order intent lacks exact optimization lineage."
            )
        if (
            lineage.configuration_fingerprint
            != self.config.configuration_fingerprint
            or lineage.output_schema_fingerprint
            != self.config.output_schema_fingerprint
            or lineage.target_schema_version != self.config.target_schema_version
        ):
            raise ArtifactContractError(
                "Portfolio publication configuration differs from decision lineage."
            )

    @staticmethod
    @contextmanager
    def _lock(lock_path: Path):
        with lock_path.open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class PortfolioArtifactReader:
    """Load one explicit, checksum-verified portfolio generation."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths

    def read(self, reference: ArtifactReference) -> LoadedPortfolioGeneration:
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.PREDICTIONS
        ):
            raise TypeError("reference must identify a prediction-stage artifact.")
        manifest = reference.load(
            Path(self.paths.data_dir),
            verify_partitions=True,
        )
        expected_partitions = {
            PORTFOLIO_DECISION_PAYLOAD,
            PORTFOLIO_ORDER_INTENT_PAYLOAD,
        }
        target_schema_version = str(
            manifest.attributes.get("target_schema_version", "1")
        )
        if target_schema_version not in {"1", "2", "3"}:
            raise ArtifactContractError(
                "Portfolio generation has an unsupported target schema."
            )
        if (
            manifest.attributes.get("artifact_kind")
            != "daily_portfolio_generation"
            or manifest.storage_format != "joblib"
            or manifest.format_version != PORTFOLIO_ARTIFACT_FORMAT_VERSION
            or manifest.schema_version
            != {"1": "1", "2": "2", "3": "3"}[target_schema_version]
            or {value.relative_path for value in manifest.partitions}
            != expected_partitions
        ):
            raise ArtifactContractError(
                "Reference is not a supported portfolio generation."
            )
        manifest_path = reference.resolve(Path(self.paths.data_dir))
        expected_date = str(manifest.attributes.get("selected_trading_date", ""))
        if (
            manifest_path.name != "manifest.json"
            or manifest_path.parent.name != reference.artifact_id
            or manifest_path.parent.parent.name != expected_date
            or manifest_path.parent.parent.parent.name != "portfolio"
        ):
            raise ArtifactContractError(
                "Portfolio generation is not stored under its date and artifact ID."
            )
        optimization = joblib.load(
            manifest_path.parent / PORTFOLIO_DECISION_PAYLOAD
        )
        order_intents = joblib.load(
            manifest_path.parent / PORTFOLIO_ORDER_INTENT_PAYLOAD
        )
        if not isinstance(optimization, PortfolioOptimizationResult) or not isinstance(
            order_intents,
            OrderIntentResult,
        ):
            raise ArtifactContractError(
                "Portfolio generation payload types are invalid."
            )
        attributes = manifest.attributes
        if (
            optimization.data_fingerprint
            != attributes.get("optimization_fingerprint")
            or order_intents.data_fingerprint
            != attributes.get("order_intent_fingerprint")
            or order_intents.optimization_fingerprint
            != optimization.data_fingerprint
            or order_intents.lineage != optimization.lineage
            or fingerprint(
                {
                    "optimization": optimization.data_fingerprint,
                    "order_intents": order_intents.data_fingerprint,
                }
            )
            != manifest.data_fingerprint
            or len(optimization.allocations)
            != attributes.get("allocation_count")
            or len(order_intents.intents)
            != attributes.get("order_intent_count")
            or len(optimization.selected_symbols)
            != attributes.get("selected_count")
            or manifest.rows
            != len(optimization.allocations) + len(order_intents.intents)
            or any(
                value.optimization_fingerprint != optimization.data_fingerprint
                for value in order_intents.intents
            )
        ):
            raise ArtifactContractError(
                "Portfolio payload identity or row counts differ from the manifest."
            )
        self._validate_lineage(optimization, manifest)
        return LoadedPortfolioGeneration(
            reference=reference,
            optimization=optimization,
            order_intents=order_intents,
            manifest=manifest,
        )

    @staticmethod
    def _validate_lineage(
        optimization: PortfolioOptimizationResult,
        manifest: ArtifactManifest,
    ) -> None:
        lineage = optimization.lineage
        lineage_target_schema_version = getattr(
            lineage,
            "target_schema_version",
            "1",
        )
        expected: dict[str, object] = {
            "selected_trading_date": lineage.trading_date.date().isoformat(),
            "prediction_artifact_id": lineage.prediction_reference.artifact_id,
            "prediction_data_fingerprint": lineage.prediction_data_fingerprint,
            "champion_bundle_id": lineage.champion_bundle_id,
            "champion_generation": lineage.champion_generation,
            "champion_event_id": lineage.champion_event_id,
            "feature_artifact_id": lineage.feature_reference.artifact_id,
            "feature_data_fingerprint": lineage.feature_data_fingerprint,
            "holdings_snapshot_id": lineage.holdings_snapshot_id,
            "holdings_data_fingerprint": lineage.holdings_data_fingerprint,
            "requested_position_count": lineage.requested_position_count,
            "portfolio_configuration_fingerprint": (
                lineage.configuration_fingerprint
            ),
            "portfolio_output_schema_fingerprint": (
                lineage.output_schema_fingerprint
            ),
        }
        if any(manifest.attributes.get(name) != value for name, value in expected.items()):
            raise ArtifactContractError(
                "Portfolio manifest lineage differs from its decision payload."
            )
        if str(manifest.attributes.get("target_schema_version", "1")) != (
            lineage_target_schema_version
        ):
            raise ArtifactContractError(
                "Portfolio manifest target schema differs from its decision payload."
            )
        if (
            manifest.configuration_fingerprint
            != lineage.configuration_fingerprint
            or set(manifest.source_artifacts)
            != {lineage.prediction_reference, lineage.feature_reference}
            or manifest.attributes.get("covariance_fingerprint")
            != optimization.covariance_fingerprint
            or manifest.attributes.get("solver") != optimization.solver
            or manifest.attributes.get("solver_fallback_used")
            != optimization.fallback_used
        ):
            raise ArtifactContractError(
                "Portfolio manifest metadata or source lineage is inconsistent."
            )


PortfolioDecisionArtifactWriter = PortfolioArtifactWriter


__all__ = [
    "LoadedPortfolioGeneration",
    "PORTFOLIO_ARTIFACT_FORMAT_VERSION",
    "PORTFOLIO_DECISION_PAYLOAD",
    "PORTFOLIO_ORDER_INTENT_PAYLOAD",
    "PortfolioArtifactReader",
    "PortfolioArtifactWriter",
    "PortfolioDecisionArtifactWriter",
]
