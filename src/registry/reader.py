"""Checksum-verifying explicit reader for immutable production candidates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from config.paths import DEFAULT_PATHS, Paths
from src.backtest import BacktestArtifactReader
from src.core.artifacts import ArtifactManifest, ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.evaluation import AcceptanceStatus, EvaluationArtifactReader

from src.refit import ProductionModelArtifactReader
from ._codec import RegistryEvent, decode_bundle, decode_registry_event
from .contracts import (
    BundleValidationReport,
    ChampionReference,
    ProductionModelBundle,
    ProductionModelBundleReference,
    PromotionEvent,
    RollbackEvent,
)


BUNDLE_ARTIFACT_SCHEMA_VERSION = "2"
BUNDLE_ARTIFACT_FORMAT_VERSION = "1"
BUNDLE_PAYLOAD = "bundle.json"
REGISTRY_EVENT_SCHEMA_VERSION = "1"
REGISTRY_EVENT_FORMAT_VERSION = "1"
REGISTRY_EVENT_PAYLOAD = "event.json"


class BundleSourceValidator(Protocol):
    """Boundary for verifying every immutable source referenced by a bundle."""

    def validate(self, bundle: ProductionModelBundle) -> None: ...


class CandidateBundleSourceValidator:
    """Perform full checksum, semantic, and reload validation of candidate inputs."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.model_reader = ProductionModelArtifactReader(paths)
        self.evaluation_reader = EvaluationArtifactReader(paths)
        self.backtest_reader = BacktestArtifactReader(paths)

    def validate(self, bundle: ProductionModelBundle) -> None:
        if not isinstance(bundle, ProductionModelBundle):
            raise TypeError("bundle must be ProductionModelBundle.")
        data_root = Path(self.paths.data_dir)
        for source in bundle.source_artifacts:
            source.load(data_root, verify_partitions=True)
        target_manifest = bundle.target_reference.load(
            data_root,
            verify_partitions=True,
        )
        if (
            target_manifest.dataset_id != bundle.key.refit_key.target_dataset_id
            or target_manifest.data_fingerprint
            != bundle.target_reference.data_fingerprint
        ):
            raise ArtifactContractError("Candidate target lineage is inconsistent.")
        schemas = {value.key: value for value in bundle.feature_schemas}
        for expected in bundle.model_references:
            loaded = self.model_reader.read(expected)
            schema = schemas[expected.key]
            manifest_schema = tuple(
                (column.name, column.dtype) for column in loaded.manifest.columns
            )
            if loaded.reference != expected or manifest_schema != tuple(
                zip(
                    schema.feature_columns,
                    schema.feature_dtypes,
                    strict=True,
                )
            ):
                raise ArtifactContractError(
                    "A production model did not reload with its exact reference "
                    "and frozen dtype schema."
                )
        evaluation = self.evaluation_reader.read(bundle.evaluation_reference)
        if (
            bundle.evaluation_reference.acceptance_status is not AcceptanceStatus.PASS
            or evaluation.reference != bundle.evaluation_reference
        ):
            raise ArtifactContractError("Candidate evaluation is not accepted.")
        for expected in bundle.backtest_references:
            loaded = self.backtest_reader.read(expected)
            if loaded.reference != expected:
                raise ArtifactContractError(
                    "A candidate backtest did not reload to its exact reference."
                )


@dataclass(frozen=True, slots=True)
class LoadedProductionModelBundle:
    """Reconstructed candidate, manifest, and successful integrity report."""

    reference: ProductionModelBundleReference
    bundle: ProductionModelBundle
    manifest: ArtifactManifest
    validation: BundleValidationReport

    def __post_init__(self) -> None:
        if self.bundle.key != self.reference.key:
            raise ArtifactContractError(
                "Loaded candidate key differs from its reference."
            )
        if self.bundle.data_fingerprint != self.reference.bundle_fingerprint:
            raise ArtifactContractError(
                "Loaded candidate fingerprint differs from its reference."
            )
        if not self.validation.valid:
            raise ArtifactContractError("Loaded candidate failed integrity validation.")


class ProductionBundleReaderContract(Protocol):
    """Structural reader used by explicit event/champion resolution."""

    def read(
        self,
        reference: ProductionModelBundleReference,
    ) -> LoadedProductionModelBundle: ...


class ProductionModelBundleReader:
    """Load only a caller-supplied candidate reference; never resolve LATEST."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        source_validator: BundleSourceValidator | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.model_data_dir) / "registry" / "bundles"
        self.source_validator = source_validator or CandidateBundleSourceValidator(
            paths
        )

    def read(
        self,
        reference: ProductionModelBundleReference,
    ) -> LoadedProductionModelBundle:
        """Verify one explicit immutable bundle and all of its source artifacts."""
        if not isinstance(reference, ProductionModelBundleReference):
            raise TypeError("reference must be ProductionModelBundleReference.")
        data_root = Path(self.paths.data_dir)
        manifest = reference.reference.load(data_root, verify_partitions=True)
        expected_manifest = (
            self.root / reference.key.name / manifest.artifact_id / "manifest.json"
        )
        if (
            reference.reference.resolve(data_root) != expected_manifest
            or manifest.stage is not ArtifactStage.MODELS
            or manifest.name != reference.key.artifact_name
            or manifest.schema_version != BUNDLE_ARTIFACT_SCHEMA_VERSION
            or manifest.storage_format != "json"
            or manifest.format_version != BUNDLE_ARTIFACT_FORMAT_VERSION
            or {value.relative_path for value in manifest.partitions}
            != {BUNDLE_PAYLOAD}
            or manifest.rows != 1
            or manifest.attributes.get("artifact_kind") != "production_model_bundle"
            or manifest.attributes.get("bundle_key_fingerprint")
            != reference.key.data_fingerprint
            or manifest.attributes.get("bundle_fingerprint")
            != reference.bundle_fingerprint
            or manifest.attributes.get("refit_fingerprint")
            != reference.key.refit_key.data_fingerprint
        ):
            raise ArtifactContractError(
                "Reference is not a supported production candidate bundle."
            )
        payload_path = manifest.partitions[0].resolve(expected_manifest.parent)
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                "Candidate bundle payload is invalid."
            ) from error
        bundle = decode_bundle(payload)
        if (
            bundle.key != reference.key
            or bundle.data_fingerprint != reference.bundle_fingerprint
            or manifest.data_fingerprint != bundle.data_fingerprint
            or manifest.configuration_fingerprint != bundle.configuration_fingerprint
            or manifest.code_version != bundle.code_version
            or manifest.source_artifacts != bundle.source_artifacts
            or manifest.attributes.get("model_count") != len(bundle.model_references)
            or manifest.attributes.get("horizon_count") != len(bundle.key.horizons)
            or manifest.attributes.get("target_dataset_id")
            != bundle.target_reference.dataset_id
            or manifest.attributes.get("target_data_fingerprint")
            != bundle.target_reference.data_fingerprint
            or manifest.attributes.get("evaluation_artifact_id")
            != bundle.evaluation_reference.reference.artifact_id
            or manifest.attributes.get("evaluation_fingerprint")
            != bundle.evaluation_reference.evaluation_fingerprint
            or manifest.attributes.get("backtest_count")
            != len(bundle.backtest_references)
        ):
            raise ArtifactContractError(
                "Candidate bundle payload, manifest, and reference are disconnected."
            )
        self.source_validator.validate(bundle)
        validation = BundleValidationReport(
            bundle_reference=reference,
            coverage=bundle.coverage,
            checksums_verified=True,
            lineage_verified=True,
            models_reloadable=True,
            feature_schemas_verified=True,
            evaluation_accepted=True,
            backtests_verified=True,
        )
        return LoadedProductionModelBundle(reference, bundle, manifest, validation)


@dataclass(frozen=True, slots=True)
class LoadedRegistryEvent:
    """Checksum-verified immutable promotion or rollback event."""

    reference: ArtifactReference
    event: RegistryEvent
    manifest: ArtifactManifest

    def __post_init__(self) -> None:
        event_type = (
            "promotion" if isinstance(self.event, PromotionEvent) else "rollback"
        )
        if (
            self.reference.stage is not ArtifactStage.MODELS
            or self.reference.name
            != f"registry_event:{event_type}:{self.event.data_fingerprint[:12]}"
            or self.manifest.data_fingerprint != self.event.data_fingerprint
        ):
            raise ArtifactContractError(
                "Loaded registry event identity is inconsistent."
            )


@dataclass(frozen=True, slots=True)
class ResolvedChampion:
    """An explicit champion pointer resolved to its event and complete bundle."""

    champion: ChampionReference
    event: LoadedRegistryEvent
    bundle: LoadedProductionModelBundle

    def __post_init__(self) -> None:
        if self.event.reference != self.champion.event_reference:
            raise ArtifactContractError("Champion event differs from its pointer.")
        if self.bundle.reference != self.champion.bundle_reference:
            raise ArtifactContractError("Champion bundle differs from its pointer.")
        if not self.bundle.validation.valid:
            raise ArtifactContractError("Champion bundle failed complete validation.")


class RegistryReader:
    """Resolve only explicit event and champion references; never an implicit latest."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        bundle_reader: ProductionBundleReaderContract | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.model_data_dir) / "registry"
        self.bundle_reader = bundle_reader or ProductionModelBundleReader(paths)

    def read_event(self, reference: ArtifactReference) -> LoadedRegistryEvent:
        """Read one explicit immutable event and verify its complete source chain."""
        return self._read_event(reference, frozenset())

    def resolve_champion(self, champion: ChampionReference) -> ResolvedChampion:
        """Resolve an explicit champion through its event to every production model."""
        if not isinstance(champion, ChampionReference):
            raise TypeError("champion must be ChampionReference.")
        return self._resolve_champion(champion, frozenset())

    def _read_event(
        self,
        reference: ArtifactReference,
        seen: frozenset[str],
    ) -> LoadedRegistryEvent:
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.MODELS
            or not reference.name.startswith("registry_event:")
        ):
            raise ArtifactContractError(
                "An explicit model-registry event reference is required."
            )
        if reference.artifact_id in seen:
            raise ArtifactContractError("Registry event history contains a cycle.")
        next_seen = seen | {reference.artifact_id}
        data_root = Path(self.paths.data_dir)
        manifest = reference.load(data_root, verify_partitions=True)
        event_type = manifest.attributes.get("event_type")
        event_fingerprint = manifest.attributes.get("event_fingerprint")
        if event_type not in {"promotion", "rollback"} or not isinstance(
            event_fingerprint, str
        ):
            raise ArtifactContractError("Registry event manifest metadata is invalid.")
        expected_manifest = (
            self.root
            / "events"
            / event_type
            / event_fingerprint
            / manifest.artifact_id
            / "manifest.json"
        )
        if (
            reference.resolve(data_root) != expected_manifest
            or manifest.stage is not ArtifactStage.MODELS
            or manifest.name != f"registry_event:{event_type}:{event_fingerprint[:12]}"
            or manifest.schema_version != REGISTRY_EVENT_SCHEMA_VERSION
            or manifest.storage_format != "json"
            or manifest.format_version != REGISTRY_EVENT_FORMAT_VERSION
            or manifest.rows != 1
            or {value.relative_path for value in manifest.partitions}
            != {REGISTRY_EVENT_PAYLOAD}
            or manifest.attributes.get("artifact_kind") != "model_registry_event"
            or manifest.data_fingerprint != event_fingerprint
        ):
            raise ArtifactContractError("Reference is not a canonical registry event.")
        payload_path = manifest.partitions[0].resolve(expected_manifest.parent)
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Registry event payload is invalid.") from error
        event = decode_registry_event(payload)
        observed_type = "promotion" if isinstance(event, PromotionEvent) else "rollback"
        target = (
            event.decision.bundle_reference
            if isinstance(event, PromotionEvent)
            else event.restored_bundle
        )
        if (
            observed_type != event_type
            or event.data_fingerprint != event_fingerprint
            or manifest.configuration_fingerprint
            != target.key.refit_key.configuration_fingerprint
            or manifest.attributes.get("target_bundle_artifact_id")
            != target.reference.artifact_id
            or manifest.attributes.get("target_bundle_fingerprint")
            != target.bundle_fingerprint
            or manifest.source_artifacts != self._event_sources(event)
        ):
            raise ArtifactContractError(
                "Registry event payload, source lineage, and manifest differ."
            )
        self.bundle_reader.read(target)
        if isinstance(event, PromotionEvent) and event.previous_champion is not None:
            self._resolve_champion(event.previous_champion, next_seen)
        elif isinstance(event, RollbackEvent):
            self._resolve_champion(event.current_champion, next_seen)
        return LoadedRegistryEvent(reference, event, manifest)

    def _resolve_champion(
        self,
        champion: ChampionReference,
        seen: frozenset[str],
    ) -> ResolvedChampion:
        loaded_event = self._read_event(champion.event_reference, seen)
        event = loaded_event.event
        if isinstance(event, PromotionEvent):
            target = event.decision.bundle_reference
            expected_generation = (
                1
                if event.previous_champion is None
                else event.previous_champion.generation + 1
            )
        else:
            target = event.restored_bundle
            expected_generation = event.current_champion.generation + 1
        if (
            champion.bundle_reference != target
            or champion.generation != expected_generation
            or champion.activated_at_utc != event.occurred_at_utc
        ):
            raise ArtifactContractError(
                "Champion pointer disagrees with its immutable registry event."
            )
        bundle = self.bundle_reader.read(champion.bundle_reference)
        return ResolvedChampion(champion, loaded_event, bundle)

    @staticmethod
    def _event_sources(event: RegistryEvent) -> tuple[ArtifactReference, ...]:
        if isinstance(event, PromotionEvent):
            values = [event.decision.bundle_reference.reference]
            if event.previous_champion is not None:
                values.extend(
                    (
                        event.previous_champion.bundle_reference.reference,
                        event.previous_champion.event_reference,
                    )
                )
        else:
            values = [
                event.current_champion.bundle_reference.reference,
                event.current_champion.event_reference,
                event.restored_bundle.reference,
            ]
        by_id: dict[str, ArtifactReference] = {}
        for value in values:
            existing = by_id.setdefault(value.artifact_id, value)
            if existing != value:
                raise ArtifactContractError(
                    "Registry event contains conflicting source references."
                )
        return tuple(sorted(by_id.values(), key=lambda value: value.artifact_id))


__all__ = [
    "BUNDLE_ARTIFACT_FORMAT_VERSION",
    "BUNDLE_ARTIFACT_SCHEMA_VERSION",
    "BUNDLE_PAYLOAD",
    "REGISTRY_EVENT_FORMAT_VERSION",
    "REGISTRY_EVENT_PAYLOAD",
    "REGISTRY_EVENT_SCHEMA_VERSION",
    "BundleSourceValidator",
    "CandidateBundleSourceValidator",
    "LoadedProductionModelBundle",
    "LoadedRegistryEvent",
    "ProductionModelBundleReader",
    "ProductionBundleReaderContract",
    "RegistryReader",
    "ResolvedChampion",
]
