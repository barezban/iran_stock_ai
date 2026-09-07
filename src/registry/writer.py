"""Atomic immutable persistence for production candidate bundles."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import (
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.exceptions import ArtifactContractError

from ._codec import encode_bundle
from ._codec import RegistryEvent, encode_registry_event
from .contracts import (
    ChampionReference,
    ProductionModelBundle,
    ProductionModelBundleReference,
    PromotionEvent,
    RollbackEvent,
)
from .reader import (
    BUNDLE_ARTIFACT_FORMAT_VERSION,
    BUNDLE_ARTIFACT_SCHEMA_VERSION,
    BUNDLE_PAYLOAD,
    BundleSourceValidator,
    CandidateBundleSourceValidator,
    LoadedProductionModelBundle,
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


class _BundleReader(Protocol):
    def read(
        self,
        reference: ProductionModelBundleReference,
    ) -> LoadedProductionModelBundle: ...


class _ChampionResolver(Protocol):
    def resolve_champion(self, champion: ChampionReference) -> object: ...


@dataclass(frozen=True, slots=True)
class ProductionModelBundleWriteResult:
    """Lightweight publication result with immutable reuse status."""

    reference: ProductionModelBundleReference
    reused: bool

    def __post_init__(self) -> None:
        if not isinstance(self.reference, ProductionModelBundleReference):
            raise TypeError("reference must be ProductionModelBundleReference.")
        if not isinstance(self.reused, bool):
            raise TypeError("reused must be boolean.")


class ProductionModelBundleWriter:
    """Publish a candidate under ``data/models/registry/bundles`` without LATEST."""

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
        self.source_validator = source_validator or CandidateBundleSourceValidator(paths)

    def write(self, bundle: ProductionModelBundle) -> ProductionModelBundleWriteResult:
        """Validate all sources and atomically publish a content-addressed bundle."""
        if not isinstance(bundle, ProductionModelBundle):
            raise TypeError("bundle must be ProductionModelBundle.")
        self.source_validator.validate(bundle)
        key_root = self.root / bundle.key.name
        key_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=key_root))
        try:
            payload_path = temporary / BUNDLE_PAYLOAD
            payload_path.write_text(
                json.dumps(
                    encode_bundle(bundle),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            _fsync_file(payload_path)
            partition = ArtifactPartition(
                relative_path=BUNDLE_PAYLOAD,
                sha256=sha256_file(payload_path),
                size_bytes=payload_path.stat().st_size,
                rows=1,
            )
            manifest = ArtifactManifest.create(
                stage=ArtifactStage.MODELS,
                name=bundle.key.artifact_name,
                schema_version=BUNDLE_ARTIFACT_SCHEMA_VERSION,
                storage_format="json",
                format_version=BUNDLE_ARTIFACT_FORMAT_VERSION,
                producer=type(self).__name__,
                configuration_fingerprint=bundle.configuration_fingerprint,
                data_fingerprint=bundle.data_fingerprint,
                code_version=bundle.code_version,
                source_artifacts=bundle.source_artifacts,
                partitions=(partition,),
                rows=1,
                attributes={
                    "artifact_kind": "production_model_bundle",
                    "bundle_key_fingerprint": bundle.key.data_fingerprint,
                    "bundle_fingerprint": bundle.data_fingerprint,
                    "refit_fingerprint": bundle.key.refit_key.data_fingerprint,
                    "model_count": len(bundle.model_references),
                    "horizon_count": len(bundle.key.horizons),
                    "target_dataset_id": bundle.target_reference.dataset_id,
                    "target_data_fingerprint": bundle.target_reference.data_fingerprint,
                    "evaluation_artifact_id": (
                        bundle.evaluation_reference.reference.artifact_id
                    ),
                    "evaluation_fingerprint": (
                        bundle.evaluation_reference.evaluation_fingerprint
                    ),
                    "backtest_count": len(bundle.backtest_references),
                },
            )
            return self._publish(temporary, key_root, manifest, bundle)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def _publish(
        self,
        temporary: Path,
        key_root: Path,
        manifest: ArtifactManifest,
        bundle: ProductionModelBundle,
    ) -> ProductionModelBundleWriteResult:
        generation = key_root / manifest.artifact_id
        manifest_path = generation / "manifest.json"
        with self._publication_lock(key_root):
            if generation.exists():
                if not manifest_path.is_file():
                    raise ArtifactContractError(
                        "Existing candidate generation is incomplete."
                    )
                existing = ArtifactManifest.from_json(
                    manifest_path.read_text(encoding="utf-8")
                )
                if existing.artifact_id != manifest.artifact_id:
                    raise ArtifactContractError(
                        "Existing candidate generation identity is inconsistent."
                    )
                existing.verify_partitions(generation)
                return ProductionModelBundleWriteResult(
                    self._reference(existing, manifest_path, bundle),
                    True,
                )
            temporary_manifest = temporary / "manifest.json"
            temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
            _fsync_file(temporary_manifest)
            _fsync_directory(temporary)
            os.replace(temporary, generation)
            _fsync_directory(key_root)
        return ProductionModelBundleWriteResult(
            self._reference(manifest, manifest_path, bundle),
            False,
        )

    def _reference(
        self,
        manifest: ArtifactManifest,
        manifest_path: Path,
        bundle: ProductionModelBundle,
    ) -> ProductionModelBundleReference:
        reference = manifest.reference(
            manifest_path=manifest_path.relative_to(
                Path(self.paths.data_dir)
            ).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        )
        return ProductionModelBundleReference(
            key=bundle.key,
            reference=reference,
            bundle_fingerprint=bundle.data_fingerprint,
        )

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


class RegistryEventWriter:
    """Atomically publish immutable promotion and rollback audit events."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        bundle_reader: _BundleReader | None = None,
        champion_resolver: _ChampionResolver | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.model_data_dir) / "registry" / "events"
        if bundle_reader is None:
            from .reader import ProductionModelBundleReader

            bundle_reader = ProductionModelBundleReader(paths)
        self.bundle_reader = bundle_reader
        self.champion_resolver = champion_resolver

    def write(
        self,
        event: RegistryEvent,
        *,
        code_version: str,
    ) -> ArtifactReference:
        """Validate event sources and publish one content-addressed event."""
        if not isinstance(event, (PromotionEvent, RollbackEvent)):
            raise TypeError("event must be PromotionEvent or RollbackEvent.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version must be non-blank.")
        event_type, target_bundle = self._validate_sources(event)
        event_root = self.root / event_type / event.data_fingerprint
        event_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=event_root))
        try:
            payload_path = temporary / "event.json"
            payload_path.write_text(
                json.dumps(
                    encode_registry_event(event),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            _fsync_file(payload_path)
            partition = ArtifactPartition(
                relative_path="event.json",
                sha256=sha256_file(payload_path),
                size_bytes=payload_path.stat().st_size,
                rows=1,
            )
            manifest = ArtifactManifest.create(
                stage=ArtifactStage.MODELS,
                name=f"registry_event:{event_type}:{event.data_fingerprint[:12]}",
                schema_version="1",
                storage_format="json",
                format_version="1",
                producer=type(self).__name__,
                configuration_fingerprint=(
                    target_bundle.key.refit_key.configuration_fingerprint
                ),
                data_fingerprint=event.data_fingerprint,
                code_version=code_version.strip(),
                source_artifacts=self._event_sources(event),
                partitions=(partition,),
                rows=1,
                attributes={
                    "artifact_kind": "model_registry_event",
                    "event_type": event_type,
                    "event_fingerprint": event.data_fingerprint,
                    "target_bundle_artifact_id": (
                        target_bundle.reference.artifact_id
                    ),
                    "target_bundle_fingerprint": (
                        target_bundle.bundle_fingerprint
                    ),
                },
            )
            generation = event_root / manifest.artifact_id
            manifest_path = generation / "manifest.json"
            with ProductionModelBundleWriter._publication_lock(event_root):
                if generation.exists():
                    if not manifest_path.is_file():
                        raise ArtifactContractError(
                            "Existing registry event generation is incomplete."
                        )
                    existing = ArtifactManifest.from_json(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    if existing.artifact_id != manifest.artifact_id:
                        raise ArtifactContractError(
                            "Existing registry event identity is inconsistent."
                        )
                    existing.verify_partitions(generation)
                    return existing.reference(
                        manifest_path=manifest_path.relative_to(
                            Path(self.paths.data_dir)
                        ).as_posix(),
                        manifest_sha256=sha256_file(manifest_path),
                    )
                temporary_manifest = temporary / "manifest.json"
                temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary)
                os.replace(temporary, generation)
                _fsync_directory(event_root)
            return manifest.reference(
                manifest_path=manifest_path.relative_to(
                    Path(self.paths.data_dir)
                ).as_posix(),
                manifest_sha256=sha256_file(manifest_path),
            )
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def _validate_sources(
        self,
        event: RegistryEvent,
    ) -> tuple[str, ProductionModelBundleReference]:
        if isinstance(event, PromotionEvent):
            target = event.decision.bundle_reference
            self.bundle_reader.read(target)
            if event.previous_champion is not None:
                self._resolve_champion(event.previous_champion)
            return "promotion", target
        self._resolve_champion(event.current_champion)
        self.bundle_reader.read(event.restored_bundle)
        return "rollback", event.restored_bundle

    def _resolve_champion(self, champion: ChampionReference) -> None:
        resolver = self.champion_resolver
        if resolver is None:
            from .reader import RegistryReader

            resolver = RegistryReader(self.paths, bundle_reader=self.bundle_reader)
        resolver.resolve_champion(champion)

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
        unique: dict[str, ArtifactReference] = {}
        for value in values:
            existing = unique.setdefault(value.artifact_id, value)
            if existing != value:
                raise ArtifactContractError(
                    "Registry event contains conflicting source references."
                )
        return tuple(sorted(unique.values(), key=lambda value: value.artifact_id))


__all__ = [
    "ProductionModelBundleWriteResult",
    "ProductionModelBundleWriter",
    "RegistryEventWriter",
]
