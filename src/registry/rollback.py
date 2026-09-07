"""Atomic rollback of an explicit champion to a prior promoted bundle."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Protocol

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.exceptions import ArtifactContractError, RegistryError

from .champion import _ChampionPointerStore, _ChampionResolver, _assert_expected_champion
from .contracts import (
    ChampionReference,
    ProductionModelBundleReference,
    PromotionEvent,
    RollbackEvent,
)
from .reader import (
    LoadedRegistryEvent,
    ProductionBundleReaderContract,
    RegistryReader,
)
from .writer import RegistryEventWriter


class RollbackError(RegistryError):
    """Raised when a requested champion rollback cannot be completed safely."""


class RollbackAlreadyCurrentBundleError(RollbackError):
    """Raised when the requested rollback destination is already champion."""


class RollbackIncompatibleBundleError(RollbackError):
    """Raised when the historic bundle lacks the current model-family contract."""


class RollbackNotPreviouslyPromotedError(RollbackError):
    """Raised when the requested bundle is absent from champion promotion history."""


class _EventWriter(Protocol):
    def write(
        self,
        event: RollbackEvent,
        *,
        code_version: str,
    ) -> ArtifactReference: ...


class _HistoryReader(_ChampionResolver, Protocol):
    def read_event(self, reference: ArtifactReference) -> LoadedRegistryEvent: ...


class RollbackManager:
    """Restore a checksum-valid, compatible bundle that was promoted before.

    A rollback writes a new immutable event and a new champion generation. It
    never mutates or deletes the original model bundle or promotion history.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        registry_reader: _HistoryReader | None = None,
        bundle_reader: ProductionBundleReaderContract | None = None,
        event_writer: _EventWriter | None = None,
        clock: Callable[[], datetime] | None = None,
        replace_file: Callable[[Path, Path], None] | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        concrete_reader = registry_reader or RegistryReader(paths)
        self.registry_reader = concrete_reader
        self.bundle_reader = bundle_reader or concrete_reader.bundle_reader
        self.event_writer = event_writer or RegistryEventWriter(
            paths,
            bundle_reader=self.bundle_reader,
            champion_resolver=concrete_reader,
        )
        self._pointers = _ChampionPointerStore(
            paths,
            concrete_reader,
            clock=clock,
            replace_file=replace_file,
        )
        self.root = self._pointers.root
        self.pointer_path = self._pointers.pointer_path

    def read_current(self) -> ChampionReference | None:
        """Read and fully verify the explicit current champion, if present."""
        return self._pointers.read_current()

    def rollback(
        self,
        restored_bundle: ProductionModelBundleReference,
        *,
        expected_champion: ChampionReference,
        operator: str,
        reason: str,
        code_version: str,
    ) -> ChampionReference:
        """Atomically restore one previously promoted compatible bundle."""
        self._validate_request(
            restored_bundle,
            expected_champion=expected_champion,
            operator=operator,
            reason=reason,
            code_version=code_version,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        with self._pointers.registry_lock():
            current = self._pointers.read_current_unlocked()
            _assert_expected_champion(current, expected_champion)
            if current is None:
                raise RollbackError("Rollback requires an existing current champion.")
            if restored_bundle == current.bundle_reference:
                raise RollbackAlreadyCurrentBundleError(
                    "Rollback destination is already the current champion."
                )

            loaded = self.bundle_reader.read(restored_bundle)
            if not loaded.validation.valid or loaded.reference != restored_bundle:
                raise ArtifactContractError(
                    "Rollback bundle failed complete registry validation."
                )
            self._validate_compatible(current, restored_bundle)
            self._require_previously_promoted(current, restored_bundle)

            occurred_at = self._pointers.utc_now()
            event = RollbackEvent(
                current_champion=current,
                restored_bundle=restored_bundle,
                operator=operator,
                reason=reason,
                occurred_at_utc=occurred_at,
            )
            event_reference = self.event_writer.write(event, code_version=code_version)
            champion = ChampionReference(
                bundle_reference=restored_bundle,
                event_reference=event_reference,
                generation=current.generation + 1,
                activated_at_utc=occurred_at,
            )
            self._pointers.replace_pointer_unlocked(champion)

            verified = self._pointers.read_current_unlocked()
            if verified != champion:
                raise ArtifactContractError(
                    "Champion pointer differs after atomic rollback publication."
                )
            resolved = self.registry_reader.resolve_champion(verified)
            if (
                getattr(resolved, "champion", None) != champion
                or getattr(getattr(resolved, "bundle", None), "reference", None)
                != restored_bundle
            ):
                raise ArtifactContractError(
                    "Restored bundle did not verify through the rollback pointer."
                )
            return verified

    @staticmethod
    def _validate_request(
        restored_bundle: ProductionModelBundleReference,
        *,
        expected_champion: ChampionReference,
        operator: str,
        reason: str,
        code_version: str,
    ) -> None:
        if not isinstance(restored_bundle, ProductionModelBundleReference):
            raise TypeError("restored_bundle must be ProductionModelBundleReference.")
        if not isinstance(expected_champion, ChampionReference):
            raise TypeError("expected_champion must be ChampionReference.")
        for value, name in (
            (operator, "operator"),
            (reason, "reason"),
            (code_version, "code_version"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")

    @staticmethod
    def _validate_compatible(
        current: ChampionReference,
        restored: ProductionModelBundleReference,
    ) -> None:
        if current.bundle_reference.key.required_model_keys != restored.key.required_model_keys:
            raise RollbackIncompatibleBundleError(
                "Rollback bundle does not provide the current family, target, and "
                "horizon model coverage."
            )

    def _require_previously_promoted(
        self,
        current: ChampionReference,
        restored: ProductionModelBundleReference,
    ) -> None:
        cursor: ChampionReference | None = current
        seen: set[str] = set()
        while cursor is not None:
            if cursor.data_fingerprint in seen:
                raise ArtifactContractError("Champion history contains a cycle.")
            seen.add(cursor.data_fingerprint)
            loaded_event = self.registry_reader.read_event(cursor.event_reference)
            event = loaded_event.event
            if isinstance(event, PromotionEvent):
                if event.decision.bundle_reference == restored:
                    return
                cursor = event.previous_champion
            else:
                cursor = event.current_champion
        raise RollbackNotPreviouslyPromotedError(
            "Rollback destination is not a previously promoted bundle."
        )


__all__ = [
    "RollbackAlreadyCurrentBundleError",
    "RollbackError",
    "RollbackIncompatibleBundleError",
    "RollbackManager",
    "RollbackNotPreviouslyPromotedError",
]
