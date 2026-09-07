"""Atomic compare-and-swap promotion of production model champions."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, TYPE_CHECKING, cast

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, RegistryError

from ._codec import decode_champion_reference, encode_champion_reference
from .acceptance import (
    ProductionCandidateAcceptanceGate,
    ProductionCandidateAcceptanceResult,
)
from .contracts import (
    ChampionReference,
    ProductionModelBundleReference,
    PromotionEvent,
    RegistryDecisionStatus,
)
from .reader import ProductionBundleReaderContract, RegistryReader
from .writer import RegistryEventWriter

if TYPE_CHECKING:
    from .reader import ResolvedChampion


CHAMPION_POINTER_FORMAT_VERSION = "1"
CHAMPION_POINTER_NAME = "CHAMPION.json"
REGISTRY_LOCK_NAME = ".registry.lock"


class ChampionPromotionError(RegistryError):
    """Raised when a candidate cannot safely become the registry champion."""


class ChampionCompareAndSwapError(ChampionPromotionError):
    """Raised when the current champion differs from the caller's expectation."""


class CandidatePromotionRejectedError(ChampionPromotionError):
    """Raised when the candidate fails the production acceptance gates."""


class _AcceptanceGate(Protocol):
    def evaluate(
        self,
        reference: ProductionModelBundleReference,
        *,
        operator: str,
    ) -> ProductionCandidateAcceptanceResult: ...


class _EventWriter(Protocol):
    def write(
        self,
        event: PromotionEvent,
        *,
        code_version: str,
    ) -> ArtifactReference: ...


class _ChampionResolver(Protocol):
    bundle_reader: ProductionBundleReaderContract

    def resolve_champion(self, champion: ChampionReference) -> object: ...


def _assert_expected_champion(
    current: ChampionReference | None,
    expected: ChampionReference | None,
) -> None:
    if current != expected:
        observed = current.data_fingerprint if current is not None else "none"
        requested = expected.data_fingerprint if expected is not None else "none"
        raise ChampionCompareAndSwapError(
            "Champion compare-and-swap failed: "
            f"expected {requested}, observed {observed}."
        )


class _ChampionPointerStore:
    """Locked, checksum-verifying storage for the sole mutable registry pointer."""

    def __init__(
        self,
        paths: Paths,
        registry_reader: _ChampionResolver,
        *,
        clock: Callable[[], datetime] | None = None,
        replace_file: Callable[[Path, Path], None] | None = None,
    ) -> None:
        model_data_dir = paths.model_data_dir
        if model_data_dir is None:
            raise ArtifactContractError("Paths must define model_data_dir.")
        self.root = model_data_dir / "registry"
        self.pointer_path = self.root / CHAMPION_POINTER_NAME
        self.lock_path = self.root / REGISTRY_LOCK_NAME
        self.registry_reader = registry_reader
        self._clock = clock or (lambda: datetime.now(tz=UTC))
        self._replace_file = replace_file or os.replace

    def read_current(self) -> ChampionReference | None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.registry_lock():
            return self.read_current_unlocked()

    def read_current_unlocked(self) -> ChampionReference | None:
        current = self._read_current_and_resolved_unlocked()
        return None if current is None else current[0]

    def read_resolved_current(self) -> tuple[ChampionReference, object] | None:
        """Read and resolve the pointer once while holding the registry lock."""
        self.root.mkdir(parents=True, exist_ok=True)
        with self.registry_lock():
            return self._read_current_and_resolved_unlocked()

    def _read_current_and_resolved_unlocked(
        self,
    ) -> tuple[ChampionReference, object] | None:
        if not self.pointer_path.exists():
            return None
        if not self.pointer_path.is_file():
            raise ArtifactContractError("CHAMPION.json is not a regular file.")
        try:
            raw = json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Champion pointer is invalid JSON.") from error
        if not isinstance(raw, dict) or set(raw) != {
            "format_version",
            "champion",
            "pointer_fingerprint",
        }:
            raise ArtifactContractError("Champion pointer schema is invalid.")
        if raw["format_version"] != CHAMPION_POINTER_FORMAT_VERSION:
            raise ArtifactContractError("Champion pointer format is unsupported.")
        champion = decode_champion_reference(raw["champion"])
        if raw["pointer_fingerprint"] != self.pointer_fingerprint(champion):
            raise ArtifactContractError("Champion pointer fingerprint is invalid.")
        resolved = self.registry_reader.resolve_champion(champion)
        if getattr(resolved, "champion", None) != champion:
            raise ArtifactContractError(
                "Resolved champion differs from the mutable pointer."
            )
        return champion, resolved

    def replace_pointer_unlocked(self, champion: ChampionReference) -> None:
        payload = {
            "format_version": CHAMPION_POINTER_FORMAT_VERSION,
            "champion": encode_champion_reference(champion),
            "pointer_fingerprint": self.pointer_fingerprint(champion),
        }
        encoded = (
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".CHAMPION-",
            suffix=".tmp",
            dir=self.root,
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            self._fsync_directory(self.root)
            self._replace_file(temporary, self.pointer_path)
            self._fsync_directory(self.root)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def pointer_fingerprint(champion: ChampionReference) -> str:
        return fingerprint(
            {
                "format_version": CHAMPION_POINTER_FORMAT_VERSION,
                "champion": champion.data_fingerprint,
            }
        )

    def utc_now(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime.")
        return value.astimezone(UTC)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @contextmanager
    def registry_lock(self):
        with self.lock_path.open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class ChampionPromoter:
    """Promote an explicit candidate using a locked atomic pointer swap.

    Immutable bundles and promotion events remain the source of truth. The only
    mutable registry object is ``CHAMPION.json``; callers must supply the exact
    champion they observed (or ``None`` for an empty registry), preventing a
    stale operator or process from overwriting a newer promotion.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        registry_reader: _ChampionResolver | None = None,
        bundle_reader: ProductionBundleReaderContract | None = None,
        acceptance_gate: _AcceptanceGate | None = None,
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
        self.acceptance_gate = acceptance_gate or ProductionCandidateAcceptanceGate(
            paths=paths,
            bundle_reader=self.bundle_reader,
        )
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
        self.lock_path = self._pointers.lock_path

    def read_current(self) -> ChampionReference | None:
        """Read and fully verify the explicit current champion, if one exists."""
        return self._pointers.read_current()

    def promote(
        self,
        candidate: ProductionModelBundleReference,
        *,
        expected_champion: ChampionReference | None,
        operator: str,
        reason: str,
        code_version: str,
    ) -> ChampionReference:
        """Validate and atomically promote ``candidate``.

        ``expected_champion`` is a mandatory compare-and-swap operand. Pass
        ``None`` only when the caller expects an empty registry.
        """
        self._validate_request(
            candidate,
            expected_champion=expected_champion,
            operator=operator,
            reason=reason,
            code_version=code_version,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        with self._pointers.registry_lock():
            current = self._pointers.read_current_unlocked()
            self._assert_expected(current, expected_champion)
            if current is not None and current.bundle_reference == candidate:
                raise ChampionPromotionError(
                    "The requested candidate is already the current champion."
                )

            loaded = self.bundle_reader.read(candidate)
            if not loaded.validation.valid or loaded.reference != candidate:
                raise ArtifactContractError(
                    "Candidate bundle failed complete registry validation."
                )
            acceptance = self.acceptance_gate.evaluate(candidate, operator=operator)
            if (
                acceptance.bundle_reference != candidate
                or acceptance.decision.bundle_reference != candidate
            ):
                raise ArtifactContractError(
                    "Candidate acceptance result identifies another bundle."
                )
            if acceptance.decision.status is not RegistryDecisionStatus.APPROVED:
                details = "; ".join(acceptance.decision.failures)
                raise CandidatePromotionRejectedError(
                    f"Candidate failed production acceptance gates: {details}"
                )

            occurred_at = self._pointers.utc_now()
            if acceptance.decision.decided_at_utc > occurred_at:
                raise ArtifactContractError(
                    "Promotion decision timestamp is later than the registry clock."
                )
            event = PromotionEvent(
                decision=acceptance.decision,
                previous_champion=current,
                operator=operator,
                reason=reason,
                occurred_at_utc=occurred_at,
            )
            event_reference = self.event_writer.write(
                event,
                code_version=code_version,
            )
            champion = ChampionReference(
                bundle_reference=candidate,
                event_reference=event_reference,
                generation=1 if current is None else current.generation + 1,
                activated_at_utc=occurred_at,
            )
            self._pointers.replace_pointer_unlocked(champion)

            verified = self._pointers.read_current_unlocked()
            if verified != champion:
                raise ArtifactContractError(
                    "Champion pointer differs after atomic publication."
                )
            return verified

    @staticmethod
    def _validate_request(
        candidate: ProductionModelBundleReference,
        *,
        expected_champion: ChampionReference | None,
        operator: str,
        reason: str,
        code_version: str,
    ) -> None:
        if not isinstance(candidate, ProductionModelBundleReference):
            raise TypeError("candidate must be ProductionModelBundleReference.")
        if expected_champion is not None and not isinstance(
            expected_champion, ChampionReference
        ):
            raise TypeError("expected_champion must be ChampionReference or None.")
        for value, name in (
            (operator, "operator"),
            (reason, "reason"),
            (code_version, "code_version"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")

    @staticmethod
    def _assert_expected(
        current: ChampionReference | None,
        expected: ChampionReference | None,
    ) -> None:
        _assert_expected_champion(current, expected)


class ChampionPointerReader:
    """Read and pin the sole mutable champion pointer for inference.

    The pointer is read under the registry lock and immediately resolved to its
    immutable event and bundle chain.  Callers retain that resolved snapshot for
    the whole operation and never consult ``CHAMPION.json`` again mid-run.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        registry_reader: _ChampionResolver | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        concrete_reader = registry_reader or RegistryReader(paths)
        self.registry_reader = concrete_reader
        self._pointers = _ChampionPointerStore(paths, concrete_reader)

    def pin(self) -> ResolvedChampion:
        """Return one fully resolved champion snapshot or fail closed."""
        current = self._pointers.read_resolved_current()
        if current is None:
            raise ArtifactContractError("No production champion is activated.")
        champion, resolved = current
        if (
            getattr(resolved, "champion", None) != champion
            or getattr(getattr(resolved, "bundle", None), "reference", None)
            != champion.bundle_reference
        ):
            raise ArtifactContractError(
                "Resolved champion snapshot differs from CHAMPION.json."
            )
        return cast("ResolvedChampion", resolved)


__all__ = [
    "CHAMPION_POINTER_FORMAT_VERSION",
    "CHAMPION_POINTER_NAME",
    "REGISTRY_LOCK_NAME",
    "CandidatePromotionRejectedError",
    "ChampionCompareAndSwapError",
    "ChampionPointerReader",
    "ChampionPromoter",
    "ChampionPromotionError",
]
