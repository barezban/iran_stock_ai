"""Validated, content-addressed persistence for per-symbol target sets."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
from pathlib import Path

import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.cache import CacheIdentity, CacheManager, fingerprint
from src.core.exceptions import CacheCorruptionError
from src.core.ohlc_validation import OHLC_COLUMNS

from .configuration import TargetConfig
from .forward_path import ForwardPathCalculator, ForwardPathInput
from .schema import TargetNameSchema
from .validation import TargetSet


# Bump the cache envelope when schema/formula-v3 becomes a generated target
# lineage. Older cache envelopes remain readable only through their historical
# identities and are never reused for a current request.
TARGET_ARTIFACT_VERSION = "4"
TARGET_CACHE_NAMESPACE = "symbol_target_set"


@dataclass(frozen=True, slots=True)
class TargetPersistenceConfig:
    """Cache reuse and refresh policy for per-symbol target artifacts."""

    enabled: bool = True
    refresh_cache: bool = False
    namespace: str = TARGET_CACHE_NAMESPACE
    artifact_version: str = TARGET_ARTIFACT_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be boolean.")
        if not isinstance(self.refresh_cache, bool):
            raise TypeError("refresh_cache must be boolean.")
        for name in ("namespace", "artifact_version"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")
            normalized = value.strip()
            if not normalized:
                raise ValueError(f"{name} cannot be blank.")
            object.__setattr__(self, name, normalized)


@dataclass(frozen=True, slots=True)
class TargetCacheArtifact:
    """Typed payload stored behind CacheManager integrity metadata."""

    dataframe: pd.DataFrame
    symbol: str
    target_config: TargetConfig
    schema_version: str
    cache_identity_digest: str
    target_fingerprint: str
    # None preserves decoding of pre-v4 cache envelopes; newly saved artifacts
    # always persist the explicit formula version.
    relevance_formula_version: str | None = None


class TargetPersistence:
    """Save and reload validated per-symbol targets through CacheManager."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: TargetPersistenceConfig | None = None,
        cache_manager: CacheManager | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.config = config if config is not None else TargetPersistenceConfig()
        if not isinstance(self.config, TargetPersistenceConfig):
            raise TypeError("config must be TargetPersistenceConfig.")
        if cache_manager is not None and not isinstance(cache_manager, CacheManager):
            raise TypeError("cache_manager must be CacheManager when provided.")
        storage_root = Path(self.paths.target_data_dir) / "symbols"
        self.cache_manager = cache_manager or CacheManager(storage_root)

    def identity(
        self,
        data: ForwardPathInput,
        *,
        symbol: str | None,
        target_config: TargetConfig,
    ) -> CacheIdentity:
        """Build the complete identity for one symbol's target artifact."""
        if not isinstance(target_config, TargetConfig):
            raise TypeError("target_config must be a TargetConfig instance.")
        calculator = ForwardPathCalculator(target_config)
        frame, normalized_symbol = calculator.resolve_input(data, symbol)
        calculator.validate_input(frame)
        identity_frame = self._identity_frame(frame, target_config)
        schema = TargetNameSchema(target_config)
        return CacheIdentity.create(
            namespace=self.config.namespace,
            name=normalized_symbol,
            version=self.config.artifact_version,
            input_data=identity_frame,
            config=self._identity_config(
                normalized_symbol,
                target_config,
                schema,
            ),
            code_version=self._implementation_fingerprint(),
        )

    def load(
        self,
        identity: CacheIdentity,
        *,
        symbol: str,
        target_config: TargetConfig,
    ) -> TargetSet:
        """Load, semantically revalidate, and return one cached target set."""
        if not isinstance(identity, CacheIdentity):
            raise TypeError("identity must be CacheIdentity.")
        self._validate_identity_contract(identity, symbol, target_config)
        artifact = self.cache_manager.load(identity)
        if not isinstance(artifact, TargetCacheArtifact):
            raise CacheCorruptionError(
                "Cached target artifact has an unexpected payload type."
            )
        if artifact.cache_identity_digest != identity.digest:
            raise CacheCorruptionError(
                "Cached target artifact identity does not match the request."
            )
        if artifact.symbol != symbol or identity.name != symbol:
            raise CacheCorruptionError("Cached target symbol identity is invalid.")
        if artifact.target_config != target_config:
            raise CacheCorruptionError(
                "Cached target configuration does not match the request."
            )
        schema = TargetNameSchema(target_config)
        if artifact.schema_version != schema.version:
            raise CacheCorruptionError("Cached target schema version is invalid.")
        if (
            artifact.relevance_formula_version is not None
            and artifact.relevance_formula_version
            != target_config.relevance_formula_version
        ):
            raise CacheCorruptionError(
                "Cached target relevance formula version is invalid."
            )
        if not isinstance(artifact.dataframe, pd.DataFrame):
            raise CacheCorruptionError("Cached target payload is not a DataFrame.")
        if fingerprint(artifact.dataframe) != artifact.target_fingerprint:
            raise CacheCorruptionError(
                "Cached target payload fingerprint does not match its envelope."
            )
        try:
            target_set = TargetSet(artifact.dataframe, target_config)
        except (TypeError, ValueError) as error:
            raise CacheCorruptionError(
                "Cached target payload violates the current TargetSet contract."
            ) from error
        if target_set.symbols != (symbol,):
            raise CacheCorruptionError(
                "Cached target payload contains an unexpected symbol."
            )
        if target_set.data_fingerprint != artifact.target_fingerprint:
            raise CacheCorruptionError(
                "Cached target validation fingerprint is inconsistent."
            )
        return target_set

    def save(
        self,
        identity: CacheIdentity,
        target_set: TargetSet,
    ) -> None:
        """Validate and atomically persist one target artifact."""
        if not isinstance(identity, CacheIdentity):
            raise TypeError("identity must be CacheIdentity.")
        if not isinstance(target_set, TargetSet):
            raise TypeError("target_set must be a TargetSet instance.")
        self._validate_identity_contract(
            identity,
            identity.name,
            target_set.config,
        )
        validated = TargetSet(target_set.dataframe, target_set.config)
        if validated.symbols != (identity.name,):
            raise ValueError("TargetSet symbol must match cache identity name.")
        artifact = TargetCacheArtifact(
            dataframe=validated.dataframe.copy(deep=True),
            symbol=validated.symbols[0],
            target_config=validated.config,
            schema_version=validated.validation.schema_version,
            cache_identity_digest=identity.digest,
            target_fingerprint=validated.data_fingerprint,
            relevance_formula_version=validated.config.relevance_formula_version,
        )
        self.cache_manager.save(identity, artifact)

    def invalidate(self, identity: CacheIdentity) -> bool:
        """Invalidate one target identity through the shared manager."""
        return self.cache_manager.invalidate(identity)

    @staticmethod
    def _identity_frame(
        frame: pd.DataFrame,
        target_config: TargetConfig,
    ) -> pd.DataFrame:
        date_column = "Date"
        columns = list(OHLC_COLUMNS)
        columns.extend(
            column
            for column in target_config.required_price_columns
            if column not in columns
        )
        if date_column in frame.columns:
            columns.insert(0, date_column)
        missing = [column for column in columns if column not in frame]
        if missing:
            raise ValueError(
                f"Cannot build target cache identity; missing columns: {missing}."
            )
        identity_frame = frame.loc[:, columns]
        if date_column in identity_frame.columns:
            identity_frame = identity_frame.reset_index(drop=True)
        return identity_frame

    def _validate_identity_contract(
        self,
        identity: CacheIdentity,
        symbol: str,
        target_config: TargetConfig,
    ) -> None:
        if identity.namespace != self.config.namespace:
            raise CacheCorruptionError("Target cache namespace is invalid.")
        if identity.version != self.config.artifact_version:
            raise CacheCorruptionError("Target cache artifact version is invalid.")
        if identity.name != symbol:
            raise CacheCorruptionError("Target cache symbol identity is invalid.")
        schema = TargetNameSchema(target_config)
        expected_config = fingerprint(
            self._identity_config(symbol, target_config, schema)
        )
        if identity.config_fingerprint != expected_config:
            raise CacheCorruptionError(
                "Target cache configuration identity is invalid."
            )
        if identity.code_version != self._implementation_fingerprint():
            raise CacheCorruptionError(
                "Target cache implementation identity is stale."
            )

    def _identity_config(
        self,
        symbol: str,
        target_config: TargetConfig,
        schema: TargetNameSchema,
    ) -> dict[str, object]:
        return {
            "symbol": symbol,
            "target_config": target_config,
            "target_schema": schema.dataset_columns,
            "schema_version": schema.version,
            "target_schema_version": schema.version,
            "relevance_formula_version": target_config.relevance_formula_version,
            "runtime": self._runtime_identity(),
        }

    @staticmethod
    def _implementation_fingerprint() -> str:
        """Hash source modules whose behavior determines target artifacts."""
        target_dir = Path(__file__).resolve().parent
        sources = [
            target_dir / name
            for name in (
                "configuration.py",
                "schema.py",
                "forward_path.py",
                "binary.py",
                "relevance.py",
                "validation.py",
                "generator.py",
                "persistence.py",
            )
        ]
        sources.append(target_dir.parent / "core" / "ohlc_validation.py")
        digest = sha256()
        for source in sorted(sources):
            digest.update(str(source.name).encode("utf-8"))
            digest.update(source.read_bytes())
        return digest.hexdigest()

    @staticmethod
    def _runtime_identity() -> dict[str, str]:
        packages: dict[str, str] = {"python": platform.python_version()}
        for package in ("numpy", "pandas", "joblib"):
            try:
                packages[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                packages[package] = "not-installed"
        return packages
