"""Pin, validate and load one complete champion generation for inference."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from config.paths import DEFAULT_PATHS, Paths
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models.contracts import ModelFamily
from src.refit import (
    FrozenFeatureSchema,
    LoadedProductionModel,
    ProductionModelArtifactReader,
    ProductionModelKey,
    ProductionModelReference,
)
from src.registry import ChampionPointerReader, ResolvedChampion

from .configuration import DailyInferenceConfig
from .contracts import PinnedModelBundle


class _ChampionReader(Protocol):
    def pin(self) -> ResolvedChampion: ...


class _ModelReader(Protocol):
    def read(self, reference: ProductionModelReference) -> LoadedProductionModel: ...


@dataclass(frozen=True, slots=True)
class LoadedChampionModelBundle:
    """One pinned champion plus its checksum-verified runtime models."""

    resolved_champion: ResolvedChampion
    pinned: PinnedModelBundle
    models: Mapping[ProductionModelKey, LoadedProductionModel]
    schemas: Mapping[ProductionModelKey, FrozenFeatureSchema]
    required_features: tuple[str, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.resolved_champion, ResolvedChampion):
            raise TypeError("resolved_champion must be ResolvedChampion.")
        if not isinstance(self.pinned, PinnedModelBundle):
            raise TypeError("pinned must be PinnedModelBundle.")
        if self.resolved_champion.champion != self.pinned.champion:
            raise ArtifactContractError(
                "Runtime champion differs from its pinned lineage."
            )
        models = dict(self.models)
        schemas = dict(self.schemas)
        expected = self.pinned.model_keys
        if tuple(sorted(models)) != expected or tuple(sorted(schemas)) != expected:
            raise ArtifactContractError(
                "Runtime models and schemas must exactly cover the pinned bundle."
            )
        required = tuple(self.required_features)
        expected_features = tuple(
            dict.fromkeys(
                feature for key in expected for feature in schemas[key].feature_columns
            )
        )
        if required != expected_features:
            raise ArtifactContractError(
                "Runtime required features differ from the frozen schema union."
            )
        object.__setattr__(self, "models", MappingProxyType(models))
        object.__setattr__(self, "schemas", MappingProxyType(schemas))
        object.__setattr__(self, "required_features", required)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "pinned": self.pinned.data_fingerprint,
                    "models": tuple(
                        models[key].reference.data_fingerprint for key in expected
                    ),
                    "features": required,
                }
            ),
        )

    @property
    def expected_keys(self) -> tuple[ProductionModelKey, ...]:
        return self.pinned.model_keys


class ChampionModelBundleLoader:
    """Perform the sole champion-pointer read and load one coherent generation."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: DailyInferenceConfig | None = None,
        champion_reader: _ChampionReader | None = None,
        model_reader: _ModelReader | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")
        self.champion_reader = champion_reader or ChampionPointerReader(paths)
        self.model_reader = model_reader or ProductionModelArtifactReader(paths)

    def pin_champion(self) -> LoadedChampionModelBundle:
        """Pin once, reject incomplete coverage, then reload every model."""
        resolved = self.champion_reader.pin()
        expected = tuple(sorted(self.config.expected_model_keys()))
        self._validate_coverage(resolved, expected)
        pinned = PinnedModelBundle.from_resolved(resolved)
        schemas = {value.key: value for value in pinned.feature_schemas}
        references = {value.key: value for value in pinned.model_references}
        models: dict[ProductionModelKey, LoadedProductionModel] = {}
        for key in expected:
            loaded = self.model_reader.read(references[key])
            self._validate_loaded_model(
                key,
                loaded,
                references[key],
                schemas[key],
            )
            models[key] = loaded
        required_features = tuple(
            dict.fromkeys(
                feature for key in expected for feature in schemas[key].feature_columns
            )
        )
        return LoadedChampionModelBundle(
            resolved_champion=resolved,
            pinned=pinned,
            models=models,
            schemas=schemas,
            required_features=required_features,
        )

    def load(self) -> LoadedChampionModelBundle:
        """Compatibility alias for callers predating the explicit pin boundary."""
        return self.pin_champion()

    def _validate_coverage(
        self,
        champion: ResolvedChampion,
        expected: tuple[ProductionModelKey, ...],
    ) -> None:
        bundle = champion.bundle.bundle
        observed_models = tuple(value.key for value in bundle.model_references)
        observed_schemas = tuple(value.key for value in bundle.feature_schemas)
        required = tuple(bundle.key.required_model_keys)
        target_reference = getattr(bundle, "target_reference", None)
        target_schema_version = getattr(
            target_reference,
            "schema_version",
            self.config.target_schema_version,
        )
        if (
            not champion.bundle.validation.valid
            or not champion.bundle.validation.coverage.complete
            or target_schema_version != self.config.target_schema_version
            or required != expected
            or tuple(sorted(observed_models)) != expected
            or tuple(sorted(observed_schemas)) != expected
            or len(observed_models) != len(set(observed_models))
            or len(observed_schemas) != len(set(observed_schemas))
        ):
            raise ArtifactContractError(
                "Champion has partial, duplicate, or unexpected horizon/model-family coverage."
            )
        for horizon in sorted({value.horizon for value in expected}):
            counts = Counter(key.family for key in expected if key.horizon == horizon)
            configured = Counter(
                key.family
                for key in self.config.expected_model_keys()
                if key.horizon == horizon
            )
            if counts != configured or sum(counts.values()) != (
                self.config.expected_models_per_horizon
            ):
                raise ArtifactContractError(
                    f"Champion horizon {horizon} does not contain the exact "
                    f"schema-{self.config.target_schema_version} model coverage."
                )

    @staticmethod
    def _validate_loaded_model(
        key: ProductionModelKey,
        loaded: LoadedProductionModel,
        reference: ProductionModelReference,
        schema: FrozenFeatureSchema,
    ) -> None:
        adapter = getattr(loaded, "adapter", None)
        manifest = getattr(loaded, "manifest", None)
        report = getattr(loaded, "report", None)
        manifest_columns = getattr(manifest, "columns", ())
        observed_manifest_schema = tuple(
            (getattr(value, "name", None), getattr(value, "dtype", None))
            for value in manifest_columns
        )
        expected_manifest_schema = tuple(
            zip(schema.feature_columns, schema.feature_dtypes, strict=True)
        )
        if (
            getattr(loaded, "reference", None) != reference
            or getattr(reference, "key", None) != key
            or getattr(reference, "feature_schema_fingerprint", None)
            != schema.data_fingerprint
            or getattr(adapter, "model_key", None) != key
            or tuple(getattr(adapter, "feature_columns", ())) != schema.feature_columns
            or observed_manifest_schema != expected_manifest_schema
            or getattr(report, "key", None) != key
            or getattr(report, "feature_schema_fingerprint", None)
            != schema.data_fingerprint
            or getattr(manifest, "attributes", {}).get("feature_schema_fingerprint")
            != schema.data_fingerprint
        ):
            raise ArtifactContractError(
                f"Production model and frozen schema differ for {key.name}."
            )
        calibrated = getattr(loaded, "calibrated_classifier", None)
        if key.family is ModelFamily.CLASSIFICATION:
            calibrator = getattr(calibrated, "calibrator", None)
            if (
                calibrated is None
                or getattr(calibrated, "adapter", None) is not adapter
                or calibrator is None
                or getattr(calibrator, "model_key_fingerprint", None)
                != key.data_fingerprint
                or getattr(calibrator, "data_fingerprint", None)
                != getattr(report, "calibrator_fingerprint", None)
            ):
                raise ArtifactContractError(
                    f"Production classifier calibrator differs for {key.name}."
                )
        elif calibrated is not None:
            raise ArtifactContractError(
                f"Non-classifier production model has a calibrator for {key.name}."
            )


__all__ = ["ChampionModelBundleLoader", "LoadedChampionModelBundle"]
