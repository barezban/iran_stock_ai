"""DataFrame-free contracts for champion-pinned daily inference."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models.contracts import ModelFamily
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelKey,
    ProductionModelReference,
)
from src.registry import ChampionReference, ProductionModelBundleReference


def _date(
    value: pd.Timestamp | str | None,
    name: str,
    *,
    optional: bool = False,
) -> pd.Timestamp | None:
    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} is required.")
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError(f"{name} must be a timezone-naive normalized date.")
    return result


def _sha256(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _positive_integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _names(values: tuple[str, ...] | None, name: str) -> tuple[str, ...] | None:
    if values is None:
        return None
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple or None.")
    normalized = tuple(
        value.strip() if isinstance(value, str) else value for value in values
    )
    if (
        not normalized
        or any(not isinstance(value, str) or not value for value in normalized)
        or len(normalized) != len(set(normalized))
    ):
        raise ValueError(f"{name} must contain unique non-blank names.")
    return tuple(value for value in normalized if isinstance(value, str))


@dataclass(frozen=True, slots=True)
class DailyInferenceRequest:
    """Model-free request for one explicit daily feature generation.

    The feature artifact is mandatory so scoring cannot accidentally resolve an
    offline or concurrently replaced ``LATEST.json`` pointer. ``as_of_date`` is
    an optional upper bound within that immutable artifact. Champion selection
    remains intentionally non-configurable.
    """

    as_of_date: pd.Timestamp | str | None = None
    feature_reference: ArtifactReference | None = None
    symbols: tuple[str, ...] | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        as_of = _date(self.as_of_date, "as_of_date", optional=True)
        feature = self.feature_reference
        if (
            not isinstance(feature, ArtifactReference)
            or feature.stage is not ArtifactStage.FEATURES
        ):
            raise ValueError("feature_reference must identify a feature artifact.")
        assert isinstance(feature, ArtifactReference)
        symbols = _names(self.symbols, "symbols")
        if symbols is not None:
            symbols = tuple(sorted(symbols))
        object.__setattr__(self, "as_of_date", as_of)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "as_of_date": as_of,
                    "feature": feature.artifact_id,
                    "symbols": symbols,
                }
            ),
        )

    @property
    def inference_date(self) -> pd.Timestamp | None:
        """Compatibility alias for the optional upper date bound."""
        return self.as_of_date


@dataclass(frozen=True, slots=True)
class PinnedModelBundle:
    """Lightweight immutable model and schema references pinned for one run."""

    champion: ChampionReference
    bundle_reference: ProductionModelBundleReference
    model_references: tuple[ProductionModelReference, ...]
    feature_schemas: tuple[FrozenFeatureSchema, ...]
    configuration_fingerprint: str
    code_version: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.champion, ChampionReference):
            raise TypeError("champion must be ChampionReference.")
        if not isinstance(self.bundle_reference, ProductionModelBundleReference):
            raise TypeError("bundle_reference must be ProductionModelBundleReference.")
        if self.champion.bundle_reference != self.bundle_reference:
            raise ArtifactContractError("Pinned champion and bundle references differ.")
        models = tuple(self.model_references)
        schemas = tuple(self.feature_schemas)
        if not models or any(
            not isinstance(value, ProductionModelReference) for value in models
        ):
            raise TypeError(
                "model_references must contain production model references."
            )
        if not schemas or any(
            not isinstance(value, FrozenFeatureSchema) for value in schemas
        ):
            raise TypeError("feature_schemas must contain frozen feature schemas.")
        model_keys = tuple(sorted(value.key for value in models))
        schema_keys = tuple(sorted(value.key for value in schemas))
        required = self.bundle_reference.key.required_model_keys
        if (
            len(models) != len(set(model_keys))
            or len(schemas) != len(set(schema_keys))
            or model_keys != required
            or schema_keys != required
        ):
            raise ArtifactContractError(
                "Pinned models and schemas must exactly cover the champion bundle."
            )
        schemas_by_key = {value.key: value for value in schemas}
        if any(
            value.feature_schema_fingerprint
            != schemas_by_key[value.key].data_fingerprint
            for value in models
        ):
            raise ArtifactContractError(
                "Pinned model references differ from their frozen schemas."
            )
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        if not isinstance(self.code_version, str) or not self.code_version.strip():
            raise ValueError("code_version must be non-blank.")
        models = tuple(sorted(models, key=lambda value: value.key))
        schemas = tuple(sorted(schemas, key=lambda value: value.key))
        object.__setattr__(self, "model_references", models)
        object.__setattr__(self, "feature_schemas", schemas)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(self, "code_version", self.code_version.strip())
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "champion": self.champion.data_fingerprint,
                    "bundle": self.bundle_reference.data_fingerprint,
                    "models": tuple(value.data_fingerprint for value in models),
                    "schemas": tuple(value.data_fingerprint for value in schemas),
                    "configuration": configuration,
                    "code_version": self.code_version.strip(),
                }
            ),
        )

    @classmethod
    def from_resolved(cls, resolved: object) -> PinnedModelBundle:
        """Discard loaded payloads while retaining a resolved champion's lineage."""
        from src.registry import ResolvedChampion

        if not isinstance(resolved, ResolvedChampion):
            raise TypeError("resolved must be ResolvedChampion.")
        bundle = resolved.bundle.bundle
        return cls(
            champion=resolved.champion,
            bundle_reference=resolved.bundle.reference,
            model_references=bundle.model_references,
            feature_schemas=bundle.feature_schemas,
            configuration_fingerprint=bundle.configuration_fingerprint,
            code_version=bundle.code_version,
        )

    @property
    def model_keys(self) -> tuple[ProductionModelKey, ...]:
        return tuple(value.key for value in self.model_references)

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted({value.horizon for value in self.model_keys}))

    @property
    def bundle_id(self) -> str:
        return self.bundle_reference.reference.artifact_id

    @property
    def generation(self) -> int:
        return self.champion.generation

    @property
    def event_id(self) -> str:
        return self.champion.event_reference.artifact_id


@dataclass(frozen=True, slots=True)
class FeatureSnapshotReference:
    """Lightweight identity of the complete feature slice selected for scoring."""

    feature_reference: ArtifactReference
    trading_date: pd.Timestamp | str
    symbols: tuple[str, ...]
    feature_columns: tuple[str, ...]
    feature_dtypes: tuple[str, ...]
    feature_data_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        reference = self.feature_reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.FEATURES
        ):
            raise ValueError("feature_reference must identify a feature artifact.")
        date = _date(self.trading_date, "trading_date")
        symbols = _names(self.symbols, "symbols")
        features = _names(self.feature_columns, "feature_columns")
        assert symbols is not None and features is not None
        symbols = tuple(sorted(symbols))
        if not isinstance(self.feature_dtypes, tuple):
            raise TypeError("feature_dtypes must be a tuple.")
        try:
            dtypes = tuple(
                str(pd.api.types.pandas_dtype(value)) for value in self.feature_dtypes
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "feature_dtypes contains an invalid pandas dtype."
            ) from error
        if len(dtypes) != len(features):
            raise ValueError("feature_dtypes must align with feature_columns.")
        feature_data = _sha256(
            self.feature_data_fingerprint,
            "feature_data_fingerprint",
        )
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "feature_columns", features)
        object.__setattr__(self, "feature_dtypes", tuple(dtypes))
        object.__setattr__(self, "feature_data_fingerprint", feature_data)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "artifact": reference.artifact_id,
                    "date": date,
                    "symbols": symbols,
                    "features": tuple(zip(features, dtypes, strict=True)),
                    "feature_data": feature_data,
                }
            ),
        )

    @property
    def row_count(self) -> int:
        """A complete daily snapshot contains one row per symbol."""
        return len(self.symbols)


@dataclass(frozen=True, slots=True)
class ResolvedInferenceInput:
    """Immutable linkage between a request, pinned champion and feature slice."""

    request: DailyInferenceRequest
    bundle: PinnedModelBundle
    feature_snapshot: FeatureSnapshotReference
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.request, DailyInferenceRequest):
            raise TypeError("request must be DailyInferenceRequest.")
        if not isinstance(self.bundle, PinnedModelBundle):
            raise TypeError("bundle must be PinnedModelBundle.")
        if not isinstance(self.feature_snapshot, FeatureSnapshotReference):
            raise TypeError("feature_snapshot must be FeatureSnapshotReference.")
        request = self.request
        snapshot = self.feature_snapshot
        if (
            request.as_of_date is not None
            and snapshot.trading_date > request.as_of_date
        ):
            raise ArtifactContractError(
                "Resolved trading date is after the request bound."
            )
        if snapshot.feature_reference != request.feature_reference:
            raise ArtifactContractError(
                "Resolved feature artifact differs from the explicit request."
            )
        if request.symbols is not None and not set(snapshot.symbols).issubset(
            request.symbols
        ):
            raise ArtifactContractError(
                "Resolved feature symbols fall outside the requested universe."
            )
        required = {
            name
            for schema in self.bundle.feature_schemas
            for name in schema.feature_columns
        }
        if not required.issubset(snapshot.feature_columns):
            raise ArtifactContractError(
                "Resolved feature snapshot does not cover every frozen schema."
            )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "request": request.data_fingerprint,
                    "bundle": self.bundle.data_fingerprint,
                    "feature_snapshot": snapshot.data_fingerprint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class FamilyPredictionResult:
    """DataFrame-free summary of one model-family prediction batch."""

    family: ModelFamily
    trading_date: pd.Timestamp | str
    model_keys: tuple[ProductionModelKey, ...]
    output_columns: tuple[str, ...]
    row_count: int
    prediction_data_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        try:
            family = ModelFamily(self.family)
        except (TypeError, ValueError) as error:
            raise ValueError("family is unsupported.") from error
        date = _date(self.trading_date, "trading_date")
        keys = tuple(sorted(self.model_keys))
        if (
            not keys
            or any(not isinstance(value, ProductionModelKey) for value in keys)
            or len(keys) != len(set(keys))
            or any(value.family is not family for value in keys)
        ):
            raise ArtifactContractError(
                "model_keys must be unique and belong to the prediction family."
            )
        columns = _names(self.output_columns, "output_columns")
        assert columns is not None
        rows = _positive_integer(self.row_count, "row_count")
        prediction = _sha256(
            self.prediction_data_fingerprint,
            "prediction_data_fingerprint",
        )
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "model_keys", keys)
        object.__setattr__(self, "output_columns", columns)
        object.__setattr__(self, "row_count", rows)
        object.__setattr__(self, "prediction_data_fingerprint", prediction)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "family": family.value,
                    "date": date,
                    "models": tuple(value.data_fingerprint for value in keys),
                    "columns": columns,
                    "rows": rows,
                    "prediction_data": prediction,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class AssembledForecastResult:
    """DataFrame-free summary of the wide date/symbol/horizon forecast."""

    trading_date: pd.Timestamp | str
    horizons: tuple[int, ...]
    family_results: tuple[FamilyPredictionResult, ...]
    output_columns: tuple[str, ...]
    symbol_count: int
    row_count: int
    forecast_data_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _date(self.trading_date, "trading_date")
        horizons = tuple(self.horizons)
        if (
            not horizons
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in horizons
            )
            or tuple(sorted(set(horizons))) != horizons
        ):
            raise ValueError("horizons must be unique, positive and increasing.")
        families = tuple(self.family_results)
        if (
            len(families) != 3
            or any(not isinstance(value, FamilyPredictionResult) for value in families)
            or {value.family for value in families} != set(ModelFamily)
        ):
            raise ArtifactContractError(
                "family_results must contain quantile, classification and ranking."
            )
        families = tuple(sorted(families, key=lambda value: value.family.value))
        if any(value.trading_date != date for value in families):
            raise ArtifactContractError(
                "Every family result must use the assembled trading date."
            )
        if any(
            tuple(sorted({key.horizon for key in value.model_keys})) != horizons
            for value in families
        ):
            raise ArtifactContractError(
                "Every family result must cover all assembled horizons."
            )
        columns = _names(self.output_columns, "output_columns")
        assert columns is not None
        symbols = _positive_integer(self.symbol_count, "symbol_count")
        rows = _positive_integer(self.row_count, "row_count")
        if rows != symbols * len(horizons):
            raise ArtifactContractError(
                "Wide forecast rows must equal symbol_count times horizon_count."
            )
        forecast = _sha256(
            self.forecast_data_fingerprint,
            "forecast_data_fingerprint",
        )
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "family_results", families)
        object.__setattr__(self, "output_columns", columns)
        object.__setattr__(self, "symbol_count", symbols)
        object.__setattr__(self, "row_count", rows)
        object.__setattr__(self, "forecast_data_fingerprint", forecast)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "horizons": horizons,
                    "families": tuple(value.data_fingerprint for value in families),
                    "columns": columns,
                    "symbols": symbols,
                    "rows": rows,
                    "forecast_data": forecast,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class DailyInferenceResult:
    """Lightweight persisted result retaining no feature or prediction frames."""

    inference_date: pd.Timestamp | str
    prediction_reference: ArtifactReference
    feature_reference: ArtifactReference
    champion_bundle_id: str
    champion_generation: int
    champion_event_id: str
    horizons: tuple[int, ...]
    symbol_count: int
    row_count: int
    configuration_fingerprint: str
    request_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _date(self.inference_date, "inference_date")
        prediction = self.prediction_reference
        feature = self.feature_reference
        if (
            not isinstance(prediction, ArtifactReference)
            or prediction.stage is not ArtifactStage.PREDICTIONS
        ):
            raise ArtifactContractError(
                "prediction_reference is not a prediction artifact."
            )
        if (
            not isinstance(feature, ArtifactReference)
            or feature.stage is not ArtifactStage.FEATURES
        ):
            raise ArtifactContractError("feature_reference is not a feature artifact.")
        bundle_id = _sha256(self.champion_bundle_id, "champion_bundle_id")
        event_id = _sha256(self.champion_event_id, "champion_event_id")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        request_fingerprint = _sha256(
            self.request_fingerprint,
            "request_fingerprint",
        )
        generation = _positive_integer(
            self.champion_generation,
            "champion_generation",
        )
        symbols = _positive_integer(self.symbol_count, "symbol_count")
        rows = _positive_integer(self.row_count, "row_count")
        horizons = tuple(self.horizons)
        if (
            not horizons
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in horizons
            )
            or tuple(sorted(set(horizons))) != horizons
        ):
            raise ValueError("horizons must be unique, positive and increasing.")
        object.__setattr__(self, "inference_date", date)
        object.__setattr__(self, "champion_bundle_id", bundle_id)
        object.__setattr__(self, "champion_event_id", event_id)
        object.__setattr__(self, "champion_generation", generation)
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "symbol_count", symbols)
        object.__setattr__(self, "row_count", rows)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(self, "request_fingerprint", request_fingerprint)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "prediction": prediction.artifact_id,
                    "feature": feature.artifact_id,
                    "champion_bundle_id": bundle_id,
                    "champion_generation": generation,
                    "champion_event_id": event_id,
                    "horizons": horizons,
                    "symbols": symbols,
                    "rows": rows,
                    "configuration": configuration,
                    "request": request_fingerprint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class DailyDecisionResult:
    """Lightweight reference to decisions derived from one pinned prediction run."""

    decision_reference: ArtifactReference
    prediction_reference: ArtifactReference
    champion_bundle_id: str
    champion_generation: int
    row_count: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.decision_reference, "decision_reference"),
            (self.prediction_reference, "prediction_reference"),
        ):
            if (
                not isinstance(value, ArtifactReference)
                or value.stage is not ArtifactStage.PREDICTIONS
            ):
                raise ArtifactContractError(
                    f"{name} must identify a prediction-stage artifact."
                )
        _sha256(self.champion_bundle_id, "champion_bundle_id")
        _positive_integer(self.champion_generation, "champion_generation")
        _positive_integer(self.row_count, "row_count")


__all__ = [
    "AssembledForecastResult",
    "DailyDecisionResult",
    "DailyInferenceRequest",
    "DailyInferenceResult",
    "FamilyPredictionResult",
    "FeatureSnapshotReference",
    "PinnedModelBundle",
    "ResolvedInferenceInput",
]
