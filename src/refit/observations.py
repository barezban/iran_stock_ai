"""Canonical mature observation sets for fold-independent production refitting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Protocol, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.core.provenance import configuration_fingerprint
from src.features import CrossSectionalArtifactReader, FeatureProjection, FeatureSet
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    PartitionedTargetDatasetReader,
    TargetDatasetReference,
    TargetNameSchema,
    UniverseTargetSet,
)
from src.validation import (
    DatasetBuilderConfig,
    FeatureTargetJoinReport,
    FeatureTargetJoiner,
)

from src.models.contracts import ModelFamily
from .configuration import ProductionRefitConfig
from .contracts import FrozenFeatureSchema, ProductionModelKey, ProductionRefitKey


_HORIZON_COLUMN = "Horizon"
_SAMPLE_WEIGHT_NAME = "sample_weight"
_MINIMUM_LOG_WEIGHT = math.log(np.finfo(np.float64).tiny)


class _CrossSectionalReader(Protocol):
    def read(self, reference: ArtifactReference | None = None) -> FeatureSet: ...

    def read_projected(self, request: FeatureProjection) -> pd.DataFrame: ...


class _TargetReader(Protocol):
    def read_reference(
        self,
        reference: TargetDatasetReference,
    ) -> UniverseTargetSet: ...


def _normalized_dates(value: pd.Series, name: str) -> pd.Series:
    if not pd.api.types.is_datetime64_any_dtype(value.dtype):
        raise DataValidationError(f"{name} must have datetime64 dtype.")
    dates = pd.Series(value, index=value.index, name=value.name).copy(deep=True)
    if (
        dates.isna().any()
        or dates.dt.tz is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise DataValidationError(
            f"{name} must contain normalized timezone-naive dates."
        )
    return dates


def _normalized_symbols(value: pd.Series) -> pd.Series:
    if value.isna().any():
        raise DataValidationError("Production symbols cannot be missing.")
    symbols = value.astype("string").copy(deep=True)
    if symbols.str.strip().eq("").any() or not symbols.eq(symbols.str.strip()).all():
        raise DataValidationError(
            "Production symbols must be stripped non-blank strings."
        )
    return symbols


def _recency_weights(
    dates: pd.Series,
    cutoff: pd.Timestamp,
    decay: float,
) -> np.ndarray:
    ages = (cutoff - dates).dt.days.to_numpy(dtype=np.float64)
    if (ages < 0.0).any():
        raise DataValidationError("Production dates cannot exceed their mature cutoff.")
    log_weights = np.maximum(-decay * ages, _MINIMUM_LOG_WEIGHT)
    return np.exp(log_weights)


@dataclass(frozen=True, slots=True, eq=False)
class ProductionObservationSet:
    """One immutable, mature, weighted training matrix with complete lineage."""

    refit_key: ProductionRefitKey
    key: ProductionModelKey
    feature_schema: FrozenFeatureSchema
    feature_reference: ArtifactReference
    target_reference: TargetDatasetReference
    X: pd.DataFrame = field(repr=False)
    y: pd.Series = field(repr=False)
    dates: pd.Series = field(repr=False)
    symbols: pd.Series = field(repr=False)
    label_end_dates: pd.Series = field(repr=False)
    sample_weight: pd.Series = field(repr=False)
    recency_decay_lambda: float
    training_cutoff: pd.Timestamp | str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        self._validate_lineage()
        if not isinstance(self.X, pd.DataFrame) or self.X.empty:
            raise DataValidationError("Production feature matrix cannot be empty.")
        if not isinstance(self.y, pd.Series):
            raise TypeError("y must be a pandas Series.")
        if (
            not self.X.columns.is_unique
            or tuple(self.X.columns) != self.feature_schema.feature_columns
        ):
            raise DataValidationError(
                "Production features must exactly follow the frozen feature schema."
            )
        if _SAMPLE_WEIGHT_NAME in self.X.columns:
            raise DataValidationError(
                "Frozen features cannot collide with the production sample-weight field."
            )
        if not self.X.index.equals(pd.RangeIndex(len(self.X))):
            raise DataValidationError("Production observations require a RangeIndex.")
        index = self.X.index
        aligned = {
            "y": self.y,
            "dates": self.dates,
            "symbols": self.symbols,
            "label_end_dates": self.label_end_dates,
            "sample_weight": self.sample_weight,
        }
        for name, value in aligned.items():
            if not isinstance(value, pd.Series) or not value.index.equals(index):
                raise DataValidationError(f"{name} must align exactly with X.")

        X = self.X.copy(deep=True)
        for feature_name, expected_dtype in zip(
            self.feature_schema.feature_columns,
            self.feature_schema.feature_dtypes,
            strict=True,
        ):
            if str(X[feature_name].dtype) != expected_dtype:
                raise DataValidationError(
                    f"Feature {feature_name!r} dtype differs from the frozen schema; "
                    f"expected {expected_dtype}, observed {X[feature_name].dtype}."
                )
            if not is_numeric_dtype(X[feature_name].dtype) and not is_bool_dtype(
                X[feature_name].dtype
            ):
                raise DataValidationError(f"Feature {feature_name!r} must be numeric.")
            values = X[feature_name].to_numpy(dtype=np.float64, na_value=np.nan)
            if np.isinf(values).any():
                raise DataValidationError(
                    f"Feature {feature_name!r} cannot contain infinity."
                )

        y = self.y.copy(deep=True)
        expected_target = (
            TARGET_RELEVANCE_GRADE
            if self.key.family is ModelFamily.RANKING
            else self.key.target_name
        )
        if y.name != expected_target or not is_numeric_dtype(y.dtype) or y.isna().any():
            raise DataValidationError(
                "Production target must be the complete numeric target for its model key."
            )
        y_values = y.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(y_values).all():
            raise DataValidationError("Production target values must be finite.")
        if self.key.family is ModelFamily.CLASSIFICATION and not set(
            np.unique(y_values)
        ).issubset({0.0, 1.0}):
            raise DataValidationError("Classifier targets must be binary.")
        if self.key.family is ModelFamily.RANKING and not is_integer_dtype(y.dtype):
            raise DataValidationError("Ranking targets must use an integer dtype.")

        dates = _normalized_dates(self.dates, "Production Date")
        label_end_dates = _normalized_dates(
            self.label_end_dates,
            "Production LabelEndDate",
        )
        symbols = _normalized_symbols(self.symbols)
        identity = pd.DataFrame({DATE_COLUMN: dates, SYMBOL_COLUMN: symbols})
        if identity.duplicated().any():
            raise DataValidationError(
                "Production observations must be unique by Date, Symbol, and Horizon."
            )
        expected_order = identity.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True
        )
        if not identity.reset_index(drop=True).equals(expected_order):
            raise DataValidationError(
                "Production observations must be chronologically sorted."
            )

        cutoff = pd.Timestamp(self.training_cutoff)
        if (
            pd.isna(cutoff)
            or cutoff.tz is not None
            or cutoff != cutoff.normalize()
            or cutoff != dates.max()
            or cutoff > pd.Timestamp(self.refit_key.as_of_date)
        ):
            raise DataValidationError(
                "training_cutoff must be the final mature signal date at or before as-of."
            )
        if (dates > cutoff).any() or (
            label_end_dates > self.refit_key.as_of_date
        ).any():
            raise DataValidationError(
                "Production observations are not mature as of refit."
            )

        decay = float(self.recency_decay_lambda)
        if not math.isfinite(decay) or decay < 0.0:
            raise ValueError("recency_decay_lambda must be finite and non-negative.")
        weights = self.sample_weight.astype(np.float64).copy(deep=True)
        expected_weights = _recency_weights(dates, cutoff, decay)
        if (
            not np.isfinite(weights.to_numpy()).all()
            or (weights <= 0.0).any()
            or (weights > 1.0).any()
            or not np.allclose(
                weights.to_numpy(), expected_weights, rtol=1e-12, atol=1e-15
            )
        ):
            raise DataValidationError(
                "sample_weight must equal exponential age weights from training_cutoff."
            )
        weights.name = _SAMPLE_WEIGHT_NAME

        object.__setattr__(self, "X", X)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "label_end_dates", label_end_dates)
        object.__setattr__(self, "sample_weight", weights)
        object.__setattr__(self, "recency_decay_lambda", decay)
        object.__setattr__(self, "training_cutoff", cutoff)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "refit": self.refit_key.data_fingerprint,
                    "key": self.key.data_fingerprint,
                    "schema": self.feature_schema.data_fingerprint,
                    "feature_artifact": self.feature_reference.artifact_id,
                    "target_artifact": self.target_reference.dataset_id,
                    "X": X,
                    "y": y,
                    "dates": dates,
                    "symbols": symbols,
                    "label_end_dates": label_end_dates,
                    "sample_weight": weights,
                    "decay": decay,
                    "training_cutoff": cutoff,
                }
            ),
        )

    def _validate_lineage(self) -> None:
        if not isinstance(self.refit_key, ProductionRefitKey):
            raise TypeError("refit_key must be ProductionRefitKey.")
        if not isinstance(self.key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        if (
            not isinstance(self.feature_schema, FrozenFeatureSchema)
            or self.feature_schema.key != self.key
        ):
            raise ValueError("feature_schema must match the production model key.")
        if (
            not isinstance(self.feature_reference, ArtifactReference)
            or self.feature_reference.stage is not ArtifactStage.FEATURES
            or self.feature_reference.name != CROSS_SECTIONAL_ARTIFACT_NAME
            or self.feature_reference.artifact_id != self.refit_key.feature_artifact_id
        ):
            raise ValueError(
                "feature_reference must match the canonical refit feature artifact."
            )
        if (
            not isinstance(self.target_reference, TargetDatasetReference)
            or self.target_reference.dataset_id != self.refit_key.target_dataset_id
        ):
            raise ValueError("target_reference must match the refit target dataset.")

    @property
    def model_target_name(self) -> str:
        """Return the physical training-label column for this model family."""
        return str(self.y.name)

    @property
    def ranking_group(self) -> pd.Series | None:
        """Return point-in-time daily query identities for the ranker only."""
        if self.key.family is not ModelFamily.RANKING:
            return None
        return self.dates.rename("ranking_group").copy(deep=True)

    def classifier_frame(self) -> pd.DataFrame:
        """Return the mature training frame accepted by the calibration splitter."""
        if self.key.family is not ModelFamily.CLASSIFICATION:
            raise ValueError("classifier_frame is available only for classifier sets.")
        return self.training_frame()

    def training_frame(self) -> pd.DataFrame:
        """Return a defensive model-ready frame with identity and maturity audit."""
        identity = pd.DataFrame(
            {
                DATE_COLUMN: self.dates,
                SYMBOL_COLUMN: self.symbols,
                _HORIZON_COLUMN: self.key.horizon,
            }
        )
        return pd.concat(
            [
                identity,
                self.X.copy(deep=True),
                self.label_end_dates.rename("LabelEndDate"),
                pd.Series(True, index=self.X.index, name="LabelAvailable"),
                self.y.copy(deep=True),
                self.sample_weight.copy(deep=True),
            ],
            axis=1,
        )

    def __len__(self) -> int:
        return len(self.X)


@dataclass(frozen=True, slots=True)
class ProductionObservationBuildReport:
    """Point-in-time row-accounting audit for one production model key."""

    key: ProductionModelKey
    input_rows: int
    after_as_of_rows: int
    unavailable_rows: int
    not_yet_mature_rows: int
    mature_rows: int
    training_cutoff: pd.Timestamp
    observation_fingerprint: str

    def __post_init__(self) -> None:
        counts = (
            self.input_rows,
            self.after_as_of_rows,
            self.unavailable_rows,
            self.not_yet_mature_rows,
            self.mature_rows,
        )
        if not isinstance(self.key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts
        ):
            raise ValueError("Observation report counts must be non-negative integers.")
        if sum(counts[1:]) != self.input_rows or self.mature_rows <= 0:
            raise ValueError("Observation report row accounting is inconsistent.")
        cutoff = pd.Timestamp(self.training_cutoff)
        if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
            raise ValueError(
                "training_cutoff must be a normalized timezone-naive date."
            )
        digest = self.observation_fingerprint
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("observation_fingerprint must be SHA-256.")
        object.__setattr__(self, "training_cutoff", cutoff)


@dataclass(frozen=True, slots=True)
class ProductionObservationBuildResult:
    """Coverage-ordered production observation sets and their join lineage."""

    observations: tuple[ProductionObservationSet, ...]
    reports: tuple[ProductionObservationBuildReport, ...]
    join_report: FeatureTargetJoinReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.join_report, FeatureTargetJoinReport):
            raise TypeError("join_report must be FeatureTargetJoinReport.")
        if any(
            not isinstance(value, ProductionObservationSet)
            for value in self.observations
        ) or any(
            not isinstance(value, ProductionObservationBuildReport)
            for value in self.reports
        ):
            raise TypeError("Observation results contain invalid contract values.")
        observations = tuple(sorted(self.observations, key=lambda value: value.key))
        reports = tuple(sorted(self.reports, key=lambda value: value.key))
        if (
            not observations
            or len(observations) != len(reports)
            or tuple(value.key for value in observations)
            != tuple(value.key for value in reports)
            or len({value.key for value in observations}) != len(observations)
        ):
            raise ValueError(
                "Observation sets and reports must have identical unique coverage."
            )
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "reports", reports)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "observations": tuple(
                        value.data_fingerprint for value in observations
                    ),
                    "join": self.join_report.data_fingerprint,
                }
            ),
        )

    def for_key(self, key: ProductionModelKey) -> ProductionObservationSet:
        """Resolve one observation set without exposing positional assumptions."""
        for value in self.observations:
            if value.key == key:
                return value
        raise KeyError(f"No production observations exist for {key.name!r}.")


class ProductionRefitObservationBuilder:
    """Read canonical generations once and build mature sets for frozen schemas."""

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        feature_reader: _CrossSectionalReader | None = None,
        target_reader: _TargetReader | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.config = config or ProductionRefitConfig()
        if not isinstance(self.config, ProductionRefitConfig):
            raise TypeError("config must be ProductionRefitConfig.")
        self.paths = paths
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)
        self.target_reader = target_reader or PartitionedTargetDatasetReader(paths)

    def build(
        self,
        *,
        refit_key: ProductionRefitKey,
        feature_schema: FrozenFeatureSchema,
        feature_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
    ) -> ProductionObservationSet:
        """Build one key while retaining the shared canonical read semantics."""
        return self.build_all(
            refit_key=refit_key,
            feature_schemas=(feature_schema,),
            feature_reference=feature_reference,
            target_reference=target_reference,
        ).observations[0]

    def build_all(
        self,
        *,
        refit_key: ProductionRefitKey,
        feature_schemas: Sequence[FrozenFeatureSchema],
        feature_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
    ) -> ProductionObservationBuildResult:
        """Read, join, and materialize all requested production schemas once."""
        schemas = self._validate_request(
            refit_key,
            feature_schemas,
            feature_reference,
            target_reference,
        )
        requested = tuple(
            dict.fromkeys(
                name
                for schema in schemas
                for name in schema.feature_columns
            )
        )
        projected_reader = getattr(self.feature_reader, "read_projected", None)
        if callable(projected_reader):
            # Production refitting needs only the union of the frozen schemas.
            # Projecting at the Parquet scan avoids materializing the complete
            # whole-market feature panel (which can contain thousands of columns).
            projected = projected_reader(
                FeatureProjection(feature_reference, columns=requested)
            )
            features = FeatureSet(projected)
            features.add_feature_group(
                "production_refit",
                requested,
                owner_name="FrozenProductionFeatureSchema",
            )
        else:
            # Retain support for small in-memory readers used by callers and tests.
            features = self.feature_reader.read(feature_reference)
        targets = self.target_reader.read_reference(target_reference)
        if targets.config != self.config.target:
            raise DataValidationError(
                "Canonical target configuration differs from production refit config."
            )

        available_features = tuple(features.feature_columns)
        requested_set = set(requested)
        missing = sorted(requested_set.difference(available_features))
        if missing:
            raise DataValidationError(
                f"Frozen production features are absent from the canonical artifact: {missing}."
            )
        union = tuple(name for name in available_features if name in requested_set)
        horizons = tuple(sorted({schema.key.horizon for schema in schemas}))
        join_config = replace(
            DatasetBuilderConfig(),
            horizons=horizons,
            feature_columns=union,
            drop_rows_with_missing_features=False,
        )
        joined = FeatureTargetJoiner(join_config).join_with_report(features, targets)
        as_of = pd.Timestamp(refit_key.as_of_date)
        target_schema = TargetNameSchema(targets.config)
        observations: list[ProductionObservationSet] = []
        reports: list[ProductionObservationBuildReport] = []
        for schema in schemas:
            value, report = self._materialize(
                joined.observations.dataframe,
                refit_key=refit_key,
                feature_schema=schema,
                feature_reference=feature_reference,
                target_reference=target_reference,
                target_schema=target_schema,
                as_of=as_of,
            )
            observations.append(value)
            reports.append(report)
        return ProductionObservationBuildResult(
            observations=tuple(observations),
            reports=tuple(reports),
            join_report=joined.report,
        )

    def _validate_request(
        self,
        refit_key: ProductionRefitKey,
        feature_schemas: Sequence[FrozenFeatureSchema],
        feature_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
    ) -> tuple[FrozenFeatureSchema, ...]:
        if not isinstance(refit_key, ProductionRefitKey):
            raise TypeError("refit_key must be ProductionRefitKey.")
        if refit_key.configuration_fingerprint != configuration_fingerprint(
            self.config
        ):
            raise ValueError("refit_key configuration fingerprint differs from config.")
        if (
            not isinstance(feature_reference, ArtifactReference)
            or feature_reference.stage is not ArtifactStage.FEATURES
            or feature_reference.name != CROSS_SECTIONAL_ARTIFACT_NAME
            or feature_reference.artifact_id != refit_key.feature_artifact_id
        ):
            raise ValueError(
                "An explicit matching canonical cross-sectional reference is required."
            )
        if (
            not isinstance(target_reference, TargetDatasetReference)
            or target_reference.dataset_id != refit_key.target_dataset_id
            or target_reference.schema_version != self.config.target.schema_version
        ):
            raise ValueError(
                "An explicit matching canonical target reference with the configured "
                "target schema is required."
            )
        schemas = tuple(feature_schemas)
        if (
            not schemas
            or any(not isinstance(value, FrozenFeatureSchema) for value in schemas)
            or len({value.key for value in schemas}) != len(schemas)
        ):
            raise ValueError(
                "feature_schemas must contain unique FrozenFeatureSchema values."
            )
        expected = set(self.config.expected_model_keys())
        unexpected = sorted(
            value.key.name for value in schemas if value.key not in expected
        )
        if unexpected:
            raise ValueError(
                f"Feature schemas are outside refit coverage: {unexpected}."
            )
        return tuple(sorted(schemas, key=lambda value: value.key))

    def _materialize(
        self,
        frame: pd.DataFrame,
        *,
        refit_key: ProductionRefitKey,
        feature_schema: FrozenFeatureSchema,
        feature_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
        target_schema: TargetNameSchema,
        as_of: pd.Timestamp,
    ) -> tuple[ProductionObservationSet, ProductionObservationBuildReport]:
        key = feature_schema.key
        horizon = frame.loc[frame[_HORIZON_COLUMN] == key.horizon].copy(deep=False)
        if horizon.empty:
            raise DataValidationError(
                f"No observations exist for horizon {key.horizon}."
            )
        after_as_of = horizon[DATE_COLUMN] > as_of
        eligible_date = horizon.loc[~after_as_of]
        available = eligible_date[target_schema.label_available]
        if not is_bool_dtype(available.dtype):
            raise DataValidationError("LabelAvailable must be boolean.")
        unavailable_rows = int((~available).sum())
        available_frame = eligible_date.loc[available]
        not_yet_mature = available_frame[target_schema.label_end_date] > as_of
        mature = available_frame.loc[~not_yet_mature].copy(deep=True)
        if mature.empty:
            raise DataValidationError(
                f"No mature observations exist for {key.name!r} at {as_of.date()}."
            )
        if mature.duplicated([DATE_COLUMN, SYMBOL_COLUMN, _HORIZON_COLUMN]).any():
            raise DataValidationError(
                "Production observations must be unique by Date, Symbol, and Horizon."
            )
        mature = mature.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True
        )
        model_target = (
            TARGET_RELEVANCE_GRADE
            if key.family is ModelFamily.RANKING
            else key.target_name
        )
        if model_target not in mature:
            raise DataValidationError(
                f"Required production target {model_target!r} is absent."
            )
        cutoff = pd.Timestamp(mature[DATE_COLUMN].max())
        weights = pd.Series(
            _recency_weights(
                mature[DATE_COLUMN],
                cutoff,
                self.config.recency_decay_lambda,
            ),
            index=mature.index,
            name=_SAMPLE_WEIGHT_NAME,
        )
        value = ProductionObservationSet(
            refit_key=refit_key,
            key=key,
            feature_schema=feature_schema,
            feature_reference=feature_reference,
            target_reference=target_reference,
            X=mature.loc[:, feature_schema.feature_columns].copy(deep=True),
            y=mature[model_target].copy(deep=True),
            dates=mature[DATE_COLUMN].copy(deep=True),
            symbols=mature[SYMBOL_COLUMN].copy(deep=True),
            label_end_dates=mature[target_schema.label_end_date].copy(deep=True),
            sample_weight=weights,
            recency_decay_lambda=self.config.recency_decay_lambda,
            training_cutoff=cutoff,
        )
        report = ProductionObservationBuildReport(
            key=key,
            input_rows=len(horizon),
            after_as_of_rows=int(after_as_of.sum()),
            unavailable_rows=unavailable_rows,
            not_yet_mature_rows=int(not_yet_mature.sum()),
            mature_rows=len(mature),
            training_cutoff=cutoff,
            observation_fingerprint=value.data_fingerprint,
        )
        return value, report


__all__ = [
    "ProductionObservationBuildReport",
    "ProductionObservationBuildResult",
    "ProductionObservationSet",
    "ProductionRefitObservationBuilder",
]
