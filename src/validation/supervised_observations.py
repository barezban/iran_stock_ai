"""Validated feature-target joining into unique supervised observations."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError, FeatureGenerationError
from src.features.base import FeatureSet
from src.features.universe_pipeline import UniverseFeatureResult
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetNameSchema,
    TargetSetValidator,
    UniverseTargetSet,
)

from .walk_forward_contracts import DatasetBuilderConfig


FeatureSetMapping: TypeAlias = Mapping[str, FeatureSet]
FeatureJoinInput: TypeAlias = FeatureSet | FeatureSetMapping | UniverseFeatureResult


@dataclass(frozen=True, slots=True)
class ObservationTableSchema:
    """Column roles for one horizon-expanded supervised observation table."""

    feature_columns: tuple[str, ...]
    target_config: TargetConfig

    def __post_init__(self) -> None:
        if not self.feature_columns:
            raise ValueError("feature_columns cannot be empty.")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("feature_columns must be unique.")
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        reserved = {
            *self.identity_columns,
            *self.label_audit_columns,
            *self.target_columns,
        }
        collisions = sorted(reserved.intersection(self.feature_columns))
        if collisions:
            raise ValueError(
                f"Feature columns collide with observation fields: {collisions}."
            )

    @property
    def identity_columns(self) -> tuple[str, str, str]:
        return DATE_COLUMN, SYMBOL_COLUMN, "Horizon"

    @property
    def label_audit_columns(self) -> tuple[str, ...]:
        target_schema = TargetNameSchema(self.target_config)
        return (
            target_schema.entry_date,
            target_schema.entry_price,
            target_schema.label_end_date,
            target_schema.label_available,
        )

    @property
    def target_columns(self) -> tuple[str, ...]:
        target_schema = TargetNameSchema(self.target_config)
        return (*target_schema.all_target_columns, TARGET_RELEVANCE_GRADE)

    @property
    def columns(self) -> tuple[str, ...]:
        return (
            *self.identity_columns,
            *self.feature_columns,
            *self.label_audit_columns,
            *self.target_columns,
        )


@dataclass(frozen=True, slots=True)
class FeatureTargetJoinReport:
    """Coverage and identity audit for one feature-target join."""

    feature_rows: int
    target_rows: int
    joined_rows: int
    feature_count: int
    symbols: tuple[str, ...]
    horizons: tuple[int, ...]
    unmatched_target_keys: int
    unused_feature_keys: int
    rows_with_missing_features: int
    feature_fingerprint: str
    target_fingerprint: str
    data_fingerprint: str


@dataclass(frozen=True, slots=True)
class JoinedObservationTable:
    """Validated Date/Symbol/Horizon observations ready for temporal splitting."""

    dataframe: pd.DataFrame
    schema: ObservationTableSchema
    feature_fingerprint: str
    target_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if not isinstance(self.schema, ObservationTableSchema):
            raise TypeError("schema must be ObservationTableSchema.")
        for name in ("feature_fingerprint", "target_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")
        owned = self.dataframe.copy(deep=True)
        if owned.empty:
            raise DataValidationError("Joined observation data cannot be empty.")
        if not owned.columns.is_unique or tuple(owned.columns) != self.schema.columns:
            raise DataValidationError(
                "Joined observation columns must be unique and follow the schema order."
            )
        if not owned.index.equals(pd.RangeIndex(len(owned))):
            raise DataValidationError(
                "Joined observation data must use a zero-based RangeIndex."
            )
        keys = list(self.schema.identity_columns)
        if owned.duplicated(keys).any():
            raise DataValidationError(
                "Joined observations must be unique by Date, Symbol, and Horizon."
            )
        expected_order = owned.sort_values(keys, kind="stable", ignore_index=True)
        if not owned.loc[:, keys].equals(expected_order.loc[:, keys]):
            raise DataValidationError(
                "Joined observations must be sorted by Date, Symbol, and Horizon."
            )
        self._validate_feature_values(owned)
        self._validate_target_values(owned)
        object.__setattr__(self, "dataframe", owned)
        object.__setattr__(self, "data_fingerprint", fingerprint(owned))

    def _validate_feature_values(self, frame: pd.DataFrame) -> None:
        for name in self.schema.feature_columns:
            series = frame[name]
            if not is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
                raise DataValidationError(f"Feature column {name!r} must be numeric.")
            values = series.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.isinf(values).any():
                raise DataValidationError(
                    f"Feature column {name!r} cannot contain infinite values."
                )

    def _validate_target_values(self, frame: pd.DataFrame) -> None:
        target_schema = TargetNameSchema(self.schema.target_config)
        target_frame = frame.loc[:, target_schema.dataset_columns]
        TargetSetValidator(self.schema.target_config).validate(
            target_frame,
            stage="complete",
        )
        grades = frame[TARGET_RELEVANCE_GRADE]
        available = frame[target_schema.label_available]
        if not is_integer_dtype(grades.dtype):
            raise DataValidationError("Relevance grades must use an integer dtype.")
        if grades[available].isna().any() or grades[~available].notna().any():
            raise DataValidationError(
                "Relevance-grade availability must match LabelAvailable."
            )
        known = grades.dropna()
        if (
            (known < 0).any()
            or (known >= self.schema.target_config.relevance_grade_count).any()
        ):
            raise DataValidationError("Relevance grades are outside configured bounds.")

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self.schema.feature_columns

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(
            sorted(int(value) for value in self.dataframe["Horizon"].unique())
        )

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted(self.dataframe[SYMBOL_COLUMN].unique().tolist()))

    def for_horizon(self, horizon: int) -> pd.DataFrame:
        """Return a defensive copy for one configured forecast horizon."""
        if not isinstance(horizon, int) or isinstance(horizon, bool):
            raise TypeError("horizon must be an integer.")
        if horizon not in self.horizons:
            raise ValueError(f"horizon {horizon} is absent from the observation table.")
        return self.dataframe.loc[self.dataframe["Horizon"] == horizon].copy(
            deep=True
        )

    def available_frame(self) -> pd.DataFrame:
        """Return observations whose complete forward labels are known."""
        name = TargetNameSchema(self.schema.target_config).label_available
        return self.dataframe.loc[self.dataframe[name]].copy(deep=True)

    def __len__(self) -> int:
        return len(self.dataframe)


@dataclass(frozen=True, slots=True)
class FeatureTargetJoinResult:
    """Joined observations and their complete coverage report."""

    observations: JoinedObservationTable
    report: FeatureTargetJoinReport


class FeatureTargetJoiner:
    """Join per-symbol features to validated long-format universe targets."""

    def __init__(
        self,
        config: DatasetBuilderConfig | None = None,
    ) -> None:
        self.config = config or DatasetBuilderConfig()
        if not isinstance(self.config, DatasetBuilderConfig):
            raise TypeError("config must be DatasetBuilderConfig.")
        self.last_report: FeatureTargetJoinReport | None = None

    def join(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
    ) -> JoinedObservationTable:
        """Return the validated unique observation table."""
        return self.join_with_report(features, targets).observations

    def transform(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
    ) -> JoinedObservationTable:
        """Pipeline-compatible alias for :meth:`join`."""
        return self.join(features, targets)

    def join_with_report(
        self,
        features: FeatureJoinInput,
        targets: UniverseTargetSet,
        *,
        dates: pd.DatetimeIndex | None = None,
    ) -> FeatureTargetJoinResult:
        """Normalize, validate, join, and report feature/target coverage."""
        if not isinstance(targets, UniverseTargetSet):
            raise TypeError("targets must be a UniverseTargetSet.")
        missing_horizons = sorted(set(self.config.horizons).difference(targets.horizons))
        if missing_horizons:
            raise DataValidationError(
                f"Configured horizons are absent from targets: {missing_horizons}."
            )
        if isinstance(features, FeatureSet):
            feature_frame, feature_columns = self._assemble_panel_features(features)
            feature_symbols = set(feature_frame[SYMBOL_COLUMN].unique())
        else:
            feature_sets = self._resolve_features(features)
            feature_symbols = set(feature_sets)
            feature_frame, feature_columns = self._assemble_features(feature_sets)
        joined, unmatched_target_keys, unused_feature_keys, target_rows = self._join_on_keys(
            feature_frame, feature_symbols, targets, dates=dates)
        schema = ObservationTableSchema(feature_columns, targets.config)
        joined = joined.loc[:, schema.columns].sort_values(
            list(schema.identity_columns), kind="stable", ignore_index=True)
        missing_feature_mask = joined.loc[:, feature_columns].isna().any(axis=1)
        rows_with_missing_features = int(missing_feature_mask.sum())
        if self.config.drop_rows_with_missing_features and rows_with_missing_features:
            joined = joined.loc[~missing_feature_mask].reset_index(drop=True)
            if joined.empty:
                raise DataValidationError("Dropping missing feature rows removed every observation.")

        feature_fingerprint = fingerprint(feature_frame)
        observations = JoinedObservationTable(
            dataframe=joined, schema=schema, feature_fingerprint=feature_fingerprint,
            target_fingerprint=targets.data_fingerprint)
        report = FeatureTargetJoinReport(
            feature_rows=len(feature_frame), target_rows=target_rows,
            joined_rows=len(observations), feature_count=len(feature_columns),
            symbols=observations.symbols, horizons=observations.horizons,
            unmatched_target_keys=unmatched_target_keys, unused_feature_keys=unused_feature_keys,
            rows_with_missing_features=rows_with_missing_features,
            feature_fingerprint=feature_fingerprint, target_fingerprint=targets.data_fingerprint,
            data_fingerprint=observations.data_fingerprint,
        )
        self.last_report = report
        return FeatureTargetJoinResult(observations, report)

    def join_keys(
        self, feature_keys: pd.DataFrame, targets: UniverseTargetSet, *,
        dates: pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """Join only canonical keys and target/audit columns for row planning.

        Missing-feature exclusion cannot be determined from keys. Callers with
        that policy must use the full join until a value-aware planner exists.
        This is not a model-ready JoinedObservationTable.
        """
        if self.config.drop_rows_with_missing_features:
            raise ValueError("Keys-only planning cannot apply missing-feature exclusion.")
        if not isinstance(targets, UniverseTargetSet):
            raise TypeError("targets must be UniverseTargetSet.")
        if set(self.config.horizons).difference(targets.horizons):
            raise DataValidationError("Configured horizons are absent from targets.")
        keys = feature_keys.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]].copy()
        if keys.empty or not keys.columns.is_unique or keys[SYMBOL_COLUMN].isna().any():
            raise DataValidationError("Feature observation keys are invalid.")
        if not keys[SYMBOL_COLUMN].map(self._normalized_symbol).eq(keys[SYMBOL_COLUMN]).all():
            raise DataValidationError("Feature symbols must be stripped NFC strings.")
        if keys.duplicated([DATE_COLUMN, SYMBOL_COLUMN]).any():
            raise DataValidationError("Feature observation keys must be unique.")
        for symbol, group in keys.groupby(SYMBOL_COLUMN, sort=False, observed=True):
            self._validate_feature_frame(group, str(symbol), ())
        joined, _, _, _ = self._join_on_keys(keys, set(keys[SYMBOL_COLUMN]), targets, dates=dates)
        return joined.sort_values([DATE_COLUMN, SYMBOL_COLUMN, "Horizon"], kind="stable", ignore_index=True)

    def _join_on_keys(
        self, feature_frame: pd.DataFrame, feature_symbols: set[str], targets: UniverseTargetSet,
        *, dates: pd.DatetimeIndex | None,
    ) -> tuple[pd.DataFrame, int, int, int]:
        """Shared strict universe/coverage contract for narrow and wide joins."""
        mask = targets.dataframe["Horizon"].isin(self.config.horizons)
        if dates is not None:
            mask &= targets.dataframe[DATE_COLUMN].isin(dates)
        target_frame = targets.dataframe.loc[mask].copy(deep=True)
        target_symbols = set(targets.symbols) if dates is None else set(target_frame[SYMBOL_COLUMN])
        if self.config.require_all_feature_symbols and feature_symbols != target_symbols:
            raise DataValidationError(
                "Feature and target symbol universes must match exactly; "
                f"missing features={sorted(target_symbols - feature_symbols)}, "
                f"extra features={sorted(feature_symbols - target_symbols)}."
            )
        target_keys = target_frame.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]].drop_duplicates()
        feature_keys = feature_frame.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]]
        key_audit = target_keys.merge(
            feature_keys,
            on=[DATE_COLUMN, SYMBOL_COLUMN],
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        unmatched_target_keys = int((key_audit["_merge"] == "left_only").sum())
        unused_feature_keys = int((key_audit["_merge"] == "right_only").sum())
        if self.config.require_complete_feature_coverage and (
            unmatched_target_keys or unused_feature_keys
        ):
            raise DataValidationError(
                "Feature and target Date/Symbol coverage must match exactly; "
                f"unmatched target keys={unmatched_target_keys}, "
                f"unused feature keys={unused_feature_keys}."
            )

        joined = target_frame.merge(
            feature_frame,
            on=[DATE_COLUMN, SYMBOL_COLUMN],
            how="inner",
            validate="many_to_one",
            sort=False,
        )
        return joined, unmatched_target_keys, unused_feature_keys, len(target_frame)

    def _assemble_panel_features(
        self,
        feature_set: FeatureSet,
    ) -> tuple[pd.DataFrame, tuple[str, ...]]:
        """Validate a canonical market-wide FeatureSet without per-symbol copies."""
        registered = tuple(feature_set.feature_columns)
        selected = tuple(self.config.feature_columns or registered)
        if not selected:
            raise DataValidationError("Cross-sectional FeatureSet has no registered features.")
        unregistered = [name for name in selected if name not in registered]
        required = (DATE_COLUMN, SYMBOL_COLUMN, *selected)
        missing = [name for name in required if name not in feature_set.dataframe]
        if unregistered or missing:
            raise DataValidationError(
                "Cross-sectional feature schema is invalid; "
                f"unregistered={unregistered}, missing={missing}."
            )
        frame = feature_set.dataframe.loc[:, required].copy(deep=True)
        if frame.empty or not frame.columns.is_unique:
            raise DataValidationError("Cross-sectional feature frame is structurally invalid.")
        if frame[SYMBOL_COLUMN].isna().any():
            raise DataValidationError("Cross-sectional Symbol values cannot be missing.")
        symbols = frame[SYMBOL_COLUMN].map(self._normalized_symbol)
        if not symbols.equals(frame[SYMBOL_COLUMN]):
            raise DataValidationError("Cross-sectional symbols must be stripped NFC strings.")
        if frame.duplicated([DATE_COLUMN, SYMBOL_COLUMN]).any():
            raise DataValidationError("Features must be unique by Date and Symbol.")
        for symbol, group in frame.groupby(SYMBOL_COLUMN, sort=False, observed=True):
            self._validate_feature_frame(group, str(symbol), selected)
        return (
            frame.sort_values(
                [DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True
            ),
            selected,
        )

    def _resolve_features(self, value: FeatureJoinInput) -> FeatureSetMapping:
        if isinstance(value, UniverseFeatureResult):
            if value.report.failures and self.config.require_all_feature_symbols:
                raise FeatureGenerationError(
                    "Cannot join a partial feature universe while failures are present."
                )
            feature_sets: FeatureSetMapping = value.feature_sets
        elif isinstance(value, Mapping):
            feature_sets = value
        else:
            raise TypeError(
                "features must be a symbol-to-FeatureSet mapping or "
                "UniverseFeatureResult."
            )
        if not feature_sets:
            raise DataValidationError("At least one FeatureSet is required.")
        return feature_sets

    def _assemble_features(
        self,
        feature_sets: FeatureSetMapping,
    ) -> tuple[pd.DataFrame, tuple[str, ...]]:
        frames: list[pd.DataFrame] = []
        expected_columns: tuple[str, ...] | None = None
        normalized_symbols: set[str] = set()
        for raw_symbol, feature_set in feature_sets.items():
            symbol = self._normalized_symbol(raw_symbol)
            key = symbol.casefold()
            if key in normalized_symbols:
                raise DataValidationError(
                    f"Duplicate normalized feature symbol: {symbol!r}."
                )
            normalized_symbols.add(key)
            if not isinstance(feature_set, FeatureSet):
                raise TypeError(f"Feature value for {symbol!r} must be FeatureSet.")
            configured_symbol = feature_set.metadata.get("symbol")
            if configured_symbol is not None and self._normalized_symbol(
                configured_symbol
            ) != symbol:
                raise DataValidationError(
                    f"FeatureSet metadata symbol does not match {symbol!r}."
                )
            registered = tuple(feature_set.feature_columns)
            selected = self.config.feature_columns or registered
            if not selected:
                raise DataValidationError(
                    f"FeatureSet for {symbol!r} has no registered features."
                )
            unregistered = [name for name in selected if name not in registered]
            missing = [name for name in selected if name not in feature_set.dataframe]
            if unregistered or missing:
                raise DataValidationError(
                    f"Feature schema for {symbol!r} is invalid; "
                    f"unregistered={unregistered}, missing={missing}."
                )
            selected_tuple = tuple(selected)
            if expected_columns is None:
                expected_columns = selected_tuple
            elif selected_tuple != expected_columns:
                raise DataValidationError(
                    "Every symbol must expose the same ordered feature schema."
                )
            frame = self._feature_identity_frame(feature_set.dataframe, symbol)
            frame = frame.loc[:, [DATE_COLUMN, SYMBOL_COLUMN, *selected_tuple]]
            self._validate_feature_frame(frame, symbol, selected_tuple)
            frames.append(frame)
        assert expected_columns is not None
        result = pd.concat(frames, ignore_index=True, copy=False)
        if result.duplicated([DATE_COLUMN, SYMBOL_COLUMN]).any():
            raise DataValidationError(
                "Features must be unique by Date and Symbol before horizon expansion."
            )
        return (
            result.sort_values(
                [DATE_COLUMN, SYMBOL_COLUMN],
                kind="stable",
                ignore_index=True,
            ),
            expected_columns,
        )

    @staticmethod
    def _normalized_symbol(value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise DataValidationError("Feature symbols must be non-blank strings.")
        normalized = unicodedata.normalize("NFC", value).strip()
        if normalized != value:
            raise DataValidationError(
                "Feature symbols must already be stripped NFC strings."
            )
        return normalized

    @staticmethod
    def _feature_identity_frame(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("FeatureSet dataframe must be a pandas DataFrame.")
        if frame.empty or not frame.columns.is_unique or not frame.index.is_unique:
            raise DataValidationError(
                f"Feature frame for {symbol!r} must be non-empty with unique axes."
            )
        result = frame.copy(deep=True)
        if DATE_COLUMN in result:
            dates = result[DATE_COLUMN]
            if isinstance(result.index, pd.DatetimeIndex):
                indexed_dates = pd.Series(result.index, index=result.index)
                column_dates = pd.Series(
                    pd.to_datetime(dates, errors="raise").to_numpy(),
                    index=result.index,
                )
                if not indexed_dates.reset_index(drop=True).equals(
                    column_dates.reset_index(drop=True)
                ):
                    raise DataValidationError(
                        f"Date column and DatetimeIndex disagree for {symbol!r}."
                    )
        elif isinstance(result.index, pd.DatetimeIndex):
            result.insert(0, DATE_COLUMN, result.index)
        else:
            raise DataValidationError(
                f"Feature frame for {symbol!r} requires Date column or DatetimeIndex."
            )
        if SYMBOL_COLUMN in result:
            values = result[SYMBOL_COLUMN]
            if values.isna().any() or set(values.unique()) != {symbol}:
                raise DataValidationError(
                    f"Feature Symbol values do not match mapping key {symbol!r}."
                )
        else:
            result.insert(1, SYMBOL_COLUMN, symbol)
        return result

    @staticmethod
    def _validate_feature_frame(
        frame: pd.DataFrame,
        symbol: str,
        feature_columns: tuple[str, ...],
    ) -> None:
        dates = frame[DATE_COLUMN]
        if not pd.api.types.is_datetime64_any_dtype(dates.dtype):
            raise DataValidationError(
                f"Feature Date values for {symbol!r} must use datetime dtype."
            )
        date_index = pd.DatetimeIndex(dates)
        if (
            date_index.tz is not None
            or date_index.hasnans
            or not date_index.is_unique
            or not date_index.equals(date_index.normalize())
            or not date_index.is_monotonic_increasing
        ):
            raise DataValidationError(
                f"Feature dates for {symbol!r} must be normalized, unique, and increasing."
            )
        for name in feature_columns:
            series = frame[name]
            if not is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
                raise DataValidationError(
                    f"Feature column {name!r} for {symbol!r} must be numeric."
                )
            if np.isinf(series.to_numpy(dtype=np.float64, na_value=np.nan)).any():
                raise DataValidationError(
                    f"Feature column {name!r} for {symbol!r} contains infinity."
                )
