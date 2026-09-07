"""Exact per-model feature-schema validation for daily inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, pandas_dtype

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.refit import FrozenFeatureSchema, ProductionModelKey

from .configuration import DailyInferenceConfig
from .contracts import FeatureSnapshotReference, ResolvedInferenceInput
from .feature_input import LoadedInferenceInput
from .model_bundle import LoadedChampionModelBundle


@dataclass(slots=True)
class ValidatedInferenceFeatures:
    """Validated run-local frame with exact ordered columns for every model."""

    resolved: ResolvedInferenceInput
    dataframe: pd.DataFrame
    model_feature_columns: Mapping[ProductionModelKey, tuple[str, ...]]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.resolved, ResolvedInferenceInput):
            raise TypeError("resolved must be ResolvedInferenceInput.")
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        columns = dict(self.model_feature_columns)
        expected_keys = self.resolved.bundle.model_keys
        if tuple(sorted(columns)) != expected_keys:
            raise ArtifactContractError(
                "Validated feature schemas must exactly cover the pinned bundle."
            )
        required = tuple(self.resolved.feature_snapshot.feature_columns)
        expected_frame_columns = ("Date", "Symbol", *required)
        if tuple(self.dataframe.columns) != expected_frame_columns:
            raise ArtifactContractError(
                "Validated feature frame has missing, extra, or reordered columns."
            )
        for key, names in columns.items():
            names = tuple(names)
            if not names or len(names) != len(set(names)):
                raise ArtifactContractError(
                    f"Validated schema is invalid for {key.name}."
                )
            if not set(names).issubset(required):
                raise ArtifactContractError(
                    f"Validated schema is outside the feature union for {key.name}."
                )
            columns[key] = names
        object.__setattr__(self, "model_feature_columns", MappingProxyType(columns))
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "resolved_input": self.resolved.data_fingerprint,
                    "validated_frame": fingerprint(self.dataframe),
                    "model_schemas": tuple(
                        (
                            key.data_fingerprint,
                            columns[key],
                            tuple(
                                str(self.dataframe[name].dtype) for name in columns[key]
                            ),
                        )
                        for key in expected_keys
                    ),
                }
            ),
        )

    @property
    def snapshot(self) -> FeatureSnapshotReference:
        return self.resolved.feature_snapshot

    @property
    def lineage(self) -> ResolvedInferenceInput:
        """Return the lightweight model/feature lineage for downstream stages."""
        return self.resolved

    def for_model(self, key: ProductionModelKey) -> pd.DataFrame:
        """Return one model's features in its exact frozen order."""
        try:
            columns = self.model_feature_columns[key]
        except KeyError as error:
            raise ArtifactContractError(
                f"No validated feature schema exists for {key.name}."
            ) from error
        result = self.dataframe.loc[:, list(columns)].copy(deep=False)
        if tuple(result.columns) != columns:
            raise ArtifactContractError(
                f"Validated feature order changed for {key.name}."
            )
        return result


class DailyInferenceSchemaValidator:
    """Fail closed unless every model sees its exact frozen production schema."""

    def __init__(self, config: DailyInferenceConfig | None = None) -> None:
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")

    def validate(
        self,
        feature_input: LoadedInferenceInput,
        bundle: LoadedChampionModelBundle,
    ) -> ValidatedInferenceFeatures:
        """Validate names, order, dtypes, values, and adapter schema per model."""
        if not isinstance(feature_input, LoadedInferenceInput):
            raise TypeError("feature_input must be LoadedInferenceInput.")
        if feature_input.resolved.bundle != bundle.pinned:
            raise ArtifactContractError(
                "Feature input and loaded champion generation differ."
            )
        expected_keys = tuple(bundle.expected_keys)
        if (
            tuple(sorted(bundle.schemas)) != expected_keys
            or tuple(sorted(bundle.models)) != expected_keys
        ):
            raise ArtifactContractError(
                "Loaded schemas and models do not exactly cover the champion."
            )
        required = tuple(bundle.required_features)
        if tuple(feature_input.snapshot.feature_columns) != required:
            raise ArtifactContractError(
                "Feature input has missing, extra, or reordered union columns."
            )
        frame = feature_input.dataframe
        expected_frame_columns = ("Date", "Symbol", *required)
        if tuple(frame.columns) != expected_frame_columns:
            raise ArtifactContractError(
                "Feature input has missing, extra, or reordered frame columns."
            )
        if fingerprint(frame) != feature_input.snapshot.feature_data_fingerprint:
            raise ArtifactContractError(
                "Feature input changed after its snapshot was resolved."
            )

        expected_dtypes = self._expected_union_dtypes(bundle.schemas, required)
        validated = frame.copy(deep=False)
        copied = False
        for name in required:
            observed = str(pandas_dtype(validated[name].dtype))
            expected = expected_dtypes[name]
            if observed != expected:
                if self.config.feature_dtype_policy == "exact":
                    raise ArtifactContractError(
                        f"Feature {name!r} has dtype {observed!r}; "
                        f"expected {expected!r}."
                    )
                if not copied:
                    validated = validated.copy(deep=True)
                    copied = True
                validated[name] = self._safe_cast(validated[name], expected, name=name)

        model_columns: dict[ProductionModelKey, tuple[str, ...]] = {}
        for key in expected_keys:
            schema = bundle.schemas[key]
            model = bundle.models[key]
            self._validate_model_schema(key, schema, model, validated)
            model_columns[key] = schema.feature_columns
        return ValidatedInferenceFeatures(
            resolved=feature_input.resolved,
            dataframe=validated,
            model_feature_columns=model_columns,
        )

    def _validate_model_schema(
        self,
        key: ProductionModelKey,
        schema: FrozenFeatureSchema,
        model: object,
        frame: pd.DataFrame,
    ) -> None:
        adapter = getattr(model, "adapter", None)
        columns = tuple(schema.feature_columns)
        if schema.key != key:
            raise ArtifactContractError(
                f"Frozen feature schema key differs for {key.name}."
            )
        if (
            getattr(adapter, "model_key", None) != key
            or tuple(getattr(adapter, "feature_columns", ())) != columns
        ):
            raise ArtifactContractError(
                f"Model adapter schema differs from the bundle for {key.name}."
            )
        missing = set(columns).difference(frame.columns)
        if missing:
            raise ArtifactContractError(
                f"Frozen features are missing for {key.name}: {sorted(missing)}."
            )
        model_frame = frame.loc[:, list(columns)]
        if tuple(model_frame.columns) != columns:
            raise ArtifactContractError(
                f"Feature names or order differ from the frozen schema for {key.name}."
            )
        observed_dtypes = tuple(
            str(pandas_dtype(frame[name].dtype)) for name in columns
        )
        if observed_dtypes != schema.feature_dtypes:
            raise ArtifactContractError(
                f"Feature dtypes differ from the frozen schema for {key.name}."
            )
        invalid_types = [
            name
            for name in columns
            if not is_numeric_dtype(frame[name].dtype)
            and not is_bool_dtype(frame[name].dtype)
        ]
        if invalid_types:
            raise ArtifactContractError(
                f"Production features must be numeric or boolean: {invalid_types}."
            )
        values = model_frame
        if self.config.missing_value_policy == "reject" and values.isna().any().any():
            raise ArtifactContractError(
                f"Missing production feature values exist for {key.name}."
            )
        for name in columns:
            try:
                numeric = values[name].to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError) as error:
                raise ArtifactContractError(
                    f"Production feature {name!r} is not numeric."
                ) from error
            if np.isinf(numeric).any():
                raise ArtifactContractError(
                    f"Infinite production feature values exist for {key.name}."
                )

    @staticmethod
    def _expected_union_dtypes(
        schemas: Mapping[ProductionModelKey, FrozenFeatureSchema],
        required_features: tuple[str, ...],
    ) -> Mapping[str, str]:
        expected: dict[str, str] = {}
        for schema in schemas.values():
            for name, dtype in zip(
                schema.feature_columns,
                schema.feature_dtypes,
                strict=True,
            ):
                normalized = str(pandas_dtype(dtype))
                previous = expected.setdefault(name, normalized)
                if previous != normalized:
                    raise ArtifactContractError(
                        f"Champion schemas disagree on dtype for feature {name!r}."
                    )
        if set(expected) != set(required_features):
            raise ArtifactContractError(
                "Champion feature union differs from its frozen schemas."
            )
        return expected

    @staticmethod
    def _safe_cast(series: pd.Series, expected: str, *, name: str) -> pd.Series:
        source = pandas_dtype(series.dtype)
        target = pandas_dtype(expected)
        try:
            safely_castable = np.can_cast(source, target, casting="safe")
        except TypeError:
            safely_castable = False
        if not safely_castable:
            raise ArtifactContractError(
                f"Feature {name!r} cannot be safely cast from {source} to {target}."
            )
        try:
            return series.astype(target, copy=False)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                f"Feature {name!r} cannot be cast to {target}."
            ) from error


__all__ = ["DailyInferenceSchemaValidator", "ValidatedInferenceFeatures"]
