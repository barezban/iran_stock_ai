"""Validated feature-generator contracts integrated with the core pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import pandas as pd
from pandas.api.types import is_float_dtype, pandas_dtype

from src.core.stage import PipelineStage


def _canonical_category(value: str) -> str:
    return value.strip().lower().replace("-", " ").replace(" ", "_")


@dataclass(frozen=True, slots=True)
class FeatureMetadata:
    """Stable identity and dependency metadata for one feature generator."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    category: str = ""
    feature_prefix: str = ""
    dependencies: Sequence[str] = ()
    tags: Sequence[str] = ()

    def __post_init__(self) -> None:
        name = self.name.strip()
        version = self.version.strip()
        category = _canonical_category(self.category)
        prefix = self.feature_prefix.strip()
        description = self.description.strip()
        dependencies = tuple(item.strip() for item in self.dependencies)
        tags = tuple(item.strip().lower() for item in self.tags)
        if not name:
            raise ValueError("Feature generator name cannot be blank.")
        if not version:
            raise ValueError("Feature generator version cannot be blank.")
        if not category:
            raise ValueError("Feature generator category cannot be blank.")
        if any(not item for item in dependencies):
            raise ValueError("Feature dependencies must be non-blank strings.")
        if name in dependencies:
            raise ValueError("A feature generator cannot depend on itself.")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("Feature dependencies must be unique.")
        if any(not item for item in tags) or len(set(tags)) != len(tags):
            raise ValueError("Feature tags must be non-blank and unique.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "category", category)
        object.__setattr__(self, "feature_prefix", prefix)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "tags", tags)


@dataclass(slots=True)
class FeatureSet:
    """Generated feature matrix and its unambiguous category membership."""

    dataframe: pd.DataFrame
    feature_groups: dict[str, list[str]] = field(default_factory=dict)
    feature_owners: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("FeatureSet dataframe must be a pandas DataFrame.")

    def add_feature_group(
        self,
        group_name: str,
        columns: Sequence[str],
        *,
        owner_name: str | None = None,
    ) -> None:
        """Register existing output columns under exactly one category."""
        group = _canonical_category(group_name)
        if not group:
            raise ValueError("Feature group name cannot be blank.")
        normalized = tuple(dict.fromkeys(column.strip() for column in columns))
        if any(not column for column in normalized):
            raise ValueError("Feature column names cannot be blank.")
        missing = [column for column in normalized if column not in self.dataframe]
        if missing:
            raise ValueError(
                f"Feature columns are absent from the dataframe: {missing}."
            )
        owners = {
            column: owner
            for owner, owned_columns in self.feature_groups.items()
            for column in owned_columns
        }
        conflicts = {
            column: owners[column]
            for column in normalized
            if column in owners and owners[column] != group
        }
        if conflicts:
            raise ValueError(
                f"Feature columns already belong to another group: {conflicts}."
            )
        owner = owner_name.strip() if owner_name is not None else group
        if not owner:
            raise ValueError("Feature owner name cannot be blank.")
        owner_conflicts = {
            column: self.feature_owners[column]
            for column in normalized
            if column in self.feature_owners and self.feature_owners[column] != owner
        }
        if owner_conflicts:
            raise ValueError(
                f"Feature columns already belong to another generator: {owner_conflicts}."
            )
        current = self.feature_groups.setdefault(group, [])
        current.extend(normalized)
        self.feature_groups[group] = list(dict.fromkeys(current))
        self.feature_owners.update(dict.fromkeys(normalized, owner))

    @property
    def feature_columns(self) -> list[str]:
        return list(
            dict.fromkeys(
                column for columns in self.feature_groups.values() for column in columns
            )
        )

    @property
    def num_features(self) -> int:
        return len(self.feature_columns)

    @property
    def num_groups(self) -> int:
        return len(self.feature_groups)


@dataclass(slots=True)
class FeatureContext:
    """Explicit runtime data shared between compatible generators.

    ``cache`` is per-pipeline scratch space and ``metadata`` is observational.
    Values that can change generated output must be placed in ``identity`` so
    persistent feature caches cannot be reused across different contexts.
    """

    cache: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    identity: dict[str, Any] = field(default_factory=dict)
    _pipeline_owns_dataframe: bool = field(default=False, repr=False)


class BaseFeatureGenerator(
    PipelineStage[pd.DataFrame, pd.DataFrame],
    ABC,
):
    """Core-compatible contract for a single-stock DataFrame generator."""

    def __init__(
        self,
        metadata: FeatureMetadata,
        *,
        configuration: object | None = None,
        cache: bool = False,
    ) -> None:
        if not isinstance(metadata, FeatureMetadata):
            raise TypeError("metadata must be FeatureMetadata.")

        self._metadata = metadata

        self.generated_features: list[str] = []

        self._feature_batches: dict[int, dict[str, pd.Series]] = {}

        self.batch_feature_assembly = True

        configured_enabled = getattr(configuration, "enabled", True)

        if not isinstance(configured_enabled, bool):
            raise TypeError("Feature configuration enabled must be boolean.")

        configured_dtype = getattr(configuration, "dtype", None)

        if configured_dtype is not None:
            configured_dtype = pandas_dtype(configured_dtype).name
            if configured_dtype not in ("float32", "float64"):
                raise ValueError("Feature output dtype must be float32 or float64.")

        self.enabled = configured_enabled

        self.copy_input = bool(getattr(configuration, "copy", True))

        self.output_dtype: str | None = configured_dtype

        identity_config: dict[str, object] = {
            "category": metadata.category,
            "feature_prefix": metadata.feature_prefix,
            "tags": metadata.tags,
        }

        if configuration is not None:
            identity_config["configuration"] = configuration

        super().__init__(
            name=metadata.name,
            dependencies=metadata.dependencies,
            cache=cache,
            cache_version=metadata.version,
            cache_config=identity_config,
        )

    @property
    def metadata(self) -> FeatureMetadata:
        return self._metadata

    @property
    def category(self) -> str:
        return self._metadata.category

    @abstractmethod
    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """Return source columns plus features derived without future data."""
        raise NotImplementedError

    def fit(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> Self:
        """Validate the generic frame contract for a stateless generator."""
        self._validate_frame_contract(df)
        return self

    def fit_transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        self.mark_unfitted()
        self.fit(df, context)
        self.mark_fitted()
        return self.transform(df, context)

    def validate_context(self, context: FeatureContext) -> None:
        """Validate generator-specific external inputs before cache lookup.

        Generators whose output depends on context data should override this
        hook. The feature pipeline invokes it before computing or loading a
        persistent cache entry, preventing stale contextual inputs from being
        hidden by an otherwise valid cache hit.
        """
        if not isinstance(context, FeatureContext):
            raise TypeError("context must be FeatureContext.")

    @staticmethod
    def _validate_frame_contract(df: pd.DataFrame) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Feature generators require a pandas DataFrame.")
        if not df.columns.is_unique:
            raise ValueError("Feature input columns must be unique.")
        if not df.index.is_unique:
            raise ValueError("Feature input index must be unique.")

    def add_feature(
        self,
        df: pd.DataFrame,
        name: str,
        values: pd.Series,
        postfix: str | None = None
    ) -> None:
        """Add one aligned, non-colliding feature and record its identity."""

        normalized_name = self._metadata.feature_prefix + "_" + name.strip() + (postfix if postfix is not None else "")

        if not normalized_name:
            raise ValueError("Feature name cannot be blank.")

        if normalized_name in df.columns:
            raise ValueError(f"Feature column {normalized_name!r} already exists.")

        if not isinstance(values, pd.Series):
            raise TypeError("Feature values must be a pandas Series.")

        if not values.index.equals(df.index):
            raise ValueError(f"Feature {normalized_name!r} index does not match input.")

        df[normalized_name] = values

        if normalized_name not in self.generated_features:
            self.generated_features.append(normalized_name)

    def get_feature(
        self,
        df: pd.DataFrame,
        name: str,
        postfix: str | None = None
    ) -> pd.Series:
        """Get one feature ."""
        
        normalized_name = self._metadata.feature_prefix + "_" + name.strip() + (postfix if postfix is not None else "")

        if not normalized_name:
            raise ValueError(f"Feature {name} cannot be blank.")

        if normalized_name not in df.columns:
            raise ValueError(f"Feature column {name} doesn't exist.")

        return df[normalized_name]

    def get_features(
            self,
            df: pd.DataFrame,
            names: list[str],
            postfixes: list[str] | None = None
    ) -> pd.DataFrame:
        """Get a batch of feature ."""

        normalized_names = [(
            self._metadata.feature_prefix
            + "_"
            + name.strip()
            + (postfixes[i] if postfixes is not None else "")
        ) for i, name in enumerate(names)]

        if not normalized_names:
            raise ValueError("Features cannot be blank.")

        if not all(col in df.columns for col in normalized_names):
            raise ValueError("One of feature column doesn't exist.")

        return df[normalized_names]

    def begin_feature_batch(self, df: pd.DataFrame) -> None:
        """Start collecting feature columns for one managed transformation."""

        self._validate_frame_contract(df)

        frame_id = id(df)

        if frame_id in self._feature_batches:
            raise RuntimeError("A feature batch is already active for this frame.")

        self._feature_batches[frame_id] = {}

    def discard_feature_batch(self, df: pd.DataFrame) -> None:
        """Discard pending columns after a failed managed transformation."""
        self._feature_batches.pop(id(df), None)

    def flush_feature_batch(
        self,
        df: pd.DataFrame,
        *,
        continue_batch: bool = False,
    ) -> pd.DataFrame:
        """Append pending columns once, optionally opening the next batch."""

        frame_id = id(df)

        pending = self._feature_batches.pop(frame_id, None)

        if not pending:
            return df

        dtype = pandas_dtype(self.output_dtype) if self.output_dtype else None

        columns: dict[str, pd.Series] = {}

        for name, values in pending.items():
            columns[name] = (
                values.astype(dtype, copy=False)
                if dtype is not None and is_float_dtype(values.dtype)
                else values
            )

        feature_frame = pd.DataFrame(columns, index=df.index)

        result = pd.concat((df, feature_frame), axis=1, copy=False)

        result.attrs.update(df.attrs)

        if continue_batch:
            self.begin_feature_batch(result)

        return result

    def disabled_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a no-op result for a directly invoked disabled generator."""
        self._validate_frame_contract(df)
        return df.copy(deep=True) if self.copy_input else df

    def prepare_frame(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """Return a writable frame using the active ownership contract.

        Direct generator calls retain their configured copy behavior. During a
        copy-on-write feature pipeline run, the pipeline has already provided a
        writable, isolated view, so generators must not deep-copy it again.
        """
        self._validate_frame_contract(df)

        if context is not None and context._pipeline_owns_dataframe:
            return df

        return df.copy(deep=True) if self.copy_input else df

    def finalize_frame(
        self,
        df: pd.DataFrame,
        source_columns: Sequence[object],
    ) -> pd.DataFrame:
        """Assemble pending columns once and enforce configured precision."""

        assembled_pending = bool(self._feature_batches.get(id(df)))

        df = self.flush_feature_batch(df)

        if self.output_dtype is None or assembled_pending:
            return df

        source = set(source_columns)

        dtype = pandas_dtype(self.output_dtype)

        for column in df.columns:
            if column not in source and is_float_dtype(df[column].dtype):
                df[column] = df[column].astype(dtype)

        return df

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"category={self.category!r}, version={self.metadata.version!r})"
        )
