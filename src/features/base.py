"""Validated feature-generator contracts integrated with the core pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self, Optional, Union

import pandas as pd
import numpy as np


from src.core.stage import PipelineStage

NumericLike = Union[
    pd.Series,
    np.ndarray,
]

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
    feature_names: Sequence[str] = ()

    def __post_init__(self) -> None:
        name = self.name.strip()
        version = self.version.strip()
        category = _canonical_category(self.category)
        prefix = self.feature_prefix.strip()
        description = self.description.strip()
        dependencies = tuple(item.strip() for item in self.dependencies)
        tags = tuple(item.strip().lower() for item in self.tags)
        feature_names = tuple(item.strip() for item in self.feature_names)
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
        if any(not item for item in feature_names):
            raise ValueError("Feature names must be non-blank strings.")
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("Feature names must be unique.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "category", category)
        object.__setattr__(self, "feature_prefix", prefix)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "tags", tags)
        object.__setattr__(self, "feature_names", feature_names)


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
    _pipeline_validated_ohlc: bool = field(default=False, repr=False)


class BaseFeatureGenerator(
    PipelineStage[pd.DataFrame, pd.DataFrame],
    ABC,
):
    """
        Base class for all feature generators.

    Provides:
        - fit / transform interface
        - feature metadata
        - feature-name tracking
        - duplicate protection
        - dtype standardization
        - infinity handling
        - optional range validation
    """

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
        
        self._configuration = configuration
        
        self._generated_features: list[str] = []
        
        self._feature_batches: dict[int, dict[str, pd.Series]] = {}
        self._active_batch_frame_id: int | None = None
        self.batch_feature_assembly = True
        
        configured_enabled = getattr(configuration, "enabled", True)
        if not isinstance(configured_enabled, bool):
            raise TypeError("Feature configuration enabled must be boolean.")

        self.copy_input = bool(getattr(configuration, "copy", True))
        
        configured_output_dtype = getattr(
            configuration,
            "dtype",
            getattr(configuration, "float_dtype", None),
        )
        
        configured_float_dtype= getattr(configuration, "float_dtype", "float32")
        configured_int_dtype= getattr(configuration, "int_dtype", "int8")
        strict_range_validation= getattr(configuration, "strict_range_validation", False)

        self.float_dtype = self._normalize_dtype(configured_float_dtype)
        self.int_dtype = self._normalize_dtype(configured_int_dtype)
        self.output_dtype = self._normalize_dtype(configured_output_dtype)
        self.strict_range_validation = strict_range_validation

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
    def enabled(self) -> bool:
        return bool(getattr(self._configuration, "enabled", True))

    @property
    def category(self) -> str:
        return self._metadata.category

    @property
    def feature_names(self) -> list[str]:
        return self._generated_features

    @feature_names.setter
    def feature_names(self, value: Sequence[str]) -> None:
        self._generated_features = list(value)

    @property
    def generated_features(self) -> list[str]:
        return self._generated_features

    @generated_features.setter
    def generated_features(self, value: Sequence[str]) -> None:
        self._generated_features = list(value)

    @property
    def feature_columns(self) -> list[str]:
        """Backward-compatible alias for columns emitted by the latest run."""
        return self._generated_features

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
    def _normalize_dtype(dtype: object) -> object:
        if isinstance(dtype, tuple) and len(dtype) == 1:
            return dtype[0]
        return dtype

    def _feature_column_name(
        self,
        name: str,
        postfix: str | None = None,
    ) -> str:
        clean_name = name.strip()
        suffix = postfix if postfix is not None else ""
        prefix = self._metadata.feature_prefix
        configured_prefix = getattr(self._configuration, "feature_prefix", None)
        if prefix and clean_name.startswith(f"{prefix}_"):
            return f"{clean_name}{suffix}"
        if prefix and configured_prefix is None:
            return f"{clean_name}{suffix}"
        if prefix:
            return f"{prefix}_{clean_name}{suffix}"
        return f"{clean_name}{suffix}"

    @staticmethod
    def _validate_frame_contract(df: pd.DataFrame) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Feature generators require a pandas DataFrame.")
        if not df.columns.is_unique:
            raise ValueError("Feature input columns must be unique.")
        if not df.index.is_unique:
            raise ValueError("Feature input index must be unique.")


    # ==========================================================
    # Transformation lifecycle
    # ==========================================================

    def prepare_frame(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """Return a frame suitable for feature insertion under pipeline ownership."""
        self._validate_frame_contract(df)

        # Reset transformation-local feature metadata
        self._generated_features.clear()

        if context is not None and not isinstance(context, FeatureContext):
            raise TypeError("context must be FeatureContext when provided.")
        if context is not None and context._pipeline_owns_dataframe:
            prepared = df
        else:
            prepared = df.copy(deep=self.copy_input)
        if (
            context is None
            and self.batch_feature_assembly
            and self._active_batch_frame_id != id(prepared)
        ):
            self.begin_feature_batch(prepared)
        return prepared

    def disabled_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and return an unchanged frame under the configured copy policy."""
        self._validate_frame_contract(df)
        self._generated_features.clear()
        return df.copy(deep=self.copy_input) if self.copy_input else df

    def begin_feature_batch(self, df: pd.DataFrame) -> None:
        """Begin buffering generated feature columns for one target frame."""
        self._validate_frame_contract(df)

        # Reset any stale batch state
        self._feature_batches.clear()

        frame_id = id(df)
        self._active_batch_frame_id = frame_id
        self._feature_batches[frame_id] = {}

    def discard_feature_batch(self, df: pd.DataFrame | None = None) -> None:
        """Discard buffered feature columns after a failed transform."""
        if df is not None:
            self._feature_batches.pop(id(df), None)
            if self._active_batch_frame_id == id(df):
                self._active_batch_frame_id = None
            return
        self._feature_batches.clear()
        self._active_batch_frame_id = None

    def flush_feature_batch(
        self,
        df: pd.DataFrame,
        *,
        continue_batch: bool = False,
    ) -> pd.DataFrame:
        """Append buffered columns to ``df`` in one concat operation."""
        frame_id = id(df)
        batch = self._feature_batches.pop(frame_id, {})
        if batch:
            df = pd.concat([df, pd.DataFrame(batch, index=df.index)], axis=1)
        if continue_batch:
            self._active_batch_frame_id = id(df)
            self._feature_batches[id(df)] = {}
        elif self._active_batch_frame_id == frame_id:
            self._active_batch_frame_id = None
        return df

    def finalize_frame(
        self,
        df: pd.DataFrame,
        source_columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Flush pending feature columns and finalize feature metadata."""
        df = self.flush_feature_batch(df)
        if source_columns is not None:
            self._generated_features = [
                column for column in df.columns if column not in set(source_columns)
            ]
        return df

    # ==========================================================
    # Central feature creation
    # ==========================================================

    def _add_feature(
        self,
        df: pd.DataFrame,
        name: str,
        values: NumericLike,
        *,
        postfix: str | None = None,
        dtype: Optional[str] = None,
        normalized: bool = False,
        valid_range: Optional[tuple[Optional[float], Optional[float]]] = None,
        allow_existing: bool = False,
    ) -> None:
        """
        Add a feature to the DataFrame in a controlled manner.

        Parameters
        ----------
        df:
            Target DataFrame.

        name:
            Name of the new feature.

        values:
            Feature values. Maybe a Series or NumPy array.

        postfix: str | None

        dtype:
            Explicit dtype.

            If None:
                boolean / integer-like -> int8
                continuous numeric     -> float32

        normalized:
            Whether this feature is conceptually normalized.

            When True and `valid_range` is None,
            the default expected range is [0, 1].

        valid_range:
            Optional expected range:

                (minimum, maximum)

            Examples:
                (0.0, 1.0)
                (-1.0, 1.0)
                (0.0, None)

        allow_existing:
            If False, attempting to overwrite an existing
            column raises an exception.

        Returns
        -------
        None

        Notes
        -----
        This method mutates `df` intentionally.
        """

        # --------------------------------------------------------
        # 1. Validate name
        # --------------------------------------------------------

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Feature name must be a non-empty string."
            )

        normalized_name = self._feature_column_name(name, postfix)

        # --------------------------------------------------------
        # 2. Duplicate protection: Prevent accidental overwrite
        # --------------------------------------------------------

        raw_name = name.strip()
        if not allow_existing and (
            normalized_name in df.columns or raw_name in df.columns
        ):
            raise ValueError(
                f"Feature '{name}' already exists "
                f"in DataFrame."
            )

        batch = (
            self._feature_batches.get(id(df))
            if self._active_batch_frame_id == id(df)
            else None
        )

        if (
            batch is not None
            and normalized_name in batch
            and not allow_existing
        ):
            raise ValueError(
                f"Feature '{name}' has already been "
                f"generated in this transformation."
            )

        if (
            normalized_name in self._generated_features and not allow_existing
        ):
            raise ValueError(
                f"Feature '{name}' has already been "
                f"generated in this transformation."
            )

        # --------------------------------------------------------
        # 3. Convert input into a Series with matching index
        # --------------------------------------------------------

        if isinstance(values, pd.Series):
            if not values.index.equals(df.index):
                raise ValueError(
                    f"Feature '{name}' index does not match DataFrame index."
                )
            series = values.copy(deep=False)

        else:
            if isinstance(values, tuple) and len(values) == 1:
                values = values[0]
            values_array = np.asarray(values)

            if len(values_array) != len(df):
                raise ValueError(
                    f"Feature '{name}' length "
                    f"({len(values_array)}) does not match "
                    f"DataFrame length ({len(df)})."
                )

            series = pd.Series(
                values_array,
                index=df.index,
                name=name,
            )

        # --------------------------------------------------------
        # 4. Ensure numeric values
        # --------------------------------------------------------

        if not pd.api.types.is_numeric_dtype(series):
            try:
                series = pd.to_numeric(
                    series,
                    errors="raise",
                )
            except Exception as exc:
                raise TypeError(
                    f"Feature '{name}' must contain "
                    f"numeric values."
                ) from exc

        # --------------------------------------------------------
        # 5. Replace +/- infinity with NaN
        # --------------------------------------------------------

        series = series.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        # --------------------------------------------------------
        # 6. Choose dtype automatically
        # --------------------------------------------------------

        if dtype is None:
            if not self._metadata.feature_prefix:
                dtype = series.dtype
            elif (
                pd.api.types.is_bool_dtype(series)
                or pd.api.types.is_integer_dtype(series)
            ):
                dtype = self.int_dtype
            else:
                dtype = self.float_dtype

        # --------------------------------------------------------
        # 7. Validate range
        # --------------------------------------------------------

        if normalized and valid_range is None:
            valid_range = (0.0, 1.0)

        if valid_range is not None:

            minimum, maximum = valid_range

            finite_values = series.dropna()

            if not finite_values.empty:

                below_min = (
                    minimum is not None
                    and (finite_values < minimum).any()
                )

                above_max = (
                    maximum is not None
                    and (finite_values > maximum).any()
                )

                if below_min or above_max:

                    observed_min = finite_values.min()
                    observed_max = finite_values.max()

                    message = (
                        f"Feature '{name}' is outside "
                        f"expected range "
                        f"{valid_range}. "
                        f"Observed range: "
                        f"[{observed_min}, {observed_max}]"
                    )

                    if self.strict_range_validation:
                        raise ValueError(message)

                    # Non-strict mode:
                    # clip only when both boundaries are meaningful.
                    lower = (
                        minimum
                        if minimum is not None
                        else -np.inf
                    )

                    upper = (
                        maximum
                        if maximum is not None
                        else np.inf
                    )

                    series = series.clip(
                        lower=lower,
                        upper=upper,
                    )

        # --------------------------------------------------------
        # 8. Cast to standardized dtype
        # --------------------------------------------------------

        try:
            series = series.astype(dtype)

        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Unable to cast feature '{name}' "
                f"to dtype '{dtype}'."
            ) from exc

        # --------------------------------------------------------
        # 9. Add feature
        # --------------------------------------------------------

        if batch is not None:
            batch[normalized_name] = series
        else:
            df[normalized_name] = series

        # --------------------------------------------------------
        # 10. Record metadata
        # --------------------------------------------------------

        if normalized_name not in self._generated_features:
            self._generated_features.append(normalized_name)


    def _get_feature(
        self,
        df: pd.DataFrame,
        name: str,
        postfix: str | None = None
    ) -> pd.Series:
        """Return one generated feature, including pending batched columns."""
        
        normalized_name = self._feature_column_name(name, postfix)

        if not normalized_name:
            raise ValueError(f"Feature {name} cannot be blank.")

        if normalized_name not in df.columns:
            batch = (
                self._feature_batches.get(id(df))
                if self._active_batch_frame_id == id(df)
                else None
            )
            if batch is not None and normalized_name in batch:
                return batch[normalized_name]
            fallback_name = f"{name.strip()}{postfix if postfix is not None else ''}"
            if fallback_name in df.columns:
                return df[fallback_name]
            if batch is not None and fallback_name in batch:
                return batch[fallback_name]
            raise ValueError(f"Feature column {name} doesn't exist.")

        return df[normalized_name]

    def _get_features(
            self,
            df: pd.DataFrame,
            names: list[str],
            postfixes: list[str] | None = None
    ) -> pd.DataFrame:
        """Return generated features, including pending batched columns."""

        if postfixes is not None and len(names) != len(postfixes):
            raise ValueError("Number of names and postfixes do not match.")

        normalized_names = [
            self._feature_column_name(
                name,
                postfixes[i] if postfixes is not None else None,
            )
            for i, name in enumerate(names)
        ]

        if not normalized_names:
            raise ValueError("Features cannot be blank.")

        missing = [column for column in normalized_names if column not in df.columns]
        batch = (
            self._feature_batches.get(id(df))
            if self._active_batch_frame_id == id(df)
            else None
        )
        if batch is None and missing:
            raise ValueError("One of feature column doesn't exist.")
        if batch is not None:
            unavailable = [column for column in missing if column not in batch]
            if unavailable:
                raise ValueError("One of feature column doesn't exist.")
            columns = {
                column: df[column] if column in df.columns else batch[column]
                for column in normalized_names
            }
            return pd.DataFrame(columns, index=df.index)

        return df[normalized_names]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"category={self.category!r}, version={self.metadata.version!r})"
        )
