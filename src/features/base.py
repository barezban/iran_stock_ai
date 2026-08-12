"""Validated feature-generator contracts integrated with the core pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self, List, Optional, Union

import pandas as pd
import numpy as np
from anaconda_navigator.utils.attribution import configuration
from pandas.api.types import is_float_dtype, pandas_dtype


from src.core.stage import PipelineStage

NumericLike = Union[
    pd.Series,
    np.ndarray,
]

def _canonical_category(value: str) -> str:
    return value.strip().lower().replace("-", " ").replace(" ", "_")


@dataclass(slots=True)
class FeatureMetadata:
    """Stable identity and dependency metadata for one feature generator."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    category: str = ""
    feature_prefix: str = ""
    dependencies: Sequence[str] = ()
    tags: Sequence[str] = ()
    feature_names: List[str] = field(default_factory=list)
    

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

        self._generated_features: list[str] = []
        
        configured_float_dtype= getattr(configuration, "float_dtype", "float32")
        configured_int_dtype= getattr(configuration, "int_dtype", "int8")
        strict_range_validation= getattr(configuration, "strict_range_validation", False)

        self.float_dtype = configured_float_dtype
        self.int_dtype = configured_int_dtype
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


    # ==========================================================
    # Transformation lifecycle
    # ==========================================================

    def _reset_feature_tracking(self) -> None:
        """
        Reset generated-feature metadata before each transform.
        """

        self._generated_features = []
        self._metadata.feature_names = []

    def _finalize_feature_tracking(self) -> None:
        """
        Commit generated feature names to metadata.
        """

        self._metadata.feature_names = (
            self._generated_features.copy()
        )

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

        normalized_name = (
                self._metadata.feature_prefix +
               "_" +
               name.strip() +
               (postfix if postfix is not None else "")
        )

        # --------------------------------------------------------
        # 2. Duplicate protection: Prevent accidental overwrite
        # --------------------------------------------------------

        if (
            normalized_name in df.columns
            and not allow_existing
        ):
            raise ValueError(
                f"Feature '{name}' already exists "
                f"in DataFrame."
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
            series = values.reindex(df.index)

        else:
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
            if (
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

        df[normalized_name] = series

        # --------------------------------------------------------
        # 10. Record metadata
        # --------------------------------------------------------

        if normalized_name not in self._generated_features:
            self._generated_features.append(normalized_name)


    def get_feature(
        self,
        df: pd.DataFrame,
        name: str,
        postfix: str | None = None
    ) -> pd.Series:
        """
        Get one feature .
        """
        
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
        """
        Get a batch of feature .
        """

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

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"category={self.category!r}, version={self.metadata.version!r})"
        )
