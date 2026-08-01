from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


# ==========================================================
# Feature Metadata
# ==========================================================

@dataclass
class FeatureMetadata:
    """
    Metadata describing one feature generator.
    """

    name: str

    version: str = "1.0.0"

    description: str = ""

    category: str = ""

    feature_prefix: str = ""

    dependencies: List[str] = field(default_factory=list)

    tags: List[str] = field(default_factory=list)

# ==========================================================
# FeatureSet
# ==========================================================

@dataclass
class FeatureSet:
    """
    Container holding the feature matrix and feature metadata.

    The pipeline owns this object and updates it after each
    feature generator finishes.
    """

    dataframe: pd.DataFrame

    feature_groups: Dict[str, List[str]] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_feature_group(
        self,
        group_name: str,
        columns: List[str],
    ) -> None:

        if group_name not in self.feature_groups:
            self.feature_groups[group_name] = []

        self.feature_groups[group_name].extend(columns)

        # Remove duplicates while preserving insertion order.
        self.feature_groups[group_name] = list(
            dict.fromkeys(self.feature_groups[group_name])
        )

    @property
    def feature_columns(self) -> List[str]:

        columns = []

        for group in self.feature_groups.values():
            columns.extend(group)

        return columns

    @property
    def num_features(self) -> int:

        return len(self.feature_columns)

    @property
    def num_groups(self) -> int:

        return len(self.feature_groups)

# ==========================================================
# Runtime Context
# ==========================================================

@dataclass
class FeatureContext:
    """
    Shared runtime context.

    Allows feature generators to access
    previously-computed information.
    """

    cache: Dict[str, Any] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)

# ==========================================================
# Base Feature Generator
# ==========================================================

class BaseFeatureGenerator(ABC):
    """
    Base class for all feature generators.
    """

    def __init__(
        self,
        metadata: FeatureMetadata,
    ) -> None:

        self._metadata = metadata
        self.generated_features: List[str] = []

    @property
    def metadata(self) -> FeatureMetadata:

        return self._metadata

    @property
    def name(self) -> str:

        return self._metadata.name

    @property
    def category(self) -> str:

        return self._metadata.category

    @abstractmethod
    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:
        """
        Generate features.

        Returns
        -------
        pd.DataFrame
            DataFrame containing all original columns
            plus newly generated features.
        """

    def fit(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ):
        """
        Most feature generators are stateless.
        Override if needed.
        """
        return self

    def fit_transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        self.fit(df, context)

        return self.transform(df, context)

    def add_feature(
        self,
        df: pd.DataFrame,
        name: str,
        values: pd.Series,
    ) -> None:
        df[name] = values
        self.generated_features.append(name)

    def __repr__(self) -> str:

        return (
            f"{self.__class__.__name__}"
            f"(category='{self.category}')"
        )