"""Typed abstract contracts for pipeline components and predictive models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generic, Self, TypeVar

import pandas as pd

from .types import PathLikeValue


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")
FeaturesT = TypeVar("FeaturesT")
TargetT = TypeVar("TargetT")
PredictionT = TypeVar("PredictionT")


class BaseComponent(ABC, Generic[InputT, OutputT]):
    """Contract for a stateful or stateless pipeline transformation.

    Implementations should learn exclusively from ``fit`` input and must not
    mutate caller-owned input in ``transform`` unless explicitly documented.
    """

    @abstractmethod
    def fit(self, data: InputT) -> Self:
        """Learn transformation state from training data and return ``self``."""
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: InputT) -> OutputT:
        """Apply learned state without fitting on the supplied data."""
        raise NotImplementedError

    def fit_transform(self, data: InputT) -> OutputT:
        """Fit on and transform the same data."""
        self.fit(data)
        return self.transform(data)


class BaseModel(
    ABC,
    Generic[FeaturesT, TargetT, PredictionT],
):
    """Contract for trainable, persistable predictive models.

    Persistence implementations must store enough model and schema metadata to
    reject incompatible artifacts when loading.
    """

    @abstractmethod
    def fit(
        self,
        X: FeaturesT,
        y: TargetT,
        *,
        sample_weight: pd.Series | None = None,
    ) -> Self:
        """Fit the model and return ``self``."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: FeaturesT) -> PredictionT:
        """Generate predictions without changing fitted state."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: PathLikeValue) -> Path:
        """Persist the fitted model and return an artifact reference."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: PathLikeValue) -> Self:
        """Load and validate a persisted model artifact."""
        raise NotImplementedError
