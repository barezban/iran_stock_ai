"""Typed preprocessing contracts integrated with the core pipeline."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Generic, Self, TypeVar, final

import pandas as pd

from src.core.stage import PipelineStage
from src.core.stock_data import StockData


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class BasePreprocessor(
    PipelineStage[InputT, OutputT],
    Generic[InputT, OutputT],
):
    """Core-compatible base class for preprocessing stages.

    Most preprocessing operations are stateless, so ``fit`` is a validated
    no-op returning ``self``. Stateful implementations may override it and
    expose learned values through :meth:`PipelineStage.fitted_state`.
    """

    def __init__(
        self,
        name: str,
        *,
        dependencies: Sequence[str] | None = None,
        cache: bool = False,
        cache_version: str = "1",
        cache_config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            name=name,
            dependencies=dependencies,
            cache=cache,
            cache_version=cache_version,
            cache_config=cache_config,
        )

    def fit(self, data: InputT) -> Self:
        """Validate fitting input for stateless stages and return ``self``."""
        self.validate_input(data)
        return self

    def validate_input(self, data: InputT) -> None:
        """Validate stage input before fitting or transforming."""


class StockDataPreprocessor(BasePreprocessor[StockData, StockData]):
    """Adapter for DataFrame operations that preserves ``StockData`` identity."""

    @final
    def validate_input(self, data: StockData) -> None:
        if not isinstance(data, StockData):
            raise TypeError(
                f"{type(self).__name__} requires StockData; "
                f"received {type(data).__name__}."
            )

    @final
    def transform(self, data: StockData) -> StockData:
        """Transform a defensive frame copy and preserve source provenance."""
        self.validate_input(data)
        transformed = self.transform_frame_for_stock(data.data.copy(), data)
        if not isinstance(transformed, pd.DataFrame):
            raise TypeError(
                f"{type(self).__name__}.transform_frame must return a DataFrame."
            )
        return data.with_data(transformed)

    def transform_frame_for_stock(
        self,
        frame: pd.DataFrame,
        stock: StockData,
    ) -> pd.DataFrame:
        """Transform with access to stock identity; default to the frame hook."""
        return self.transform_frame(frame)

    @abstractmethod
    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Transform an independent frame and return the result."""
        raise NotImplementedError
