"""Version-aware relevance-score generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.core.exceptions import DataValidationError

from .configuration import TargetConfig
from .schema import TargetColumnsV3, TargetNameSchema
from .validation import TargetSetValidator


@dataclass(frozen=True, slots=True)
class RelevanceScoreGenerator:
    """Append the version-appropriate percentage-point-scaled relevance label."""

    config: TargetConfig = TargetConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")

    @property
    def schema(self) -> TargetNameSchema:
        return TargetNameSchema(self.config)

    def generate(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with relevance derived from the configured target schema."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame.")
        columns = self.schema.for_horizon(self.config.horizons[0])
        relevance_name = self.schema.for_horizon(
            self.config.horizons[0]
        ).relevance_score
        if relevance_name in frame:
            raise DataValidationError(
                f"Relevance target output column already exists: {relevance_name!r}."
            )
        validator = TargetSetValidator(self.config)
        arrays = validator.validate_arrays(frame, stage="binary")
        relevance = np.full(len(frame), np.nan, dtype=np.float64)
        if isinstance(columns, TargetColumnsV3):
            relevance[arrays.available] = validator.calculate_relevance(
                arrays.maximum_return[arrays.available],
                arrays.maximum_adverse_excursion[arrays.available],
                None,
            )
        else:
            relevance[arrays.available] = validator.calculate_relevance(
                arrays.maximum_return[arrays.available],
                arrays.pre_peak_drawdown[arrays.available],
                arrays.time_to_peak[arrays.available],
            )
        with np.errstate(over="ignore", invalid="ignore"):
            stored = relevance.astype(self.config.float_dtype, copy=False)
        result = frame.copy(deep=True)
        result[relevance_name] = stored
        validator.validate_arrays(result, stage="complete")
        return result

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.generate(frame)
