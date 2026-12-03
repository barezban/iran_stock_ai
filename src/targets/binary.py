"""Binary realized-outcome generation from validated forward-path targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.core.exceptions import DataValidationError

from .configuration import TargetConfig
from .schema import TargetNameSchema
from .validation import TargetSetValidator


@dataclass(frozen=True, slots=True)
class BinaryOutcomeGenerator:
    """Append the two realized Stage-A classification labels."""

    config: TargetConfig = TargetConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")

    @property
    def schema(self) -> TargetNameSchema:
        return TargetNameSchema(self.config)

    def generate(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a validated copy with two nullable binary labels appended."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame.")
        columns = self.schema.for_horizon(self.config.horizons[0])
        collisions = [name for name in columns.classification if name in frame]
        if collisions:
            raise DataValidationError(
                f"Binary target output columns already exist: {collisions}."
            )
        arrays = TargetSetValidator(self.config).validate_arrays(
            frame,
            stage="forward_path",
        )
        return_threshold = float(
            np.asarray(self.config.return_threshold, dtype=self.config.float_dtype)
        )
        downside_threshold = float(
            np.asarray(
                self.config.maximum_drawdown_threshold,
                dtype=self.config.float_dtype,
            )
        )
        downside = (
            arrays.maximum_adverse_excursion
            if arrays.maximum_adverse_excursion is not None
            else arrays.pre_peak_drawdown
        )
        downside_target = columns.classification[1]
        result = frame.copy(deep=True)
        result[columns.return_at_least_threshold] = self._nullable_binary(
            arrays.available,
            arrays.maximum_return >= return_threshold,
            index=frame.index,
        )
        result[downside_target] = self._nullable_binary(
            arrays.available,
            downside <= downside_threshold,
            index=frame.index,
        )
        TargetSetValidator(self.config).validate_arrays(result, stage="binary")
        return result

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.generate(frame)

    @staticmethod
    def _nullable_binary(
        available: np.ndarray,
        outcome: np.ndarray,
        *,
        index: pd.Index,
    ) -> pd.Series:
        values = pd.array(np.zeros(len(available), dtype=np.int8), dtype="Int8")
        values[available] = outcome[available].astype(np.int8, copy=False)
        values[~available] = pd.NA
        return pd.Series(values, index=index)
