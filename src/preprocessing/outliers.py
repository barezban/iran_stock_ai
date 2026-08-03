"""Causal market-observation outlier detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from config.constants import CLOSE, VOLUME
from src.core.exceptions import DataValidationError

from .base import StockDataPreprocessor


@dataclass(frozen=True, slots=True)
class OutlierDetectionConfig:
    """Thresholds for non-destructive, backward-looking outlier flags."""

    max_absolute_return: float = 0.50
    volume_multiple: float = 10.0
    volume_window: int = 20
    min_history: int = 5
    output_column: str = "IsOutlier"
    return_flag_column: str = "IsReturnOutlier"
    volume_flag_column: str = "IsVolumeOutlier"

    def __post_init__(self) -> None:
        if not np.isfinite(self.max_absolute_return) or self.max_absolute_return <= 0:
            raise ValueError("max_absolute_return must be finite and positive.")
        if not np.isfinite(self.volume_multiple) or self.volume_multiple <= 1:
            raise ValueError("volume_multiple must be finite and greater than one.")
        if self.volume_window <= 0:
            raise ValueError("volume_window must be positive.")
        if not 1 <= self.min_history <= self.volume_window:
            raise ValueError("min_history must be between one and volume_window.")
        columns = (
            self.output_column,
            self.return_flag_column,
            self.volume_flag_column,
        )
        if any(not column.strip() for column in columns) or len(set(columns)) != 3:
            raise ValueError("Outlier flag columns must be non-blank and unique.")


class OutlierDetector(StockDataPreprocessor):
    """Flag suspicious rows without deleting or winsorizing market history."""

    def __init__(self, config: OutlierDetectionConfig | None = None) -> None:
        self.config = config or OutlierDetectionConfig()
        super().__init__(name="outlier_detector", cache_config=asdict(self.config))

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in (CLOSE, VOLUME) if column not in frame]
        if missing:
            raise DataValidationError(f"Outlier detection requires columns: {missing}.")
        outputs = (
            self.config.output_column,
            self.config.return_flag_column,
            self.config.volume_flag_column,
        )
        collisions = [column for column in outputs if column in frame]
        if collisions:
            raise DataValidationError(
                f"Outlier output columns already exist: {collisions}."
            )

        close = pd.to_numeric(frame[CLOSE], errors="coerce")
        volume = pd.to_numeric(frame[VOLUME], errors="coerce")
        returns = close.pct_change(fill_method=None)
        return_flag = returns.abs().gt(self.config.max_absolute_return).fillna(False)

        # Shift before rolling so today's observation can never set its own baseline.
        baseline = volume.shift(1).rolling(
            self.config.volume_window,
            min_periods=self.config.min_history,
        ).median()
        volume_flag = (
            baseline.gt(0)
            & volume.gt(baseline * self.config.volume_multiple)
        ).fillna(False)

        result = frame.copy()
        result[self.config.return_flag_column] = return_flag.astype(bool)
        result[self.config.volume_flag_column] = volume_flag.astype(bool)
        result[self.config.output_column] = (return_flag | volume_flag).astype(bool)
        return result
