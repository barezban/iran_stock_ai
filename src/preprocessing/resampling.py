from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from config.constants import (
    DATE_COLUMN,
    OPEN,
    HIGH,
    LOW,
    CLOSE,
    VOLUME,
)


class OHLCVResampler:
    """
    Resample daily OHLCV data into higher timeframes.

    Supported frequencies:
        W  -> Weekly
        M  -> Monthly
        Q  -> Quarterly
        Y  -> Yearly

    Notes
    -----
    The Date column must be convertible to datetime.
    """

    DEFAULT_AGGREGATION = {
        OPEN: "first",
        HIGH: "max",
        LOW: "min",
        CLOSE: "last",
        VOLUME: "sum",
    }

    def __init__(
        self,
        frequency: str = "W",
        date_column: str = DATE_COLUMN,
        aggregation: Optional[Dict[str, str]] = None,
    ):

        self.frequency = frequency
        self.date_column = date_column

        self.aggregation = (
            aggregation
            if aggregation is not None
            else self.DEFAULT_AGGREGATION
        )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Resample an OHLCV dataframe.

        Parameters
        ----------
        df : DataFrame

        Returns
        -------
        DataFrame
        """

        data = df.copy()

        data[self.date_column] = pd.to_datetime(
            data[self.date_column]
        )

        data = data.sort_values(self.date_column)

        data = data.set_index(self.date_column)

        # Keep only aggregation columns that exist
        agg = {
            col: func
            for col, func in self.aggregation.items()
            if col in data.columns
        }

        resampled = (
            data
            .resample(self.frequency)
            .agg(agg)
            .dropna(subset=[OPEN, HIGH, LOW, CLOSE])
        )

        # Aggregate remaining columns
        ignored = set(agg.keys())

        for column in data.columns:

            if column in ignored:
                continue

            if pd.api.types.is_numeric_dtype(data[column]):
                resampled[column] = (
                    data[column]
                    .resample(self.frequency)
                    .last()
                )

        resampled.reset_index(inplace=True)

        return resampled