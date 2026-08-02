from pathlib import Path

import pandas as pd

from config.constants import DATE_COLUMN
from src.core.stock_data import StockData

from .validator import DataValidator


class CSVLoader:
    """
    Loads one stock CSV file.
    """

    def load(self, filepath):

        filepath = Path(filepath)

        df = pd.read_csv(filepath)

        DataValidator.validate(df)

        df.sort_values(DATE_COLUMN, inplace=True)

        df.reset_index(drop=True, inplace=True)

        symbol = filepath.stem

        return StockData(

            symbol=symbol,

            data=df

        )
