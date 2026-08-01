from dataclasses import dataclass
import pandas as pd


@dataclass
class StockData:
    """
    Holds one stock history.
    """

    symbol: str

    data: pd.DataFrame