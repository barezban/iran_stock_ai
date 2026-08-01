from pathlib import Path

from config.paths import Paths

from .csv_loader import CSVLoader


class StockDirectoryLoader:
    """
    Loads every stock CSV
    from data/raw.
    """

    def __init__(self):

        self.loader = CSVLoader()

    def load(self):

        stocks = {}

        files = sorted(

            Path(

                Paths.RAW_DATA_DIR

            ).glob("*.csv")

        )

        for file in files:

            stock = self.loader.load(file)

            stocks[stock.symbol] = stock

        return stocks