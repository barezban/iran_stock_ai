from pathlib import Path

from config.paths import DEFAULT_PATHS, Paths

from .csv_loader import CSVLoader


class StockDirectoryLoader:
    """
    Loads every stock CSV
    from data/raw.
    """

    def __init__(self, paths: Paths = DEFAULT_PATHS):

        self.loader = CSVLoader()
        self.paths = paths

    def load(self):

        stocks = {}

        files = sorted(

            Path(

                self.paths.raw_data_dir

            ).glob("*.csv")

        )

        for file in files:

            stock = self.loader.load(file)

            stocks[stock.symbol] = stock

        return stocks
