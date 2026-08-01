from pathlib import Path

import pandas as pd


class MarketLoader:

    def load(self, filepath):

        df = pd.read_csv(filepath)

        df.sort_values("Date", inplace=True)

        df.reset_index(drop=True, inplace=True)

        return df