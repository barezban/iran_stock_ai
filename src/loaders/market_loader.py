from pathlib import Path

import pandas as pd

from config.constants import DATE_COLUMN


class MarketLoader:

    def load(self, filepath):

        df = pd.read_csv(filepath)

        df.sort_values(DATE_COLUMN, inplace=True)

        df.reset_index(drop=True, inplace=True)

        return df
