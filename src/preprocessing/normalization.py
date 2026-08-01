import numpy as np


class PriceNormalizer:
    """
    normalizes raw prices for chart-independent analysis
    """

    def transform(self, df):

        df = df.copy()

        df["LogClose"] = np.log(df["Close"])

        return df