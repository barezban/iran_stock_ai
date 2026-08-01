import pandas as pd


class FinancialDataValidator:

    def transform(self, df: pd.DataFrame):
        """
        performs financial validation.
        Validate OHLCV integrity.
        """

        assert (df["High"] >= df["Low"]).all()

        assert (df["High"] >= df["Open"]).all()

        assert (df["High"] >= df["Close"]).all()

        assert (df["Low"] <= df["Open"]).all()

        assert (df["Low"] <= df["Close"]).all()

        assert (df["Volume"] >= 0).all()

        return df