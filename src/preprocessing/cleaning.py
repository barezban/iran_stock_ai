import pandas as pd


class DataCleaner:

    def transform(self, df: pd.DataFrame):
        """
        General cleaning
        """

        df = df.copy()

        df.sort_values("Date", inplace=True)

        df.drop_duplicates(inplace=True)

        df.reset_index(drop=True, inplace=True)

        return df