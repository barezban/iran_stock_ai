import pandas as pd

from config.constants import DATE_COLUMN


class DataCleaner:

    def transform(self, df: pd.DataFrame):
        """
        General cleaning
        """

        df = df.copy()

        df.sort_values(DATE_COLUMN, inplace=True)

        df.drop_duplicates(inplace=True)

        df.reset_index(drop=True, inplace=True)

        return df
