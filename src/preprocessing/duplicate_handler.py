from config.constants import DATE_COLUMN


class DuplicateHandler:

    def transform(self, df):
        """
        Duplicate removal
        """

        return df.drop_duplicates(
            subset=[DATE_COLUMN],
            keep="last"
        )
