class DuplicateHandler:

    def transform(self, df):
        """
        Duplicate removal
        """

        return df.drop_duplicates(
            subset=["Date"],
            keep="last"
        )