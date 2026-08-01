class MissingValueHandler:

    def transform(self, df):
        """
        Missing value handling
        """

        df = df.ffill()

        df = df.bfill()

        return df