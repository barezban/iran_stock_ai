class OutlierDetector:
    """
    Outlier detection
    """

    def transform(self, df):

        df = df[df["Volume"] >= 0]

        return df