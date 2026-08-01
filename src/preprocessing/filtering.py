class LiquidityFilter:

    def __init__(self,

                 min_volume=1000):

        self.min_volume = min_volume

    def transform(self, df):

        return df[
            df["Volume"] >= self.min_volume
        ]