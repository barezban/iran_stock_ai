import pandas as pd


class MetadataLoader:

    def load(self, filepath):

        return pd.read_csv(filepath)