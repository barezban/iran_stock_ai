from dataclasses import dataclass
import pandas as pd


@dataclass
class Dataset:
    """
    Train / Validation / Test datasets.
    """

    X_train: pd.DataFrame

    y_train: pd.DataFrame

    X_valid: pd.DataFrame

    y_valid: pd.DataFrame

    X_test: pd.DataFrame

    y_test: pd.DataFrame