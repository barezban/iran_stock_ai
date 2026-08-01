import pandas as pd

from config.constants import (
    DATE_COLUMN,
    OPEN,
    HIGH,
    LOW,
    CLOSE,
    VOLUME
)


class DataValidator:

    REQUIRED_COLUMNS = [

        DATE_COLUMN,
        OPEN,
        HIGH,
        LOW,
        CLOSE,
        VOLUME
    ]

    @classmethod
    def validate(cls, df: pd.DataFrame):

        missing = [

            c for c in cls.REQUIRED_COLUMNS

            if c not in df.columns

        ]

        if missing:

            raise ValueError(

                f"Missing columns: {missing}"

            )

        if df.empty:

            raise ValueError("Empty dataframe.")

        return True