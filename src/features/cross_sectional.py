"""
===============================================================================
Cross Sectional Features
===============================================================================

Universe-level feature engineering.

Unlike technical indicators that operate on one symbol,
cross-sectional features compare each symbol against the entire market universe.

Examples:

- return percentile
- volume percentile
- momentum rank
- volatility rank

Design Principles
-----------------
1. Universe aware
2. No look-ahead bias
3. Configuration driven
4. Ranking based
5. Compatible with ranking models
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import FeatureGenerator

@dataclass(slots=True)
class CrossSectionalConfig:

    enabled: bool = True

    copy: bool = True

    dtype: str = "float32"

    minimum_symbols: int = 20

    ###########################################################################
    # Ranking method
    ###########################################################################

    ranking_method: str = "percentile"

    ###########################################################################
    # Output
    ###########################################################################

    add_rank_features: bool = True

    add_zscore_features: bool = True

class CrossSectionalFeatures(FeatureGenerator):

    def __init__(
        self,
        config: CrossSectionalConfig | None = None,
    ) -> None:

        super().__init__()

        self.config = (
            config
            or CrossSectionalConfig()
        )

        self._feature_columns: list[str] = []

    def _validate(
        self,
        universe: dict[str, pd.DataFrame],
    ) -> None:
        if not isinstance(
            universe,
            dict,
        ):
            raise TypeError("Universe must be dictionary of symbol -> dataframe")

        if len(universe) < self.config.minimum_symbols:
            raise ValueError(
                f"Universe requires at least {self.config.minimum_symbols} symbols"
            )

        for symbol, df in universe.items():
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"{symbol} must contain DataFrame")

    def _build_cache(
        self,
        universe: dict[str, pd.DataFrame],
    ) -> CrossSectionalCache:
        symbols = list(universe.keys())

        latest_date = None

        if len(universe) > 0:
            first_df = next(iter(universe.values()))

            if "date" in first_df.columns:
                latest_date = first_df["date"].iloc[-1]

        return CrossSectionalCache(
            symbols=symbols,
            number_of_symbols=len(symbols),
            latest_date=latest_date,
        )

    def transform(
        self,
        universe: dict[str, pd.DataFrame],
    ) -> dict[str, pd.DataFrame]:
        self._validate(universe)

        data = {
            symbol: (df.copy() if self.config.copy else df)
            for symbol, df in universe.items()
        }

        cache = self._build_cache(data)

        ###########################################################################
        # Future iterations
        ###########################################################################

        # Iteration 2:
        # return ranking features

        # Iteration 3:
        # momentum ranks

        # Iteration 4:
        # volume ranks

        # Iteration 5:
        # volatility ranks

        return data

    @staticmethod
    def _percentile_rank(
        series: pd.Series,
    ) -> pd.Series:
        """
        Convert values into market percentile.

        Output:

        0.0 -> weakest

        1.0 -> strongest
        """

        return series.rank(
            pct=True,
            method="average",
        ).astype(np.float32)

    @staticmethod
    def _zscore(
        series: pd.Series,
    ) -> pd.Series:
        """
        Standardized cross-sectional score.
        """

        mean = series.mean()

        std = series.std()

        if std == 0:
            return pd.Series(
                0.0,
                index=series.index,
                dtype=np.float32,
            )

        return ((series - mean) / std).astype(np.float32)