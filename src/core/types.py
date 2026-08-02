"""Shared type aliases for data, modeling, and ranking contracts."""

from __future__ import annotations

from datetime import date, datetime
from os import PathLike
from pathlib import Path
from typing import TypeAlias

import pandas as pd

from .stock_data import StockData


DataFrame: TypeAlias = pd.DataFrame
Target: TypeAlias = pd.Series | pd.DataFrame
OptionalDataFrame: TypeAlias = pd.DataFrame | None

Symbol: TypeAlias = str
TradingTimestamp: TypeAlias = pd.Timestamp
DateLike: TypeAlias = str | date | datetime | pd.Timestamp
PathLikeValue: TypeAlias = str | Path | PathLike[str]

StockDictionary: TypeAlias = dict[Symbol, StockData]
FeatureList: TypeAlias = list[str]
FeatureNames: TypeAlias = tuple[str, ...]
SampleWeight: TypeAlias = pd.Series
RankingGroup: TypeAlias = pd.Series
