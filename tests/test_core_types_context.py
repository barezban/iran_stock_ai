"""Tests for shared core types and validated runtime context."""

from __future__ import annotations

from datetime import date, datetime
from typing import get_args, get_type_hints

import pandas as pd
import pytest

from config.settings import Settings
from src.core.context import Context
from src.core.stock_data import StockData
from src.core.types import (
    DateLike,
    FeatureList,
    FeatureNames,
    OptionalDataFrame,
    StockDictionary,
    Target,
)
from src.loaders.stock_directory_loader import StockDirectoryLoader


def test_stock_dictionary_matches_loader_output_contract() -> None:
    key_type, value_type = get_args(StockDictionary)
    return_type = get_type_hints(StockDirectoryLoader.load)["return"]

    assert key_type is str
    assert value_type is StockData
    assert return_type == StockDictionary


def test_modern_collection_and_dataframe_aliases() -> None:
    assert get_args(FeatureList) == (str,)
    assert get_args(FeatureNames) == (str, ...)
    assert type(None) in get_args(OptionalDataFrame)
    assert pd.Series in get_args(Target)
    assert pd.DataFrame in get_args(Target)


@pytest.mark.parametrize(
    "value",
    [
        "2025-01-01",
        date(2025, 1, 1),
        datetime(2025, 1, 1, 12, 30),
        pd.Timestamp("2025-01-01"),
    ],
)
def test_context_normalizes_supported_date_values(value: DateLike) -> None:
    context = Context(settings=Settings(), current_date=value, fold=2)

    assert isinstance(context.current_date, pd.Timestamp)
    assert context.has_current_date
    assert context.fold == 2


def test_context_supports_absent_current_date() -> None:
    context = Context(settings=Settings())

    assert context.current_date is None
    assert not context.has_current_date


def test_context_rejects_invalid_fold() -> None:
    with pytest.raises(ValueError, match="fold cannot be negative"):
        Context(settings=Settings(), fold=-1)


def test_context_rejects_invalid_date() -> None:
    with pytest.raises((ValueError, pd.errors.ParserError)):
        Context(settings=Settings(), current_date="not-a-date")


def test_context_requires_validated_settings() -> None:
    with pytest.raises(TypeError, match="Settings instance"):
        Context(settings=object())  # type: ignore[arg-type]
