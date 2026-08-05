"""Integration tests for relaxed raw ingestion and strict cleaned output."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from config.paths import Paths
from src.core.exceptions import DataValidationError
from src.loaders import CSVLoader, CSVLoaderConfig
from src.preprocessing.cleaning import DataCleaner, DataCleaningConfig
from src.preprocessing.preprocessing_pipeline import PreprocessingPipeline


def _raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-03", "2025-01-01", "2025-01-02"],
            JALALI_DATE_COLUMN: ["1403-10-14", "1403-10-12", "1403-10-13"],
            WEEKDAY_COLUMN: ["Friday", "Wednesday", "Thursday"],
            VALUE: [1_300_000.0, 0.0, 1_200_000.0],
            VOLUME: [12_000.0, 0.0, 11_000.0],
            OPEN: [110.0, 0.0, 105.0],
            HIGH: [115.0, 0.0, 110.0],
            LOW: [105.0, 0.0, 106.0],
            CLOSE: [118.0, 0.0, 112.0],
            FINAL: [117.0, 0.0, 111.0],
        }
    )


def _write(tmp_path: Path, frame: pd.DataFrame) -> Path:
    path = tmp_path / "FOLD.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_default_loader_admits_repairable_prices_with_relaxed_identity(
    tmp_path: Path,
) -> None:
    stock = CSVLoader().load(_write(tmp_path, _raw_frame()))

    assert not stock.enforce_price_bounds
    assert not stock.enforce_positive_prices
    assert stock.row_count == 3
    assert stock.provenance is not None


def test_strict_loader_remains_available_for_clean_sources(tmp_path: Path) -> None:
    loader = CSVLoader(
        CSVLoaderConfig(
            enforce_price_bounds=True,
            enforce_positive_prices=True,
        )
    )

    with pytest.raises(DataValidationError):
        loader.load(_write(tmp_path, _raw_frame()))


def test_default_preprocessing_repairs_and_promotes_strict_stock(
    tmp_path: Path,
) -> None:
    stock = CSVLoader().load(_write(tmp_path, _raw_frame()))

    result = PreprocessingPipeline(
        paths=Paths(project_root=tmp_path)
    ).fit_transform(stock)

    assert result.row_count == 2
    assert result.enforce_price_bounds
    assert result.enforce_positive_prices
    assert not result.allow_missing_prices
    assert result.data[DATE_COLUMN].is_monotonic_increasing
    assert (result.data.loc[:, (OPEN, HIGH, LOW, CLOSE, FINAL)] > 0).all().all()
    assert (result.data[HIGH] >= result.data[[OPEN, CLOSE]].max(axis=1)).all()
    assert (result.data[LOW] <= result.data[[OPEN, CLOSE]].min(axis=1)).all()
    assert result.provenance is stock.provenance


def test_non_positive_error_policy_rejects_instead_of_dropping() -> None:
    cleaner = DataCleaner(
        DataCleaningConfig(non_positive_price_policy="error")
    )

    with pytest.raises(ValueError, match="non-positive"):
        cleaner.transform_frame(_raw_frame())


def test_cleaner_rejects_source_containing_only_price_sentinels() -> None:
    frame = _raw_frame().iloc[[1]].copy()

    with pytest.raises(ValueError, match="removed every"):
        DataCleaner().transform_frame(frame)
