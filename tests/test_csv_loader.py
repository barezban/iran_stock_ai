"""Tests for configuration-driven, safe stock CSV ingestion."""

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
from src.core.exceptions import DataValidationError
from src.loaders import (
    CSVLoader,
    CSVLoaderConfig,
    CSVParseError,
    SourceAccessError,
    SourceTooLargeError,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-02", "2025-01-01"],
            JALALI_DATE_COLUMN: ["1403-10-13", "1403-10-12"],
            WEEKDAY_COLUMN: ["Thursday", "Wednesday"],
            VALUE: [1_200_000, 1_000_000],
            VOLUME: [11_000, 10_000],
            OPEN: [105.0, 100.0],
            HIGH: [115.0, 110.0],
            LOW: [100.0, 95.0],
            CLOSE: [112.0, 105.0],
            FINAL: [111.0, 104.0],
        }
    )


def test_default_loader_parses_types_and_sorts_dates(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    _frame().to_csv(path, index=False, encoding="utf-8-sig")

    stock = CSVLoader().load(path)

    assert stock.symbol == "FOLD"
    assert pd.api.types.is_datetime64_any_dtype(stock.data[DATE_COLUMN])
    assert stock.data[DATE_COLUMN].is_monotonic_increasing
    assert str(stock.data[OPEN].dtype) == "float64"
    assert str(stock.data[JALALI_DATE_COLUMN].dtype) == "string"


def test_loader_normalizes_real_world_lowercase_price_headers(tmp_path: Path) -> None:
    path = tmp_path / "کگل.csv"
    frame = _frame().rename(
        columns={
            VALUE: "value",
            VOLUME: "volume",
            OPEN: "open",
            HIGH: "high",
            LOW: "low",
            CLOSE: "close",
            FINAL: "final",
        }
    )
    frame.to_csv(path, index=False, encoding="utf-8-sig")

    stock = CSVLoader().load(path)

    assert stock.symbol == "کگل"
    assert list(stock.data.columns) == list(_frame().columns)
    assert all(
        str(stock.data[column].dtype) == "float64"
        for column in (VALUE, VOLUME, OPEN, HIGH, LOW, CLOSE, FINAL)
    )


def test_loader_rejects_headers_that_collide_after_normalization(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    frame = _frame()
    frame["open"] = frame[OPEN]
    frame.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="canonical normalization"):
        CSVLoader().load(path)


def test_price_bound_validation_can_be_explicitly_relaxed_for_raw_inspection(
    tmp_path: Path,
) -> None:
    path = tmp_path / "FOLD.csv"
    frame = _frame()
    frame.loc[0, HIGH] = frame.loc[0, CLOSE] - 1
    frame.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="High"):
        CSVLoader().load(path)

    stock = CSVLoader(
        CSVLoaderConfig(enforce_price_bounds=False)
    ).load(path)

    assert not stock.enforce_price_bounds
    assert stock.row_count == 2


def test_positive_price_validation_can_be_explicitly_relaxed_for_raw_inspection(
    tmp_path: Path,
) -> None:
    path = tmp_path / "FOLD.csv"
    frame = _frame()
    frame.loc[0, [OPEN, HIGH, LOW, CLOSE, FINAL]] = 0
    frame.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="positive"):
        CSVLoader().load(path)

    stock = CSVLoader(
        CSVLoaderConfig(
            enforce_price_bounds=False,
            enforce_positive_prices=False,
        )
    ).load(path)

    assert not stock.enforce_positive_prices
    assert stock.data.loc[1, OPEN] == 0


def test_custom_delimiter_and_decimal_are_supported(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    _frame().to_csv(
        path,
        index=False,
        sep=";",
        decimal=",",
        encoding="utf-8",
    )
    loader = CSVLoader(
        CSVLoaderConfig(
            encoding="utf-8",
            delimiter=";",
            decimal=",",
        )
    )

    stock = loader.load(path)

    assert stock.row_count == 2
    assert stock.data[CLOSE].iloc[-1] == pytest.approx(112.0)


def test_configuration_is_validated_and_dtype_mapping_is_immutable() -> None:
    config = CSVLoaderConfig()

    with pytest.raises(TypeError):
        config.dtypes[OPEN] = "object"  # type: ignore[index]
    with pytest.raises(ValueError, match="delimiter"):
        CSVLoaderConfig(delimiter="||")
    with pytest.raises(ValueError, match="must differ"):
        CSVLoaderConfig(delimiter=".", decimal=".")
    with pytest.raises(ValueError, match="max_file_size_bytes"):
        CSVLoaderConfig(max_file_size_bytes=0)


def test_missing_source_raises_contextual_access_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"

    with pytest.raises(SourceAccessError, match=str(missing)):
        CSVLoader().load(missing)


def test_directory_source_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceAccessError, match="not a file"):
        CSVLoader().load(tmp_path)


def test_wrong_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.txt"
    path.write_text("content", encoding="utf-8")

    with pytest.raises(SourceAccessError, match="must use '.csv'"):
        CSVLoader().load(path)


def test_empty_file_is_rejected_before_pandas(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    path.touch()

    with pytest.raises(SourceAccessError, match="is empty"):
        CSVLoader().load(path)


def test_oversized_source_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    path.write_text("more than ten bytes", encoding="utf-8")
    loader = CSVLoader(CSVLoaderConfig(max_file_size_bytes=10))

    with pytest.raises(SourceTooLargeError, match="configured maximum"):
        loader.load(path)


def test_decoding_failure_is_wrapped(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(CSVParseError, match="Unable to decode") as captured:
        CSVLoader(CSVLoaderConfig(encoding="utf-8")).load(path)

    assert isinstance(captured.value.__cause__, UnicodeError)


def test_schema_failure_includes_source_path(tmp_path: Path) -> None:
    path = tmp_path / "FOLD.csv"
    pd.DataFrame({DATE_COLUMN: ["2025-01-01"]}).to_csv(path, index=False)

    with pytest.raises(DataValidationError, match=str(path)) as captured:
        CSVLoader().load(path)

    assert isinstance(captured.value.__cause__, DataValidationError)
