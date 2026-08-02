"""Defensive and failure-path tests for the loader subsystem."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from config.paths import Paths
from src.loaders import (
    BaseLoader,
    CSVLoader,
    CSVLoaderConfig,
    CSVParseError,
    LoaderConfigurationError,
    LoaderExecutionError,
    LoaderFactory,
    MarketDataValidationError,
    MarketLoader,
    MarketLoaderConfig,
    MetadataLoader,
    MetadataLoaderConfig,
    MetadataValidationError,
    SourceAccessError,
    SourceProvenance,
    StockDirectoryLoaderConfig,
    loader_error_boundary,
    configuration_fingerprint,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"encoding": " "},
        {"decimal": ".."},
        {"thousands": "--"},
        {"required_extension": "csv"},
    ],
)
def test_csv_config_rejects_remaining_invalid_options(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CSVLoaderConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"date_column": ""},
        {"encoding": " "},
        {"delimiter": "::"},
        {"delimiter": ".", "decimal": "."},
        {"thousands": "--"},
        {"max_file_size_bytes": 0},
        {"required_extension": "csv"},
    ],
)
def test_market_config_rejects_remaining_invalid_options(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        MarketLoaderConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"symbol_column": ""},
        {"encoding": " "},
        {"max_file_size_bytes": 0},
        {"true_values": (), "false_values": ("no",)},
        {"required_extension": "csv"},
    ],
)
def test_metadata_config_rejects_remaining_invalid_options(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        MetadataLoaderConfig(**kwargs)  # type: ignore[arg-type]


def test_directory_config_rejects_invalid_extension() -> None:
    with pytest.raises(ValueError, match="file_extension"):
        StockDirectoryLoaderConfig(file_extension="csv")


def test_base_loader_placeholder_is_defensive() -> None:
    with pytest.raises(NotImplementedError):
        BaseLoader.load(object(), object())


@pytest.mark.parametrize(
    ("loader", "raised", "expected"),
    [
        (CSVLoader(), UnicodeDecodeError("utf-8", b"x", 0, 1, "bad"), CSVParseError),
        (CSVLoader(), pd.errors.ParserError("bad row"), CSVParseError),
        (CSVLoader(), OSError("read failed"), SourceAccessError),
        (MarketLoader(), UnicodeDecodeError("utf-8", b"x", 0, 1, "bad"), CSVParseError),
        (MarketLoader(), pd.errors.ParserError("bad row"), CSVParseError),
        (MarketLoader(), OSError("read failed"), SourceAccessError),
        (MetadataLoader(), UnicodeDecodeError("utf-8", b"x", 0, 1, "bad"), CSVParseError),
        (MetadataLoader(), pd.errors.ParserError("bad row"), CSVParseError),
        (MetadataLoader(), OSError("read failed"), SourceAccessError),
    ],
)
def test_pandas_backend_failures_are_translated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    loader: object,
    raised: Exception,
    expected: type[Exception],
) -> None:
    source = tmp_path / "source.csv"
    source.write_text("non-empty", encoding="utf-8")

    def fail(*args: object, **kwargs: object) -> pd.DataFrame:
        raise raised

    monkeypatch.setattr(pd, "read_csv", fail)

    with pytest.raises(expected) as captured:
        loader.load(source)  # type: ignore[attr-defined]

    assert captured.value.__cause__ is raised


@pytest.mark.parametrize("loader", [CSVLoader(), MarketLoader(), MetadataLoader()])
def test_source_stat_failures_are_translated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    loader: object,
) -> None:
    source = tmp_path / "source.csv"
    monkeypatch.setattr(Path, "exists", lambda self: True)
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    def fail_stat(self: Path) -> object:
        raise OSError("stat failed")

    monkeypatch.setattr(Path, "stat", fail_stat)

    with pytest.raises(SourceAccessError, match="inspect") as captured:
        loader._validate_source(source)  # type: ignore[attr-defined]

    assert isinstance(captured.value.__cause__, OSError)


def test_market_loader_rejects_empty_file(tmp_path: Path) -> None:
    source = tmp_path / "market.csv"
    source.touch()

    with pytest.raises(SourceAccessError, match="empty"):
        MarketLoader().load(source)


def _market_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"]),
            "TEDPIX_Close": [2_000_000.0],
            "EqualWeight_Close": [700_000.0],
            "AdvanceCount": [300.0],
            "DeclineCount": [200.0],
            "UpVolume": [1_000.0],
            "DownVolume": [800.0],
            "MarketTurnover": [10_000.0],
            "MoneyFlow": [50.0],
        }
    )


def test_market_validator_rejects_empty_duplicate_columns_and_missing_dates() -> None:
    loader = MarketLoader()
    with pytest.raises(MarketDataValidationError, match="empty"):
        loader.validate(pd.DataFrame())

    duplicate_columns = _market_frame()
    duplicate_columns.columns = ["Date", "Date", *duplicate_columns.columns[2:]]
    with pytest.raises(MarketDataValidationError, match="unique"):
        loader.validate(duplicate_columns)

    missing_date = _market_frame()
    missing_date.loc[0, "Date"] = pd.NaT
    with pytest.raises(MarketDataValidationError, match="cannot be missing"):
        loader.validate(missing_date)


def test_market_validator_rejects_non_numeric_context() -> None:
    frame = _market_frame()
    frame["MoneyFlow"] = "invalid"

    with pytest.raises(MarketDataValidationError, match="numeric"):
        MarketLoader().validate(frame)


def test_metadata_validator_rejects_empty_duplicate_columns_and_future_date() -> None:
    loader = MetadataLoader()
    with pytest.raises(MetadataValidationError, match="empty"):
        loader.validate_and_normalize(pd.DataFrame())

    duplicate_columns = pd.DataFrame(
        [["A", "Metals", "2000-01-01", "Main", "true"]],
        columns=["Symbol", "Industry", "ListingDate", "Board", "Board"],
    )
    with pytest.raises(MetadataValidationError, match="unique"):
        loader.validate_and_normalize(duplicate_columns)

    future = pd.DataFrame(
        {
            "Symbol": ["A"],
            "Industry": ["Metals"],
            "ListingDate": ["2100-01-01"],
            "Board": ["Main"],
            "IsActive": ["true"],
        }
    )
    with pytest.raises(MetadataValidationError, match="future"):
        loader.validate_and_normalize(future)


@pytest.mark.parametrize("option", ["paths", "stock_loader", "logger"])
def test_factory_rejects_every_directory_only_option_for_scalar_loaders(
    tmp_path: Path, option: str
) -> None:
    kwargs: dict[str, object]
    if option == "paths":
        kwargs = {option: Paths(project_root=tmp_path)}
    elif option == "stock_loader":
        kwargs = {option: CSVLoader()}
    else:
        kwargs = {option: logging.getLogger("tests.edge")}

    with pytest.raises(LoaderConfigurationError, match=option):
        LoaderFactory.create("metadata", **kwargs)  # type: ignore[arg-type]


def test_error_boundary_supports_calls_without_instance_or_source() -> None:
    @loader_error_boundary
    def fail() -> None:
        raise RuntimeError("failed")

    with pytest.raises(LoaderExecutionError) as captured:
        fail()

    assert captured.value.loader_name == "Loader"
    assert captured.value.source is None


def _provenance(**overrides: object) -> SourceProvenance:
    values: dict[str, object] = {
        "source_path": Path("/tmp/source.csv"),
        "source_sha256": "a" * 64,
        "source_size_bytes": 1,
        "source_modified_at": datetime.now(UTC),
        "loaded_at": datetime.now(UTC),
        "loader_name": "CSVLoader",
        "loader_config_sha256": "b" * 64,
    }
    values.update(overrides)
    return SourceProvenance(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_path": Path("relative.csv")},
        {"source_sha256": "not-a-digest"},
        {"source_size_bytes": 0},
        {"loader_name": " "},
        {"loaded_at": datetime.now()},
    ],
)
def test_source_provenance_rejects_invalid_audit_metadata(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        _provenance(**overrides)


def test_configuration_fingerprint_canonicalizes_paths_and_unknown_objects() -> None:
    class CustomValue:
        def __repr__(self) -> str:
            return "custom-value"

    first = configuration_fingerprint({"path": Path("data/file.csv")})
    second = configuration_fingerprint({"value": CustomValue()})

    assert len(first) == 64
    assert len(second) == 64
    assert first != second
