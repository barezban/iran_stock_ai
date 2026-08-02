"""Focused tests for validated symbol-master metadata loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.loaders import (
    MetadataLoader,
    MetadataLoaderConfig,
    MetadataValidationError,
    SourceAccessError,
    SourceTooLargeError,
)


def _write_metadata(path: Path, rows: list[dict[str, object]], **kwargs: object) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, **kwargs)


def _valid_rows() -> list[dict[str, object]]:
    return [
        {
            "Symbol": " خودرو ",
            "Industry": " خودرو ",
            "ListingDate": "2001-01-02",
            "Board": " اصلی ",
            "IsActive": "فعال",
            "TickerId": 20,
        },
        {
            "Symbol": "فملی",
            "Industry": "فلزات",
            "ListingDate": "2000-01-01",
            "Board": "فرعی",
            "IsActive": "no",
            "TickerId": 10,
        },
    ]


def test_load_normalizes_types_sorts_symbols_and_preserves_optional_columns(
    tmp_path: Path,
) -> None:
    source = tmp_path / "metadata.csv"
    _write_metadata(source, _valid_rows())

    result = MetadataLoader().load(source)

    assert result["Symbol"].tolist() == sorted(["خودرو", "فملی"])
    assert result.set_index("Symbol").loc["خودرو", "Industry"] == "خودرو"
    assert result.set_index("Symbol").loc["خودرو", "Board"] == "اصلی"
    assert pd.api.types.is_datetime64_any_dtype(result["ListingDate"])
    assert result.set_index("Symbol")["IsActive"].to_dict() == {
        "خودرو": True,
        "فملی": False,
    }
    assert "TickerId" in result


@pytest.mark.parametrize(
    "symbols",
    [
        ("FOLD", "fold"),
        ("e\N{COMBINING ACUTE ACCENT}", "\N{LATIN SMALL LETTER E WITH ACUTE}"),
    ],
)
def test_load_rejects_symbols_duplicated_after_normalization(
    tmp_path: Path, symbols: tuple[str, str]
) -> None:
    source = tmp_path / "metadata.csv"
    rows = _valid_rows()
    rows[0]["Symbol"], rows[1]["Symbol"] = symbols
    _write_metadata(source, rows)

    with pytest.raises(MetadataValidationError, match="unique after normalization"):
        MetadataLoader().load(source)


def test_load_reports_missing_required_column_with_source_context(tmp_path: Path) -> None:
    source = tmp_path / "metadata.csv"
    rows = _valid_rows()
    for row in rows:
        row.pop("Board")
    _write_metadata(source, rows)

    with pytest.raises(MetadataValidationError, match=str(source)) as error:
        MetadataLoader().load(source)

    assert isinstance(error.value.__cause__, MetadataValidationError)
    assert "Board" in str(error.value)


@pytest.mark.parametrize("column,value", [("Symbol", "  "), ("Industry", None)])
def test_load_rejects_blank_or_missing_required_values(
    tmp_path: Path, column: str, value: object
) -> None:
    source = tmp_path / "metadata.csv"
    rows = _valid_rows()
    rows[0][column] = value
    _write_metadata(source, rows)

    with pytest.raises(MetadataValidationError):
        MetadataLoader().load(source)


@pytest.mark.parametrize("listing_date", ["not-a-date", "2999-01-01"])
def test_load_rejects_invalid_or_future_listing_dates(
    tmp_path: Path, listing_date: str
) -> None:
    source = tmp_path / "metadata.csv"
    rows = _valid_rows()
    rows[0]["ListingDate"] = listing_date
    _write_metadata(source, rows)

    with pytest.raises(MetadataValidationError, match="Listing dates"):
        MetadataLoader().load(source)


def test_load_can_allow_future_listing_dates(tmp_path: Path) -> None:
    source = tmp_path / "metadata.csv"
    rows = _valid_rows()
    rows[0]["ListingDate"] = "2100-01-01"
    _write_metadata(source, rows)

    result = MetadataLoader(
        MetadataLoaderConfig(allow_future_listing_dates=True)
    ).load(source)

    assert result["ListingDate"].max() == pd.Timestamp("2100-01-01")


def test_load_rejects_unknown_active_status(tmp_path: Path) -> None:
    source = tmp_path / "metadata.csv"
    rows = _valid_rows()
    rows[0]["IsActive"] = "maybe"
    _write_metadata(source, rows)

    with pytest.raises(MetadataValidationError, match="maybe"):
        MetadataLoader().load(source)


def test_custom_schema_and_delimiter_are_supported(tmp_path: Path) -> None:
    source = tmp_path / "metadata.csv"
    _write_metadata(
        source,
        [
            {
                "ticker": "AAA",
                "sector": "Metals",
                "listed": "2020/01/02",
                "market": "Main",
                "enabled": "Y",
            }
        ],
        sep=";",
    )
    config = MetadataLoaderConfig(
        symbol_column="ticker",
        industry_column="sector",
        listing_date_column="listed",
        board_column="market",
        active_column="enabled",
        delimiter=";",
        date_format="%Y/%m/%d",
        true_values=("Y",),
        false_values=("N",),
    )

    result = MetadataLoader(config).load(source)

    assert result.loc[0, "ticker"] == "AAA"
    assert bool(result.loc[0, "enabled"])


@pytest.mark.parametrize("source_kind", ["missing", "directory", "extension", "empty"])
def test_load_rejects_invalid_sources(tmp_path: Path, source_kind: str) -> None:
    source = tmp_path / "metadata.csv"
    if source_kind == "directory":
        source.mkdir()
    elif source_kind == "extension":
        source = tmp_path / "metadata.txt"
        source.write_text("data", encoding="utf-8")
    elif source_kind == "empty":
        source.touch()

    with pytest.raises(SourceAccessError):
        MetadataLoader().load(source)


def test_load_enforces_file_size_limit(tmp_path: Path) -> None:
    source = tmp_path / "metadata.csv"
    source.write_text("too large", encoding="utf-8")

    with pytest.raises(SourceTooLargeError):
        MetadataLoader(MetadataLoaderConfig(max_file_size_bytes=1)).load(source)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"industry_column": "Symbol"},
        {"true_values": ("yes",), "false_values": ("YES",)},
        {"delimiter": "::"},
    ],
)
def test_config_rejects_ambiguous_schema(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        MetadataLoaderConfig(**kwargs)  # type: ignore[arg-type]
