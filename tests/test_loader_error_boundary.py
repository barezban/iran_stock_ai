"""Tests for consistent public loader exception boundaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.loaders import (
    CSVLoader,
    LoaderExecutionError,
    SourceAccessError,
    StockDirectoryLoader,
)


def test_expected_loader_errors_are_preserved(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"

    with pytest.raises(SourceAccessError) as captured:
        CSVLoader().load(missing)

    assert type(captured.value) is SourceAccessError
    assert not isinstance(captured.value, LoaderExecutionError)


def test_unexpected_failure_is_wrapped_with_operation_and_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "stock.csv"
    source.write_text("not-empty", encoding="utf-8")

    def fail_unexpectedly(*args: object, **kwargs: object) -> pd.DataFrame:
        raise RuntimeError("parser backend crashed")

    monkeypatch.setattr(pd, "read_csv", fail_unexpectedly)

    with pytest.raises(LoaderExecutionError, match="parser backend crashed") as captured:
        CSVLoader().load(source)

    error = captured.value
    assert error.loader_name == "CSVLoader"
    assert error.operation == "load"
    assert error.source == source
    assert error.cause_type == "RuntimeError"
    assert isinstance(error.__cause__, RuntimeError)


def test_directory_orchestration_failure_crosses_same_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = StockDirectoryLoader()

    def fail_resolution(source: object) -> Path:
        raise RuntimeError("directory service unavailable")

    monkeypatch.setattr(loader, "_resolve_directory", fail_resolution)

    with pytest.raises(LoaderExecutionError) as captured:
        loader.load_with_report(tmp_path)

    assert captured.value.loader_name == "StockDirectoryLoader"
    assert captured.value.operation == "load_with_report"
    assert captured.value.source == tmp_path


def test_nested_directory_boundaries_do_not_double_wrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = StockDirectoryLoader()

    def fail_resolution(source: object) -> Path:
        raise RuntimeError("directory service unavailable")

    monkeypatch.setattr(loader, "_resolve_directory", fail_resolution)

    with pytest.raises(LoaderExecutionError) as captured:
        loader.load(tmp_path)

    assert captured.value.operation == "load_with_report"
    assert isinstance(captured.value.__cause__, RuntimeError)


def test_process_control_exceptions_are_never_wrapped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "stock.csv"
    source.write_text("not-empty", encoding="utf-8")

    def interrupt(*args: object, **kwargs: object) -> pd.DataFrame:
        raise KeyboardInterrupt

    monkeypatch.setattr(pd, "read_csv", interrupt)

    with pytest.raises(KeyboardInterrupt):
        CSVLoader().load(source)
