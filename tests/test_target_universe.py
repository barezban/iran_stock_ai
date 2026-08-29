"""Tests for bounded parallel target generation across a stock universe."""

from __future__ import annotations

import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, DATE_COLUMN, FINAL, HIGH, LOW, OPEN
from config.paths import Paths
from src.core.stock_data import StockData
from src.targets import (
    TargetConfig,
    TargetPersistence,
    TargetPersistenceConfig,
    UniverseTargetConfig,
    UniverseTargetGenerationError,
    UniverseTargetPipeline,
)


def _frame(scale: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: [92.0, 102.0, 110.0, 108.0, 112.0, 111.0, 113.0],
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=pd.date_range("2024-01-01", periods=7, freq="D", name=DATE_COLUMN),
    ).mul(scale)


def _stock(symbol: str) -> StockData:
    frame = _frame().reset_index()
    frame["J-Date"] = "1402-01-01"
    frame["Weekday"] = "Monday"
    frame["Value"] = 1_000.0
    frame["Volume"] = 100.0
    frame[FINAL] = frame[CLOSE]
    return StockData(symbol=symbol, data=frame)


def _pipeline(
    tmp_path,
    *,
    error_policy: str = "raise",
    cache_enabled: bool = False,
    max_workers: int = 2,
) -> UniverseTargetPipeline:
    return UniverseTargetPipeline(
        TargetConfig(horizons=(2, 3)),
        paths=Paths(project_root=tmp_path),
        config=UniverseTargetConfig(
            max_workers=max_workers,
            error_policy=error_policy,  # type: ignore[arg-type]
            cache_enabled=cache_enabled,
        ),
    )


def test_generates_in_original_symbol_order_with_bounded_workers(tmp_path) -> None:
    pipeline = _pipeline(tmp_path, max_workers=8)
    sources = {"B": _frame(1.1), "A": _frame()}

    result = pipeline.generate_with_report(sources)

    assert tuple(result.target_sets) == ("B", "A")
    assert result.report.requested_symbols == ("B", "A")
    assert result.report.completed_symbols == ("B", "A")
    assert result.report.workers == 2
    assert result.report.success is True
    assert result.report.requested_count == 2
    assert result.report.completed_count == 2
    assert result.report.input_rows == 14
    assert result.report.output_rows == 28
    assert result.report.available_rows == 18
    assert result.report.unavailable_rows == 10
    assert pipeline.last_report == result.report


def test_accepts_dataframe_and_stock_data_without_mutating_sources(tmp_path) -> None:
    frame = _frame()
    expected_frame = frame.copy(deep=True)
    stock = _stock("کگل")
    expected_stock = stock.data.copy(deep=True)

    generated = _pipeline(tmp_path).transform({"TEST": frame, "کگل": stock})

    assert tuple(generated) == ("TEST", "کگل")
    pdt.assert_frame_equal(frame, expected_frame)
    pdt.assert_frame_equal(stock.data, expected_stock)


def test_skip_policy_isolates_failure_and_records_failed_stage(tmp_path) -> None:
    invalid = _frame()
    invalid.loc[invalid.index[2], HIGH] = 1.0
    pipeline = _pipeline(tmp_path, error_policy="skip")

    result = pipeline.generate_with_report({"GOOD": _frame(), "BAD": invalid})

    assert tuple(result.target_sets) == ("GOOD",)
    assert result.report.success is False
    assert result.report.completed_symbols == ("GOOD",)
    assert len(result.report.failures) == 1
    failure = result.report.failures[0]
    assert failure.symbol == "BAD"
    assert failure.error_type == "DataValidationError"
    assert failure.failed_stage == "forward_path"
    assert result.report.input_rows == 14


def test_raise_policy_finishes_batch_and_exposes_partial_result(tmp_path) -> None:
    invalid = _frame()
    invalid.loc[invalid.index[2], LOW] = 1_000.0
    pipeline = _pipeline(tmp_path, error_policy="raise")

    with pytest.raises(UniverseTargetGenerationError) as captured:
        pipeline.generate({"GOOD": _frame(), "BAD": invalid})

    assert tuple(captured.value.result.target_sets) == ("GOOD",)
    assert captured.value.result.report.completed_count == 1
    assert captured.value.result.report.failures[0].symbol == "BAD"


def test_generate_with_report_never_raises_for_symbol_failure(tmp_path) -> None:
    invalid = _frame().drop(columns=[OPEN])

    result = _pipeline(tmp_path).generate_with_report({"BAD": invalid})

    assert result.target_sets == {}
    assert result.report.completed_count == 0
    assert result.report.failures[0].failed_stage == "forward_path"


def test_per_symbol_cache_misses_then_hits(tmp_path) -> None:
    pipeline = _pipeline(tmp_path, cache_enabled=True)
    universe = {"A": _frame(), "B": _frame(1.1)}

    first = pipeline.generate_with_report(universe)
    second = pipeline.generate_with_report(universe)

    assert first.report.cache_misses == 2
    assert first.report.cache_hits == 0
    assert second.report.cache_hits == 2
    assert second.report.cache_misses == 0
    assert list((tmp_path / "data" / "targets" / "symbols").rglob("*.joblib"))


def test_disabled_cache_is_reported_and_creates_no_artifacts(tmp_path) -> None:
    result = _pipeline(tmp_path, cache_enabled=False).generate_with_report(
        {"A": _frame(), "B": _frame(1.1)}
    )

    assert result.report.cache_enabled is False
    assert result.report.cache_disabled == 2
    assert result.report.cache_hits == 0
    assert not list((tmp_path / "data" / "targets").rglob("*.joblib"))


def test_empty_universe_has_successful_zero_worker_report(tmp_path) -> None:
    result = _pipeline(tmp_path).run({})
    report = _pipeline(tmp_path).generate_with_report({}).report

    assert result == {}
    assert report.success is True
    assert report.workers == 0
    assert report.input_rows == report.output_rows == 0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"max_workers": 0}, ValueError),
        ({"max_workers": -2}, ValueError),
        ({"max_workers": True}, TypeError),
        ({"error_policy": "ignore"}, ValueError),
        ({"cache_enabled": 1}, TypeError),
        ({"refresh_cache": 0}, TypeError),
    ],
)
def test_universe_config_rejects_invalid_values(kwargs, error) -> None:
    with pytest.raises(error):
        UniverseTargetConfig(**kwargs)


def test_worker_count_is_validated_and_bounded(monkeypatch) -> None:
    monkeypatch.setattr("src.targets.universe.os.cpu_count", lambda: 4)
    automatic = UniverseTargetConfig(max_workers=-1)

    assert automatic.worker_count(0) == 0
    assert automatic.worker_count(2) == 2
    assert automatic.worker_count(10) == 4
    assert UniverseTargetConfig(max_workers=20).worker_count(3) == 3
    with pytest.raises(ValueError, match="negative"):
        automatic.worker_count(-1)


def test_structural_universe_contract_is_checked_before_execution(tmp_path) -> None:
    pipeline = _pipeline(tmp_path)

    with pytest.raises(TypeError, match="mapping"):
        pipeline.generate_with_report([_frame()])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-blank"):
        pipeline.generate_with_report({" ": _frame()})
    with pytest.raises(ValueError, match="Duplicate normalized"):
        pipeline.generate_with_report({"TEST": _frame(), "test": _frame()})
    with pytest.raises(TypeError, match="DataFrame or StockData"):
        pipeline.generate_with_report({"TEST": object()})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="does not match"):
        pipeline.generate_with_report({"OTHER": _stock("TEST")})


def test_injected_persistence_must_match_universe_cache_policy(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    persistence = TargetPersistence(
        paths,
        config=TargetPersistenceConfig(enabled=True),
    )

    with pytest.raises(ValueError, match="cache policy"):
        UniverseTargetPipeline(
            TargetConfig(horizons=(2,)),
            paths=paths,
            config=UniverseTargetConfig(cache_enabled=False),
            persistence=persistence,
        )


def test_constructor_validates_public_dependencies(tmp_path) -> None:
    with pytest.raises(TypeError, match="TargetConfig"):
        UniverseTargetPipeline(target_config=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="logging.Logger"):
        UniverseTargetPipeline(logger="bad")  # type: ignore[arg-type]
