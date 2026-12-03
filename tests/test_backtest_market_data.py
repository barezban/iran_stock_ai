"""Tests for checksum-verified execution market data and calendar alignment."""

from __future__ import annotations

from hashlib import sha256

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
from src.backtest import (
    HAS_CORPORATE_ACTION,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    IS_PRICE_ADJUSTED,
    IS_SUSPENDED,
    IS_TRADABLE,
    LOWER_PRICE_LIMIT,
    MARKET_PANEL_COLUMNS,
    SECTOR,
    SESSION_NUMBER,
    UPPER_PRICE_LIMIT,
    BacktestConfig,
    BacktestInputBundle,
    BacktestKey,
    BacktestMarketDataReader,
    BacktestMarketLookup,
    BacktestMetricsConfig,
    PortfolioConfig,
    TradingConstraintConfig,
    TradingSessionCalendar,
)
from src.core import ArtifactReference, ArtifactStage, StockData
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.models.predictions import PredictionPartition
from src.preprocessing import ProcessedDataWriter


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _frame(
    dates: tuple[str, ...],
    *,
    sector: str = "Metals",
    include_execution_fields: bool = True,
) -> pd.DataFrame:
    size = len(dates)
    close = pd.Series([100.0 + index for index in range(size)])
    frame = pd.DataFrame(
        {
            DATE_COLUMN: pd.to_datetime(dates),
            JALALI_DATE_COLUMN: [f"1403/10/{12 + index:02d}" for index in range(size)],
            WEEKDAY_COLUMN: ["Day"] * size,
            VALUE: [1_000_000.0 + index for index in range(size)],
            VOLUME: [10_000.0 + index for index in range(size)],
            OPEN: close,
            HIGH: close + 2.0,
            LOW: close - 2.0,
            CLOSE: close + 0.5,
            FINAL: close + 0.25,
        }
    )
    if include_execution_fields:
        frame[IS_TRADABLE] = True
        frame[IS_SUSPENDED] = False
        frame[IS_PRICE_ADJUSTED] = True
        frame[HAS_CORPORATE_ACTION] = False
        frame[LOWER_PRICE_LIMIT] = 80.0
        frame[UPPER_PRICE_LIMIT] = 130.0
        frame[SECTOR] = sector
    return frame


def _publish(
    paths: Paths,
    symbol: str,
    frame: pd.DataFrame,
) -> ArtifactReference:
    result = ProcessedDataWriter(paths).write(
        StockData(symbol, frame),
        configuration_fingerprint=_digest("preprocessing-config"),
        code_version="test-preprocessing-v1",
    )
    return result.reference


def _inputs(
    config: BacktestConfig,
    references: dict[str, ArtifactReference],
) -> BacktestInputBundle:
    evaluation = EvaluationRunReference(
        reference=_reference(
            ArtifactStage.EVALUATION,
            "model_evaluation:run",
            "evaluation",
        ),
        evaluation_fingerprint=_digest("evaluation-fingerprint"),
        acceptance_status=AcceptanceStatus.PASS,
    )
    return BacktestInputBundle(
        key=BacktestKey(
            config.strategy_name,
            5,
            PredictionPartition.TEST,
            (0, 1),
        ),
        evaluation_reference=evaluation,
        processed_market_references=references,
        diagnostic_context_reference=_reference(
            ArtifactStage.FEATURES,
            "market_cross_sectional",
            "features",
        ),
        configuration_fingerprint=configuration_fingerprint(config),
    )


@pytest.fixture
def calendar() -> TradingSessionCalendar:
    return TradingSessionCalendar(
        "TSE-test",
        tuple(pd.date_range("2025-01-01", periods=4, freq="D")),
    )


def test_reader_constructs_complete_non_fabricated_market_panel(
    tmp_path,
    calendar,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = BacktestConfig(horizons=(5,))
    references = {
        "A": _publish(paths, "A", _frame(("2025-01-01", "2025-01-03"))),
        "B": _publish(
            paths,
            "B",
            _frame(("2025-01-02", "2025-01-03"), sector="Banks"),
        ),
    }

    result = BacktestMarketDataReader(calendar, config, paths).read(
        _inputs(config, references)
    )

    assert tuple(result.values.columns) == MARKET_PANEL_COLUMNS
    assert len(result.values) == 8
    assert result.report.rows == 8
    assert result.source_references == references
    first = result.values.loc[result.values["Symbol"].eq("A")].reset_index(drop=True)
    second = result.values.loc[result.values["Symbol"].eq("B")].reset_index(drop=True)
    assert first[IS_OBSERVED].tolist() == [True, False, True, False]
    assert first[IS_LISTED].tolist() == [True, True, True, True]
    assert first[IS_MISSING_OBSERVATION].tolist() == [False, True, False, True]
    assert second[IS_LISTED].tolist() == [False, True, True, True]
    assert second[IS_MISSING_OBSERVATION].tolist() == [False, False, False, True]
    assert first[SESSION_NUMBER].tolist() == [0, 1, 2, 3]
    unavailable = first.loc[~first[IS_OBSERVED]]
    assert (
        unavailable[[OPEN, HIGH, LOW, CLOSE, FINAL, VOLUME, VALUE]].isna().all().all()
    )
    assert unavailable[IS_TRADABLE].isna().all()
    assert second.loc[0, SECTOR] is pd.NA
    assert second.loc[3, SECTOR] == "Banks"
    a_coverage = result.report.coverage[0]
    assert a_coverage.observed_sessions == 2
    assert a_coverage.missing_observations == 2
    assert a_coverage.tradable_observations == 2

    lookup = BacktestMarketLookup(result)
    assert lookup.row("2025-01-03", "A")[CLOSE] == first.loc[2, CLOSE]
    assert tuple(lookup.history("B").index) == tuple(calendar.sessions)
    assert len(lookup.history("A", start="2025-01-02", end="2025-01-03")) == 2


def test_reader_rejects_missing_execution_metadata(tmp_path, calendar) -> None:
    paths = Paths(project_root=tmp_path)
    config = BacktestConfig(horizons=(5,))
    reference = _publish(
        paths,
        "A",
        _frame(("2025-01-01",), include_execution_fields=False),
    )

    with pytest.raises(DataValidationError, match="lacks execution fields"):
        BacktestMarketDataReader(calendar, config, paths).read(
            _inputs(config, {"A": reference})
        )


def test_reader_can_use_explicit_observed_ohlcv_proxy_policy(tmp_path, calendar) -> None:
    paths = Paths(project_root=tmp_path)
    config = BacktestConfig(
        horizons=(5,),
        constraints=TradingConstraintConfig(
            require_explicit_tradability=False,
            corporate_action_policy="unavailable",
            execution_metadata_policy="observed_ohlcv_proxy",
        ),
        portfolio=PortfolioConfig(maximum_sector_weight=1.0),
        metrics=BacktestMetricsConfig(include_sector_diagnostics=False),
    )
    reference = _publish(
        paths,
        "A",
        _frame(("2025-01-01", "2025-01-03"), include_execution_fields=False),
    )

    result = BacktestMarketDataReader(calendar, config, paths).read(
        _inputs(config, {"A": reference})
    )

    observed = result.values.loc[result.values[IS_OBSERVED]]
    assert observed[IS_TRADABLE].eq(True).all()
    assert observed[IS_SUSPENDED].eq(False).all()
    assert observed[IS_PRICE_ADJUSTED].eq(False).all()
    assert observed[HAS_CORPORATE_ACTION].eq(False).all()
    assert observed[LOWER_PRICE_LIMIT].eq(observed[LOW]).all()
    assert observed[UPPER_PRICE_LIMIT].eq(observed[HIGH]).all()
    assert observed[SECTOR].eq("UNAVAILABLE").all()


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (
            lambda frame: frame.assign(IsSuspended=True),
            "tradable and suspended",
        ),
        (
            lambda frame: frame.assign(IsPriceAdjusted=False),
            "unadjusted observations",
        ),
        (
            lambda frame: frame.assign(UpperPriceLimit=99.0),
            "violate configured daily limits",
        ),
        (
            lambda frame: frame.assign(Sector=" "),
            "Sector values",
        ),
    ),
)
def test_reader_rejects_invalid_execution_fields(
    tmp_path,
    calendar,
    mutation,
    message,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = BacktestConfig(horizons=(5,))
    reference = _publish(
        paths,
        "A",
        mutation(_frame(("2025-01-01", "2025-01-02"))),
    )

    with pytest.raises(DataValidationError, match=message):
        BacktestMarketDataReader(calendar, config, paths).read(
            _inputs(config, {"A": reference})
        )


def test_reader_rejects_observations_outside_authoritative_calendar(
    tmp_path,
    calendar,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = BacktestConfig(horizons=(5,))
    reference = _publish(paths, "A", _frame(("2025-01-05",)))

    with pytest.raises(DataValidationError, match="outside calendar"):
        BacktestMarketDataReader(calendar, config, paths).read(
            _inputs(config, {"A": reference})
        )


def test_reader_rejects_backtest_configuration_mismatch(tmp_path, calendar) -> None:
    paths = Paths(project_root=tmp_path)
    config = BacktestConfig(horizons=(5,))
    reference = _publish(paths, "A", _frame(("2025-01-01",)))
    inputs = _inputs(config, {"A": reference})

    with pytest.raises(ArtifactContractError, match="configuration differs"):
        BacktestMarketDataReader(
            calendar,
            BacktestConfig(horizons=(5,), strategy_name="different"),
            paths,
        ).read(inputs)


def test_calendar_is_explicit_normalized_and_supports_exact_offsets(calendar) -> None:
    assert calendar.start_date == pd.Timestamp("2025-01-01")
    assert calendar.end_date == pd.Timestamp("2025-01-04")
    assert calendar.contains("2025-01-02")
    assert calendar.ordinal("2025-01-02") == 1
    assert calendar.offset("2025-01-02", 2) == pd.Timestamp("2025-01-04")
    assert len(calendar.data_fingerprint) == 64
    with pytest.raises(KeyError):
        calendar.ordinal("2025-01-05")
    with pytest.raises(IndexError):
        calendar.offset("2025-01-04", 1)


@pytest.mark.parametrize(
    "sessions",
    (
        (),
        ("2025-01-02", "2025-01-01"),
        ("2025-01-01", "2025-01-01"),
        ("2025-01-01 12:00:00",),
        ("2025-01-01T00:00:00+03:30",),
    ),
)
def test_calendar_rejects_invalid_session_contract(sessions) -> None:
    with pytest.raises((TypeError, ValueError)):
        TradingSessionCalendar("TSE", sessions)
