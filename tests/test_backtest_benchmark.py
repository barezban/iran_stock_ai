"""Tests for causal explicit and point-in-time equal-weight benchmarks."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest import (
    BENCHMARK_COLUMNS,
    BENCHMARK_RETURN,
    BENCHMARK_VALUE,
    CONSTITUENT_COUNT,
    HAS_CORPORATE_ACTION,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    IS_PRICE_ADJUSTED,
    IS_SUSPENDED,
    IS_TRADABLE,
    LOWER_PRICE_LIMIT,
    MARKET_PANEL_COLUMNS,
    OBSERVED_CONSTITUENT_COUNT,
    SECTOR,
    SESSION_NUMBER,
    STALE_CONSTITUENT_COUNT,
    UPPER_PRICE_LIMIT,
    BacktestConfig,
    BacktestKey,
    BacktestMarketPanel,
    BenchmarkConfig,
    BenchmarkEngine,
    MarketDataReport,
    SymbolMarketCoverage,
    TradingSessionCalendar,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.models.predictions import PredictionPartition


DATES = tuple(pd.date_range("2025-01-01", periods=5, freq="D"))


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _reference(stage: ArtifactStage, name: str) -> ArtifactReference:
    digest = _digest(f"{stage.value}-{name}")
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{name}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _config(
    kind: str = "equal_weight_universe",
) -> BacktestConfig:
    return BacktestConfig(
        horizons=(5,),
        benchmark=BenchmarkConfig(kind=kind),  # type: ignore[arg-type]
    )


def _observed_row(
    date: pd.Timestamp,
    symbol: str,
    ordinal: int,
    price: float,
) -> dict[str, object]:
    return {
        "Date": date,
        "Symbol": symbol,
        SESSION_NUMBER: ordinal,
        "Open": price,
        "High": price * 1.02,
        "Low": price * 0.98,
        "Close": price,
        "Final": price,
        "Volume": 10_000.0,
        "Value": price * 10_000.0,
        IS_TRADABLE: True,
        IS_SUSPENDED: False,
        IS_PRICE_ADJUSTED: True,
        HAS_CORPORATE_ACTION: False,
        LOWER_PRICE_LIMIT: price * 0.90,
        UPPER_PRICE_LIMIT: price * 1.10,
        SECTOR: "Sector",
        IS_OBSERVED: True,
        IS_LISTED: True,
        IS_MISSING_OBSERVATION: False,
    }


def _unobserved_row(
    date: pd.Timestamp,
    symbol: str,
    ordinal: int,
    *,
    listed: bool,
) -> dict[str, object]:
    row = {
        name: pd.NA if name == SECTOR else float("nan")
        for name in MARKET_PANEL_COLUMNS
    }
    row.update(
        {
            "Date": date,
            "Symbol": symbol,
            SESSION_NUMBER: ordinal,
            IS_TRADABLE: pd.NA,
            IS_SUSPENDED: pd.NA,
            IS_PRICE_ADJUSTED: pd.NA,
            HAS_CORPORATE_ACTION: pd.NA,
            IS_OBSERVED: False,
            IS_LISTED: listed,
            IS_MISSING_OBSERVATION: listed,
        }
    )
    return row


def _market(config: BacktestConfig) -> BacktestMarketPanel:
    key = BacktestKey(
        config.strategy_name,
        5,
        PredictionPartition.TEST,
        (0,),
    )
    calendar = TradingSessionCalendar("TSE-test", DATES)
    rows: list[dict[str, object]] = []
    a_prices = (100.0, 110.0, 121.0, 133.1, 146.41)
    b_prices = {2: 100.0, 3: 120.0}
    for ordinal, date in enumerate(DATES):
        rows.append(_observed_row(date, "A", ordinal, a_prices[ordinal]))
        if ordinal in b_prices:
            rows.append(_observed_row(date, "B", ordinal, b_prices[ordinal]))
        else:
            rows.append(
                _unobserved_row(
                    date,
                    "B",
                    ordinal,
                    listed=ordinal >= 2,
                )
            )
    values = pd.DataFrame(rows, columns=MARKET_PANEL_COLUMNS).sort_values(
        ["Date", "Symbol"],
        ignore_index=True,
    )
    for name in (
        IS_TRADABLE,
        IS_SUSPENDED,
        IS_PRICE_ADJUSTED,
        HAS_CORPORATE_ACTION,
    ):
        values[name] = values[name].astype("boolean")
    values[SECTOR] = values[SECTOR].astype("string")
    references = {
        symbol: _reference(ArtifactStage.PROCESSED, symbol)
        for symbol in ("A", "B")
    }
    coverage = (
        SymbolMarketCoverage(
            "A",
            references["A"],
            DATES[0],
            DATES[-1],
            5,
            5,
            0,
            0,
            5,
            0,
            0,
        ),
        SymbolMarketCoverage(
            "B",
            references["B"],
            DATES[2],
            DATES[3],
            5,
            2,
            2,
            1,
            2,
            0,
            0,
        ),
    )
    report = MarketDataReport(
        key,
        calendar,
        coverage,
        len(values),
        fingerprint(values),
    )
    return BacktestMarketPanel(key, values, calendar, references, report)


class _Reader:
    def __init__(self, reference: ArtifactReference, values: pd.DataFrame) -> None:
        self.reference = reference
        self.values = values

    def read(self, reference: ArtifactReference) -> object:
        assert reference == self.reference
        if reference.stage is ArtifactStage.PROCESSED:
            return SimpleNamespace(reference=reference, dataframe=self.values)
        return SimpleNamespace(
            reference=reference,
            feature_set=SimpleNamespace(dataframe=self.values),
        )


def test_equal_weight_membership_is_lagged_and_missing_prices_are_stale() -> None:
    config = _config()

    result = BenchmarkEngine(config).build(_market(config))

    assert tuple(result.values.columns) == BENCHMARK_COLUMNS
    assert result.values[BENCHMARK_RETURN].tolist() == pytest.approx(
        [0.0, 0.10, 0.10, 0.15, 0.05]
    )
    assert result.values[CONSTITUENT_COUNT].tolist() == [0, 1, 1, 2, 2]
    assert result.values[OBSERVED_CONSTITUENT_COUNT].tolist() == [0, 1, 1, 2, 1]
    assert result.values[STALE_CONSTITUENT_COUNT].tolist() == [0, 0, 0, 0, 1]
    assert result.values[BENCHMARK_VALUE].iloc[-1] == pytest.approx(
        1.10 * 1.10 * 1.15 * 1.05
    )
    assert result.report.stale_sessions == 1
    assert result.report.explicit_reference is None


def test_future_market_mutation_does_not_change_benchmark_prefix() -> None:
    config = _config()
    market = _market(config)
    cutoff = DATES[2]
    baseline = BenchmarkEngine(config).build(market)
    values = market.values.copy(deep=True)
    future = values["Date"].gt(cutoff) & values[IS_OBSERVED]
    for name in (
        "Open",
        "High",
        "Low",
        "Close",
        "Final",
        "Value",
        LOWER_PRICE_LIMIT,
        UPPER_PRICE_LIMIT,
    ):
        values.loc[future, name] *= 3.0
    changed_report = replace(
        market.report,
        output_fingerprint=fingerprint(values),
    )
    changed_market = replace(market, values=values, report=changed_report)

    changed = BenchmarkEngine(config).build(changed_market)

    pd.testing.assert_frame_equal(
        baseline.values.loc[baseline.values["Date"].le(cutoff)],
        changed.values.loc[changed.values["Date"].le(cutoff)],
    )


@pytest.mark.parametrize(
    "stage",
    (ArtifactStage.PROCESSED, ArtifactStage.FEATURES),
)
def test_explicit_index_is_loaded_from_exact_lineage_and_calendar(stage) -> None:
    config = _config("explicit_artifact")
    market = _market(config)
    reference = _reference(stage, "TEDPIX")
    source = pd.DataFrame(
        {
            "Date": DATES,
            "Final": (100.0, 110.0, 99.0, 108.9, 108.9),
        }
    )
    reader = _Reader(reference, source)
    engine = BenchmarkEngine(
        config,
        processed_reader=reader,
        feature_reader=reader,
    )

    result = engine.build(market, reference)

    assert result.values[BENCHMARK_RETURN].tolist() == pytest.approx(
        [0.0, 0.10, -0.10, 0.10, 0.0]
    )
    assert result.report.explicit_reference == reference
    assert result.values[CONSTITUENT_COUNT].eq(1).all()


def test_benchmark_kind_and_explicit_calendar_contracts_are_enforced() -> None:
    equal_config = _config()
    market = _market(equal_config)
    reference = _reference(ArtifactStage.PROCESSED, "TEDPIX")

    with pytest.raises(ArtifactContractError, match="does not accept"):
        BenchmarkEngine(equal_config).build(market, reference)

    explicit_config = _config("explicit_artifact")
    explicit_market = _market(explicit_config)
    source = pd.DataFrame({"Date": DATES[:-1], "Final": 100.0})
    reader = _Reader(reference, source)
    with pytest.raises(DataValidationError, match="exact backtest calendar"):
        BenchmarkEngine(
            explicit_config,
            processed_reader=reader,
        ).build(explicit_market, reference)
