"""Tests for causal Stage-B/Stage-A signal selection and order intents."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pandas as pd
import pytest

from config.constants import TARGET_RELEVANCE
from src.backtest import (
    CREATED_AFTER_CLOSE,
    EARLIEST_EXECUTION_DATE,
    FORECAST_SCORE,
    FORECAST_UNCERTAINTY,
    HAS_CORPORATE_ACTION,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    IS_PRICE_ADJUSTED,
    IS_SUSPENDED,
    IS_TRADABLE,
    LOWER_PRICE_LIMIT,
    MARKET_PANEL_COLUMNS,
    ORDER_INTENT_COLUMNS,
    PASS_DRAWDOWN_SAFETY,
    PASS_PESSIMISTIC_RETURN,
    PASS_QUANTILE_WIDTH,
    PASS_RETURN_PROBABILITY,
    PASS_TIME_TO_PEAK,
    SECTOR,
    SELECTED,
    SELECTION_RANK,
    UPPER_PRICE_LIMIT,
    BacktestConfig,
    BacktestKey,
    BacktestMarketPanel,
    BacktestSignalPanel,
    DailySignalSummary,
    MarketDataReport,
    SignalBuilder,
    SignalBuildResult,
    SignalInputReport,
    SignalModelCoverage,
    SignalPolicyConfig,
    SymbolMarketCoverage,
    TradingSessionCalendar,
    candidate_columns,
    signal_prediction_columns,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.models import ModelFamily, ModelKey, ModelStage
from src.models.predictions import PredictionPartition
from src.targets import TargetConfig, TargetNameSchema


SIGNAL_DATE = pd.Timestamp("2025-01-02")
SYMBOLS = tuple(chr(ord("A") + index) for index in range(12))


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


def _config(**signal_overrides) -> BacktestConfig:
    signal_values = {
        "candidate_count": 10,
        "selection_count": 3,
        "minimum_return_probability": 0.60,
        "minimum_drawdown_safety_probability": 0.60,
        "minimum_pessimistic_return": 0.0,
        "maximum_quantile_width": 0.15,
        "maximum_median_time_to_peak": 4.0,
    }
    signal_values.update(signal_overrides)
    return BacktestConfig(
        horizons=(5,),
        signal=SignalPolicyConfig(**signal_values),
    )


def _signal_values(
    target_config: TargetConfig,
    *,
    conflicting_rank: bool = False,
    all_probabilities: float | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for rank, symbol in enumerate(SYMBOLS, start=1):
        return_probability = 0.90
        drawdown_safety = 0.90
        q10, q50, q90 = 0.02, 0.06, 0.10
        time_to_peak = 3.0
        if rank == 2:
            return_probability = 0.40
        elif rank == 3:
            drawdown_safety = 0.40
        elif rank == 4:
            q10, q50, q90 = -0.02, 0.03, 0.08
        elif rank == 5:
            q10, q50, q90 = 0.01, 0.10, 0.25
        elif rank == 6:
            time_to_peak = 5.0
        if all_probabilities is not None:
            return_probability = all_probabilities
            drawdown_safety = all_probabilities
        ranking_score = float(100 - rank)
        if conflicting_rank and rank == 2:
            ranking_score = 200.0
        row: dict[str, object] = {
            "Date": SIGNAL_DATE,
            "Symbol": symbol,
            "Horizon": 5,
            "Fold": 0,
            "Partition": "test",
        }
        for prefix, quantiles in (
            ("MaximumReturn", (q10, q50, q90)),
            ("MaximumDrawdown", (0.01, 0.03, 0.05)),
            ("TimeToPeak", (1.0, time_to_peak, 4.0 if time_to_peak <= 4 else 6.0)),
        ):
            for label, value in zip(("Q10", "Q50", "Q90"), quantiles, strict=True):
                row[f"{prefix}_Raw_{label}"] = value
                row[f"{prefix}_{label}"] = value
            row[f"{prefix}_QuantileProjected"] = False
        row.update(
            {
                "ReturnThreshold_RawProbability": return_probability,
                "ReturnThreshold_CalibratedProbability": return_probability,
                "DrawdownSafety_RawProbability": drawdown_safety,
                "DrawdownSafety_CalibratedProbability": drawdown_safety,
                "RankingScore": ranking_score,
                "Rank": rank,
            }
        )
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=(
            "Date",
            "Symbol",
            "Horizon",
            "Fold",
            "Partition",
            *signal_prediction_columns(target_config, 5),
        ),
    )


def _signal_panel(
    *,
    target_config: TargetConfig | None = None,
    conflicting_rank: bool = False,
    all_probabilities: float | None = None,
) -> BacktestSignalPanel:
    target_config = target_config or TargetConfig(horizons=(5,))
    target_columns = TargetNameSchema(target_config).for_horizon(5)
    key = BacktestKey("stage_a_b_top3", 5, PredictionPartition.TEST, (0,))
    values = _signal_values(
        target_config,
        conflicting_rank=conflicting_rank,
        all_probabilities=all_probabilities,
    )
    references: dict[ModelKey, ArtifactReference] = {}
    coverage: list[SignalModelCoverage] = []
    for target_name in target_columns.all:
        family = (
            ModelFamily.QUANTILE
            if target_name in target_columns.quantile_regression
            else ModelFamily.CLASSIFICATION
            if target_name in target_columns.classification
            else ModelFamily.RANKING
        )
        model_key = ModelKey(
            ModelStage.STAGE_B
            if target_name == TARGET_RELEVANCE
            else ModelStage.STAGE_A,
            family,
            target_name,
            5,
            0,
            quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
        )
        reference = _reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{model_key.name}",
            f"prediction-{model_key.name}",
        )
        references[model_key] = reference
        coverage.append(
            SignalModelCoverage(
                key=model_key,
                prediction_reference=reference,
                rows=len(values),
                dates=1,
                start_date=SIGNAL_DATE,
                end_date=SIGNAL_DATE,
                prediction_fingerprint=_digest(f"values-{model_key.name}"),
            )
        )
    report = SignalInputReport(
        key=key,
        model_coverage=tuple(coverage),
        rows=len(values),
        dates=1,
        symbols=SYMBOLS,
        start_date=SIGNAL_DATE,
        end_date=SIGNAL_DATE,
        target_configuration_fingerprint=_digest("target-config"),
        output_fingerprint=fingerprint(values),
    )
    evaluation = EvaluationRunReference(
        reference=_reference(
            ArtifactStage.EVALUATION,
            "model_evaluation:run",
            "evaluation",
        ),
        evaluation_fingerprint=_digest("evaluation-fingerprint"),
        acceptance_status=AcceptanceStatus.PASS,
    )
    return BacktestSignalPanel(
        key=key,
        values=values,
        target_config=target_config,
        evaluation_reference=evaluation,
        prediction_references=references,
        report=report,
    )


def _market_panel(
    key: BacktestKey,
    *,
    sessions: tuple[str, ...] = ("2025-01-02", "2025-01-03"),
    missing_signal_symbol: str | None = None,
    future_price_multiplier: float = 1.0,
) -> BacktestMarketPanel:
    calendar = TradingSessionCalendar("TSE-test", sessions)
    rows: list[dict[str, object]] = []
    references: dict[str, ArtifactReference] = {}
    coverage: list[SymbolMarketCoverage] = []
    for symbol in SYMBOLS:
        reference = _reference(ArtifactStage.PROCESSED, symbol, f"processed-{symbol}")
        references[symbol] = reference
        observed_count = 0
        for ordinal, date in enumerate(calendar.sessions):
            observed = not (symbol == missing_signal_symbol and ordinal == 0)
            base = 100.0 * (future_price_multiplier if ordinal > 0 else 1.0)
            row: dict[str, object] = {
                "Date": date,
                "Symbol": symbol,
                "SessionNumber": ordinal,
                "Open": base if observed else float("nan"),
                "High": base + 2.0 if observed else float("nan"),
                "Low": base - 2.0 if observed else float("nan"),
                "Close": base + 0.5 if observed else float("nan"),
                "Final": base + 0.25 if observed else float("nan"),
                "Volume": 10_000.0 if observed else float("nan"),
                "Value": 1_000_000.0 if observed else float("nan"),
                IS_TRADABLE: True if observed else pd.NA,
                IS_SUSPENDED: False if observed else pd.NA,
                IS_PRICE_ADJUSTED: True if observed else pd.NA,
                HAS_CORPORATE_ACTION: False if observed else pd.NA,
                LOWER_PRICE_LIMIT: base - 10.0 if observed else float("nan"),
                UPPER_PRICE_LIMIT: base + 10.0 if observed else float("nan"),
                SECTOR: "Sector",
                IS_OBSERVED: observed,
                IS_LISTED: True,
                IS_MISSING_OBSERVATION: not observed,
            }
            rows.append(row)
            observed_count += int(observed)
        coverage.append(
            SymbolMarketCoverage(
                symbol=symbol,
                reference=reference,
                listing_date=calendar.start_date,
                source_end_date=calendar.end_date,
                calendar_sessions=len(calendar.sessions),
                observed_sessions=observed_count,
                pre_listing_sessions=0,
                missing_observations=len(calendar.sessions) - observed_count,
                tradable_observations=observed_count,
                suspended_observations=0,
                corporate_action_observations=0,
            )
        )
    values = pd.DataFrame(rows, columns=MARKET_PANEL_COLUMNS).sort_values(
        ["Date", "Symbol"], ignore_index=True
    )
    for name in (IS_TRADABLE, IS_SUSPENDED, IS_PRICE_ADJUSTED, HAS_CORPORATE_ACTION):
        values[name] = values[name].astype("boolean")
    report = MarketDataReport(
        key=key,
        calendar=calendar,
        coverage=tuple(coverage),
        rows=len(values),
        output_fingerprint=fingerprint(values),
    )
    return BacktestMarketPanel(key, values, calendar, references, report)


def test_builder_selects_top_10_filters_stage_a_and_emits_top_3() -> None:
    config = _config()
    signals = _signal_panel()
    market = _market_panel(signals.key)

    result = SignalBuilder(config).build(signals, market)

    assert tuple(result.candidates.columns) == candidate_columns(
        signals.target_config, 5
    )
    assert tuple(result.orders.columns) == ORDER_INTENT_COLUMNS
    assert result.candidates["Rank"].tolist() == list(range(1, 11))
    selected = result.candidates.loc[result.candidates[SELECTED]]
    assert selected["Symbol"].tolist() == ["A", "G", "H"]
    assert selected[SELECTION_RANK].tolist() == [1, 2, 3]
    assert result.orders["Symbol"].tolist() == ["A", "G", "H"]
    assert result.orders[EARLIEST_EXECUTION_DATE].eq("2025-01-03").all()
    assert result.orders[CREATED_AFTER_CLOSE].all()
    assert result.orders["EntryPolicy"].eq("next_session_open").all()
    assert result.orders["EntryPriceColumn"].eq("Open").all()
    assert result.orders["OrderStatus"].eq("pending").all()
    assert result.report.candidate_rows == 10
    assert result.report.selected_rows == 3
    assert isinstance(result.report.daily[0], DailySignalSummary)
    assert result.candidates.loc[0, FORECAST_UNCERTAINTY] == pytest.approx(0.08)
    assert result.candidates.loc[0, FORECAST_SCORE] == pytest.approx(
        0.06 / (0.08 + 1e-8)
    )


def test_builder_records_each_individual_risk_filter_decision() -> None:
    result = SignalBuilder(_config()).build(
        _signal_panel(),
        _market_panel(_signal_panel().key),
    )
    by_rank = result.candidates.set_index("Rank")

    assert not by_rank.loc[2, PASS_RETURN_PROBABILITY]
    assert not by_rank.loc[3, PASS_DRAWDOWN_SAFETY]
    assert not by_rank.loc[4, PASS_PESSIMISTIC_RETURN]
    assert not by_rank.loc[5, PASS_QUANTILE_WIDTH]
    assert not by_rank.loc[6, PASS_TIME_TO_PEAK]


def test_builder_never_reads_next_session_prices_when_creating_orders() -> None:
    config = _config()
    signals = _signal_panel()
    baseline = SignalBuilder(config).build(signals, _market_panel(signals.key))
    mutated = SignalBuilder(config).build(
        signals,
        _market_panel(signals.key, future_price_multiplier=50.0),
    )

    pd.testing.assert_frame_equal(baseline.candidates, mutated.candidates)
    pd.testing.assert_frame_equal(baseline.orders, mutated.orders)


def test_builder_allows_risk_filters_to_emit_no_orders() -> None:
    config = _config(
        minimum_return_probability=1.0,
        minimum_drawdown_safety_probability=1.0,
    )
    signals = _signal_panel(all_probabilities=0.5)

    result = SignalBuilder(config).build(signals, _market_panel(signals.key))

    assert not result.candidates[SELECTED].any()
    assert result.orders.empty
    assert tuple(result.orders.columns) == ORDER_INTENT_COLUMNS
    assert result.report.order_rows == 0


def test_builder_rejects_unobserved_signal_close_market_rows() -> None:
    signals = _signal_panel()
    market = _market_panel(signals.key, missing_signal_symbol="A")

    with pytest.raises(DataValidationError, match="observed, listed"):
        SignalBuilder(_config()).build(signals, market)


def test_builder_rejects_stage_b_rank_score_conflicts() -> None:
    signals = _signal_panel(conflicting_rank=True)

    with pytest.raises(DataValidationError, match="Rank conflicts"):
        SignalBuilder(_config()).build(signals, _market_panel(signals.key))


def test_builder_rejects_signal_dates_without_a_next_open_session() -> None:
    signals = _signal_panel()
    market = _market_panel(signals.key, sessions=("2025-01-02",))

    with pytest.raises(DataValidationError, match="no configured next-open"):
        SignalBuilder(_config()).build(signals, market)


def test_builder_rejects_target_execution_semantic_mismatch() -> None:
    signals = _signal_panel(target_config=TargetConfig(horizons=(5,), entry_lag=2))

    with pytest.raises(ArtifactContractError, match="entry semantics"):
        SignalBuilder(_config()).build(signals, _market_panel(signals.key))


def test_result_contract_recomputes_derived_signal_semantics() -> None:
    result = SignalBuilder(_config()).build(
        _signal_panel(),
        _market_panel(_signal_panel().key),
    )
    tampered = result.candidates.copy(deep=True)
    tampered.loc[0, "ExpectedReturn"] += 1.0
    report = replace(
        result.report,
        candidates_fingerprint=fingerprint(tampered),
    )

    with pytest.raises(DataValidationError, match="Derived candidate field"):
        SignalBuildResult(
            key=result.key,
            candidates=tampered,
            orders=result.orders,
            target_config=result.target_config,
            config=result.config,
            report=report,
        )
