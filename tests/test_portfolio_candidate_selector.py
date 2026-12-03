"""Tests for deterministic per-horizon Stage-B candidate selection."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    CandidateSelectionConfig,
    HoldingsSnapshot,
    PortfolioConfig,
    PortfolioConstraintConfig,
    PortfolioDecisionRequest,
    PortfolioLineage,
    StageBCandidateSelector,
    ValidatedPortfolioPredictionInput,
)


DATE = pd.Timestamp("2026-09-06")


def _digest(value: str) -> str:
    return fingerprint(value)


def _reference(stage: ArtifactStage, name: str) -> ArtifactReference:
    artifact_id = _digest(name)
    return ArtifactReference(
        artifact_id=artifact_id,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{artifact_id}/manifest.json",
        manifest_sha256=_digest(f"manifest:{name}"),
        schema_version="1",
    )


def _config(*, top_k: int = 2) -> PortfolioConfig:
    return replace(
        PortfolioConfig(),
        candidate_selection=CandidateSelectionConfig(top_k=top_k),
        constraints=PortfolioConstraintConfig(maximum_position_weight=0.50),
    )


def _frame() -> pd.DataFrame:
    scores = {
        5: {"AAA": 0.8, "BBB": 0.8, "CCC": 0.9},
        10: {"AAA": 0.7, "BBB": 0.95, "CCC": 0.6},
    }
    rows: list[dict[str, object]] = []
    for horizon, values in scores.items():
        ordered = sorted(values, key=lambda symbol: (-values[symbol], symbol))
        ranks = {symbol: index + 1 for index, symbol in enumerate(ordered)}
        for symbol, score in values.items():
            expected_return = 0.10 + horizon / 1_000
            rows.append(
                {
                    "Date": DATE,
                    "Symbol": symbol,
                    "Horizon": horizon,
                    "DailyRank": ranks[symbol],
                    "RankingScore": score,
                    "ExpectedReturn": expected_return,
                    "ReturnAtLeast10PctCalibratedProbability": 0.70,
                    "DrawdownAtMost5PctCalibratedProbability": 0.80,
                    "DownsideRisk": expected_return - 0.05,
                    "Uncertainty": 0.15 - 0.05,
                    "MaximumReturnQ10": 0.05,
                    "MaximumReturnQ50": expected_return,
                    "MaximumReturnQ90": 0.15,
                    "MaximumDrawdownQ10": 0.01,
                    "MaximumDrawdownQ50": 0.03,
                    "MaximumDrawdownQ90": 0.05,
                    "TimeToPeakQ10": 2.0,
                    "TimeToPeakQ50": 3.0,
                    "TimeToPeakQ90": 4.0,
                }
            )
    return pd.DataFrame(rows)


def _input(
    frame: pd.DataFrame,
    config: PortfolioConfig,
    *,
    horizons: tuple[int, ...] = (5, 10),
    approved_symbols: tuple[str, ...] | None = None,
) -> ValidatedPortfolioPredictionInput:
    prediction = _reference(ArtifactStage.PREDICTIONS, "predictions")
    holdings = HoldingsSnapshot(
        snapshot_id=_digest("holdings"),
        as_of_date=DATE,
        cash=1_000_000.0,
    )
    request = PortfolioDecisionRequest(
        prediction_reference=prediction,
        holdings=holdings,
        position_count=min(config.candidate_selection.top_k, 2),
        approved_symbols=approved_symbols,
    )
    lineage = PortfolioLineage(
        trading_date=DATE,
        prediction_reference=prediction,
        prediction_data_fingerprint=fingerprint(frame),
        feature_reference=_reference(ArtifactStage.FEATURES, "features"),
        feature_data_fingerprint=_digest("feature-data"),
        champion_bundle_id=_digest("bundle"),
        champion_generation=2,
        champion_event_id=_digest("event"),
        holdings_snapshot_id=holdings.snapshot_id,
        holdings_data_fingerprint=holdings.data_fingerprint,
        configuration_fingerprint=config.configuration_fingerprint,
        output_schema_fingerprint=config.output_schema_fingerprint,
        requested_position_count=request.position_count,
        target_schema_version=config.target_schema_version,
    )
    return ValidatedPortfolioPredictionInput(
        request=request,
        lineage=lineage,
        dataframe=frame,
        symbols=tuple(sorted(frame["Symbol"].astype(str).unique())),
        horizons=horizons,
    )


def test_selects_top_k_independently_per_horizon() -> None:
    config = _config()

    result = StageBCandidateSelector(config).select(_input(_frame(), config))

    selected = {
        horizon: tuple(
            candidate.symbol
            for candidate in result.candidates
            if candidate.horizon == horizon
        )
        for horizon in result.horizons
    }
    assert selected == {5: ("CCC", "AAA"), 10: ("BBB", "AAA")}
    assert result.top_k == 2
    assert result.source_symbol_count == 3
    assert len(result.candidates) == 4


def test_score_ties_use_symbol_ascending_independent_of_row_order() -> None:
    config = _config()
    original = _frame()
    shuffled = original.sample(frac=1.0, random_state=42).reset_index(drop=True)

    first = StageBCandidateSelector(config).select(_input(original, config))
    second = StageBCandidateSelector(config).select(_input(shuffled, config))

    assert [(item.horizon, item.symbol) for item in first.candidates] == [
        (5, "CCC"),
        (5, "AAA"),
        (10, "BBB"),
        (10, "AAA"),
    ]
    assert tuple(item.data_fingerprint for item in first.candidates) == tuple(
        item.data_fingerprint for item in second.candidates
    )
    # Aggregate fingerprints intentionally retain the distinct source-artifact
    # ordering through prediction lineage.
    assert first.data_fingerprint != second.data_fingerprint


def test_rejects_persisted_rank_that_violates_tie_break_rule() -> None:
    config = _config()
    frame = _frame()
    rows = frame["Horizon"] == 5
    frame.loc[rows & (frame["Symbol"] == "AAA"), "DailyRank"] = 3
    frame.loc[rows & (frame["Symbol"] == "BBB"), "DailyRank"] = 2

    with pytest.raises(ArtifactContractError, match="Persisted DailyRank"):
        StageBCandidateSelector(config).select(_input(frame, config))


def test_rejects_missing_configured_horizon() -> None:
    config = _config()
    frame = _frame().loc[lambda value: value["Horizon"] == 5].reset_index(drop=True)
    predictions = _input(frame, config, horizons=(5,))

    with pytest.raises(ArtifactContractError, match="every portfolio horizon"):
        StageBCandidateSelector(config).select(predictions)


def test_rejects_incomplete_symbol_coverage_within_a_horizon() -> None:
    config = _config()
    frame = _frame().loc[
        lambda value: ~(
            (value["Horizon"] == 10) & (value["Symbol"] == "CCC")
        )
    ].reset_index(drop=True)
    predictions = _input(frame, config)

    with pytest.raises(ArtifactContractError, match="incomplete symbol coverage"):
        StageBCandidateSelector(config).select(predictions)


def test_approved_universe_is_explicit_and_complete_for_each_horizon() -> None:
    config = _config()
    predictions = _input(
        _frame(),
        config,
        approved_symbols=("BBB", "AAA"),
    )

    result = StageBCandidateSelector(config).select(predictions)

    assert result.source_symbol_count == 2
    assert {(item.horizon, item.symbol) for item in result.candidates} == {
        (5, "AAA"),
        (5, "BBB"),
        (10, "AAA"),
        (10, "BBB"),
    }


def test_rejects_unknown_approved_symbol() -> None:
    config = _config()
    predictions = _input(
        _frame(),
        config,
        approved_symbols=("UNKNOWN",),
    )

    with pytest.raises(ArtifactContractError, match="absent from predictions"):
        StageBCandidateSelector(config).select(predictions)


def test_rejects_crossed_corrected_quantiles() -> None:
    config = _config()
    frame = _frame()
    frame.loc[0, "MaximumReturnQ10"] = 0.20

    with pytest.raises(ArtifactContractError, match="not monotonic"):
        StageBCandidateSelector(config).select(_input(frame, config))


def test_rejects_metrics_not_derived_from_corrected_quantiles() -> None:
    config = _config()
    frame = _frame()
    frame.loc[0, "ExpectedReturn"] = 0.50

    with pytest.raises(ArtifactContractError, match="corrected maximum-return"):
        StageBCandidateSelector(config).select(_input(frame, config))


def test_schema_v2_uses_mae_safety_classifier_and_both_downside_forecasts() -> None:
    config = PortfolioConfig(target_schema_version="2")
    frame = _frame().rename(
        columns={
            name: name.replace("MaximumDrawdown", "PrePeakDrawdown")
            for name in _frame().columns
            if name.startswith("MaximumDrawdown")
        }
    ).rename(
        columns={
            "DrawdownAtMost5PctCalibratedProbability": (
                "MaxAdverseExcursionAtMost5PctCalibratedProbability"
            )
        }
    )
    frame["MaximumAdverseExcursionQ10"] = 0.02
    frame["MaximumAdverseExcursionQ50"] = 0.05
    frame["MaximumAdverseExcursionQ90"] = 0.08

    result = StageBCandidateSelector(config).select(_input(frame, config))

    assert result.candidates
    assert {
        value.downside_safety_target for value in result.candidates
    } == {"Target_MaxAdverseExcursionAtMost5Pct"}

    frame.loc[0, "MaximumAdverseExcursionQ10"] = 0.10
    with pytest.raises(ArtifactContractError, match="MaximumAdverseExcursion"):
        StageBCandidateSelector(config).select(_input(frame, config))
