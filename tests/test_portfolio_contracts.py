"""Tests for immutable portfolio-engine boundary contracts."""

from __future__ import annotations

from dataclasses import fields

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio.contracts import (
    CandidateRejectionStage,
    CandidateSelectionResult,
    HoldingPosition,
    HoldingsSnapshot,
    HoldingsValidationResult,
    MarkedHolding,
    OptimizationConstraintSet,
    OrderIntent,
    OrderIntentResult,
    OrderSide,
    PortfolioAllocation,
    PortfolioCandidate,
    PortfolioDecisionRequest,
    PortfolioDecisionResult,
    PortfolioLineage,
    PortfolioOptimizationResult,
    RejectedPortfolioCandidate,
    RiskFilterResult,
    TradabilityRecord,
    TradabilitySnapshot,
)


def _digest(value: str) -> str:
    return fingerprint(value)


def _reference(stage: ArtifactStage, name: str) -> ArtifactReference:
    artifact_id = _digest(f"artifact:{name}")
    return ArtifactReference(
        artifact_id=artifact_id,
        stage=stage,
        name=name,
        manifest_path=f"{name}/{artifact_id}/manifest.json",
        manifest_sha256=_digest(f"manifest:{name}"),
        schema_version="1",
    )


def _position(symbol: str = "فولاد") -> HoldingPosition:
    return HoldingPosition(
        symbol=symbol,
        quantity=100.0,
        available_quantity=80.0,
        average_cost=900.0,
        reference_price=1_000.0,
        sector="Metals",
    )


def _holdings(*positions: HoldingPosition) -> HoldingsSnapshot:
    return HoldingsSnapshot(
        snapshot_id=_digest("holdings-snapshot"),
        as_of_date="2026-09-06",
        cash=50_000.0,
        positions=positions,
    )


def _lineage(*, configuration: str = "configuration") -> PortfolioLineage:
    return PortfolioLineage(
        trading_date="2026-09-06",
        prediction_reference=_reference(ArtifactStage.PREDICTIONS, "daily-prediction"),
        prediction_data_fingerprint=_digest("prediction-data"),
        feature_reference=_reference(ArtifactStage.FEATURES, "daily-features"),
        feature_data_fingerprint=_digest("feature-data"),
        champion_bundle_id=_digest("champion-bundle"),
        champion_generation=4,
        champion_event_id=_digest("champion-event"),
        holdings_snapshot_id=_digest("holdings-snapshot"),
        holdings_data_fingerprint=_digest("holdings-data"),
        configuration_fingerprint=_digest(configuration),
        output_schema_fingerprint=_digest("output-schema"),
        requested_position_count=3,
    )


def _candidate(
    symbol: str = "فولاد",
    *,
    horizon: int = 5,
    rank: int = 1,
) -> PortfolioCandidate:
    return PortfolioCandidate(
        symbol=symbol,
        horizon=horizon,
        daily_rank=rank,
        ranking_score=0.75,
        expected_return=0.12,
        return_probability=0.70,
        drawdown_safety_probability=0.80,
        downside_risk=0.04,
        uncertainty=0.10,
        median_time_to_peak=3.0,
        source_row_fingerprint=_digest(f"row:{symbol}:{horizon}"),
    )


def _allocation(symbol: str = "فولاد") -> PortfolioAllocation:
    return PortfolioAllocation(
        symbol=symbol,
        sector="Metals",
        reference_price=1_000.0,
        current_quantity=100.0,
        target_quantity=120.0,
        current_weight=0.20,
        target_weight=0.24,
        expected_return=0.12,
        estimated_capacity=1_000_000.0,
        utility_contribution=0.03,
    )


def _intent(lineage: PortfolioLineage, symbol: str = "فولاد") -> OrderIntent:
    return OrderIntent(
        lineage=lineage,
        symbol=symbol,
        side=OrderSide.BUY,
        reference_price=1_000.0,
        current_quantity=100.0,
        target_quantity=120.0,
        current_weight=0.20,
        target_weight=0.24,
        gross_notional=20_000.0,
        estimated_transaction_cost=100.0,
        net_notional=20_100.0,
        capacity_utilization=0.02,
        reason_codes=("TARGET_WEIGHT_INCREASE",),
    )


def test_holdings_are_canonical_and_deterministically_fingerprinted() -> None:
    first = _position("فولاد")
    second = _position("خودرو")

    left = _holdings(first, second)
    right = _holdings(second, first)

    assert tuple(position.symbol for position in left.positions) == ("خودرو", "فولاد")
    assert left.data_fingerprint == right.data_fingerprint
    assert left.portfolio_value == 250_000.0


def test_holdings_reject_duplicate_symbols_and_invalid_availability() -> None:
    with pytest.raises(ValueError, match="unique symbols"):
        _holdings(_position(), _position())

    with pytest.raises(ValueError, match="cannot exceed quantity"):
        HoldingPosition(
            symbol="فولاد",
            quantity=10.0,
            available_quantity=11.0,
            average_cost=900.0,
            reference_price=1_000.0,
            sector="Metals",
        )


def test_request_requires_an_explicit_prediction_artifact() -> None:
    request = PortfolioDecisionRequest(
        prediction_reference=_reference(ArtifactStage.PREDICTIONS, "predictions"),
        holdings=_holdings(),
        position_count=4,
        approved_symbols=("فولاد", "خودرو"),
    )
    assert request.approved_symbols == ("خودرو", "فولاد")
    assert request.position_count == 4

    with pytest.raises(ArtifactContractError, match="prediction artifact"):
        PortfolioDecisionRequest(
            prediction_reference=_reference(ArtifactStage.FEATURES, "features"),
            holdings=_holdings(),
            position_count=3,
        )

    with pytest.raises(ValueError, match="position_count"):
        PortfolioDecisionRequest(
            prediction_reference=_reference(
                ArtifactStage.PREDICTIONS,
                "predictions",
            ),
            holdings=_holdings(),
            position_count=0,
        )


def test_lineage_requires_all_exact_upstream_identities() -> None:
    lineage = _lineage()

    assert lineage.trading_date == pd.Timestamp("2026-09-06")
    assert lineage.champion_generation == 4
    assert len(lineage.data_fingerprint) == 64

    with pytest.raises(ArtifactContractError, match="feature artifact"):
        PortfolioLineage(
            trading_date="2026-09-06",
            prediction_reference=lineage.prediction_reference,
            prediction_data_fingerprint=lineage.prediction_data_fingerprint,
            feature_reference=lineage.prediction_reference,
            feature_data_fingerprint=lineage.feature_data_fingerprint,
            champion_bundle_id=lineage.champion_bundle_id,
            champion_generation=4,
            champion_event_id=lineage.champion_event_id,
            holdings_snapshot_id=lineage.holdings_snapshot_id,
            holdings_data_fingerprint=lineage.holdings_data_fingerprint,
            configuration_fingerprint=lineage.configuration_fingerprint,
            output_schema_fingerprint=lineage.output_schema_fingerprint,
            requested_position_count=lineage.requested_position_count,
        )


def test_candidate_metrics_ranks_and_stage_coverage_are_validated() -> None:
    lineage = _lineage()
    selection = CandidateSelectionResult(
        lineage=lineage,
        horizons=(5, 10),
        candidates=(
            _candidate("فولاد", horizon=10),
            _candidate("خودرو", horizon=5),
        ),
        top_k=2,
        source_symbol_count=2,
    )
    assert [(item.horizon, item.symbol) for item in selection.candidates] == [
        (5, "خودرو"),
        (10, "فولاد"),
    ]

    with pytest.raises(ValueError, match="at most 1.0"):
        PortfolioCandidate(
            symbol="فولاد",
            horizon=5,
            daily_rank=1,
            ranking_score=1.0,
            expected_return=0.1,
            return_probability=1.1,
            drawdown_safety_probability=0.5,
            downside_risk=0.1,
            uncertainty=0.2,
            median_time_to_peak=2.0,
            source_row_fingerprint=_digest("row"),
        )


def test_rejection_reasons_are_normalized_and_stage_results_chain_fingerprints() -> None:
    lineage = _lineage()
    candidate = _candidate()
    selection = CandidateSelectionResult(
        lineage=lineage,
        horizons=(5,),
        candidates=(candidate,),
        top_k=10,
        source_symbol_count=1,
    )
    rejection = RejectedPortfolioCandidate(
        symbol=candidate.symbol,
        stage=CandidateRejectionStage.RISK_FILTER,
        reason_codes=("UNCERTAINTY_HIGH", "EXPECTED_RETURN_LOW"),
        horizons=(5,),
        source_candidate_fingerprint=candidate.data_fingerprint,
    )
    filtered = RiskFilterResult(
        lineage=lineage,
        source_selection_fingerprint=selection.data_fingerprint,
        accepted=(),
        rejected=(rejection,),
    )

    assert rejection.reason_codes == ("EXPECTED_RETURN_LOW", "UNCERTAINTY_HIGH")
    assert filtered.source_selection_fingerprint == selection.data_fingerprint
    assert filtered.lineage is lineage


def test_optimization_validates_allocations_and_supports_cash_only_result() -> None:
    lineage = _lineage()
    result = PortfolioOptimizationResult(
        lineage=lineage,
        source_constraint_fingerprint=_digest("constraints"),
        allocations=(_allocation(),),
        portfolio_value=500_000.0,
        cash_before=100_000.0,
        target_cash=120_000.0,
        turnover=0.04,
        estimated_transaction_cost=100.0,
        objective_value=0.02,
        solver="deterministic_two_pass",
        converged=True,
    )
    cash_only = PortfolioOptimizationResult(
        lineage=lineage,
        source_constraint_fingerprint=_digest("constraints-empty"),
        allocations=(),
        portfolio_value=500_000.0,
        cash_before=500_000.0,
        target_cash=500_000.0,
        turnover=0.0,
        estimated_transaction_cost=0.0,
        objective_value=0.0,
        solver="deterministic_two_pass",
        converged=True,
    )

    assert result.selected_symbols == ("فولاد",)
    assert cash_only.selected_symbols == ()

    with pytest.raises(ValueError, match="weights cannot exceed one"):
        PortfolioOptimizationResult(
            lineage=lineage,
            source_constraint_fingerprint=_digest("constraints-overweight"),
            allocations=(
                _allocation("فولاد"),
                PortfolioAllocation(
                    symbol="خودرو",
                    sector="Auto",
                    reference_price=500.0,
                    current_quantity=0.0,
                    target_quantity=500.0,
                    current_weight=0.0,
                    target_weight=0.80,
                    expected_return=0.1,
                    estimated_capacity=500_000.0,
                    utility_contribution=0.01,
                ),
            ),
            portfolio_value=500_000.0,
            cash_before=100_000.0,
            target_cash=0.0,
            turnover=0.5,
            estimated_transaction_cost=100.0,
            objective_value=0.02,
            solver="deterministic_two_pass",
            converged=True,
        )


def test_order_intents_are_deterministic_and_validate_cash_direction() -> None:
    lineage = _lineage()
    left = _intent(lineage)
    right = _intent(lineage)

    assert left.intent_id == right.intent_id == left.data_fingerprint
    assert left.quantity_delta == 20.0

    with pytest.raises(ValueError, match="side differs"):
        OrderIntent(
            lineage=lineage,
            symbol="فولاد",
            side=OrderSide.SELL,
            reference_price=1_000.0,
            current_quantity=100.0,
            target_quantity=120.0,
            current_weight=0.20,
            target_weight=0.24,
            gross_notional=20_000.0,
            estimated_transaction_cost=100.0,
            net_notional=19_900.0,
            capacity_utilization=0.02,
            reason_codes=("REBALANCE",),
        )

    sell = OrderIntent(
        lineage=lineage,
        symbol="فولاد",
        side=OrderSide.SELL,
        reference_price=1_000.0,
        current_quantity=100.0,
        target_quantity=80.0,
        current_weight=0.20,
        target_weight=0.16,
        gross_notional=20_000.0,
        estimated_transaction_cost=100.0,
        net_notional=19_900.0,
        capacity_utilization=0.02,
        reason_codes=("TARGET_WEIGHT_DECREASE",),
    )
    assert sell.quantity_delta == -20.0


def test_order_intent_result_rejects_lineage_drift() -> None:
    lineage = _lineage()
    drifted = _lineage(configuration="different-configuration")

    with pytest.raises(ArtifactContractError, match="exact decision lineage"):
        OrderIntentResult(
            lineage=lineage,
            optimization_fingerprint=_digest("optimization"),
            intents=(_intent(drifted),),
        )


def test_final_result_is_lightweight_and_reference_only() -> None:
    lineage = _lineage()
    result = PortfolioDecisionResult(
        lineage=lineage,
        decision_reference=_reference(ArtifactStage.PREDICTIONS, "decision"),
        order_intent_reference=_reference(ArtifactStage.PREDICTIONS, "order-intents"),
        selected_symbols=("فولاد",),
        candidate_count=4,
        rejected_count=3,
        order_intent_count=1,
        optimization_fingerprint=_digest("optimization"),
        request_fingerprint=_digest("request"),
    )

    assert result.selected_symbols == ("فولاد",)
    assert len(result.data_fingerprint) == 64
    assert all("DataFrame" not in str(item.type) for item in fields(result))


def test_all_public_contracts_are_dataframe_free() -> None:
    contract_types = (
        HoldingPosition,
        HoldingsSnapshot,
        MarkedHolding,
        HoldingsValidationResult,
        TradabilityRecord,
        TradabilitySnapshot,
        OptimizationConstraintSet,
        PortfolioDecisionRequest,
        PortfolioLineage,
        PortfolioCandidate,
        RejectedPortfolioCandidate,
        CandidateSelectionResult,
        RiskFilterResult,
        PortfolioAllocation,
        PortfolioOptimizationResult,
        OrderIntent,
        OrderIntentResult,
        PortfolioDecisionResult,
    )
    for contract_type in contract_types:
        assert all("DataFrame" not in str(item.type) for item in fields(contract_type))
