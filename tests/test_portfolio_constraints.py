"""Tests for tradability pre-filters and optimizer constraint separation."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    CombinedPortfolioCandidate,
    ConstraintRejectionReason,
    HorizonCombinationResult,
    PortfolioConfig,
    PortfolioConstraintConfig,
    PortfolioConstraintEvaluator,
    PortfolioLineage,
    TradabilityRecord,
    TradabilitySnapshot,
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


def _lineage(config: PortfolioConfig) -> PortfolioLineage:
    return PortfolioLineage(
        trading_date=DATE,
        prediction_reference=_reference(ArtifactStage.PREDICTIONS, "prediction"),
        prediction_data_fingerprint=_digest("prediction-data"),
        feature_reference=_reference(ArtifactStage.FEATURES, "features"),
        feature_data_fingerprint=_digest("feature-data"),
        champion_bundle_id=_digest("bundle"),
        champion_generation=3,
        champion_event_id=_digest("event"),
        holdings_snapshot_id=_digest("holdings"),
        holdings_data_fingerprint=_digest("holdings-data"),
        configuration_fingerprint=config.configuration_fingerprint,
        output_schema_fingerprint=config.output_schema_fingerprint,
        requested_position_count=3,
    )


def _candidate(symbol: str) -> CombinedPortfolioCandidate:
    return CombinedPortfolioCandidate(
        symbol=symbol,
        horizons=(5, 10),
        combined_ranking_score=0.8,
        combined_expected_return=0.10,
        combined_return_probability=0.75,
        combined_drawdown_safety_probability=0.80,
        combined_downside_risk=0.04,
        combined_uncertainty=0.10,
        horizon_disagreement=0.02,
        source_candidate_fingerprints=(
            _digest(f"{symbol}:5"),
            _digest(f"{symbol}:10"),
        ),
    )


def _combination(
    config: PortfolioConfig,
    *candidates: CombinedPortfolioCandidate,
) -> HorizonCombinationResult:
    return HorizonCombinationResult(
        lineage=_lineage(config),
        source_risk_filter_fingerprint=_digest("risk-filter"),
        candidates=tuple(candidates),
        rejected=(),
    )


def _record(
    symbol: str,
    *,
    sector: str = "Metals",
    price: float = 1_000.0,
    average_daily_value: float = 1_000_000.0,
    tradable: bool = True,
    suspended: bool = False,
) -> TradabilityRecord:
    return TradabilityRecord(
        symbol=symbol,
        sector=sector,
        reference_price=price,
        average_daily_value=average_daily_value,
        tradable=tradable,
        suspended=suspended,
    )


def _snapshot(*records: TradabilityRecord, date: pd.Timestamp = DATE) -> TradabilitySnapshot:
    return TradabilitySnapshot(
        trading_date=date,
        source_reference=_reference(ArtifactStage.PROCESSED, "daily-market-state"),
        source_data_fingerprint=_digest("daily-market-data"),
        records=records,
    )


def test_enriches_eligible_candidate_and_calculates_value_capacity() -> None:
    config = PortfolioConfig()
    candidate = _candidate("AAA")
    snapshot = _snapshot(_record("AAA", average_daily_value=2_000_000.0))

    result = PortfolioConstraintEvaluator(config).evaluate(
        _combination(config, candidate),
        snapshot,
    )

    assert result.rejected == ()
    assert len(result.eligible) == 1
    eligible = result.eligible[0]
    assert eligible.symbol == "AAA"
    assert eligible.estimated_capacity == 200_000.0
    assert eligible.tradable
    assert not eligible.suspended
    assert eligible.tradability_record_fingerprint == snapshot.records[0].data_fingerprint
    assert result.tradability_reference == snapshot.source_reference
    assert result.tradability_data_fingerprint == snapshot.source_data_fingerprint
    assert result.tradability_snapshot_fingerprint == snapshot.data_fingerprint


def test_records_all_hard_prefilter_failures() -> None:
    constraints = replace(
        PortfolioConfig().constraints,
        minimum_average_daily_value=100.0,
        minimum_order_value=10.0,
        excluded_sectors=("Blocked",),
    )
    config = replace(PortfolioConfig(), constraints=constraints)
    candidate = _candidate("AAA")
    snapshot = _snapshot(
        _record(
            "AAA",
            sector="Blocked",
            average_daily_value=0.0,
            tradable=False,
            suspended=True,
        )
    )

    result = PortfolioConstraintEvaluator(config).evaluate(
        _combination(config, candidate),
        snapshot,
    )

    assert result.eligible == ()
    assert set(result.rejected[0].reason_codes) == {
        ConstraintRejectionReason.SUSPENDED.value,
        ConstraintRejectionReason.NOT_TRADABLE.value,
        ConstraintRejectionReason.EXCLUDED_SECTOR.value,
        ConstraintRejectionReason.BELOW_MINIMUM_AVERAGE_DAILY_VALUE.value,
        ConstraintRejectionReason.NO_ESTIMATED_CAPACITY.value,
        ConstraintRejectionReason.CAPACITY_BELOW_MINIMUM_ORDER_VALUE.value,
    }


def test_missing_tradability_record_is_an_auditable_rejection() -> None:
    config = PortfolioConfig()

    result = PortfolioConstraintEvaluator(config).evaluate(
        _combination(config, _candidate("AAA")),
        _snapshot(_record("BBB")),
    )

    assert result.eligible == ()
    assert result.rejected[0].reason_codes == (
        ConstraintRejectionReason.MISSING_TRADABILITY_RECORD.value,
    )


def test_sector_concentration_is_deferred_to_optimization() -> None:
    config = PortfolioConfig()
    combination = _combination(config, _candidate("AAA"), _candidate("BBB"))
    snapshot = _snapshot(
        _record("AAA", sector="SameSector"),
        _record("BBB", sector="SameSector"),
    )

    result = PortfolioConstraintEvaluator(config).evaluate(combination, snapshot)

    assert {value.symbol for value in result.eligible} == {"AAA", "BBB"}
    assert result.rejected == ()
    assert result.optimization_constraints.maximum_sector_weight == 0.50


def test_portfolio_wide_limits_are_exposed_separately_for_optimizer() -> None:
    config = PortfolioConfig(
        constraints=PortfolioConstraintConfig(
            maximum_position_weight=0.40,
            maximum_sector_weight=0.60,
            minimum_cash_reserve=0.15,
            maximum_turnover=0.30,
            minimum_order_value=50_000.0,
            maximum_value_participation=0.20,
            round_lot_size=10,
        )
    )

    limits = PortfolioConstraintEvaluator(config).optimization_constraints(
        position_count=4
    )

    assert limits.maximum_position_weight == 0.40
    assert limits.maximum_sector_weight == 0.60
    assert limits.minimum_cash_reserve == 0.15
    assert limits.maximum_turnover == 0.30
    assert limits.maximum_positions == 4
    assert limits.minimum_order_value == 50_000.0
    assert not limits.allow_fractional_shares
    assert limits.round_lot_size == 10
    assert limits.configuration_fingerprint == config.configuration_fingerprint


def test_rejects_tradability_snapshot_for_another_date() -> None:
    config = PortfolioConfig()
    snapshot = _snapshot(
        _record("AAA"),
        date=pd.Timestamp("2026-09-05"),
    )

    with pytest.raises(ArtifactContractError, match="different trading dates"):
        PortfolioConstraintEvaluator(config).evaluate(
            _combination(config, _candidate("AAA")),
            snapshot,
        )


def test_tradability_contract_rejects_invalid_price_and_status() -> None:
    with pytest.raises(ValueError, match="greater than"):
        _record("AAA", price=0.0)
    with pytest.raises(ValueError, match="both tradable and suspended"):
        _record("AAA", tradable=True, suspended=True)


def test_capacity_below_minimum_order_is_rejected_without_applying_weights() -> None:
    config = replace(
        PortfolioConfig(),
        constraints=replace(
            PortfolioConfig().constraints,
            minimum_order_value=150_000.0,
        ),
    )
    snapshot = _snapshot(_record("AAA", average_daily_value=1_000_000.0))

    result = PortfolioConstraintEvaluator(config).evaluate(
        _combination(config, _candidate("AAA")),
        snapshot,
    )

    assert result.eligible == ()
    assert result.rejected[0].reason_codes == (
        ConstraintRejectionReason.CAPACITY_BELOW_MINIMUM_ORDER_VALUE.value,
    )


def test_non_tradable_candidate_can_only_pass_when_policy_explicitly_allows_it() -> None:
    config = replace(
        PortfolioConfig(),
        constraints=replace(
            PortfolioConfig().constraints,
            require_tradable=False,
        ),
    )

    result = PortfolioConstraintEvaluator(config).evaluate(
        _combination(config, _candidate("AAA")),
        _snapshot(_record("AAA", tradable=False)),
    )

    assert len(result.eligible) == 1
    assert not result.eligible[0].tradable
    assert result.rejected == ()
