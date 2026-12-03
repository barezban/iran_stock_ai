"""Tests for the stable daily portfolio policy contract."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.portfolio import (
    HorizonCombinationConfig,
    PortfolioConfig,
    PortfolioConstraintConfig,
    PortfolioObjectiveConfig,
    PortfolioOutputSchema,
    RiskFilterConfig,
)


def test_default_portfolio_policy_finalizes_candidate_and_risk_thresholds() -> None:
    config = PortfolioConfig()

    assert config.horizons == (5, 10)
    assert config.candidate_selection.top_k == 10
    assert config.candidate_selection.tie_break_columns == (
        "RankingScore",
        "Symbol",
    )
    assert config.risk_filter.minimum_expected_return == 0.0
    assert config.risk_filter.minimum_return_probability == 0.50
    assert config.risk_filter.minimum_drawdown_safety_probability == 0.50
    assert config.risk_filter.maximum_downside_risk == 0.10
    assert config.risk_filter.maximum_uncertainty == 0.20
    assert config.risk_filter.drawdown_probability_semantic == "safety_probability"
    assert config.horizon_combination.weights == (0.50, 0.50)
    assert config.horizon_combination.require_complete_horizons


def test_default_portfolio_constraints_and_objective_are_complete() -> None:
    config = PortfolioConfig()

    assert config.constraints.maximum_position_weight == 0.35
    assert config.constraints.maximum_sector_weight == 0.50
    assert config.constraints.minimum_cash_reserve == 0.10
    assert config.constraints.maximum_turnover == 0.50
    assert config.constraints.maximum_value_participation == 0.10
    assert config.objective.expected_return_weight == 1.0
    assert config.objective.covariance_risk_penalty == 1.0
    assert config.objective.downside_penalty == 1.0
    assert config.objective.uncertainty_penalty == 0.25
    assert config.objective.turnover_penalty == 0.10
    assert config.objective.estimated_transaction_cost_bps == 100.0
    assert config.objective.covariance_lookback_sessions == 60
    assert config.objective.method == "deterministic_two_pass"
    assert config.objective.random_state == 42


def test_portfolio_output_columns_are_unique_stable_and_lineage_complete() -> None:
    schema = PortfolioOutputSchema()

    assert schema.schema_version == "1"
    assert schema.decision_columns[:2] == ("Date", "Symbol")
    assert schema.order_intent_columns[:3] == ("Date", "IntentId", "Symbol")
    assert len(schema.decision_columns) == len(set(schema.decision_columns))
    assert len(schema.order_intent_columns) == len(set(schema.order_intent_columns))
    for column in (
        "PredictionArtifactId",
        "PredictionDataFingerprint",
        "ChampionBundleId",
        "ChampionGeneration",
        "ChampionEventId",
        "FeatureArtifactId",
        "FeatureDataFingerprint",
        "HoldingsSnapshotId",
        "HoldingsDataFingerprint",
        "PortfolioConfigurationFingerprint",
        "PortfolioOutputSchemaFingerprint",
        "TradabilityArtifactId",
        "TradabilityDataFingerprint",
        "TradabilitySnapshotFingerprint",
    ):
        assert column in schema.decision_columns
        assert column in schema.order_intent_columns
    assert "IntentStatus" in schema.order_intent_columns
    assert "TargetWeight" in schema.decision_columns
    assert "EstimatedTransactionCost" in schema.decision_columns
    assert len(schema.data_fingerprint) == 64


def test_configuration_fingerprints_are_deterministic_and_policy_sensitive() -> None:
    baseline = PortfolioConfig()
    changed_risk = replace(
        baseline,
        risk_filter=replace(baseline.risk_filter, maximum_uncertainty=0.15),
    )
    changed_cost = replace(
        baseline,
        objective=replace(
            baseline.objective,
            estimated_transaction_cost_bps=75.0,
        ),
    )
    changed_schema = PortfolioConfig(target_schema_version="2")

    assert baseline.configuration_fingerprint == PortfolioConfig().configuration_fingerprint
    assert baseline.output_schema_fingerprint == PortfolioOutputSchema().data_fingerprint
    assert baseline.configuration_fingerprint != changed_risk.configuration_fingerprint
    assert baseline.configuration_fingerprint != changed_cost.configuration_fingerprint
    assert baseline.configuration_fingerprint != changed_schema.configuration_fingerprint
    assert baseline.output_schema_fingerprint != changed_schema.output_schema_fingerprint


def test_schema_v2_routes_mae_safety_and_versions_portfolio_output() -> None:
    config = PortfolioConfig(target_schema_version="2")

    assert config.target_schema_version == "2"
    assert config.return_event_target == "Target_ReturnAtLeast10Pct"
    assert (
        config.downside_safety_target
        == "Target_MaxAdverseExcursionAtMost5Pct"
    )
    assert config.output.schema_version == "2"


def test_output_schema_cannot_be_decoupled_from_target_schema() -> None:
    with pytest.raises(ValueError, match="match the configured target schema"):
        PortfolioConfig(
            target_schema_version="2",
            output=PortfolioOutputSchema(schema_version="1"),
        )


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (
            lambda: RiskFilterConfig(minimum_return_probability=1.1),
            "minimum_return_probability",
        ),
        (
            lambda: HorizonCombinationConfig(weights=(0.4, 0.4)),
            "sum to one",
        ),
        (
            lambda: PortfolioConstraintConfig(
                maximum_position_weight=0.6,
                maximum_sector_weight=0.5,
            ),
            "maximum_sector_weight",
        ),
        (
            lambda: PortfolioObjectiveConfig(
                covariance_lookback_sessions=10,
                minimum_covariance_observations=11,
            ),
            "minimum_covariance_observations",
        ),
        (
            lambda: PortfolioOutputSchema(
                order_intent_columns=("Date", "Symbol", "IntentId"),
            ),
            "Order-intent output",
        ),
    ],
)
def test_portfolio_configuration_rejects_unsafe_policies(factory, message) -> None:
    with pytest.raises(ValueError, match=message):
        factory()


def test_root_configuration_rejects_inconsistent_horizons_and_weights() -> None:
    with pytest.raises(ValueError, match="production horizons"):
        PortfolioConfig(horizons=(5,))
    with pytest.raises(ValueError, match="weight"):
        PortfolioConfig(
            horizon_combination=HorizonCombinationConfig(weights=(1.0,)),
        )


def test_root_configuration_requires_typed_nested_contracts() -> None:
    with pytest.raises(TypeError, match="constraints"):
        PortfolioConfig(constraints=object())  # type: ignore[arg-type]
