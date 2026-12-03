"""Characterization tests for schema-v3 portfolio contracts."""

from src.portfolio import PortfolioConfig


def test_schema_v3_portfolio_uses_mae_safety_and_versioned_output() -> None:
    config = PortfolioConfig(target_schema_version="3")

    assert config.target_config.relevance_formula_version == "3"
    assert config.return_event_target == "Target_ReturnAtLeast10Pct"
    assert config.downside_safety_target == "Target_MaxAdverseExcursionAtMost5Pct"
    assert config.output.schema_version == "3"


def test_schema_v3_rejects_time_to_peak_risk_policy() -> None:
    from dataclasses import replace

    base = PortfolioConfig(target_schema_version="3")
    try:
        PortfolioConfig(
            target_schema_version="3",
            risk_filter=replace(base.risk_filter, maximum_time_to_peak=5.0),
        )
    except ValueError as error:
        assert "maximum_time_to_peak" in str(error)
    else:  # pragma: no cover - characterization assertion
        raise AssertionError("schema v3 must reject a removed time-to-peak policy")
