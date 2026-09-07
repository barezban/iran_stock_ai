"""Tests for the deterministic score-weighted baseline optimizer."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    CombinedPortfolioCandidate,
    CovarianceSnapshot,
    DeterministicPortfolioOptimizer,
    HoldingPosition,
    HoldingsSnapshot,
    HorizonCombinationResult,
    PortfolioConfig,
    PortfolioConstraintConfig,
    PortfolioConstraintEvaluator,
    PortfolioHoldingsValidator,
    PortfolioLineage,
    TradabilityRecord,
    TradabilitySnapshot,
)


DATE = pd.Timestamp("2026-09-07")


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


def _candidate(
    symbol: str,
    *,
    score: float,
    expected_return: float = 0.12,
    downside: float = 0.04,
    uncertainty: float = 0.10,
) -> CombinedPortfolioCandidate:
    return CombinedPortfolioCandidate(
        symbol=symbol,
        horizons=(5, 10),
        combined_ranking_score=score,
        combined_expected_return=expected_return,
        combined_return_probability=0.75,
        combined_drawdown_safety_probability=0.80,
        combined_downside_risk=downside,
        combined_uncertainty=uncertainty,
        horizon_disagreement=0.02,
        source_candidate_fingerprints=(
            _digest(f"{symbol}:5"),
            _digest(f"{symbol}:10"),
        ),
    )


def _holding(
    symbol: str,
    *,
    quantity: float,
    price: float,
    sector: str,
) -> HoldingPosition:
    return HoldingPosition(
        symbol=symbol,
        quantity=quantity,
        available_quantity=quantity,
        average_cost=price,
        reference_price=price,
        sector=sector,
    )


def _runtime(
    config: PortfolioConfig,
    candidates: tuple[CombinedPortfolioCandidate, ...],
    *,
    cash: float = 1_000_000.0,
    positions: tuple[HoldingPosition, ...] = (),
    sectors: dict[str, str] | None = None,
    average_values: dict[str, float] | None = None,
    prices: dict[str, float] | None = None,
):
    sectors = sectors or {}
    average_values = average_values or {}
    prices = prices or {}
    snapshot = HoldingsSnapshot(
        snapshot_id=_digest("holdings"),
        as_of_date=DATE,
        cash=cash,
        positions=positions,
    )
    holdings = PortfolioHoldingsValidator(config).validate(
        snapshot,
        trading_date=DATE,
    )
    lineage = PortfolioLineage(
        trading_date=DATE,
        prediction_reference=_reference(ArtifactStage.PREDICTIONS, "prediction"),
        prediction_data_fingerprint=_digest("prediction-data"),
        feature_reference=_reference(ArtifactStage.FEATURES, "features"),
        feature_data_fingerprint=_digest("feature-data"),
        champion_bundle_id=_digest("bundle"),
        champion_generation=3,
        champion_event_id=_digest("event"),
        holdings_snapshot_id=snapshot.snapshot_id,
        holdings_data_fingerprint=snapshot.data_fingerprint,
        configuration_fingerprint=config.configuration_fingerprint,
        output_schema_fingerprint=config.output_schema_fingerprint,
        requested_position_count=3,
    )
    combination = HorizonCombinationResult(
        lineage=lineage,
        source_risk_filter_fingerprint=_digest("risk-filter"),
        candidates=candidates,
        rejected=(),
    )
    records = tuple(
        TradabilityRecord(
            symbol=value.symbol,
            sector=sectors.get(value.symbol, "SectorA"),
            reference_price=prices.get(value.symbol, 1_000.0),
            average_daily_value=average_values.get(value.symbol, 10_000_000.0),
            tradable=True,
            suspended=False,
        )
        for value in candidates
    )
    tradability = TradabilitySnapshot(
        trading_date=DATE,
        source_reference=_reference(ArtifactStage.PROCESSED, "market-state"),
        source_data_fingerprint=_digest("market-data"),
        records=records,
    )
    constrained = PortfolioConstraintEvaluator(config).evaluate(
        combination,
        tradability,
    )
    return constrained, holdings


def test_selects_and_reweights_exactly_three_candidates() -> None:
    config = PortfolioConfig()
    candidates = (
        _candidate("AAA", score=0.90),
        _candidate("BBB", score=0.80),
        _candidate("CCC", score=0.70),
        _candidate("DDD", score=0.10),
    )
    constrained, holdings = _runtime(
        config,
        candidates,
        sectors={"AAA": "A", "BBB": "B", "CCC": "C", "DDD": "D"},
    )

    result = DeterministicPortfolioOptimizer(config).optimize(constrained, holdings)

    assert result.selected_symbols == ("AAA", "BBB", "CCC")
    assert len(result.selected_symbols) == 3
    assert sum(value.target_weight for value in result.allocations) <= 0.50 + 1e-8
    assert result.turnover <= config.constraints.maximum_turnover + 1e-8
    assert result.target_cash >= config.constraints.minimum_cash_reserve * result.portfolio_value
    assert result.converged
    assert result.solver == "deterministic_two_pass"


def test_enforces_position_sector_cash_and_capacity_limits() -> None:
    config = replace(
        PortfolioConfig(),
        constraints=PortfolioConstraintConfig(
            maximum_position_weight=0.30,
            maximum_sector_weight=0.40,
            minimum_cash_reserve=0.20,
            maximum_turnover=2.0,
            maximum_value_participation=0.10,
        ),
    )
    candidates = (
        _candidate("AAA", score=1.0),
        _candidate("BBB", score=0.9),
        _candidate("CCC", score=0.8),
        _candidate("DDD", score=0.1),
    )
    capacities = {
        "AAA": 1_000_000.0,
        "BBB": 10_000_000.0,
        "CCC": 10_000_000.0,
        "DDD": 10_000_000.0,
    }
    constrained, holdings = _runtime(
        config,
        candidates,
        sectors={"AAA": "Same", "BBB": "Same", "CCC": "Other", "DDD": "Other2"},
        average_values=capacities,
    )

    result = DeterministicPortfolioOptimizer(config).optimize(constrained, holdings)

    by_symbol = {value.symbol: value for value in result.allocations}
    assert all(value.target_weight <= 0.30 + 1e-10 for value in result.allocations)
    assert by_symbol["AAA"].target_quantity * by_symbol["AAA"].reference_price <= 100_000.0
    same_sector = by_symbol["AAA"].target_weight + by_symbol["BBB"].target_weight
    assert same_sector <= 0.40 + 1e-10
    assert result.target_cash >= 0.20 * result.portfolio_value


def test_inverse_risk_weighting_reduces_riskier_symbol_weight() -> None:
    config = replace(
        PortfolioConfig(),
        constraints=replace(
            PortfolioConfig().constraints,
            maximum_turnover=2.0,
        ),
    )
    candidates = (
        _candidate("LOW_RISK", score=1.0, downside=0.02, uncertainty=0.05),
        _candidate("HIGH_RISK", score=1.0, downside=0.10, uncertainty=0.20),
        _candidate("THIRD", score=0.9),
    )
    constrained, holdings = _runtime(
        config,
        candidates,
        sectors={value.symbol: value.symbol for value in candidates},
    )

    result = DeterministicPortfolioOptimizer(config).optimize(constrained, holdings)
    weights = {value.symbol: value.target_weight for value in result.allocations}

    assert weights["LOW_RISK"] > weights["HIGH_RISK"]


def test_selection_is_deterministic_with_symbol_tie_breaking() -> None:
    config = PortfolioConfig()
    candidates = tuple(
        _candidate(symbol, score=1.0)
        for symbol in ("DDD", "CCC", "BBB", "AAA")
    )
    first_inputs = _runtime(
        config,
        candidates,
        sectors={value.symbol: value.symbol for value in candidates},
    )
    second_inputs = _runtime(
        config,
        tuple(reversed(candidates)),
        sectors={value.symbol: value.symbol for value in candidates},
    )

    first = DeterministicPortfolioOptimizer(config).optimize(*first_inputs)
    second = DeterministicPortfolioOptimizer(config).optimize(*second_inputs)

    assert first.selected_symbols == ("AAA", "BBB", "CCC")
    assert first.data_fingerprint == second.data_fingerprint


def test_rounds_target_quantities_down_to_configured_lots() -> None:
    config = replace(
        PortfolioConfig(),
        constraints=replace(
            PortfolioConfig().constraints,
            round_lot_size=100,
        ),
    )
    candidates = tuple(
        _candidate(symbol, score=score)
        for symbol, score in (("AAA", 1.0), ("BBB", 0.9), ("CCC", 0.8))
    )
    constrained, holdings = _runtime(config, candidates, prices={"AAA": 700.0})

    result = DeterministicPortfolioOptimizer(config).optimize(constrained, holdings)

    assert all(value.target_quantity % 100 == 0 for value in result.allocations)


def test_insufficient_candidates_hold_cash_without_allocations() -> None:
    config = PortfolioConfig()
    constrained, holdings = _runtime(
        config,
        (_candidate("AAA", score=1.0), _candidate("BBB", score=0.9)),
    )

    result = DeterministicPortfolioOptimizer(config).optimize(constrained, holdings)

    assert result.allocations == ()
    assert result.selected_symbols == ()
    assert result.target_cash == holdings.cash
    assert result.turnover == 0.0


def test_turnover_limit_rejects_infeasible_required_liquidation() -> None:
    config = PortfolioConfig()
    held = _holding("OLD", quantity=600.0, price=1_000.0, sector="Old")
    candidates = tuple(
        _candidate(symbol, score=score)
        for symbol, score in (("AAA", 1.0), ("BBB", 0.9), ("CCC", 0.8))
    )
    constrained, holdings = _runtime(
        config,
        candidates,
        cash=400_000.0,
        positions=(held,),
        sectors={value.symbol: value.symbol for value in candidates},
    )

    with pytest.raises(ArtifactContractError, match="turnover limit"):
        DeterministicPortfolioOptimizer(config).optimize(constrained, holdings)


def _covariance(
    symbols: tuple[str, ...],
    matrix: tuple[tuple[float, ...], ...],
    *,
    observations: int = 60,
    shrinkage: float = 0.10,
    date: pd.Timestamp = DATE,
) -> CovarianceSnapshot:
    return CovarianceSnapshot(
        as_of_date=date,
        symbols=symbols,
        covariance_matrix=matrix,
        observation_count=observations,
        shrinkage=shrinkage,
        source_reference=_reference(ArtifactStage.PROCESSED, "return-history"),
        source_data_fingerprint=_digest("return-history-data"),
    )


def _diagonal_covariance(
    symbols: tuple[str, ...],
    variances: tuple[float, ...],
) -> CovarianceSnapshot:
    matrix = tuple(
        tuple(variance if row == column else 0.0 for column in range(len(symbols)))
        for row, variance in enumerate(variances)
    )
    return _covariance(symbols, matrix)


def test_covariance_penalty_diversifies_away_from_high_variance_symbol() -> None:
    base = PortfolioConfig()
    config = replace(
        base,
        constraints=replace(base.constraints, maximum_turnover=2.0),
        objective=replace(
            base.objective,
            covariance_risk_penalty=10.0,
            turnover_penalty=0.0,
            transaction_cost_penalty=0.0,
        ),
    )
    candidates = tuple(
        _candidate(symbol, score=1.0)
        for symbol in ("AAA", "BBB", "CCC")
    )
    constrained, holdings = _runtime(
        config,
        candidates,
        sectors={value.symbol: value.symbol for value in candidates},
    )
    covariance = _diagonal_covariance(
        ("AAA", "BBB", "CCC"),
        (0.001, 0.001, 1.0),
    )

    result = DeterministicPortfolioOptimizer(config).optimize(
        constrained,
        holdings,
        covariance,
    )
    weights = {value.symbol: value.target_weight for value in result.allocations}

    assert result.used_covariance
    assert not result.fallback_used
    assert result.solver == "scipy_slsqp"
    assert weights["CCC"] < weights["AAA"]
    assert weights["CCC"] < weights["BBB"]


def test_covariance_objective_can_select_a_more_diversified_final_three() -> None:
    base = PortfolioConfig()
    config = replace(
        base,
        constraints=replace(base.constraints, maximum_turnover=2.0),
        objective=replace(
            base.objective,
            covariance_risk_penalty=20.0,
            turnover_penalty=0.0,
            transaction_cost_penalty=0.0,
        ),
    )
    candidates = tuple(
        _candidate(symbol, score=score)
        for symbol, score in (
            ("AAA", 1.0),
            ("BBB", 0.9),
            ("CCC", 0.8),
            ("DDD", 0.1),
        )
    )
    constrained, holdings = _runtime(
        config,
        candidates,
        sectors={value.symbol: value.symbol for value in candidates},
    )
    covariance = _diagonal_covariance(
        ("AAA", "BBB", "CCC", "DDD"),
        (0.10, 0.10, 0.10, 0.0001),
    )

    result = DeterministicPortfolioOptimizer(config).optimize(
        constrained,
        holdings,
        covariance,
    )

    assert result.used_covariance
    assert "DDD" in result.selected_symbols
    assert len(result.selected_symbols) == 3


@pytest.mark.parametrize(
    ("penalty_name", "high_penalty"),
    (("turnover_penalty", 10.0), ("transaction_cost_penalty", 1_000.0)),
)
def test_turnover_and_cost_penalties_reduce_trading(
    penalty_name: str,
    high_penalty: float,
) -> None:
    base = PortfolioConfig()
    common_constraints = replace(base.constraints, maximum_turnover=2.0)
    low_objective = replace(
        base.objective,
        covariance_risk_penalty=0.0,
        turnover_penalty=0.0,
        transaction_cost_penalty=0.0,
    )
    high_objective = replace(low_objective, **{penalty_name: high_penalty})
    low_config = replace(
        base,
        constraints=common_constraints,
        objective=low_objective,
    )
    high_config = replace(
        base,
        constraints=common_constraints,
        objective=high_objective,
    )
    candidates = tuple(
        _candidate(symbol, score=1.0)
        for symbol in ("AAA", "BBB", "CCC")
    )
    positions = tuple(
        _holding(symbol, quantity=200.0, price=1_000.0, sector=symbol)
        for symbol in ("AAA", "BBB", "CCC")
    )
    covariance = _diagonal_covariance(
        ("AAA", "BBB", "CCC"),
        (0.001, 0.001, 0.001),
    )
    low_inputs = _runtime(
        low_config,
        candidates,
        cash=400_000.0,
        positions=positions,
        sectors={value.symbol: value.symbol for value in candidates},
    )
    high_inputs = _runtime(
        high_config,
        candidates,
        cash=400_000.0,
        positions=positions,
        sectors={value.symbol: value.symbol for value in candidates},
    )

    low = DeterministicPortfolioOptimizer(low_config).optimize(
        *low_inputs,
        covariance,
    )
    high = DeterministicPortfolioOptimizer(high_config).optimize(
        *high_inputs,
        covariance,
    )

    assert low.used_covariance and high.used_covariance
    assert high.turnover < low.turnover


def test_covariance_contract_rejects_invalid_matrices() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        _covariance(("AAA", "BBB"), ((1.0, 0.2), (0.1, 1.0)))
    with pytest.raises(ValueError, match="positive semidefinite"):
        _covariance(("AAA", "BBB"), ((1.0, 2.0), (2.0, 1.0)))
    with pytest.raises(ValueError, match="finite"):
        _covariance(("AAA",), ((float("nan"),),))
    with pytest.raises(ValueError, match="dimensions"):
        _covariance(("AAA", "BBB"), ((1.0,),))


def test_covariance_validation_requires_exact_coverage_date_and_observations() -> None:
    config = PortfolioConfig()
    candidates = tuple(
        _candidate(symbol, score=1.0)
        for symbol in ("AAA", "BBB", "CCC")
    )
    inputs = _runtime(config, candidates)
    optimizer = DeterministicPortfolioOptimizer(config)
    with pytest.raises(ArtifactContractError, match="coverage"):
        optimizer.optimize(
            *inputs,
            _diagonal_covariance(("AAA", "BBB"), (0.1, 0.1)),
        )
    with pytest.raises(ArtifactContractError, match="date"):
        optimizer.optimize(
            *inputs,
            _covariance(
                ("AAA", "BBB", "CCC"),
                ((0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)),
                date=DATE - pd.Timedelta(days=1),
            ),
        )
    with pytest.raises(ArtifactContractError, match="insufficient observations"):
        optimizer.optimize(
            *inputs,
            _covariance(
                ("AAA", "BBB", "CCC"),
                ((0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)),
                observations=19,
            ),
        )


def test_numerical_optimization_is_deterministic_for_reordered_covariance() -> None:
    config = replace(
        PortfolioConfig(),
        constraints=replace(PortfolioConfig().constraints, maximum_turnover=2.0),
    )
    candidates = tuple(
        _candidate(symbol, score=score)
        for symbol, score in (("AAA", 1.0), ("BBB", 0.9), ("CCC", 0.8))
    )
    inputs = _runtime(
        config,
        candidates,
        sectors={value.symbol: value.symbol for value in candidates},
    )
    ordered = _diagonal_covariance(
        ("AAA", "BBB", "CCC"),
        (0.01, 0.02, 0.03),
    )
    reordered = _diagonal_covariance(
        ("CCC", "AAA", "BBB"),
        (0.03, 0.01, 0.02),
    )
    optimizer = DeterministicPortfolioOptimizer(config)

    first = optimizer.optimize(*inputs, ordered)
    repeated = optimizer.optimize(*inputs, ordered)
    other_order = optimizer.optimize(*inputs, reordered)

    assert first.data_fingerprint == repeated.data_fingerprint
    assert tuple(
        (value.symbol, value.target_weight) for value in first.allocations
    ) == tuple(
        (value.symbol, value.target_weight) for value in other_order.allocations
    )


def test_solver_failure_and_infeasible_solution_use_identical_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PortfolioConfig()
    candidates = tuple(
        _candidate(symbol, score=score)
        for symbol, score in (("AAA", 1.0), ("BBB", 0.9), ("CCC", 0.8))
    )
    inputs = _runtime(config, candidates)
    covariance = _diagonal_covariance(
        ("AAA", "BBB", "CCC"),
        (0.01, 0.02, 0.03),
    )
    baseline = DeterministicPortfolioOptimizer(config).optimize(*inputs)
    optimizer = DeterministicPortfolioOptimizer(config)

    def fail(*_args: object, **_kwargs: object) -> dict[str, float]:
        raise RuntimeError("forced failure")

    monkeypatch.setattr(optimizer, "_solve_numerical", fail)
    failed = optimizer.optimize(*inputs, covariance)

    assert failed.fallback_used
    assert not failed.used_covariance
    assert failed.covariance_fingerprint == covariance.data_fingerprint
    assert tuple(value.data_fingerprint for value in failed.allocations) == tuple(
        value.data_fingerprint for value in baseline.allocations
    )

    monkeypatch.setattr(
        optimizer,
        "_solve_numerical",
        lambda *_args, **_kwargs: {"AAA": 0.9, "BBB": 0.9, "CCC": 0.9},
    )
    infeasible = optimizer.optimize(*inputs, covariance)
    assert infeasible.fallback_used
    assert tuple(value.data_fingerprint for value in infeasible.allocations) == tuple(
        value.data_fingerprint for value in baseline.allocations
    )
