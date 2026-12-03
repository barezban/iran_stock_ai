"""Tests for the strategy gate that is separate from model acceptance."""

from __future__ import annotations

from hashlib import sha256

import pytest

from src.backtest import (
    BacktestAcceptanceConfig,
    BacktestAcceptanceEvaluator,
    BacktestAcceptanceResult,
    BacktestAcceptanceStatus,
    BacktestConfig,
    BacktestKey,
    BacktestMetricsConfig,
    PortfolioConfig,
    TradingConstraintConfig,
)
from src.models.predictions import PredictionPartition


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _key() -> BacktestKey:
    return BacktestKey(
        strategy_name="strategy",
        horizon=10,
        partition=PredictionPartition.TEST,
        fold_ids=(0,),
    )


def test_gate_fails_when_any_realized_strategy_rule_fails() -> None:
    passing = BacktestAcceptanceEvaluator._minimum("trades", 40, 30)
    failing = BacktestAcceptanceEvaluator._maximum("drawdown", 0.30, 0.25)

    result = BacktestAcceptanceResult(
        key=_key(),
        status=BacktestAcceptanceStatus.FAIL,
        rules=(passing, failing),
        configuration_fingerprint=_digest("config"),
        analytics_fingerprint=_digest("analytics"),
        simulation_fingerprint=_digest("simulation"),
    )

    assert result.status is BacktestAcceptanceStatus.FAIL
    assert failing.status is BacktestAcceptanceStatus.FAIL


def test_missing_metric_makes_gate_inconclusive_not_passed() -> None:
    unavailable = BacktestAcceptanceEvaluator._minimum("sharpe", None, 0.0)

    result = BacktestAcceptanceResult(
        key=_key(),
        status=BacktestAcceptanceStatus.INCONCLUSIVE,
        rules=(unavailable,),
        configuration_fingerprint=_digest("config"),
        analytics_fingerprint=_digest("analytics"),
        simulation_fingerprint=_digest("simulation"),
    )

    assert result.status is BacktestAcceptanceStatus.INCONCLUSIVE
    assert unavailable.observed is None


def test_overall_gate_status_must_reconcile_with_rule_evidence() -> None:
    failing = BacktestAcceptanceEvaluator._minimum("return", -0.01, 0.0)

    with pytest.raises(ValueError, match="reconcile"):
        BacktestAcceptanceResult(
            key=_key(),
            status=BacktestAcceptanceStatus.PASS,
            rules=(failing,),
            configuration_fingerprint=_digest("config"),
            analytics_fingerprint=_digest("analytics"),
            simulation_fingerprint=_digest("simulation"),
        )


def _proxy_evaluator(*, allow_proxy: bool) -> BacktestAcceptanceEvaluator:
    return BacktestAcceptanceEvaluator(
        BacktestConfig(
            portfolio=PortfolioConfig(maximum_sector_weight=1.0),
            constraints=TradingConstraintConfig(
                require_explicit_tradability=False,
                corporate_action_policy="unavailable",
                execution_metadata_policy="observed_ohlcv_proxy",
            ),
            metrics=BacktestMetricsConfig(include_sector_diagnostics=False),
            acceptance=BacktestAcceptanceConfig(
                allow_observed_ohlcv_proxy=allow_proxy,
            ),
        )
    )


def test_proxy_execution_metadata_is_inconclusive_by_default() -> None:
    rule = _proxy_evaluator(allow_proxy=False)._execution_metadata_rule()

    assert rule.name == "execution_metadata_eligibility"
    assert rule.status is BacktestAcceptanceStatus.INCONCLUSIVE
    assert rule.observed is None


def test_reviewed_policy_can_accept_proxy_execution_metadata() -> None:
    rule = _proxy_evaluator(allow_proxy=True)._execution_metadata_rule()

    assert rule.name == "execution_metadata_eligibility"
    assert rule.status is BacktestAcceptanceStatus.PASS
    assert rule.observed == 1
    assert "inferred" in rule.explanation
