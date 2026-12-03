"""Tests for complete and conservative multi-horizon signal combination."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    CandidateRejectionStage,
    HorizonCombinationConfig,
    HorizonRejectionReason,
    HorizonSignalCombiner,
    PortfolioCandidate,
    PortfolioConfig,
    PortfolioLineage,
    RejectedPortfolioCandidate,
    RiskFilterResult,
)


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
        trading_date=pd.Timestamp("2026-09-06"),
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
        target_schema_version=config.target_schema_version,
    )


def _candidate(
    symbol: str,
    horizon: int,
    *,
    score: float,
    expected_return: float,
    return_probability: float,
    safety_probability: float,
    downside: float,
    uncertainty: float,
    downside_safety_target: str = "Target_DrawdownAtMost5Pct",
) -> PortfolioCandidate:
    return PortfolioCandidate(
        symbol=symbol,
        horizon=horizon,
        daily_rank=1,
        ranking_score=score,
        expected_return=expected_return,
        return_probability=return_probability,
        drawdown_safety_probability=safety_probability,
        downside_risk=downside,
        uncertainty=uncertainty,
        median_time_to_peak=3.0,
        source_row_fingerprint=_digest(f"row:{symbol}:{horizon}"),
        downside_safety_target=downside_safety_target,
    )


def _filtered(
    config: PortfolioConfig,
    *,
    accepted: tuple[PortfolioCandidate, ...],
    rejected: tuple[RejectedPortfolioCandidate, ...] = (),
) -> RiskFilterResult:
    return RiskFilterResult(
        lineage=_lineage(config),
        source_selection_fingerprint=_digest("selection"),
        accepted=accepted,
        rejected=rejected,
    )


def test_combines_reward_signals_and_uses_conservative_risk_aggregation() -> None:
    config = replace(
        PortfolioConfig(),
        horizon_combination=HorizonCombinationConfig(
            weights=(0.25, 0.75),
            maximum_expected_return_disagreement=0.20,
        ),
    )
    short = _candidate(
        "AAA",
        5,
        score=0.40,
        expected_return=0.08,
        return_probability=0.60,
        safety_probability=0.90,
        downside=0.03,
        uncertainty=0.10,
    )
    long = _candidate(
        "AAA",
        10,
        score=0.80,
        expected_return=0.12,
        return_probability=0.80,
        safety_probability=0.70,
        downside=0.06,
        uncertainty=0.15,
    )

    result = HorizonSignalCombiner(config).combine(
        _filtered(config, accepted=(long, short))
    )

    assert result.rejected == ()
    assert len(result.candidates) == 1
    combined = result.candidates[0]
    assert combined.horizons == (5, 10)
    assert combined.combined_ranking_score == pytest.approx(0.70)
    assert combined.combined_expected_return == pytest.approx(0.11)
    assert combined.combined_return_probability == pytest.approx(0.75)
    assert combined.combined_drawdown_safety_probability == 0.70
    assert combined.combined_downside_risk == 0.06
    assert combined.combined_uncertainty == 0.15
    assert combined.horizon_disagreement == pytest.approx(0.04)
    assert combined.source_candidate_fingerprints == (
        short.data_fingerprint,
        long.data_fingerprint,
    )
    assert result.source_risk_filter_fingerprint == _filtered(
        config,
        accepted=(long, short),
    ).data_fingerprint


def test_combines_symbols_deterministically() -> None:
    config = PortfolioConfig()
    values = (
        _candidate(
            "BBB",
            10,
            score=0.5,
            expected_return=0.11,
            return_probability=0.7,
            safety_probability=0.8,
            downside=0.04,
            uncertainty=0.1,
        ),
        _candidate(
            "AAA",
            5,
            score=0.6,
            expected_return=0.09,
            return_probability=0.7,
            safety_probability=0.8,
            downside=0.04,
            uncertainty=0.1,
        ),
        _candidate(
            "BBB",
            5,
            score=0.4,
            expected_return=0.10,
            return_probability=0.7,
            safety_probability=0.8,
            downside=0.04,
            uncertainty=0.1,
        ),
        _candidate(
            "AAA",
            10,
            score=0.7,
            expected_return=0.12,
            return_probability=0.7,
            safety_probability=0.8,
            downside=0.04,
            uncertainty=0.1,
        ),
    )

    first = HorizonSignalCombiner(config).combine(
        _filtered(config, accepted=values)
    )
    second = HorizonSignalCombiner(config).combine(
        _filtered(config, accepted=tuple(reversed(values)))
    )

    assert tuple(item.symbol for item in first.candidates) == ("AAA", "BBB")
    assert first.data_fingerprint == second.data_fingerprint


def test_rejects_symbol_with_incomplete_horizon_coverage() -> None:
    config = PortfolioConfig()
    accepted = _candidate(
        "AAA",
        5,
        score=0.5,
        expected_return=0.10,
        return_probability=0.7,
        safety_probability=0.8,
        downside=0.04,
        uncertainty=0.1,
    )
    rejected_source = _candidate(
        "AAA",
        10,
        score=0.5,
        expected_return=0.11,
        return_probability=0.2,
        safety_probability=0.8,
        downside=0.04,
        uncertainty=0.1,
    )
    prior_rejection = RejectedPortfolioCandidate(
        symbol="AAA",
        stage=CandidateRejectionStage.RISK_FILTER,
        reason_codes=("RETURN_PROBABILITY_BELOW_MINIMUM",),
        horizons=(10,),
        source_candidate_fingerprint=rejected_source.data_fingerprint,
    )

    result = HorizonSignalCombiner(config).combine(
        _filtered(
            config,
            accepted=(accepted,),
            rejected=(prior_rejection,),
        )
    )

    assert result.candidates == ()
    assert result.rejected[0].stage is CandidateRejectionStage.HORIZON_COMBINATION
    assert result.rejected[0].reason_codes == (
        HorizonRejectionReason.INCOMPLETE_HORIZON_COVERAGE.value,
    )
    assert result.rejected[0].horizons == (5, 10)


def test_rejects_excessive_expected_return_disagreement() -> None:
    config = PortfolioConfig()
    short = _candidate(
        "AAA",
        5,
        score=0.5,
        expected_return=-0.02,
        return_probability=0.7,
        safety_probability=0.8,
        downside=0.04,
        uncertainty=0.1,
    )
    long = _candidate(
        "AAA",
        10,
        score=0.5,
        expected_return=0.09,
        return_probability=0.7,
        safety_probability=0.8,
        downside=0.04,
        uncertainty=0.1,
    )

    result = HorizonSignalCombiner(config).combine(
        _filtered(config, accepted=(short, long))
    )

    assert result.candidates == ()
    assert result.rejected[0].reason_codes == (
        HorizonRejectionReason.EXPECTED_RETURN_DISAGREEMENT_ABOVE_MAXIMUM.value,
    )


def test_disagreement_threshold_is_inclusive() -> None:
    config = PortfolioConfig()
    short = _candidate(
        "AAA",
        5,
        score=0.5,
        expected_return=0.0,
        return_probability=0.7,
        safety_probability=0.8,
        downside=0.04,
        uncertainty=0.1,
    )
    long = _candidate(
        "AAA",
        10,
        score=0.5,
        expected_return=0.10,
        return_probability=0.7,
        safety_probability=0.8,
        downside=0.04,
        uncertainty=0.1,
    )

    result = HorizonSignalCombiner(config).combine(
        _filtered(config, accepted=(short, long))
    )

    assert len(result.candidates) == 1
    assert result.candidates[0].horizon_disagreement == pytest.approx(0.10)


def test_production_combiner_rejects_partial_horizon_policy() -> None:
    config = replace(
        PortfolioConfig(),
        horizon_combination=replace(
            PortfolioConfig().horizon_combination,
            require_complete_horizons=False,
        ),
    )
    candidate = _candidate(
        "AAA",
        5,
        score=0.5,
        expected_return=0.1,
        return_probability=0.7,
        safety_probability=0.8,
        downside=0.04,
        uncertainty=0.1,
    )

    with pytest.raises(ArtifactContractError, match="complete coverage"):
        HorizonSignalCombiner(config).combine(
            _filtered(config, accepted=(candidate,))
        )


def test_schema_v2_combination_preserves_mae_safety_identity() -> None:
    config = PortfolioConfig(target_schema_version="2")
    values = tuple(
        _candidate(
            "AAA",
            horizon,
            score=0.5,
            expected_return=0.10,
            return_probability=0.7,
            safety_probability=0.8,
            downside=0.04,
            uncertainty=0.1,
            downside_safety_target=config.downside_safety_target,
        )
        for horizon in config.horizons
    )

    combined = HorizonSignalCombiner(config).combine(
        _filtered(config, accepted=values)
    ).candidates[0]

    assert combined.downside_safety_target == config.downside_safety_target
