"""Tests for corrected-quantile and calibrated-probability risk gates."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    CandidateSelectionResult,
    PortfolioCandidate,
    PortfolioConfig,
    PortfolioLineage,
    PortfolioRiskFilter,
    RiskFilterConfig,
    RiskRejectionReason,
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
    rank: int,
    *,
    expected_return: float = 0.08,
    return_probability: float = 0.70,
    drawdown_safety_probability: float = 0.80,
    downside_risk: float = 0.04,
    uncertainty: float = 0.10,
    median_time_to_peak: float = 3.0,
    downside_safety_target: str = "Target_DrawdownAtMost5Pct",
) -> PortfolioCandidate:
    return PortfolioCandidate(
        symbol=symbol,
        horizon=horizon,
        daily_rank=rank,
        ranking_score=1.0 / rank,
        expected_return=expected_return,
        return_probability=return_probability,
        drawdown_safety_probability=drawdown_safety_probability,
        downside_risk=downside_risk,
        uncertainty=uncertainty,
        median_time_to_peak=median_time_to_peak,
        source_row_fingerprint=_digest(f"row:{symbol}:{horizon}"),
        downside_safety_target=downside_safety_target,
    )


def _selection(
    config: PortfolioConfig,
    *candidates: PortfolioCandidate,
) -> CandidateSelectionResult:
    return CandidateSelectionResult(
        lineage=_lineage(config),
        horizons=config.horizons,
        candidates=tuple(candidates),
        top_k=config.candidate_selection.top_k,
        source_symbol_count=len({candidate.symbol for candidate in candidates}),
    )


def test_accepts_candidates_that_pass_every_gate() -> None:
    config = PortfolioConfig()
    selection = _selection(
        config,
        _candidate("AAA", 5, 1),
        _candidate("AAA", 10, 1),
    )

    result = PortfolioRiskFilter(config).apply(selection)

    assert result.accepted == selection.candidates
    assert result.rejected == ()
    assert result.source_selection_fingerprint == selection.data_fingerprint
    assert result.lineage == selection.lineage


def test_records_every_rejection_reason_without_short_circuiting() -> None:
    config = replace(
        PortfolioConfig(),
        risk_filter=replace(
            PortfolioConfig().risk_filter,
            maximum_time_to_peak=2.0,
        ),
    )
    failed = _candidate(
        "AAA",
        5,
        1,
        expected_return=-0.01,
        return_probability=0.20,
        drawdown_safety_probability=0.10,
        downside_risk=0.20,
        uncertainty=0.30,
        median_time_to_peak=3.0,
    )

    result = PortfolioRiskFilter(config).apply(_selection(config, failed))

    assert result.accepted == ()
    assert len(result.rejected) == 1
    assert set(result.rejected[0].reason_codes) == {
        reason.value
        for reason in RiskRejectionReason
        if reason
        is not RiskRejectionReason.MAX_ADVERSE_EXCURSION_SAFETY_PROBABILITY_BELOW_MINIMUM
    }
    assert result.rejected[0].source_candidate_fingerprint == failed.data_fingerprint
    assert result.rejected[0].horizons == (5,)


def test_drawdown_probability_is_explicitly_a_safety_probability() -> None:
    config = PortfolioConfig()
    safe = _candidate("SAFE", 5, 1, drawdown_safety_probability=0.90)
    unsafe = _candidate("UNSAFE", 5, 2, drawdown_safety_probability=0.10)

    result = PortfolioRiskFilter(config).apply(
        _selection(config, safe, unsafe)
    )

    assert tuple(candidate.symbol for candidate in result.accepted) == ("SAFE",)
    assert tuple(candidate.symbol for candidate in result.rejected) == ("UNSAFE",)
    assert result.rejected[0].reason_codes == (
        RiskRejectionReason.DRAWDOWN_SAFETY_PROBABILITY_BELOW_MINIMUM.value,
    )


def test_threshold_boundaries_are_inclusive() -> None:
    config = replace(
        PortfolioConfig(),
        risk_filter=RiskFilterConfig(maximum_time_to_peak=3.0),
    )
    boundary = _candidate(
        "AAA",
        5,
        1,
        expected_return=config.risk_filter.minimum_expected_return,
        return_probability=config.risk_filter.minimum_return_probability,
        drawdown_safety_probability=(
            config.risk_filter.minimum_drawdown_safety_probability
        ),
        downside_risk=config.risk_filter.maximum_downside_risk,
        uncertainty=config.risk_filter.maximum_uncertainty,
        median_time_to_peak=3.0,
    )

    result = PortfolioRiskFilter(config).apply(_selection(config, boundary))

    assert result.accepted == (boundary,)
    assert result.rejected == ()


def test_each_gate_emits_only_its_stable_reason_code() -> None:
    config = replace(
        PortfolioConfig(),
        risk_filter=replace(
            PortfolioConfig().risk_filter,
            maximum_time_to_peak=3.0,
        ),
    )
    cases = (
        (
            _candidate("RETURN", 5, 1, expected_return=-0.01),
            RiskRejectionReason.EXPECTED_RETURN_BELOW_MINIMUM,
        ),
        (
            _candidate("PROB", 5, 2, return_probability=0.49),
            RiskRejectionReason.RETURN_PROBABILITY_BELOW_MINIMUM,
        ),
        (
            _candidate("DD", 5, 3, downside_risk=0.11),
            RiskRejectionReason.DOWNSIDE_RISK_ABOVE_MAXIMUM,
        ),
        (
            _candidate("UNC", 5, 4, uncertainty=0.21),
            RiskRejectionReason.UNCERTAINTY_ABOVE_MAXIMUM,
        ),
        (
            _candidate("TIME", 5, 5, median_time_to_peak=3.1),
            RiskRejectionReason.TIME_TO_PEAK_ABOVE_MAXIMUM,
        ),
    )

    result = PortfolioRiskFilter(config).apply(
        _selection(config, *(candidate for candidate, _ in cases))
    )

    reasons = {
        rejection.symbol: rejection.reason_codes for rejection in result.rejected
    }
    assert reasons == {
        candidate.symbol: (reason.value,) for candidate, reason in cases
    }


def test_production_filter_rejects_raw_quantile_policy() -> None:
    config = replace(
        PortfolioConfig(),
        risk_filter=replace(
            PortfolioConfig().risk_filter,
            require_crossing_corrected_quantiles=False,
        ),
    )

    with pytest.raises(ArtifactContractError, match="crossing-corrected"):
        PortfolioRiskFilter(config).apply(
            _selection(config, _candidate("AAA", 5, 1))
        )


def test_schema_v2_emits_mae_specific_safety_rejection() -> None:
    config = PortfolioConfig(target_schema_version="2")
    candidate = _candidate(
        "AAA",
        5,
        1,
        drawdown_safety_probability=0.10,
        downside_safety_target=config.downside_safety_target,
    )

    result = PortfolioRiskFilter(config).apply(_selection(config, candidate))

    assert result.rejected[0].reason_codes == (
        RiskRejectionReason.MAX_ADVERSE_EXCURSION_SAFETY_PROBABILITY_BELOW_MINIMUM.value,
    )


def test_risk_filter_rejects_cross_schema_safety_target() -> None:
    config = PortfolioConfig(target_schema_version="2")

    with pytest.raises(ArtifactContractError, match="downside-safety target"):
        PortfolioRiskFilter(config).apply(
            _selection(config, _candidate("AAA", 5, 1))
        )
