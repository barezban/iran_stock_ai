"""Stage-A risk and calibrated-probability gates for Stage-B candidates."""

from __future__ import annotations

from enum import StrEnum

from src.core.exceptions import ArtifactContractError

from .configuration import PortfolioConfig
from .contracts import (
    CandidateRejectionStage,
    CandidateSelectionResult,
    RejectedPortfolioCandidate,
    RiskFilterResult,
)


class RiskRejectionReason(StrEnum):
    """Stable, machine-readable reasons emitted by the risk filter."""

    EXPECTED_RETURN_BELOW_MINIMUM = "EXPECTED_RETURN_BELOW_MINIMUM"
    RETURN_PROBABILITY_BELOW_MINIMUM = "RETURN_PROBABILITY_BELOW_MINIMUM"
    DRAWDOWN_SAFETY_PROBABILITY_BELOW_MINIMUM = (
        "DRAWDOWN_SAFETY_PROBABILITY_BELOW_MINIMUM"
    )
    MAX_ADVERSE_EXCURSION_SAFETY_PROBABILITY_BELOW_MINIMUM = (
        "MAX_ADVERSE_EXCURSION_SAFETY_PROBABILITY_BELOW_MINIMUM"
    )
    DOWNSIDE_RISK_ABOVE_MAXIMUM = "DOWNSIDE_RISK_ABOVE_MAXIMUM"
    UNCERTAINTY_ABOVE_MAXIMUM = "UNCERTAINTY_ABOVE_MAXIMUM"
    TIME_TO_PEAK_ABOVE_MAXIMUM = "TIME_TO_PEAK_ABOVE_MAXIMUM"


class PortfolioRiskFilter:
    """Apply every configured Stage-A gate independently to each candidate."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def apply(self, selection: CandidateSelectionResult) -> RiskFilterResult:
        """Return accepted rows and all reasons for every rejected row."""
        if not isinstance(selection, CandidateSelectionResult):
            raise TypeError("selection must be CandidateSelectionResult.")
        if selection.lineage.configuration_fingerprint != (
            self.config.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Candidate selection used a different portfolio policy."
            )
        if selection.lineage.target_schema_version != self.config.target_schema_version:
            raise ArtifactContractError(
                "Candidate selection target schema differs from portfolio policy."
            )
        if selection.horizons != self.config.horizons:
            raise ArtifactContractError(
                "Candidate selection does not cover every portfolio horizon."
            )
        policy = self.config.risk_filter
        if policy.drawdown_probability_semantic != "safety_probability":
            raise ArtifactContractError(
                "Drawdown probability must use the safety-probability semantic."
            )
        if not policy.require_crossing_corrected_quantiles:
            raise ArtifactContractError(
                "Production risk filtering requires crossing-corrected quantiles."
            )

        accepted = []
        rejected = []
        for candidate in selection.candidates:
            if candidate.downside_safety_target != self.config.downside_safety_target:
                raise ArtifactContractError(
                    "Candidate downside-safety target differs from portfolio policy."
                )
            reasons = self._rejection_reasons(candidate)
            if not reasons:
                accepted.append(candidate)
                continue
            rejected.append(
                RejectedPortfolioCandidate(
                    symbol=candidate.symbol,
                    stage=CandidateRejectionStage.RISK_FILTER,
                    reason_codes=tuple(reason.value for reason in reasons),
                    horizons=(candidate.horizon,),
                    source_candidate_fingerprint=candidate.data_fingerprint,
                )
            )
        if len(accepted) + len(rejected) != len(selection.candidates):
            raise ArtifactContractError(
                "Risk filtering did not account for every selected candidate."
            )
        return RiskFilterResult(
            lineage=selection.lineage,
            source_selection_fingerprint=selection.data_fingerprint,
            accepted=tuple(accepted),
            rejected=tuple(rejected),
        )

    def _rejection_reasons(self, candidate) -> tuple[RiskRejectionReason, ...]:
        policy = self.config.risk_filter
        reasons: list[RiskRejectionReason] = []
        if candidate.expected_return < policy.minimum_expected_return:
            reasons.append(RiskRejectionReason.EXPECTED_RETURN_BELOW_MINIMUM)
        if candidate.return_probability < policy.minimum_return_probability:
            reasons.append(RiskRejectionReason.RETURN_PROBABILITY_BELOW_MINIMUM)
        # This is P(the configured downside measure remains at most its
        # threshold), not P(a breach). Higher values are therefore safer.
        if (
            candidate.downside_safety_probability
            < policy.minimum_drawdown_safety_probability
        ):
            reasons.append(self._safety_probability_reason())
        if candidate.downside_risk > policy.maximum_downside_risk:
            reasons.append(RiskRejectionReason.DOWNSIDE_RISK_ABOVE_MAXIMUM)
        if candidate.uncertainty > policy.maximum_uncertainty:
            reasons.append(RiskRejectionReason.UNCERTAINTY_ABOVE_MAXIMUM)
        if (
            policy.maximum_time_to_peak is not None
            and candidate.median_time_to_peak is not None
            and candidate.median_time_to_peak > policy.maximum_time_to_peak
        ):
            reasons.append(RiskRejectionReason.TIME_TO_PEAK_ABOVE_MAXIMUM)
        return tuple(reasons)

    def _safety_probability_reason(self) -> RiskRejectionReason:
        if self.config.target_schema_version == "1":
            return RiskRejectionReason.DRAWDOWN_SAFETY_PROBABILITY_BELOW_MINIMUM
        return RiskRejectionReason.MAX_ADVERSE_EXCURSION_SAFETY_PROBABILITY_BELOW_MINIMUM


CandidateRiskFilter = PortfolioRiskFilter


__all__ = [
    "CandidateRiskFilter",
    "PortfolioRiskFilter",
    "RiskRejectionReason",
]
