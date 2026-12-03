"""Deterministic multi-horizon signal combination for portfolio candidates."""

from __future__ import annotations

from collections import defaultdict
from enum import StrEnum

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError

from .configuration import PortfolioConfig
from .contracts import (
    CandidateRejectionStage,
    CombinedPortfolioCandidate,
    HorizonCombinationResult,
    PortfolioCandidate,
    RejectedPortfolioCandidate,
    RiskFilterResult,
)


class HorizonRejectionReason(StrEnum):
    """Stable reasons for rejecting a symbol during horizon combination."""

    INCOMPLETE_HORIZON_COVERAGE = "INCOMPLETE_HORIZON_COVERAGE"
    EXPECTED_RETURN_DISAGREEMENT_ABOVE_MAXIMUM = (
        "EXPECTED_RETURN_DISAGREEMENT_ABOVE_MAXIMUM"
    )


class PortfolioHorizonCombiner:
    """Combine complete 5/10-candle signals with conservative risk estimates."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def combine(self, filtered: RiskFilterResult) -> HorizonCombinationResult:
        """Combine accepted horizon rows and reject incomplete symbol coverage."""
        if not isinstance(filtered, RiskFilterResult):
            raise TypeError("filtered must be RiskFilterResult.")
        if filtered.lineage.configuration_fingerprint != (
            self.config.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Risk-filter result used a different portfolio policy."
            )
        if filtered.lineage.target_schema_version != self.config.target_schema_version:
            raise ArtifactContractError(
                "Risk-filter target schema differs from portfolio policy."
            )
        policy = self.config.horizon_combination
        if policy.method != "weighted_mean_conservative_risk":
            raise ArtifactContractError("Horizon-combination method is unsupported.")
        if not policy.require_complete_horizons:
            raise ArtifactContractError(
                "Production horizon combination requires complete coverage."
            )

        accepted_by_symbol: dict[str, list[PortfolioCandidate]] = defaultdict(list)
        rejected_by_symbol: dict[str, list[RejectedPortfolioCandidate]] = defaultdict(
            list
        )
        for candidate in filtered.accepted:
            if candidate.downside_safety_target != self.config.downside_safety_target:
                raise ArtifactContractError(
                    "Risk-approved candidate downside-safety target differs from "
                    "portfolio policy."
                )
            accepted_by_symbol[candidate.symbol].append(candidate)
        for rejection in filtered.rejected:
            rejected_by_symbol[rejection.symbol].append(rejection)
        symbols = tuple(sorted(set(accepted_by_symbol) | set(rejected_by_symbol)))
        if not symbols:
            raise ArtifactContractError("Risk-filter result contains no symbols.")

        combined: list[CombinedPortfolioCandidate] = []
        rejected: list[RejectedPortfolioCandidate] = []
        for symbol in symbols:
            candidates = tuple(
                sorted(
                    accepted_by_symbol[symbol],
                    key=lambda value: value.horizon,
                )
            )
            observed = tuple(value.horizon for value in candidates)
            if observed != self.config.horizons:
                rejected.append(
                    self._rejection(
                        symbol,
                        HorizonRejectionReason.INCOMPLETE_HORIZON_COVERAGE,
                        candidates,
                        tuple(rejected_by_symbol[symbol]),
                        filtered,
                    )
                )
                continue
            disagreement = max(
                value.expected_return for value in candidates
            ) - min(value.expected_return for value in candidates)
            if disagreement > policy.maximum_expected_return_disagreement:
                rejected.append(
                    self._rejection(
                        symbol,
                        HorizonRejectionReason.EXPECTED_RETURN_DISAGREEMENT_ABOVE_MAXIMUM,
                        candidates,
                        tuple(rejected_by_symbol[symbol]),
                        filtered,
                    )
                )
                continue
            combined.append(self._combine_symbol(candidates, disagreement))

        return HorizonCombinationResult(
            lineage=filtered.lineage,
            source_risk_filter_fingerprint=filtered.data_fingerprint,
            candidates=tuple(combined),
            rejected=tuple(rejected),
        )

    def _combine_symbol(
        self,
        candidates: tuple[PortfolioCandidate, ...],
        disagreement: float,
    ) -> CombinedPortfolioCandidate:
        weights = self.config.horizon_combination.weights
        if len(candidates) != len(weights):
            raise ArtifactContractError(
                "One horizon weight is required for every candidate signal."
            )

        def weighted(name: str) -> float:
            return sum(
                weight * float(getattr(candidate, name))
                for candidate, weight in zip(candidates, weights, strict=True)
            )

        return CombinedPortfolioCandidate(
            symbol=candidates[0].symbol,
            horizons=self.config.horizons,
            combined_ranking_score=weighted("ranking_score"),
            combined_expected_return=weighted("expected_return"),
            combined_return_probability=weighted("return_probability"),
            combined_drawdown_safety_probability=min(
                value.downside_safety_probability for value in candidates
            ),
            combined_downside_risk=max(
                value.downside_risk for value in candidates
            ),
            combined_uncertainty=max(value.uncertainty for value in candidates),
            horizon_disagreement=disagreement,
            source_candidate_fingerprints=tuple(
                value.data_fingerprint for value in candidates
            ),
            downside_safety_target=self.config.downside_safety_target,
        )

    def _rejection(
        self,
        symbol: str,
        reason: HorizonRejectionReason,
        accepted: tuple[PortfolioCandidate, ...],
        prior_rejections: tuple[RejectedPortfolioCandidate, ...],
        filtered: RiskFilterResult,
    ) -> RejectedPortfolioCandidate:
        sources = tuple(
            sorted(
                (
                    *(value.data_fingerprint for value in accepted),
                    *(value.data_fingerprint for value in prior_rejections),
                )
            )
        )
        return RejectedPortfolioCandidate(
            symbol=symbol,
            stage=CandidateRejectionStage.HORIZON_COMBINATION,
            reason_codes=(reason.value,),
            horizons=self.config.horizons,
            source_candidate_fingerprint=fingerprint(
                {
                    "risk_filter": filtered.data_fingerprint,
                    "symbol": symbol,
                    "sources": sources,
                }
            ),
        )


HorizonSignalCombiner = PortfolioHorizonCombiner


__all__ = [
    "HorizonRejectionReason",
    "HorizonSignalCombiner",
    "PortfolioHorizonCombiner",
]
