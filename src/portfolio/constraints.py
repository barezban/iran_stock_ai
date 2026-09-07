"""Tradability pre-filters and optimizer-owned portfolio constraint contracts."""

from __future__ import annotations

import math
from enum import StrEnum

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError

from .configuration import PortfolioConfig
from .contracts import (
    CandidateRejectionStage,
    CombinedPortfolioCandidate,
    ConstrainedPortfolioCandidate,
    ConstraintEvaluationResult,
    HorizonCombinationResult,
    OptimizationConstraintSet,
    RejectedPortfolioCandidate,
    TradabilityRecord,
    TradabilitySnapshot,
)


class ConstraintRejectionReason(StrEnum):
    """Stable hard pre-filter rejection reasons."""

    MISSING_TRADABILITY_RECORD = "MISSING_TRADABILITY_RECORD"
    SUSPENDED = "SUSPENDED"
    NOT_TRADABLE = "NOT_TRADABLE"
    EXCLUDED_SECTOR = "EXCLUDED_SECTOR"
    BELOW_MINIMUM_AVERAGE_DAILY_VALUE = "BELOW_MINIMUM_AVERAGE_DAILY_VALUE"
    NO_ESTIMATED_CAPACITY = "NO_ESTIMATED_CAPACITY"
    CAPACITY_BELOW_MINIMUM_ORDER_VALUE = "CAPACITY_BELOW_MINIMUM_ORDER_VALUE"


class PortfolioConstraintEvaluator:
    """Apply hard market-data filters and expose allocation constraints separately."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def evaluate(
        self,
        combination: HorizonCombinationResult,
        tradability: TradabilitySnapshot,
    ) -> ConstraintEvaluationResult:
        """Pre-filter candidates without applying portfolio-wide allocation limits."""
        if not isinstance(combination, HorizonCombinationResult):
            raise TypeError("combination must be HorizonCombinationResult.")
        if not isinstance(tradability, TradabilitySnapshot):
            raise TypeError("tradability must be TradabilitySnapshot.")
        if combination.lineage.configuration_fingerprint != (
            self.config.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Horizon combination used a different portfolio policy."
            )
        if tradability.trading_date != combination.lineage.trading_date:
            raise ArtifactContractError(
                "Tradability snapshot and predictions use different trading dates."
            )
        self._validate_snapshot_integrity(tradability)
        records = {value.symbol: value for value in tradability.records}

        eligible: list[ConstrainedPortfolioCandidate] = []
        rejected: list[RejectedPortfolioCandidate] = []
        for candidate in combination.candidates:
            record = records.get(candidate.symbol)
            if record is None:
                rejected.append(
                    self._rejection(
                        candidate,
                        (ConstraintRejectionReason.MISSING_TRADABILITY_RECORD,),
                        tradability,
                    )
                )
                continue
            capacity = (
                record.average_daily_value
                * self.config.constraints.maximum_value_participation
            )
            reasons = self._rejection_reasons(record, capacity=capacity)
            if reasons:
                rejected.append(
                    self._rejection(candidate, reasons, tradability, record=record)
                )
                continue
            eligible.append(
                ConstrainedPortfolioCandidate(
                    candidate=candidate,
                    sector=record.sector,
                    reference_price=record.reference_price,
                    average_daily_value=record.average_daily_value,
                    estimated_capacity=capacity,
                    tradable=record.tradable,
                    suspended=record.suspended,
                    tradability_record_fingerprint=record.data_fingerprint,
                )
            )

        return ConstraintEvaluationResult(
            lineage=combination.lineage,
            source_combination_fingerprint=combination.data_fingerprint,
            tradability_reference=tradability.source_reference,
            tradability_data_fingerprint=tradability.source_data_fingerprint,
            tradability_snapshot_fingerprint=tradability.data_fingerprint,
            optimization_constraints=self.optimization_constraints(
                position_count=combination.lineage.requested_position_count,
            ),
            eligible=tuple(eligible),
            rejected=tuple(rejected),
        )

    def optimization_constraints(
        self,
        *,
        position_count: int,
    ) -> OptimizationConstraintSet:
        """Return only limits that require portfolio-level optimization."""
        if (
            not isinstance(position_count, int)
            or isinstance(position_count, bool)
            or position_count <= 0
        ):
            raise ValueError("position_count must be a positive integer.")
        if position_count > self.config.candidate_selection.top_k:
            raise ArtifactContractError(
                "Requested position_count cannot exceed the configured top_k."
            )
        policy = self.config.constraints
        return OptimizationConstraintSet(
            maximum_position_weight=policy.maximum_position_weight,
            maximum_sector_weight=policy.maximum_sector_weight,
            minimum_cash_reserve=policy.minimum_cash_reserve,
            maximum_turnover=policy.maximum_turnover,
            maximum_positions=position_count,
            minimum_order_value=policy.minimum_order_value,
            allow_fractional_shares=policy.allow_fractional_shares,
            round_lot_size=policy.round_lot_size,
            configuration_fingerprint=self.config.configuration_fingerprint,
        )

    def _rejection_reasons(
        self,
        record: TradabilityRecord,
        *,
        capacity: float,
    ) -> tuple[ConstraintRejectionReason, ...]:
        policy = self.config.constraints
        reasons: list[ConstraintRejectionReason] = []
        if record.suspended:
            reasons.append(ConstraintRejectionReason.SUSPENDED)
        if policy.require_tradable and not record.tradable:
            reasons.append(ConstraintRejectionReason.NOT_TRADABLE)
        if record.sector in policy.excluded_sectors:
            reasons.append(ConstraintRejectionReason.EXCLUDED_SECTOR)
        if record.average_daily_value < policy.minimum_average_daily_value:
            reasons.append(
                ConstraintRejectionReason.BELOW_MINIMUM_AVERAGE_DAILY_VALUE
            )
        if not math.isfinite(capacity) or capacity <= 0.0:
            reasons.append(ConstraintRejectionReason.NO_ESTIMATED_CAPACITY)
        if capacity < policy.minimum_order_value:
            reasons.append(
                ConstraintRejectionReason.CAPACITY_BELOW_MINIMUM_ORDER_VALUE
            )
        return tuple(reasons)

    @staticmethod
    def _rejection(
        candidate: CombinedPortfolioCandidate,
        reasons: tuple[ConstraintRejectionReason, ...],
        snapshot: TradabilitySnapshot,
        *,
        record: TradabilityRecord | None = None,
    ) -> RejectedPortfolioCandidate:
        return RejectedPortfolioCandidate(
            symbol=candidate.symbol,
            stage=CandidateRejectionStage.CONSTRAINTS,
            reason_codes=tuple(value.value for value in reasons),
            horizons=candidate.horizons,
            source_candidate_fingerprint=fingerprint(
                {
                    "candidate": candidate.data_fingerprint,
                    "tradability_snapshot": snapshot.data_fingerprint,
                    "tradability_record": (
                        None if record is None else record.data_fingerprint
                    ),
                }
            ),
        )

    @staticmethod
    def _validate_snapshot_integrity(snapshot: TradabilitySnapshot) -> None:
        rebuilt = TradabilitySnapshot(
            trading_date=snapshot.trading_date,
            source_reference=snapshot.source_reference,
            source_data_fingerprint=snapshot.source_data_fingerprint,
            records=snapshot.records,
        )
        if rebuilt.data_fingerprint != snapshot.data_fingerprint:
            raise ArtifactContractError(
                "Tradability snapshot changed after its immutable identity was created."
            )


TradabilityConstraintEvaluator = PortfolioConstraintEvaluator


__all__ = [
    "ConstraintRejectionReason",
    "PortfolioConstraintEvaluator",
    "TradabilityConstraintEvaluator",
]
