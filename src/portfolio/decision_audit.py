"""Deterministic two-level audit ledger for portfolio decisions.

The audit assembler is deliberately downstream of every decision stage.  It
converts the run-local prediction frame and immutable stage contracts into
DataFrame-free records suitable for atomic persistence and human inspection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from enum import StrEnum
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.inference import DailyInferenceConfig
from src.targets import (
    IMPLEMENTED_TARGET_SCHEMA_VERSIONS,
    LEGACY_TARGET_SCHEMA_VERSION,
)

from .contracts import (
    CandidateSelectionResult,
    ConstraintEvaluationResult,
    HoldingsValidationResult,
    HorizonCombinationResult,
    OrderIntentResult,
    PortfolioAllocation,
    PortfolioLineage,
    PortfolioOptimizationResult,
    RejectedPortfolioCandidate,
    RiskFilterResult,
    TradabilitySnapshot,
)
from .configuration import PortfolioConfig
from .prediction_input import ValidatedPortfolioPredictionInput


class HorizonDecisionStatus(StrEnum):
    """Terminal status for one symbol/horizon prediction row."""

    NOT_IN_TOP_K = "NOT_IN_TOP_K"
    RISK_REJECTED = "RISK_REJECTED"
    RISK_APPROVED = "RISK_APPROVED"


class SymbolDecisionStatus(StrEnum):
    """Terminal status for one symbol in the complete decision funnel."""

    NOT_IN_TOP_K = "NOT_IN_TOP_K"
    RISK_REJECTED = "RISK_REJECTED"
    INCOMPLETE_HORIZONS = "INCOMPLETE_HORIZONS"
    HORIZON_DISAGREEMENT = "HORIZON_DISAGREEMENT"
    CONSTRAINT_REJECTED = "CONSTRAINT_REJECTED"
    ELIGIBLE_NOT_SELECTED = "ELIGIBLE_NOT_SELECTED"
    SELECTED = "SELECTED"
    HELD_UNCHANGED = "HELD_UNCHANGED"


def _date(value: object) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError("trading_date must be a valid date.") from error
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError("trading_date must be timezone-naive and normalized.")
    return result


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    return value.strip()


def _integer(value: object, name: str, *, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return value


def _number(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return result


def _optional_number(
    value: object | None,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _number(value, name, minimum=minimum, maximum=maximum)


def _reasons(values: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError("reason_codes must be a tuple.")
    normalized = tuple(_text(value, "reason code") for value in values)
    if len(normalized) != len(set(normalized)):
        raise ValueError("reason_codes must be unique.")
    return tuple(sorted(normalized))


def _fingerprints(values: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(values, tuple) or not values:
        raise TypeError("source_fingerprints must be a non-empty tuple.")
    normalized = tuple(_text(value, "source fingerprint") for value in values)
    if any(
        len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in normalized
    ):
        raise ValueError("source_fingerprints must contain SHA-256 digests.")
    return tuple(sorted(set(normalized)))


@dataclass(frozen=True, slots=True)
class HorizonDecisionAuditRecord:
    """Complete Stage-A/Stage-B evidence for one symbol and horizon."""

    trading_date: pd.Timestamp | str
    symbol: str
    horizon: int
    daily_rank: int
    ranking_score: float
    top_k_selected: bool
    status: HorizonDecisionStatus
    risk_filter_passed: bool
    reason_codes: tuple[str, ...]
    target_schema_version: str
    maximum_return_raw_q10: float
    maximum_return_raw_q50: float
    maximum_return_raw_q90: float
    maximum_return_q10: float
    maximum_return_q50: float
    maximum_return_q90: float
    maximum_return_crossing_corrected: bool
    pre_peak_drawdown_raw_q10: float | None
    pre_peak_drawdown_raw_q50: float | None
    pre_peak_drawdown_raw_q90: float | None
    pre_peak_drawdown_q10: float | None
    pre_peak_drawdown_q50: float | None
    pre_peak_drawdown_q90: float | None
    pre_peak_drawdown_crossing_corrected: bool | None
    maximum_adverse_excursion_raw_q10: float | None
    maximum_adverse_excursion_raw_q50: float | None
    maximum_adverse_excursion_raw_q90: float | None
    maximum_adverse_excursion_q10: float | None
    maximum_adverse_excursion_q50: float | None
    maximum_adverse_excursion_q90: float | None
    maximum_adverse_excursion_crossing_corrected: bool | None
    time_to_peak_raw_q10: float | None
    time_to_peak_raw_q50: float | None
    time_to_peak_raw_q90: float | None
    time_to_peak_q10: float | None
    time_to_peak_q50: float | None
    time_to_peak_q90: float | None
    time_to_peak_crossing_corrected: bool | None
    return_event_target: str
    return_raw_probability: float
    return_calibrated_probability: float
    downside_safety_target: str
    downside_safety_raw_probability: float
    downside_calibrated_safety_probability: float
    expected_return: float
    upside_potential: float
    downside_risk: float
    uncertainty: float
    skewness_proxy: float
    risk_adjusted_forecast_score: float
    source_row_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _date(self.trading_date)
        symbol = _text(self.symbol, "symbol")
        horizon = _integer(self.horizon, "horizon")
        rank = _integer(self.daily_rank, "daily_rank")
        try:
            status = HorizonDecisionStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("Unsupported horizon decision status.") from error
        if not isinstance(self.top_k_selected, bool) or not isinstance(
            self.risk_filter_passed,
            bool,
        ):
            raise TypeError("Selection and risk flags must be boolean.")
        reasons = _reasons(self.reason_codes)
        version = _text(self.target_schema_version, "target_schema_version")
        if version not in IMPLEMENTED_TARGET_SCHEMA_VERSIONS:
            raise ValueError("Unsupported target schema version in horizon audit.")
        expected_status = (
            HorizonDecisionStatus.NOT_IN_TOP_K
            if not self.top_k_selected
            else HorizonDecisionStatus.RISK_APPROVED
            if self.risk_filter_passed
            else HorizonDecisionStatus.RISK_REJECTED
        )
        if status is not expected_status:
            raise ArtifactContractError(
                "Horizon status differs from its selection and risk flags."
            )
        if (status is HorizonDecisionStatus.RISK_APPROVED) == bool(reasons):
            raise ArtifactContractError(
                "Approved horizon rows cannot have reasons and rejected rows require them."
            )
        numeric_names = [
            "ranking_score",
            "maximum_return_raw_q10",
            "maximum_return_raw_q50",
            "maximum_return_raw_q90",
            "maximum_return_q10",
            "maximum_return_q50",
            "maximum_return_q90",
            "expected_return",
            "upside_potential",
            "downside_risk",
            "uncertainty",
            "skewness_proxy",
            "risk_adjusted_forecast_score",
        ]
        if version in {"1", "2"}:
            numeric_names.extend(
                (
                    "pre_peak_drawdown_raw_q10",
                    "pre_peak_drawdown_raw_q50",
                    "pre_peak_drawdown_raw_q90",
                    "pre_peak_drawdown_q10",
                    "pre_peak_drawdown_q50",
                    "pre_peak_drawdown_q90",
                )
            )
        if version in {"1", "2"}:
            numeric_names.extend(
                (
                    "time_to_peak_raw_q10",
                    "time_to_peak_raw_q50",
                    "time_to_peak_raw_q90",
                    "time_to_peak_q10",
                    "time_to_peak_q50",
                    "time_to_peak_q90",
                )
            )
        metrics = {name: _number(getattr(self, name), name) for name in numeric_names}
        maximum_adverse_excursion_names = (
            "maximum_adverse_excursion_raw_q10",
            "maximum_adverse_excursion_raw_q50",
            "maximum_adverse_excursion_raw_q90",
            "maximum_adverse_excursion_q10",
            "maximum_adverse_excursion_q50",
            "maximum_adverse_excursion_q90",
        )
        maximum_adverse_excursion = {
            name: _optional_number(getattr(self, name), name)
            for name in maximum_adverse_excursion_names
        }
        if version == LEGACY_TARGET_SCHEMA_VERSION:
            if any(value is not None for value in maximum_adverse_excursion.values()):
                raise ArtifactContractError(
                    "Schema-v1 audit cannot contain maximum-adverse-excursion quantiles."
                )
            if self.maximum_adverse_excursion_crossing_corrected is not None:
                raise ArtifactContractError(
                    "Schema-v1 audit cannot contain an MAE crossing flag."
                )
        elif version == "2":
            if any(value is None for value in maximum_adverse_excursion.values()):
                raise ArtifactContractError(
                    "Schema-v2 audit requires complete maximum-adverse-excursion quantiles."
                )
            if not isinstance(
                self.maximum_adverse_excursion_crossing_corrected,
                bool,
            ):
                raise TypeError("Schema-v2 MAE crossing flag must be boolean.")
            metrics.update(
                {
                    name: value
                    for name, value in maximum_adverse_excursion.items()
                    if value is not None
                }
            )
        else:
            if any(
                getattr(self, name) is not None
                for name in (
                    "pre_peak_drawdown_raw_q10",
                    "pre_peak_drawdown_raw_q50",
                    "pre_peak_drawdown_raw_q90",
                    "pre_peak_drawdown_q10",
                    "pre_peak_drawdown_q50",
                    "pre_peak_drawdown_q90",
                )
            ) or self.pre_peak_drawdown_crossing_corrected is not None:
                raise ArtifactContractError(
                    "Schema-v3 audit cannot contain pre-peak-drawdown quantiles."
                )
            if any(getattr(self, name) is not None for name in (
                "time_to_peak_raw_q10", "time_to_peak_raw_q50",
                "time_to_peak_raw_q90", "time_to_peak_q10",
                "time_to_peak_q50", "time_to_peak_q90",
            )) or self.time_to_peak_crossing_corrected is not None:
                raise ArtifactContractError(
                    "Schema-v3 audit cannot contain time-to-peak quantiles."
                )
            if any(value is None for value in maximum_adverse_excursion.values()):
                raise ArtifactContractError(
                    "Schema-v3 audit requires complete maximum-adverse-excursion quantiles."
                )
            if not isinstance(self.maximum_adverse_excursion_crossing_corrected, bool):
                raise TypeError("Schema-v3 MAE crossing flag must be boolean.")
            metrics.update(
                {name: value for name, value in maximum_adverse_excursion.items()
                 if value is not None}
            )
        for name in (
            "return_raw_probability",
            "return_calibrated_probability",
            "downside_safety_raw_probability",
            "downside_calibrated_safety_probability",
        ):
            metrics[name] = _number(
                getattr(self, name),
                name,
                minimum=0.0,
                maximum=1.0,
            )
        prefixes = ["maximum_return"]
        if version in {"1", "2"}:
            prefixes.extend(("pre_peak_drawdown", "time_to_peak"))
        if version in {"2", "3"}:
            prefixes.append("maximum_adverse_excursion")
        for prefix in prefixes:
            if not (
                metrics[f"{prefix}_q10"]
                <= metrics[f"{prefix}_q50"]
                <= metrics[f"{prefix}_q90"]
            ):
                raise ArtifactContractError(
                    f"Corrected {prefix} audit quantiles are not monotonic."
                )
        expected_derived = {
            "expected_return": metrics["maximum_return_q50"],
            "upside_potential": (
                metrics["maximum_return_q90"]
                - metrics["maximum_return_q50"]
            ),
            "downside_risk": (
                metrics["maximum_return_q50"]
                - metrics["maximum_return_q10"]
            ),
            "uncertainty": (
                metrics["maximum_return_q90"]
                - metrics["maximum_return_q10"]
            ),
            "skewness_proxy": (
                metrics["maximum_return_q90"]
                - metrics["maximum_return_q50"]
                - metrics["maximum_return_q50"]
                + metrics["maximum_return_q10"]
            ),
        }
        if any(
            not math.isclose(
                metrics[name],
                expected,
                rel_tol=1e-10,
                abs_tol=1e-12,
            )
            for name, expected in expected_derived.items()
        ):
            raise ArtifactContractError(
                "Horizon audit metrics differ from corrected return quantiles."
            )
        crossing = {"maximum_return_crossing_corrected": self.maximum_return_crossing_corrected}
        if version in {"1", "2"}:
            crossing.update({
                "pre_peak_drawdown_crossing_corrected": self.pre_peak_drawdown_crossing_corrected,
                "time_to_peak_crossing_corrected": self.time_to_peak_crossing_corrected,
            })
        if any(not isinstance(value, bool) for value in crossing.values()):
            raise TypeError("Quantile-crossing audit flags must be boolean.")
        if version in {"2", "3"}:
            crossing["maximum_adverse_excursion_crossing_corrected"] = (
                self.maximum_adverse_excursion_crossing_corrected
            )
        return_target = _text(self.return_event_target, "return_event_target")
        safety_target = _text(self.downside_safety_target, "downside_safety_target")
        if not return_target.startswith("Target_ReturnAtLeast"):
            raise ArtifactContractError("Horizon audit return target is invalid.")
        expected_safety_prefix = (
            "Target_DrawdownAtMost"
            if version == LEGACY_TARGET_SCHEMA_VERSION
            else "Target_MaxAdverseExcursionAtMost"
        )
        if not safety_target.startswith(expected_safety_prefix):
            raise ArtifactContractError(
                "Horizon audit downside-safety target differs from its schema."
            )
        source = _fingerprints((self.source_row_fingerprint,))[0]
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "daily_rank", rank)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "target_schema_version", version)
        object.__setattr__(self, "return_event_target", return_target)
        object.__setattr__(self, "downside_safety_target", safety_target)
        object.__setattr__(self, "source_row_fingerprint", source)
        for name, value in maximum_adverse_excursion.items():
            object.__setattr__(self, name, value)
        for name, value in metrics.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "symbol": symbol,
                    "horizon": horizon,
                    "rank": rank,
                    "top_k_selected": self.top_k_selected,
                    "status": status.value,
                    "risk_filter_passed": self.risk_filter_passed,
                    "reasons": reasons,
                    "target_schema_version": version,
                    "return_event_target": return_target,
                    "downside_safety_target": safety_target,
                    "metrics": metrics,
                    "crossing": crossing,
                    "source_row": source,
                }
            ),
        )

    @property
    def maximum_drawdown_q50(self) -> float:
        """Compatibility alias for schema-v1 pre-peak drawdown."""
        return self.pre_peak_drawdown_q50

    @property
    def drawdown_calibrated_safety_probability(self) -> float:
        """Compatibility alias; target identity is carried separately."""
        return self.downside_calibrated_safety_probability


@dataclass(frozen=True, slots=True)
class SymbolDecisionAuditRecord:
    """Complete combined, eligibility, allocation, and intent evidence."""

    trading_date: pd.Timestamp | str
    symbol: str
    status: SymbolDecisionStatus
    requested_position_count: int
    top_k_horizons: tuple[int, ...]
    risk_approved_horizons: tuple[int, ...]
    reason_codes: tuple[str, ...]
    optimizer_eligible: bool
    selected: bool
    final_rank: int | None
    combined_ranking_score: float | None
    combined_expected_return: float | None
    combined_return_probability: float | None
    downside_safety_target: str
    combined_drawdown_safety_probability: float | None
    combined_downside_risk: float | None
    combined_uncertainty: float | None
    horizon_disagreement: float | None
    sector: str | None
    reference_price: float | None
    average_daily_value: float | None
    estimated_capacity: float | None
    tradable: bool | None
    suspended: bool | None
    current_quantity: float
    target_quantity: float
    current_weight: float
    target_weight: float
    utility_contribution: float
    order_intent_id: str | None
    order_side: str | None
    gross_notional: float
    estimated_transaction_cost: float
    net_notional: float
    capacity_utilization: float
    source_fingerprints: tuple[str, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _date(self.trading_date)
        symbol = _text(self.symbol, "symbol")
        try:
            status = SymbolDecisionStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("Unsupported symbol decision status.") from error
        requested = _integer(
            self.requested_position_count,
            "requested_position_count",
        )
        top_k = tuple(sorted(set(self.top_k_horizons)))
        approved = tuple(sorted(set(self.risk_approved_horizons)))
        if any(not isinstance(value, int) or value <= 0 for value in (*top_k, *approved)):
            raise ValueError("Audit horizons must be positive integers.")
        if not set(approved).issubset(top_k):
            raise ArtifactContractError(
                "Risk-approved horizons must be part of the top-k set."
            )
        reasons = _reasons(self.reason_codes)
        safety_target = _text(self.downside_safety_target, "downside_safety_target")
        if not isinstance(self.optimizer_eligible, bool) or not isinstance(
            self.selected,
            bool,
        ):
            raise TypeError("Eligibility and selection flags must be boolean.")
        if self.selected != (status is SymbolDecisionStatus.SELECTED):
            raise ArtifactContractError("Symbol status differs from selected flag.")
        if self.selected and not self.optimizer_eligible:
            raise ArtifactContractError("A selected symbol must be optimizer eligible.")
        rejection_statuses = {
            SymbolDecisionStatus.NOT_IN_TOP_K,
            SymbolDecisionStatus.RISK_REJECTED,
            SymbolDecisionStatus.INCOMPLETE_HORIZONS,
            SymbolDecisionStatus.HORIZON_DISAGREEMENT,
            SymbolDecisionStatus.CONSTRAINT_REJECTED,
        }
        if status in rejection_statuses and not reasons:
            raise ArtifactContractError(
                "Rejected symbol statuses require rejection reasons."
            )
        if status in {
            SymbolDecisionStatus.SELECTED,
            SymbolDecisionStatus.ELIGIBLE_NOT_SELECTED,
        } and reasons:
            raise ArtifactContractError(
                "Selected and optimizer-eligible symbols cannot contain rejection "
                "reasons."
            )
        if self.selected:
            final_rank = _integer(self.final_rank, "final_rank")
        elif self.final_rank is not None:
            raise ArtifactContractError("Only selected symbols may have a final rank.")
        else:
            final_rank = None
        combined_names = (
            "combined_ranking_score",
            "combined_expected_return",
            "combined_return_probability",
            "combined_drawdown_safety_probability",
            "combined_downside_risk",
            "combined_uncertainty",
            "horizon_disagreement",
        )
        combined = {
            name: _optional_number(
                getattr(self, name),
                name,
                minimum=(
                    0.0
                    if name
                    in {
                        "combined_return_probability",
                        "combined_drawdown_safety_probability",
                        "combined_downside_risk",
                        "combined_uncertainty",
                        "horizon_disagreement",
                    }
                    else None
                ),
                maximum=(
                    1.0
                    if name
                    in {
                        "combined_return_probability",
                        "combined_drawdown_safety_probability",
                    }
                    else None
                ),
            )
            for name in combined_names
        }
        if self.optimizer_eligible and any(value is None for value in combined.values()):
            raise ArtifactContractError(
                "Optimizer-eligible symbols require complete combined metrics."
            )
        sector = None if self.sector is None else _text(self.sector, "sector")
        market = {
            "reference_price": _optional_number(
                self.reference_price,
                "reference_price",
                minimum=0.0,
            ),
            "average_daily_value": _optional_number(
                self.average_daily_value,
                "average_daily_value",
                minimum=0.0,
            ),
            "estimated_capacity": _optional_number(
                self.estimated_capacity,
                "estimated_capacity",
                minimum=0.0,
            ),
        }
        if (self.tradable is not None and not isinstance(self.tradable, bool)) or (
            self.suspended is not None and not isinstance(self.suspended, bool)
        ):
            raise TypeError("Tradability audit values must be boolean or None.")
        allocation_names = (
            "current_quantity",
            "target_quantity",
            "current_weight",
            "target_weight",
            "gross_notional",
            "estimated_transaction_cost",
            "net_notional",
            "capacity_utilization",
        )
        allocation = {
            name: _number(getattr(self, name), name, minimum=0.0)
            for name in allocation_names
        }
        allocation["utility_contribution"] = _number(
            self.utility_contribution,
            "utility_contribution",
        )
        for name in ("current_weight", "target_weight", "capacity_utilization"):
            if allocation[name] > 1.0:
                raise ValueError(f"{name} must be at most 1.0.")
        intent = (
            None
            if self.order_intent_id is None
            else _fingerprints((self.order_intent_id,))[0]
        )
        side = None if self.order_side is None else _text(self.order_side, "order_side")
        if (intent is None) != (side is None):
            raise ArtifactContractError(
                "Order intent ID and side must either both be present or absent."
            )
        if side not in {None, "buy", "sell"}:
            raise ValueError("order_side must be buy, sell or None.")
        sources = _fingerprints(self.source_fingerprints)
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "requested_position_count", requested)
        object.__setattr__(self, "top_k_horizons", top_k)
        object.__setattr__(self, "risk_approved_horizons", approved)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "downside_safety_target", safety_target)
        object.__setattr__(self, "final_rank", final_rank)
        object.__setattr__(self, "sector", sector)
        object.__setattr__(self, "order_intent_id", intent)
        object.__setattr__(self, "order_side", side)
        object.__setattr__(self, "source_fingerprints", sources)
        for name, value in {**combined, **market, **allocation}.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "symbol": symbol,
                    "status": status.value,
                    "requested_position_count": requested,
                    "top_k_horizons": top_k,
                    "risk_approved_horizons": approved,
                    "reasons": reasons,
                    "optimizer_eligible": self.optimizer_eligible,
                    "selected": self.selected,
                    "final_rank": final_rank,
                    "combined": combined,
                    "downside_safety_target": safety_target,
                    "sector": sector,
                    "market": market,
                    "tradable": self.tradable,
                    "suspended": self.suspended,
                    "allocation": allocation,
                    "order_intent_id": intent,
                    "order_side": side,
                    "sources": sources,
                }
            ),
        )


DECISION_AUDIT_SCHEMA_VERSION = "2"
HORIZON_DECISION_AUDIT_COLUMNS = tuple(
    value.name
    for value in fields(HorizonDecisionAuditRecord)
    if value.name != "data_fingerprint"
)
SYMBOL_DECISION_AUDIT_COLUMNS = tuple(
    value.name
    for value in fields(SymbolDecisionAuditRecord)
    if value.name != "data_fingerprint"
)
DECISION_AUDIT_SCHEMA_FINGERPRINT = fingerprint(
    {
        "version": DECISION_AUDIT_SCHEMA_VERSION,
        "horizon_columns": HORIZON_DECISION_AUDIT_COLUMNS,
        "symbol_columns": SYMBOL_DECISION_AUDIT_COLUMNS,
    }
)


@dataclass(frozen=True, slots=True)
class PortfolioDecisionAudit:
    """Complete deterministic audit ledger with two record levels."""

    lineage: PortfolioLineage
    source_prediction_validation_fingerprint: str
    source_selection_fingerprint: str
    source_risk_filter_fingerprint: str
    source_combination_fingerprint: str
    source_constraint_fingerprint: str
    source_optimization_fingerprint: str
    source_order_intent_fingerprint: str
    horizon_records: tuple[HorizonDecisionAuditRecord, ...]
    symbol_records: tuple[SymbolDecisionAuditRecord, ...]
    schema_version: str = DECISION_AUDIT_SCHEMA_VERSION
    schema_fingerprint: str = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        if self.schema_version != DECISION_AUDIT_SCHEMA_VERSION:
            raise ValueError("Unsupported decision-audit schema version.")
        source_names = (
            "source_prediction_validation_fingerprint",
            "source_selection_fingerprint",
            "source_risk_filter_fingerprint",
            "source_combination_fingerprint",
            "source_constraint_fingerprint",
            "source_optimization_fingerprint",
            "source_order_intent_fingerprint",
        )
        sources = {
            name: _fingerprints((getattr(self, name),))[0]
            for name in source_names
        }
        if not isinstance(self.horizon_records, tuple) or any(
            not isinstance(value, HorizonDecisionAuditRecord)
            for value in self.horizon_records
        ):
            raise TypeError(
                "horizon_records must contain HorizonDecisionAuditRecord values."
            )
        if not isinstance(self.symbol_records, tuple) or any(
            not isinstance(value, SymbolDecisionAuditRecord)
            for value in self.symbol_records
        ):
            raise TypeError(
                "symbol_records must contain SymbolDecisionAuditRecord values."
            )
        horizons = tuple(
            sorted(
                self.horizon_records,
                key=lambda value: (value.horizon, value.daily_rank, value.symbol),
            )
        )
        symbols = tuple(sorted(self.symbol_records, key=lambda value: value.symbol))
        horizon_ids = tuple((value.symbol, value.horizon) for value in horizons)
        symbol_ids = tuple(value.symbol for value in symbols)
        if not horizons or len(horizon_ids) != len(set(horizon_ids)):
            raise ArtifactContractError(
                "Horizon audit records must have unique non-empty identities."
            )
        if not symbols or len(symbol_ids) != len(set(symbol_ids)):
            raise ArtifactContractError(
                "Symbol audit records must have unique non-empty identities."
            )
        if not set(value.symbol for value in horizons).issubset(symbol_ids):
            raise ArtifactContractError(
                "Every horizon audit symbol requires a symbol-level record."
            )
        if any(
            value.trading_date != self.lineage.trading_date
            for value in (*horizons, *symbols)
        ):
            raise ArtifactContractError(
                "Audit record dates differ from decision lineage."
            )
        if any(
            value.target_schema_version != self.lineage.target_schema_version
            for value in horizons
        ):
            raise ArtifactContractError(
                "Horizon audit target schema differs from decision lineage."
            )
        if any(
            value.downside_safety_target
            != horizons[0].downside_safety_target
            for value in (*horizons, *symbols)
        ):
            raise ArtifactContractError(
                "Audit records do not share one downside-safety target."
            )
        if any(
            value.requested_position_count
            != self.lineage.requested_position_count
            for value in symbols
        ):
            raise ArtifactContractError(
                "Symbol audit cardinality differs from decision lineage."
            )
        selected_ranks = tuple(
            sorted(
                value.final_rank
                for value in symbols
                if value.selected and value.final_rank is not None
            )
        )
        if selected_ranks != tuple(range(1, len(selected_ranks) + 1)):
            raise ArtifactContractError("Selected audit ranks must be contiguous.")
        for name, value in sources.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "horizon_records", horizons)
        object.__setattr__(self, "symbol_records", symbols)
        object.__setattr__(
            self,
            "schema_fingerprint",
            DECISION_AUDIT_SCHEMA_FINGERPRINT,
        )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "schema_version": self.schema_version,
                    "schema_fingerprint": DECISION_AUDIT_SCHEMA_FINGERPRINT,
                    "sources": sources,
                    "horizon_records": tuple(
                        value.data_fingerprint for value in horizons
                    ),
                    "symbol_records": tuple(
                        value.data_fingerprint for value in symbols
                    ),
                }
            ),
        )

    @property
    def selected_symbols(self) -> tuple[str, ...]:
        return tuple(value.symbol for value in self.symbol_records if value.selected)

    @property
    def rejection_count(self) -> int:
        return sum(bool(value.reason_codes) for value in self.symbol_records)

    @property
    def horizon_row_count(self) -> int:
        return len(self.horizon_records)

    @property
    def symbol_row_count(self) -> int:
        return len(self.symbol_records)


class PortfolioDecisionAuditAssembler:
    """Join every real decision stage into a stable two-level audit ledger."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def assemble(
        self,
        *,
        predictions: ValidatedPortfolioPredictionInput,
        holdings: HoldingsValidationResult,
        selection: CandidateSelectionResult,
        risk_filter: RiskFilterResult,
        combination: HorizonCombinationResult,
        constraints: ConstraintEvaluationResult,
        optimization: PortfolioOptimizationResult,
        order_intents: OrderIntentResult,
        tradability: TradabilitySnapshot,
    ) -> PortfolioDecisionAudit:
        """Assemble auditable horizon and symbol records after one complete run."""
        self._validate_chain(
            predictions,
            holdings,
            selection,
            risk_filter,
            combination,
            constraints,
            optimization,
            order_intents,
            tradability,
        )
        horizon_records = self._horizon_records(predictions, selection, risk_filter)
        symbol_records = self._symbol_records(
            predictions,
            holdings,
            selection,
            risk_filter,
            combination,
            constraints,
            optimization,
            order_intents,
            tradability,
            horizon_records,
        )
        return PortfolioDecisionAudit(
            lineage=predictions.lineage,
            source_prediction_validation_fingerprint=(
                predictions.validation_fingerprint
            ),
            source_selection_fingerprint=selection.data_fingerprint,
            source_risk_filter_fingerprint=risk_filter.data_fingerprint,
            source_combination_fingerprint=combination.data_fingerprint,
            source_constraint_fingerprint=constraints.data_fingerprint,
            source_optimization_fingerprint=optimization.data_fingerprint,
            source_order_intent_fingerprint=order_intents.data_fingerprint,
            horizon_records=horizon_records,
            symbol_records=symbol_records,
        )

    def _validate_chain(
        self,
        predictions: ValidatedPortfolioPredictionInput,
        holdings: HoldingsValidationResult,
        selection: CandidateSelectionResult,
        risk_filter: RiskFilterResult,
        combination: HorizonCombinationResult,
        constraints: ConstraintEvaluationResult,
        optimization: PortfolioOptimizationResult,
        order_intents: OrderIntentResult,
        tradability: TradabilitySnapshot,
    ) -> None:
        expected_types = (
            (predictions, ValidatedPortfolioPredictionInput, "predictions"),
            (holdings, HoldingsValidationResult, "holdings"),
            (selection, CandidateSelectionResult, "selection"),
            (risk_filter, RiskFilterResult, "risk_filter"),
            (combination, HorizonCombinationResult, "combination"),
            (constraints, ConstraintEvaluationResult, "constraints"),
            (optimization, PortfolioOptimizationResult, "optimization"),
            (order_intents, OrderIntentResult, "order_intents"),
            (tradability, TradabilitySnapshot, "tradability"),
        )
        for value, expected, name in expected_types:
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__}.")
        lineage = predictions.lineage
        if (
            lineage.configuration_fingerprint
            != self.config.configuration_fingerprint
            or lineage.target_schema_version != self.config.target_schema_version
        ):
            raise ArtifactContractError(
                "Decision audit inputs use a different portfolio configuration."
            )
        if any(
            value.lineage != lineage
            for value in (
                selection,
                risk_filter,
                combination,
                constraints,
                optimization,
                order_intents,
            )
        ):
            raise ArtifactContractError(
                "Decision audit inputs do not share exact lineage."
            )
        chain = (
            risk_filter.source_selection_fingerprint == selection.data_fingerprint,
            combination.source_risk_filter_fingerprint == risk_filter.data_fingerprint,
            constraints.source_combination_fingerprint == combination.data_fingerprint,
            optimization.source_constraint_fingerprint == constraints.data_fingerprint,
            order_intents.optimization_fingerprint == optimization.data_fingerprint,
        )
        if not all(chain):
            raise ArtifactContractError("Decision audit stage fingerprints are broken.")
        if (
            holdings.snapshot.snapshot_id != lineage.holdings_snapshot_id
            or holdings.snapshot.data_fingerprint != lineage.holdings_data_fingerprint
            or holdings.trading_date != lineage.trading_date
        ):
            raise ArtifactContractError("Decision audit holdings lineage differs.")
        if (
            tradability.trading_date != lineage.trading_date
            or tradability.source_reference != constraints.tradability_reference
            or tradability.source_data_fingerprint
            != constraints.tradability_data_fingerprint
            or tradability.data_fingerprint
            != constraints.tradability_snapshot_fingerprint
        ):
            raise ArtifactContractError("Decision audit tradability lineage differs.")

    def _horizon_records(
        self,
        predictions: ValidatedPortfolioPredictionInput,
        selection: CandidateSelectionResult,
        risk_filter: RiskFilterResult,
    ) -> tuple[HorizonDecisionAuditRecord, ...]:
        inference = DailyInferenceConfig.from_target_config(self.config.target_config)
        classifier_routes = inference.classification_target_routes
        return_target, return_prefix = classifier_routes[0]
        safety_target, safety_prefix = classifier_routes[1]
        version = self.config.target_schema_version
        pre_peak_prefix = (
            "MaximumDrawdown" if version == LEGACY_TARGET_SCHEMA_VERSION
            else "PrePeakDrawdown" if version == "2" else None
        )
        mae_prefix = None if version == LEGACY_TARGET_SCHEMA_VERSION else "MaximumAdverseExcursion"
        time_prefix = "TimeToPeak" if version in {"1", "2"} else None
        selected = {
            (value.symbol, value.horizon): value for value in selection.candidates
        }
        accepted = {
            (value.symbol, value.horizon) for value in risk_filter.accepted
        }
        rejected = {
            (value.symbol, value.horizons[0]): value
            for value in risk_filter.rejected
        }
        records = []
        for _, row in predictions.dataframe.iterrows():
            symbol = str(row["Symbol"])
            horizon = int(row["Horizon"])
            identity = (symbol, horizon)
            is_selected = identity in selected
            risk_passed = identity in accepted
            if not is_selected:
                status = HorizonDecisionStatus.NOT_IN_TOP_K
                reasons = (HorizonDecisionStatus.NOT_IN_TOP_K.value,)
            elif risk_passed:
                status = HorizonDecisionStatus.RISK_APPROVED
                reasons = ()
            else:
                status = HorizonDecisionStatus.RISK_REJECTED
                try:
                    reasons = rejected[identity].reason_codes
                except KeyError as error:
                    raise ArtifactContractError(
                        "Selected horizon row lacks a risk-filter outcome."
                    ) from error
            identity_rows = predictions.dataframe.loc[
                (predictions.dataframe["Symbol"] == symbol)
                & (predictions.dataframe["Horizon"] == horizon)
            ]
            records.append(
                HorizonDecisionAuditRecord(
                    trading_date=row["Date"],
                    symbol=symbol,
                    horizon=horizon,
                    daily_rank=int(row["DailyRank"]),
                    ranking_score=float(row["RankingScore"]),
                    top_k_selected=is_selected,
                    status=status,
                    risk_filter_passed=risk_passed,
                    reason_codes=reasons,
                    target_schema_version=self.config.target_schema_version,
                    maximum_return_raw_q10=float(row["MaximumReturnRawQ10"]),
                    maximum_return_raw_q50=float(row["MaximumReturnRawQ50"]),
                    maximum_return_raw_q90=float(row["MaximumReturnRawQ90"]),
                    maximum_return_q10=float(row["MaximumReturnQ10"]),
                    maximum_return_q50=float(row["MaximumReturnQ50"]),
                    maximum_return_q90=float(row["MaximumReturnQ90"]),
                    maximum_return_crossing_corrected=bool(
                        row["MaximumReturnQuantileCrossingCorrected"]
                    ),
                    pre_peak_drawdown_raw_q10=(
                        None if pre_peak_prefix is None else float(row[f"{pre_peak_prefix}RawQ10"])
                    ),
                    pre_peak_drawdown_raw_q50=(
                        None if pre_peak_prefix is None else float(row[f"{pre_peak_prefix}RawQ50"])
                    ),
                    pre_peak_drawdown_raw_q90=(
                        None if pre_peak_prefix is None else float(row[f"{pre_peak_prefix}RawQ90"])
                    ),
                    pre_peak_drawdown_q10=(
                        None if pre_peak_prefix is None else float(row[f"{pre_peak_prefix}Q10"])
                    ),
                    pre_peak_drawdown_q50=(
                        None if pre_peak_prefix is None else float(row[f"{pre_peak_prefix}Q50"])
                    ),
                    pre_peak_drawdown_q90=(
                        None if pre_peak_prefix is None else float(row[f"{pre_peak_prefix}Q90"])
                    ),
                    pre_peak_drawdown_crossing_corrected=(
                        None if pre_peak_prefix is None else bool(row[f"{pre_peak_prefix}QuantileCrossingCorrected"])
                    ),
                    maximum_adverse_excursion_raw_q10=(
                        None if mae_prefix is None else float(row[f"{mae_prefix}RawQ10"])
                    ),
                    maximum_adverse_excursion_raw_q50=(
                        None if mae_prefix is None else float(row[f"{mae_prefix}RawQ50"])
                    ),
                    maximum_adverse_excursion_raw_q90=(
                        None if mae_prefix is None else float(row[f"{mae_prefix}RawQ90"])
                    ),
                    maximum_adverse_excursion_q10=(
                        None if mae_prefix is None else float(row[f"{mae_prefix}Q10"])
                    ),
                    maximum_adverse_excursion_q50=(
                        None if mae_prefix is None else float(row[f"{mae_prefix}Q50"])
                    ),
                    maximum_adverse_excursion_q90=(
                        None if mae_prefix is None else float(row[f"{mae_prefix}Q90"])
                    ),
                    maximum_adverse_excursion_crossing_corrected=(
                        None
                        if mae_prefix is None
                        else bool(row[f"{mae_prefix}QuantileCrossingCorrected"])
                    ),
                    time_to_peak_raw_q10=(None if time_prefix is None else float(row["TimeToPeakRawQ10"])),
                    time_to_peak_raw_q50=(None if time_prefix is None else float(row["TimeToPeakRawQ50"])),
                    time_to_peak_raw_q90=(None if time_prefix is None else float(row["TimeToPeakRawQ90"])),
                    time_to_peak_q10=(None if time_prefix is None else float(row["TimeToPeakQ10"])),
                    time_to_peak_q50=(None if time_prefix is None else float(row["TimeToPeakQ50"])),
                    time_to_peak_q90=(None if time_prefix is None else float(row["TimeToPeakQ90"])),
                    time_to_peak_crossing_corrected=(
                        None if time_prefix is None else bool(row["TimeToPeakQuantileCrossingCorrected"])
                    ),
                    return_event_target=return_target,
                    return_raw_probability=float(row[f"{return_prefix}RawProbability"]),
                    return_calibrated_probability=float(
                        row[f"{return_prefix}CalibratedProbability"]
                    ),
                    downside_safety_target=safety_target,
                    downside_safety_raw_probability=float(
                        row[f"{safety_prefix}RawProbability"]
                    ),
                    downside_calibrated_safety_probability=float(
                        row[f"{safety_prefix}CalibratedProbability"]
                    ),
                    expected_return=float(row["ExpectedReturn"]),
                    upside_potential=float(row["UpsidePotential"]),
                    downside_risk=float(row["DownsideRisk"]),
                    uncertainty=float(row["Uncertainty"]),
                    skewness_proxy=float(row["SkewnessProxy"]),
                    risk_adjusted_forecast_score=float(
                        row["RiskAdjustedForecastScore"]
                    ),
                    source_row_fingerprint=fingerprint(
                        identity_rows.reset_index(drop=True)
                    ),
                )
            )
        return tuple(records)

    def _symbol_records(
        self,
        predictions: ValidatedPortfolioPredictionInput,
        holdings: HoldingsValidationResult,
        selection: CandidateSelectionResult,
        risk_filter: RiskFilterResult,
        combination: HorizonCombinationResult,
        constraints: ConstraintEvaluationResult,
        optimization: PortfolioOptimizationResult,
        order_intents: OrderIntentResult,
        tradability: TradabilitySnapshot,
        horizon_records: tuple[HorizonDecisionAuditRecord, ...],
    ) -> tuple[SymbolDecisionAuditRecord, ...]:
        selected_by_symbol: dict[str, list[int]] = {}
        for value in selection.candidates:
            selected_by_symbol.setdefault(value.symbol, []).append(value.horizon)
        approved_by_symbol: dict[str, list[int]] = {}
        for value in risk_filter.accepted:
            approved_by_symbol.setdefault(value.symbol, []).append(value.horizon)
        risk_rejections = PortfolioDecisionAuditAssembler._rejections_by_symbol(
            risk_filter.rejected
        )
        horizon_rejections = PortfolioDecisionAuditAssembler._rejections_by_symbol(
            combination.rejected
        )
        constraint_rejections = PortfolioDecisionAuditAssembler._rejections_by_symbol(
            constraints.rejected
        )
        combined = {value.symbol: value for value in combination.candidates}
        eligible = {value.symbol: value for value in constraints.eligible}
        market = {value.symbol: value for value in tradability.records}
        held = {value.symbol: value for value in holdings.positions}
        allocations = {value.symbol: value for value in optimization.allocations}
        intents = {value.symbol: value for value in order_intents.intents}
        insufficient_safe_candidates = (
            len(eligible) < predictions.lineage.requested_position_count
        )
        selected_safe = (
            ()
            if insufficient_safe_candidates
            else tuple(
                value
                for value in optimization.allocations
                if value.symbol in eligible and value.target_weight > 0.0
            )
        )
        final_ranks = {
            value.symbol: rank
            for rank, value in enumerate(
                sorted(
                    selected_safe,
                    key=lambda item: (-item.target_weight, item.symbol),
                ),
                start=1,
            )
        }
        horizon_sources: dict[str, list[str]] = {}
        for value in horizon_records:
            horizon_sources.setdefault(value.symbol, []).append(value.data_fingerprint)
        symbols = tuple(
            sorted(set(predictions.symbols) | set(held) | set(allocations) | set(intents))
        )
        records = []
        for symbol in symbols:
            combined_value = combined.get(symbol)
            eligible_value = eligible.get(symbol)
            market_value = market.get(symbol)
            allocation = allocations.get(symbol)
            intent = intents.get(symbol)
            top_k_horizons = tuple(sorted(selected_by_symbol.get(symbol, ())))
            approved_horizons = tuple(sorted(approved_by_symbol.get(symbol, ())))
            reasons = tuple(
                sorted(
                    {
                        *risk_rejections.get(symbol, ()),
                        *horizon_rejections.get(symbol, ()),
                        *constraint_rejections.get(symbol, ()),
                    }
                )
            )
            selected = symbol in final_ranks
            status = PortfolioDecisionAuditAssembler._symbol_status(
                symbol=symbol,
                selected=selected,
                allocation=allocation,
                eligible=eligible_value is not None,
                top_k_horizons=top_k_horizons,
                risk_rejected=symbol in risk_rejections,
                horizon_reasons=horizon_rejections.get(symbol, ()),
                constraint_rejected=symbol in constraint_rejections,
            )
            if not reasons and status is SymbolDecisionStatus.NOT_IN_TOP_K:
                reasons = (SymbolDecisionStatus.NOT_IN_TOP_K.value,)
            source_fingerprints = tuple(
                {
                    *horizon_sources.get(symbol, ()),
                    *(
                        ()
                        if combined_value is None
                        else (combined_value.data_fingerprint,)
                    ),
                    *(
                        ()
                        if eligible_value is None
                        else (eligible_value.data_fingerprint,)
                    ),
                    *(() if allocation is None else (allocation.data_fingerprint,)),
                    *(() if intent is None else (intent.data_fingerprint,)),
                }
            )
            current = held.get(symbol)
            records.append(
                SymbolDecisionAuditRecord(
                    trading_date=predictions.trading_date,
                    symbol=symbol,
                    status=status,
                    requested_position_count=(
                        predictions.lineage.requested_position_count
                    ),
                    top_k_horizons=top_k_horizons,
                    risk_approved_horizons=approved_horizons,
                    reason_codes=reasons,
                    optimizer_eligible=eligible_value is not None,
                    selected=selected,
                    final_rank=final_ranks.get(symbol),
                    combined_ranking_score=(
                        None
                        if combined_value is None
                        else combined_value.combined_ranking_score
                    ),
                    combined_expected_return=(
                        None
                        if combined_value is None
                        else combined_value.combined_expected_return
                    ),
                    combined_return_probability=(
                        None
                        if combined_value is None
                        else combined_value.combined_return_probability
                    ),
                    downside_safety_target=self.config.downside_safety_target,
                    combined_drawdown_safety_probability=(
                        None
                        if combined_value is None
                        else combined_value.combined_drawdown_safety_probability
                    ),
                    combined_downside_risk=(
                        None
                        if combined_value is None
                        else combined_value.combined_downside_risk
                    ),
                    combined_uncertainty=(
                        None
                        if combined_value is None
                        else combined_value.combined_uncertainty
                    ),
                    horizon_disagreement=(
                        None
                        if combined_value is None
                        else combined_value.horizon_disagreement
                    ),
                    sector=(None if market_value is None else market_value.sector),
                    reference_price=(
                        None if market_value is None else market_value.reference_price
                    ),
                    average_daily_value=(
                        None
                        if market_value is None
                        else market_value.average_daily_value
                    ),
                    estimated_capacity=(
                        None
                        if market_value is None
                        else market_value.average_daily_value
                        * self.config.constraints.maximum_value_participation
                    ),
                    tradable=(None if market_value is None else market_value.tradable),
                    suspended=(None if market_value is None else market_value.suspended),
                    current_quantity=(
                        allocation.current_quantity
                        if allocation is not None
                        else 0.0
                        if current is None
                        else current.position.quantity
                    ),
                    target_quantity=(
                        allocation.target_quantity
                        if allocation is not None
                        else 0.0
                        if current is None
                        else current.position.quantity
                    ),
                    current_weight=(
                        allocation.current_weight
                        if allocation is not None
                        else 0.0
                        if current is None
                        else current.current_weight
                    ),
                    target_weight=(
                        allocation.target_weight
                        if allocation is not None
                        else 0.0
                        if current is None
                        else current.current_weight
                    ),
                    utility_contribution=(
                        0.0 if allocation is None else allocation.utility_contribution
                    ),
                    order_intent_id=None if intent is None else intent.intent_id,
                    order_side=None if intent is None else intent.side.value,
                    gross_notional=(
                        0.0 if intent is None else intent.gross_notional
                    ),
                    estimated_transaction_cost=(
                        0.0
                        if intent is None
                        else intent.estimated_transaction_cost
                    ),
                    net_notional=0.0 if intent is None else intent.net_notional,
                    capacity_utilization=(
                        0.0 if intent is None else intent.capacity_utilization
                    ),
                    source_fingerprints=source_fingerprints,
                )
            )
        return tuple(records)

    @staticmethod
    def _rejections_by_symbol(
        values: tuple[RejectedPortfolioCandidate, ...],
    ) -> dict[str, tuple[str, ...]]:
        grouped: dict[str, set[str]] = {}
        for value in values:
            grouped.setdefault(value.symbol, set()).update(value.reason_codes)
        return {symbol: tuple(sorted(reasons)) for symbol, reasons in grouped.items()}

    @staticmethod
    def _symbol_status(
        *,
        symbol: str,
        selected: bool,
        allocation: PortfolioAllocation | None,
        eligible: bool,
        top_k_horizons: tuple[int, ...],
        risk_rejected: bool,
        horizon_reasons: tuple[str, ...],
        constraint_rejected: bool,
    ) -> SymbolDecisionStatus:
        if selected:
            return SymbolDecisionStatus.SELECTED
        if (
            allocation is not None
            and allocation.target_weight > 0.0
            and math.isclose(
                allocation.current_quantity,
                allocation.target_quantity,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            return SymbolDecisionStatus.HELD_UNCHANGED
        if constraint_rejected:
            return SymbolDecisionStatus.CONSTRAINT_REJECTED
        if risk_rejected:
            return SymbolDecisionStatus.RISK_REJECTED
        if "EXPECTED_RETURN_DISAGREEMENT_ABOVE_MAXIMUM" in horizon_reasons:
            return SymbolDecisionStatus.HORIZON_DISAGREEMENT
        if "INCOMPLETE_HORIZON_COVERAGE" in horizon_reasons:
            return SymbolDecisionStatus.INCOMPLETE_HORIZONS
        if eligible:
            return SymbolDecisionStatus.ELIGIBLE_NOT_SELECTED
        if top_k_horizons:
            return SymbolDecisionStatus.INCOMPLETE_HORIZONS
        return SymbolDecisionStatus.NOT_IN_TOP_K


DecisionAuditAssembler = PortfolioDecisionAuditAssembler


__all__ = [
    "DECISION_AUDIT_SCHEMA_FINGERPRINT",
    "DECISION_AUDIT_SCHEMA_VERSION",
    "DecisionAuditAssembler",
    "HORIZON_DECISION_AUDIT_COLUMNS",
    "HorizonDecisionAuditRecord",
    "HorizonDecisionStatus",
    "PortfolioDecisionAudit",
    "PortfolioDecisionAuditAssembler",
    "SYMBOL_DECISION_AUDIT_COLUMNS",
    "SymbolDecisionAuditRecord",
    "SymbolDecisionStatus",
]
