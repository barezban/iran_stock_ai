"""Immutable, DataFrame-free contracts for daily portfolio construction."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.targets import IMPLEMENTED_TARGET_SCHEMA_VERSIONS


def _date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError(f"{name} must be a timezone-naive normalized date.")
    return result


def _sha256(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    return value.strip()


def _finite(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None:
        invalid = result < minimum if minimum_inclusive else result <= minimum
        if invalid:
            relation = "at least" if minimum_inclusive else "greater than"
            raise ValueError(f"{name} must be {relation} {minimum}.")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return result


def _positive_integer(value: Any, name: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer.")
    return value


def _names(
    values: tuple[str, ...],
    name: str,
    *,
    allow_empty: bool = False,
    sort: bool = False,
) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple.")
    normalized = tuple(
        value.strip() if isinstance(value, str) else value for value in values
    )
    if (
        (not normalized and not allow_empty)
        or any(not isinstance(value, str) or not value for value in normalized)
        or len(normalized) != len(set(normalized))
    ):
        qualifier = "unique non-blank names"
        if allow_empty:
            qualifier += " or be empty"
        raise ValueError(f"{name} must contain {qualifier}.")
    result = tuple(value for value in normalized if isinstance(value, str))
    return tuple(sorted(result)) if sort else result


def _horizons(values: tuple[int, ...], name: str = "horizons") -> tuple[int, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple.")
    if (
        not values
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in values
        )
        or tuple(sorted(set(values))) != values
    ):
        raise ValueError(
            f"{name} must contain unique increasing positive integers."
        )
    return values


def _fingerprints(
    values: tuple[str, ...],
    name: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if not isinstance(values, tuple) or (not values and not allow_empty):
        raise TypeError(f"{name} must be a tuple.")
    result = tuple(_sha256(value, name) for value in values)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must be unique.")
    return result


class CandidateRejectionStage(StrEnum):
    """Decision stage that rejected a candidate."""

    RISK_FILTER = "risk_filter"
    HORIZON_COMBINATION = "horizon_combination"
    CONSTRAINTS = "constraints"


class OrderSide(StrEnum):
    """Direction of a proposed position change."""

    BUY = "buy"
    SELL = "sell"


class OrderIntentStatus(StrEnum):
    """Non-executable status supported by this decision engine."""

    PROPOSED = "proposed"


@dataclass(frozen=True, slots=True)
class HoldingPosition:
    """One marked position in an immutable holdings snapshot."""

    symbol: str
    quantity: float
    available_quantity: float
    average_cost: float
    reference_price: float
    sector: str
    tradable: bool = True
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        symbol = _text(self.symbol, "symbol")
        sector = _text(self.sector, "sector")
        quantity = _finite(self.quantity, "quantity", minimum=0.0)
        available = _finite(
            self.available_quantity,
            "available_quantity",
            minimum=0.0,
        )
        if available > quantity:
            raise ValueError("available_quantity cannot exceed quantity.")
        average_cost = _finite(self.average_cost, "average_cost", minimum=0.0)
        price = _finite(
            self.reference_price,
            "reference_price",
            minimum=0.0,
            minimum_inclusive=False,
        )
        if not isinstance(self.tradable, bool):
            raise TypeError("tradable must be boolean.")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "sector", sector)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "available_quantity", available)
        object.__setattr__(self, "average_cost", average_cost)
        object.__setattr__(self, "reference_price", price)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "symbol": symbol,
                    "quantity": quantity,
                    "available_quantity": available,
                    "average_cost": average_cost,
                    "reference_price": price,
                    "sector": sector,
                    "tradable": self.tradable,
                }
            ),
        )

    @property
    def market_value(self) -> float:
        return self.quantity * self.reference_price


@dataclass(frozen=True, slots=True)
class HoldingsSnapshot:
    """Cash and marked positions supplied explicitly to one decision run."""

    snapshot_id: str
    as_of_date: pd.Timestamp | str
    cash: float
    positions: tuple[HoldingPosition, ...] = ()
    currency: str = "IRR"
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        snapshot_id = _sha256(self.snapshot_id, "snapshot_id")
        date = _date(self.as_of_date, "as_of_date")
        cash = _finite(self.cash, "cash", minimum=0.0)
        if not isinstance(self.positions, tuple) or any(
            not isinstance(value, HoldingPosition) for value in self.positions
        ):
            raise TypeError("positions must contain HoldingPosition values.")
        positions = tuple(sorted(self.positions, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in positions)
        if len(symbols) != len(set(symbols)):
            raise ValueError("Holdings positions must contain unique symbols.")
        currency = _text(self.currency, "currency").upper()
        if len(currency) != 3 or not currency.isalpha():
            raise ValueError("currency must be a three-letter alphabetic code.")
        object.__setattr__(self, "snapshot_id", snapshot_id)
        object.__setattr__(self, "as_of_date", date)
        object.__setattr__(self, "cash", cash)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "currency", currency)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "snapshot_id": snapshot_id,
                    "date": date,
                    "cash": cash,
                    "currency": currency,
                    "positions": tuple(
                        value.data_fingerprint for value in positions
                    ),
                }
            ),
        )

    @property
    def portfolio_value(self) -> float:
        return self.cash + sum(value.market_value for value in self.positions)


@dataclass(frozen=True, slots=True)
class MarkedHolding:
    """Validated symbol-level contribution to current portfolio NAV."""

    position: HoldingPosition
    market_value: float
    current_weight: float
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.position, HoldingPosition):
            raise TypeError("position must be HoldingPosition.")
        market_value = _finite(self.market_value, "market_value", minimum=0.0)
        expected_value = self.position.quantity * self.position.reference_price
        if not math.isclose(
            market_value,
            expected_value,
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "market_value differs from quantity and reference_price."
            )
        weight = _finite(
            self.current_weight,
            "current_weight",
            minimum=0.0,
            maximum=1.0,
        )
        object.__setattr__(self, "market_value", market_value)
        object.__setattr__(self, "current_weight", weight)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "position": self.position.data_fingerprint,
                    "market_value": market_value,
                    "current_weight": weight,
                }
            ),
        )

    @property
    def symbol(self) -> str:
        return self.position.symbol


@dataclass(frozen=True, slots=True)
class HoldingsValidationResult:
    """Lightweight marked holdings state validated for one prediction date."""

    snapshot: HoldingsSnapshot
    trading_date: pd.Timestamp | str
    age_sessions: int
    nav: float
    cash: float
    cash_weight: float
    positions: tuple[MarkedHolding, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, HoldingsSnapshot):
            raise TypeError("snapshot must be HoldingsSnapshot.")
        date = _date(self.trading_date, "trading_date")
        age = _positive_integer(
            self.age_sessions,
            "age_sessions",
            allow_zero=True,
        )
        nav = _finite(
            self.nav,
            "nav",
            minimum=0.0,
            minimum_inclusive=False,
        )
        cash = _finite(self.cash, "cash", minimum=0.0)
        cash_weight = _finite(
            self.cash_weight,
            "cash_weight",
            minimum=0.0,
            maximum=1.0,
        )
        if not isinstance(self.positions, tuple) or any(
            not isinstance(value, MarkedHolding) for value in self.positions
        ):
            raise TypeError("positions must contain MarkedHolding values.")
        positions = tuple(sorted(self.positions, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in positions)
        if len(symbols) != len(set(symbols)):
            raise ArtifactContractError("Marked holdings must have unique symbols.")
        expected_nav = cash + sum(value.market_value for value in positions)
        if not math.isclose(nav, expected_nav, rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError("nav differs from cash plus marked positions.")
        if not math.isclose(cash, self.snapshot.cash, rel_tol=0.0, abs_tol=1e-9):
            raise ArtifactContractError("Validated cash differs from the snapshot.")
        if not math.isclose(cash_weight, cash / nav, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("cash_weight differs from cash divided by NAV.")
        total_weight = cash_weight + sum(
            value.current_weight for value in positions
        )
        if not math.isclose(total_weight, 1.0, rel_tol=0.0, abs_tol=1e-10):
            raise ValueError("Cash and position weights must sum to one.")
        if tuple(value.position for value in positions) != self.snapshot.positions:
            raise ArtifactContractError(
                "Marked positions differ from the holdings snapshot."
            )
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "age_sessions", age)
        object.__setattr__(self, "nav", nav)
        object.__setattr__(self, "cash", cash)
        object.__setattr__(self, "cash_weight", cash_weight)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "snapshot": self.snapshot.data_fingerprint,
                    "trading_date": date,
                    "age_sessions": age,
                    "nav": nav,
                    "cash": cash,
                    "cash_weight": cash_weight,
                    "positions": tuple(
                        value.data_fingerprint for value in positions
                    ),
                }
            ),
        )

    @property
    def current_weights(self) -> tuple[tuple[str, float], ...]:
        """Return deterministic symbol/current-weight pairs."""
        return tuple((value.symbol, value.current_weight) for value in self.positions)


@dataclass(frozen=True, slots=True)
class PortfolioDecisionRequest:
    """Explicit prediction and holdings inputs for one decision run."""

    prediction_reference: ArtifactReference
    holdings: HoldingsSnapshot
    position_count: int
    approved_symbols: tuple[str, ...] | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.prediction_reference, ArtifactReference)
            or self.prediction_reference.stage is not ArtifactStage.PREDICTIONS
        ):
            raise ArtifactContractError(
                "prediction_reference must identify a prediction artifact."
            )
        if not isinstance(self.holdings, HoldingsSnapshot):
            raise TypeError("holdings must be HoldingsSnapshot.")
        position_count = _positive_integer(self.position_count, "position_count")
        approved = self.approved_symbols
        if approved is not None:
            approved = _names(
                approved,
                "approved_symbols",
                sort=True,
            )
        object.__setattr__(self, "approved_symbols", approved)
        object.__setattr__(self, "position_count", position_count)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "prediction": self.prediction_reference.artifact_id,
                    "holdings": self.holdings.data_fingerprint,
                    "position_count": position_count,
                    "approved_symbols": approved,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PortfolioLineage:
    """Exact immutable lineage shared by every downstream decision stage."""

    trading_date: pd.Timestamp | str
    prediction_reference: ArtifactReference
    prediction_data_fingerprint: str
    feature_reference: ArtifactReference
    feature_data_fingerprint: str
    champion_bundle_id: str
    champion_generation: int
    champion_event_id: str
    holdings_snapshot_id: str
    holdings_data_fingerprint: str
    configuration_fingerprint: str
    output_schema_fingerprint: str
    requested_position_count: int
    target_schema_version: str = "1"
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _date(self.trading_date, "trading_date")
        prediction = self.prediction_reference
        feature = self.feature_reference
        if (
            not isinstance(prediction, ArtifactReference)
            or prediction.stage is not ArtifactStage.PREDICTIONS
        ):
            raise ArtifactContractError(
                "prediction_reference must identify a prediction artifact."
            )
        if (
            not isinstance(feature, ArtifactReference)
            or feature.stage is not ArtifactStage.FEATURES
        ):
            raise ArtifactContractError(
                "feature_reference must identify a feature artifact."
            )
        digests = {
            "prediction_data_fingerprint": self.prediction_data_fingerprint,
            "feature_data_fingerprint": self.feature_data_fingerprint,
            "champion_bundle_id": self.champion_bundle_id,
            "champion_event_id": self.champion_event_id,
            "holdings_snapshot_id": self.holdings_snapshot_id,
            "holdings_data_fingerprint": self.holdings_data_fingerprint,
            "configuration_fingerprint": self.configuration_fingerprint,
            "output_schema_fingerprint": self.output_schema_fingerprint,
        }
        normalized = {
            name: _sha256(value, name) for name, value in digests.items()
        }
        generation = _positive_integer(
            self.champion_generation,
            "champion_generation",
        )
        position_count = _positive_integer(
            self.requested_position_count,
            "requested_position_count",
        )
        target_schema_version = (
            self.target_schema_version.strip()
            if isinstance(self.target_schema_version, str)
            else ""
        )
        if target_schema_version not in IMPLEMENTED_TARGET_SCHEMA_VERSIONS:
            raise ValueError("target_schema_version is unsupported.")
        for name, value in normalized.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "champion_generation", generation)
        object.__setattr__(self, "requested_position_count", position_count)
        object.__setattr__(
            self,
            "target_schema_version",
            target_schema_version,
        )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "prediction": prediction.artifact_id,
                    "prediction_data": normalized["prediction_data_fingerprint"],
                    "feature": feature.artifact_id,
                    "feature_data": normalized["feature_data_fingerprint"],
                    "champion_bundle": normalized["champion_bundle_id"],
                    "champion_generation": generation,
                    "champion_event": normalized["champion_event_id"],
                    "holdings_snapshot": normalized["holdings_snapshot_id"],
                    "holdings_data": normalized["holdings_data_fingerprint"],
                    "configuration": normalized["configuration_fingerprint"],
                    "output_schema": normalized["output_schema_fingerprint"],
                    "requested_position_count": position_count,
                    "target_schema_version": target_schema_version,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PortfolioCandidate:
    """One Stage-B top-k row enriched with Stage-A forecast values."""

    symbol: str
    horizon: int
    daily_rank: int
    ranking_score: float
    expected_return: float
    return_probability: float
    drawdown_safety_probability: float
    downside_risk: float
    uncertainty: float
    median_time_to_peak: float | None
    source_row_fingerprint: str
    downside_safety_target: str = "Target_DrawdownAtMost5Pct"
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        symbol = _text(self.symbol, "symbol")
        horizon = _positive_integer(self.horizon, "horizon")
        rank = _positive_integer(self.daily_rank, "daily_rank")
        metrics = {
            "ranking_score": _finite(self.ranking_score, "ranking_score"),
            "expected_return": _finite(self.expected_return, "expected_return"),
            "return_probability": _finite(
                self.return_probability,
                "return_probability",
                minimum=0.0,
                maximum=1.0,
            ),
            "drawdown_safety_probability": _finite(
                self.drawdown_safety_probability,
                "drawdown_safety_probability",
                minimum=0.0,
                maximum=1.0,
            ),
            "downside_risk": _finite(
                self.downside_risk,
                "downside_risk",
                minimum=0.0,
            ),
            "uncertainty": _finite(
                self.uncertainty,
                "uncertainty",
                minimum=0.0,
            ),
            "median_time_to_peak": (
                None
                if self.median_time_to_peak is None
                else _finite(
                    self.median_time_to_peak,
                    "median_time_to_peak",
                    minimum=0.0,
                )
            ),
        }
        row = _sha256(self.source_row_fingerprint, "source_row_fingerprint")
        safety_target = _text(
            self.downside_safety_target,
            "downside_safety_target",
        )
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "daily_rank", rank)
        object.__setattr__(self, "source_row_fingerprint", row)
        object.__setattr__(self, "downside_safety_target", safety_target)
        for name, value in metrics.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "symbol": symbol,
                    "horizon": horizon,
                    "rank": rank,
                    "metrics": metrics,
                    "source_row": row,
                    "downside_safety_target": safety_target,
                }
            ),
        )

    @property
    def downside_safety_probability(self) -> float:
        """Return the calibrated safety probability for its explicit target."""
        return self.drawdown_safety_probability


@dataclass(frozen=True, slots=True)
class RejectedPortfolioCandidate:
    """Auditable rejection with stable reason codes and source identity."""

    symbol: str
    stage: CandidateRejectionStage
    reason_codes: tuple[str, ...]
    horizons: tuple[int, ...]
    source_candidate_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        symbol = _text(self.symbol, "symbol")
        try:
            stage = CandidateRejectionStage(self.stage)
        except (TypeError, ValueError) as error:
            raise ValueError("stage is not a supported rejection stage.") from error
        reasons = _names(self.reason_codes, "reason_codes", sort=True)
        horizons = _horizons(self.horizons)
        source = _sha256(
            self.source_candidate_fingerprint,
            "source_candidate_fingerprint",
        )
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "source_candidate_fingerprint", source)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "symbol": symbol,
                    "stage": stage.value,
                    "reasons": reasons,
                    "horizons": horizons,
                    "source": source,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class CandidateSelectionResult:
    """Lightweight deterministic Stage-B top-k selection result."""

    lineage: PortfolioLineage
    horizons: tuple[int, ...]
    candidates: tuple[PortfolioCandidate, ...]
    top_k: int
    source_symbol_count: int
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        horizons = _horizons(self.horizons)
        top_k = _positive_integer(self.top_k, "top_k")
        source_count = _positive_integer(
            self.source_symbol_count,
            "source_symbol_count",
        )
        if not isinstance(self.candidates, tuple) or not self.candidates or any(
            not isinstance(value, PortfolioCandidate) for value in self.candidates
        ):
            raise TypeError("candidates must contain PortfolioCandidate values.")
        candidates = tuple(
            sorted(
                self.candidates,
                key=lambda value: (value.horizon, value.daily_rank, value.symbol),
            )
        )
        identities = tuple((value.symbol, value.horizon) for value in candidates)
        if len(identities) != len(set(identities)):
            raise ArtifactContractError("Candidate Date/Symbol/Horizon rows must be unique.")
        if any(value.horizon not in horizons for value in candidates):
            raise ArtifactContractError("Candidates contain an unexpected horizon.")
        counts = Counter(value.horizon for value in candidates)
        if any(counts[horizon] > top_k for horizon in horizons):
            raise ArtifactContractError("Candidate coverage exceeds top_k.")
        for horizon in horizons:
            ranks = [
                value.daily_rank for value in candidates if value.horizon == horizon
            ]
            if len(ranks) != len(set(ranks)):
                raise ArtifactContractError(
                    "Candidate ranks must be unique within each horizon."
                )
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "top_k", top_k)
        object.__setattr__(self, "source_symbol_count", source_count)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "horizons": horizons,
                    "candidates": tuple(
                        value.data_fingerprint for value in candidates
                    ),
                    "top_k": top_k,
                    "source_symbols": source_count,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class RiskFilterResult:
    """Accepted horizon rows and explicit Stage-A rejection evidence."""

    lineage: PortfolioLineage
    source_selection_fingerprint: str
    accepted: tuple[PortfolioCandidate, ...]
    rejected: tuple[RejectedPortfolioCandidate, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        source = _sha256(
            self.source_selection_fingerprint,
            "source_selection_fingerprint",
        )
        if not isinstance(self.accepted, tuple) or any(
            not isinstance(value, PortfolioCandidate) for value in self.accepted
        ):
            raise TypeError("accepted must contain PortfolioCandidate values.")
        if not isinstance(self.rejected, tuple) or any(
            not isinstance(value, RejectedPortfolioCandidate)
            or value.stage is not CandidateRejectionStage.RISK_FILTER
            for value in self.rejected
        ):
            raise TypeError("rejected must contain risk-filter rejections.")
        if not self.accepted and not self.rejected:
            raise ValueError("Risk filtering cannot produce an empty audit result.")
        accepted = tuple(
            sorted(self.accepted, key=lambda value: (value.horizon, value.symbol))
        )
        rejected = tuple(
            sorted(
                self.rejected,
                key=lambda value: (value.horizons, value.symbol, value.reason_codes),
            )
        )
        accepted_ids = tuple(value.data_fingerprint for value in accepted)
        rejected_sources = tuple(
            value.source_candidate_fingerprint for value in rejected
        )
        if len({(value.symbol, value.horizon) for value in accepted}) != len(accepted):
            raise ArtifactContractError("Accepted candidate rows must be unique.")
        if any(len(value.horizons) != 1 for value in rejected):
            raise ArtifactContractError(
                "Each risk rejection must identify exactly one horizon."
            )
        if len(rejected_sources) != len(set(rejected_sources)):
            raise ArtifactContractError("Risk rejections must have unique sources.")
        if set(accepted_ids).intersection(rejected_sources):
            raise ArtifactContractError(
                "A candidate cannot be both accepted and rejected."
            )
        object.__setattr__(self, "source_selection_fingerprint", source)
        object.__setattr__(self, "accepted", accepted)
        object.__setattr__(self, "rejected", rejected)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "source": source,
                    "accepted": tuple(value.data_fingerprint for value in accepted),
                    "rejected": tuple(value.data_fingerprint for value in rejected),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class CombinedPortfolioCandidate:
    """One symbol-level signal combined across all required horizons."""

    symbol: str
    horizons: tuple[int, ...]
    combined_ranking_score: float
    combined_expected_return: float
    combined_return_probability: float
    combined_drawdown_safety_probability: float
    combined_downside_risk: float
    combined_uncertainty: float
    horizon_disagreement: float
    source_candidate_fingerprints: tuple[str, ...]
    downside_safety_target: str = "Target_DrawdownAtMost5Pct"
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        symbol = _text(self.symbol, "symbol")
        horizons = _horizons(self.horizons)
        sources = _fingerprints(
            self.source_candidate_fingerprints,
            "source_candidate_fingerprints",
        )
        if len(sources) != len(horizons):
            raise ValueError(
                "One source candidate fingerprint is required for every horizon."
            )
        metrics = {
            "combined_ranking_score": _finite(
                self.combined_ranking_score,
                "combined_ranking_score",
            ),
            "combined_expected_return": _finite(
                self.combined_expected_return,
                "combined_expected_return",
            ),
            "combined_return_probability": _finite(
                self.combined_return_probability,
                "combined_return_probability",
                minimum=0.0,
                maximum=1.0,
            ),
            "combined_drawdown_safety_probability": _finite(
                self.combined_drawdown_safety_probability,
                "combined_drawdown_safety_probability",
                minimum=0.0,
                maximum=1.0,
            ),
            "combined_downside_risk": _finite(
                self.combined_downside_risk,
                "combined_downside_risk",
                minimum=0.0,
            ),
            "combined_uncertainty": _finite(
                self.combined_uncertainty,
                "combined_uncertainty",
                minimum=0.0,
            ),
            "horizon_disagreement": _finite(
                self.horizon_disagreement,
                "horizon_disagreement",
                minimum=0.0,
            ),
        }
        safety_target = _text(
            self.downside_safety_target,
            "downside_safety_target",
        )
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "source_candidate_fingerprints", sources)
        object.__setattr__(self, "downside_safety_target", safety_target)
        for name, value in metrics.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "symbol": symbol,
                    "horizons": horizons,
                    "metrics": metrics,
                    "sources": sources,
                    "downside_safety_target": safety_target,
                }
            ),
        )

    @property
    def combined_downside_safety_probability(self) -> float:
        """Return the conservative probability for its explicit safety target."""
        return self.combined_drawdown_safety_probability


@dataclass(frozen=True, slots=True)
class HorizonCombinationResult:
    """Combined symbol signals and horizon-combination rejections."""

    lineage: PortfolioLineage
    source_risk_filter_fingerprint: str
    candidates: tuple[CombinedPortfolioCandidate, ...]
    rejected: tuple[RejectedPortfolioCandidate, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        source = _sha256(
            self.source_risk_filter_fingerprint,
            "source_risk_filter_fingerprint",
        )
        if not isinstance(self.candidates, tuple) or any(
            not isinstance(value, CombinedPortfolioCandidate)
            for value in self.candidates
        ):
            raise TypeError(
                "candidates must contain CombinedPortfolioCandidate values."
            )
        if not isinstance(self.rejected, tuple) or any(
            not isinstance(value, RejectedPortfolioCandidate)
            or value.stage is not CandidateRejectionStage.HORIZON_COMBINATION
            for value in self.rejected
        ):
            raise TypeError("rejected must contain horizon-combination rejections.")
        if not self.candidates and not self.rejected:
            raise ValueError("Horizon combination cannot produce an empty audit result.")
        candidates = tuple(sorted(self.candidates, key=lambda value: value.symbol))
        rejected = tuple(sorted(self.rejected, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in candidates)
        if len(symbols) != len(set(symbols)):
            raise ArtifactContractError("Combined candidate symbols must be unique.")
        object.__setattr__(self, "source_risk_filter_fingerprint", source)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "rejected", rejected)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "source": source,
                    "candidates": tuple(
                        value.data_fingerprint for value in candidates
                    ),
                    "rejected": tuple(value.data_fingerprint for value in rejected),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class TradabilityRecord:
    """Point-in-time market constraints for one symbol."""

    symbol: str
    sector: str
    reference_price: float
    average_daily_value: float
    tradable: bool
    suspended: bool
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        symbol = _text(self.symbol, "symbol")
        sector = _text(self.sector, "sector")
        price = _finite(
            self.reference_price,
            "reference_price",
            minimum=0.0,
            minimum_inclusive=False,
        )
        average_value = _finite(
            self.average_daily_value,
            "average_daily_value",
            minimum=0.0,
        )
        if not isinstance(self.tradable, bool) or not isinstance(self.suspended, bool):
            raise TypeError("tradable and suspended must be boolean.")
        if self.tradable and self.suspended:
            raise ValueError("A symbol cannot be both tradable and suspended.")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "sector", sector)
        object.__setattr__(self, "reference_price", price)
        object.__setattr__(self, "average_daily_value", average_value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "symbol": symbol,
                    "sector": sector,
                    "reference_price": price,
                    "average_daily_value": average_value,
                    "tradable": self.tradable,
                    "suspended": self.suspended,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class TradabilitySnapshot:
    """Immutable market-status and liquidity snapshot for one decision date."""

    trading_date: pd.Timestamp | str
    source_reference: ArtifactReference
    source_data_fingerprint: str
    records: tuple[TradabilityRecord, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _date(self.trading_date, "trading_date")
        reference = self.source_reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage not in {ArtifactStage.FEATURES, ArtifactStage.PROCESSED}
        ):
            raise ArtifactContractError(
                "source_reference must identify a feature or processed artifact."
            )
        source_data = _sha256(
            self.source_data_fingerprint,
            "source_data_fingerprint",
        )
        if not isinstance(self.records, tuple) or not self.records or any(
            not isinstance(value, TradabilityRecord) for value in self.records
        ):
            raise TypeError("records must contain TradabilityRecord values.")
        records = tuple(sorted(self.records, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in records)
        if len(symbols) != len(set(symbols)):
            raise ArtifactContractError(
                "Tradability snapshot must contain unique symbols."
            )
        object.__setattr__(self, "trading_date", date)
        object.__setattr__(self, "source_data_fingerprint", source_data)
        object.__setattr__(self, "records", records)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "source": reference.artifact_id,
                    "source_data": source_data,
                    "records": tuple(value.data_fingerprint for value in records),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class OptimizationConstraintSet:
    """Portfolio-wide limits passed to optimization, never used as pre-filters."""

    maximum_position_weight: float
    maximum_sector_weight: float
    minimum_cash_reserve: float
    maximum_turnover: float
    maximum_positions: int
    minimum_order_value: float
    allow_fractional_shares: bool
    round_lot_size: int
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        metrics = {
            name: _finite(
                getattr(self, name),
                name,
                minimum=0.0,
                maximum=maximum,
            )
            for name, maximum in (
                ("maximum_position_weight", 1.0),
                ("maximum_sector_weight", 1.0),
                ("minimum_cash_reserve", 1.0),
                ("maximum_turnover", 2.0),
            )
        }
        if (
            metrics["maximum_position_weight"] <= 0.0
            or metrics["maximum_sector_weight"] <= 0.0
            or metrics["minimum_cash_reserve"] >= 1.0
        ):
            raise ValueError("Optimization weight and reserve limits are invalid.")
        maximum_positions = _positive_integer(
            self.maximum_positions,
            "maximum_positions",
        )
        minimum_order = _finite(
            self.minimum_order_value,
            "minimum_order_value",
            minimum=0.0,
        )
        if not isinstance(self.allow_fractional_shares, bool):
            raise TypeError("allow_fractional_shares must be boolean.")
        lot = _positive_integer(self.round_lot_size, "round_lot_size")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        for name, value in metrics.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "maximum_positions", maximum_positions)
        object.__setattr__(self, "minimum_order_value", minimum_order)
        object.__setattr__(self, "round_lot_size", lot)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    **metrics,
                    "maximum_positions": maximum_positions,
                    "minimum_order_value": minimum_order,
                    "allow_fractional_shares": self.allow_fractional_shares,
                    "round_lot_size": lot,
                    "configuration": configuration,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ConstrainedPortfolioCandidate:
    """Combined signal enriched with point-in-time execution constraints."""

    candidate: CombinedPortfolioCandidate
    sector: str
    reference_price: float
    average_daily_value: float
    estimated_capacity: float
    tradable: bool
    suspended: bool
    tradability_record_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, CombinedPortfolioCandidate):
            raise TypeError("candidate must be CombinedPortfolioCandidate.")
        sector = _text(self.sector, "sector")
        price = _finite(
            self.reference_price,
            "reference_price",
            minimum=0.0,
            minimum_inclusive=False,
        )
        average_value = _finite(
            self.average_daily_value,
            "average_daily_value",
            minimum=0.0,
        )
        capacity = _finite(
            self.estimated_capacity,
            "estimated_capacity",
            minimum=0.0,
        )
        if not isinstance(self.tradable, bool) or not isinstance(self.suspended, bool):
            raise TypeError("tradable and suspended must be boolean.")
        if self.suspended:
            raise ValueError("A constrained candidate must not be suspended.")
        record = _sha256(
            self.tradability_record_fingerprint,
            "tradability_record_fingerprint",
        )
        object.__setattr__(self, "sector", sector)
        object.__setattr__(self, "reference_price", price)
        object.__setattr__(self, "average_daily_value", average_value)
        object.__setattr__(self, "estimated_capacity", capacity)
        object.__setattr__(self, "tradability_record_fingerprint", record)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "candidate": self.candidate.data_fingerprint,
                    "sector": sector,
                    "reference_price": price,
                    "average_daily_value": average_value,
                    "estimated_capacity": capacity,
                    "tradable": self.tradable,
                    "suspended": self.suspended,
                    "tradability_record": record,
                }
            ),
        )

    @property
    def symbol(self) -> str:
        return self.candidate.symbol


@dataclass(frozen=True, slots=True)
class ConstraintEvaluationResult:
    """Eligible optimizer inputs plus auditable hard-constraint rejections."""

    lineage: PortfolioLineage
    source_combination_fingerprint: str
    tradability_reference: ArtifactReference
    tradability_data_fingerprint: str
    tradability_snapshot_fingerprint: str
    optimization_constraints: OptimizationConstraintSet
    eligible: tuple[ConstrainedPortfolioCandidate, ...]
    rejected: tuple[RejectedPortfolioCandidate, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        source = _sha256(
            self.source_combination_fingerprint,
            "source_combination_fingerprint",
        )
        snapshot = _sha256(
            self.tradability_snapshot_fingerprint,
            "tradability_snapshot_fingerprint",
        )
        reference = self.tradability_reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage not in {ArtifactStage.FEATURES, ArtifactStage.PROCESSED}
        ):
            raise ArtifactContractError(
                "tradability_reference must identify feature or processed data."
            )
        tradability_data = _sha256(
            self.tradability_data_fingerprint,
            "tradability_data_fingerprint",
        )
        if not isinstance(self.optimization_constraints, OptimizationConstraintSet):
            raise TypeError(
                "optimization_constraints must be OptimizationConstraintSet."
            )
        if (
            self.optimization_constraints.configuration_fingerprint
            != self.lineage.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Optimization constraints differ from decision lineage."
            )
        if not isinstance(self.eligible, tuple) or any(
            not isinstance(value, ConstrainedPortfolioCandidate)
            for value in self.eligible
        ):
            raise TypeError(
                "eligible must contain ConstrainedPortfolioCandidate values."
            )
        if not isinstance(self.rejected, tuple) or any(
            not isinstance(value, RejectedPortfolioCandidate)
            or value.stage is not CandidateRejectionStage.CONSTRAINTS
            for value in self.rejected
        ):
            raise TypeError("rejected must contain constraint rejections.")
        eligible = tuple(sorted(self.eligible, key=lambda value: value.symbol))
        rejected = tuple(sorted(self.rejected, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in eligible)
        if len(symbols) != len(set(symbols)):
            raise ArtifactContractError("Eligible candidate symbols must be unique.")
        rejected_symbols = tuple(value.symbol for value in rejected)
        if len(rejected_symbols) != len(set(rejected_symbols)):
            raise ArtifactContractError("Constraint rejections must have unique symbols.")
        if set(symbols).intersection(rejected_symbols):
            raise ArtifactContractError(
                "A symbol cannot be both constraint-eligible and rejected."
            )
        object.__setattr__(self, "source_combination_fingerprint", source)
        object.__setattr__(self, "tradability_data_fingerprint", tradability_data)
        object.__setattr__(self, "tradability_snapshot_fingerprint", snapshot)
        object.__setattr__(self, "eligible", eligible)
        object.__setattr__(self, "rejected", rejected)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "source": source,
                    "tradability_reference": reference.artifact_id,
                    "tradability_data": tradability_data,
                    "tradability_snapshot": snapshot,
                    "optimization_constraints": (
                        self.optimization_constraints.data_fingerprint
                    ),
                    "eligible": tuple(value.data_fingerprint for value in eligible),
                    "rejected": tuple(value.data_fingerprint for value in rejected),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class CovarianceSnapshot:
    """Explicit, ordered covariance estimate used by one optimization run.

    The matrix is intentionally stored as immutable tuples.  Its symbol order is
    part of the contract and fingerprint, preventing a numerically valid matrix
    from being applied to the wrong assets.
    """

    as_of_date: pd.Timestamp | str
    symbols: tuple[str, ...]
    covariance_matrix: tuple[tuple[float, ...], ...]
    observation_count: int
    shrinkage: float
    source_reference: ArtifactReference
    source_data_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _date(self.as_of_date, "as_of_date")
        symbols = _names(self.symbols, "symbols")
        if not isinstance(self.covariance_matrix, tuple) or any(
            not isinstance(row, tuple) for row in self.covariance_matrix
        ):
            raise TypeError("covariance_matrix must be a tuple of tuples.")
        if len(self.covariance_matrix) != len(symbols) or any(
            len(row) != len(symbols) for row in self.covariance_matrix
        ):
            raise ValueError(
                "covariance_matrix dimensions must exactly match symbols."
            )
        matrix = tuple(
            tuple(_finite(value, "covariance_matrix value") for value in row)
            for row in self.covariance_matrix
        )
        array = np.asarray(matrix, dtype=np.float64)
        tolerance = 1e-10
        if not (abs(array - array.T) <= tolerance).all():
            raise ValueError("covariance_matrix must be symmetric.")
        if (array.diagonal() < -tolerance).any():
            raise ValueError("covariance_matrix diagonal must be non-negative.")
        minimum_eigenvalue = float(np.linalg.eigvalsh(array).min())
        if minimum_eigenvalue < -tolerance:
            raise ValueError("covariance_matrix must be positive semidefinite.")
        observations = _positive_integer(
            self.observation_count,
            "observation_count",
        )
        shrinkage = _finite(
            self.shrinkage,
            "shrinkage",
            minimum=0.0,
            maximum=1.0,
        )
        reference = self.source_reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage not in {ArtifactStage.FEATURES, ArtifactStage.PROCESSED}
        ):
            raise ArtifactContractError(
                "source_reference must identify feature or processed return data."
            )
        source = _sha256(
            self.source_data_fingerprint,
            "source_data_fingerprint",
        )
        object.__setattr__(self, "as_of_date", date)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "covariance_matrix", matrix)
        object.__setattr__(self, "observation_count", observations)
        object.__setattr__(self, "shrinkage", shrinkage)
        object.__setattr__(self, "source_data_fingerprint", source)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "date": date,
                    "symbols": symbols,
                    "matrix": matrix,
                    "observations": observations,
                    "shrinkage": shrinkage,
                    "source_reference": reference.artifact_id,
                    "source_data": source,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PortfolioAllocation:
    """One optimized current-to-target position transition."""

    symbol: str
    sector: str
    reference_price: float
    current_quantity: float
    target_quantity: float
    current_weight: float
    target_weight: float
    expected_return: float
    estimated_capacity: float
    utility_contribution: float
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        symbol = _text(self.symbol, "symbol")
        sector = _text(self.sector, "sector")
        metrics = {
            "reference_price": _finite(
                self.reference_price,
                "reference_price",
                minimum=0.0,
                minimum_inclusive=False,
            ),
            "current_quantity": _finite(
                self.current_quantity,
                "current_quantity",
                minimum=0.0,
            ),
            "target_quantity": _finite(
                self.target_quantity,
                "target_quantity",
                minimum=0.0,
            ),
            "current_weight": _finite(
                self.current_weight,
                "current_weight",
                minimum=0.0,
                maximum=1.0,
            ),
            "target_weight": _finite(
                self.target_weight,
                "target_weight",
                minimum=0.0,
                maximum=1.0,
            ),
            "expected_return": _finite(
                self.expected_return,
                "expected_return",
            ),
            "estimated_capacity": _finite(
                self.estimated_capacity,
                "estimated_capacity",
                minimum=0.0,
            ),
            "utility_contribution": _finite(
                self.utility_contribution,
                "utility_contribution",
            ),
        }
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "sector", sector)
        for name, value in metrics.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint({"symbol": symbol, "sector": sector, **metrics}),
        )

    @property
    def quantity_delta(self) -> float:
        return self.target_quantity - self.current_quantity

    @property
    def weight_delta(self) -> float:
        return self.target_weight - self.current_weight


@dataclass(frozen=True, slots=True)
class PortfolioOptimizationResult:
    """Lightweight allocation result with exact constraint-input lineage."""

    lineage: PortfolioLineage
    source_constraint_fingerprint: str
    allocations: tuple[PortfolioAllocation, ...]
    portfolio_value: float
    cash_before: float
    target_cash: float
    turnover: float
    estimated_transaction_cost: float
    objective_value: float
    solver: str
    converged: bool
    covariance_fingerprint: str | None = None
    used_covariance: bool = False
    fallback_used: bool = False
    fallback_reason: str | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        source = _sha256(
            self.source_constraint_fingerprint,
            "source_constraint_fingerprint",
        )
        if not isinstance(self.allocations, tuple) or any(
            not isinstance(value, PortfolioAllocation) for value in self.allocations
        ):
            raise TypeError("allocations must contain PortfolioAllocation values.")
        allocations = tuple(sorted(self.allocations, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in allocations)
        if len(symbols) != len(set(symbols)):
            raise ArtifactContractError("Portfolio allocations must have unique symbols.")
        metrics = {
            "portfolio_value": _finite(
                self.portfolio_value,
                "portfolio_value",
                minimum=0.0,
                minimum_inclusive=False,
            ),
            "cash_before": _finite(self.cash_before, "cash_before", minimum=0.0),
            "target_cash": _finite(self.target_cash, "target_cash", minimum=0.0),
            "turnover": _finite(self.turnover, "turnover", minimum=0.0),
            "estimated_transaction_cost": _finite(
                self.estimated_transaction_cost,
                "estimated_transaction_cost",
                minimum=0.0,
            ),
            "objective_value": _finite(self.objective_value, "objective_value"),
        }
        if self.cash_before > self.portfolio_value:
            raise ValueError("cash_before cannot exceed portfolio_value.")
        if self.target_cash > self.portfolio_value:
            raise ValueError("target_cash cannot exceed portfolio_value.")
        if sum(value.target_weight for value in allocations) > 1.0 + 1e-12:
            raise ValueError("Target allocation weights cannot exceed one.")
        solver = _text(self.solver, "solver")
        if not isinstance(self.converged, bool):
            raise TypeError("converged must be boolean.")
        if self.covariance_fingerprint is not None:
            covariance = _sha256(
                self.covariance_fingerprint,
                "covariance_fingerprint",
            )
        else:
            covariance = None
        if not isinstance(self.used_covariance, bool):
            raise TypeError("used_covariance must be boolean.")
        if not isinstance(self.fallback_used, bool):
            raise TypeError("fallback_used must be boolean.")
        if self.used_covariance and covariance is None:
            raise ValueError(
                "used_covariance requires covariance_fingerprint."
            )
        if self.fallback_used:
            fallback_reason = _text(self.fallback_reason, "fallback_reason")
            if self.used_covariance:
                raise ValueError("A fallback result cannot use covariance weights.")
        elif self.fallback_reason is not None:
            raise ValueError("fallback_reason requires fallback_used=True.")
        else:
            fallback_reason = None
        object.__setattr__(self, "source_constraint_fingerprint", source)
        object.__setattr__(self, "allocations", allocations)
        object.__setattr__(self, "solver", solver)
        object.__setattr__(self, "covariance_fingerprint", covariance)
        object.__setattr__(self, "fallback_reason", fallback_reason)
        for name, value in metrics.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "source": source,
                    "allocations": tuple(
                        value.data_fingerprint for value in allocations
                    ),
                    "metrics": metrics,
                    "solver": solver,
                    "converged": self.converged,
                    "covariance": covariance,
                    "used_covariance": self.used_covariance,
                    "fallback_used": self.fallback_used,
                    "fallback_reason": fallback_reason,
                }
            ),
        )

    @property
    def selected_symbols(self) -> tuple[str, ...]:
        return tuple(
            value.symbol for value in self.allocations if value.target_weight > 0.0
        )


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """One deterministic proposal; this contract cannot submit a broker order."""

    lineage: PortfolioLineage
    symbol: str
    side: OrderSide
    reference_price: float
    current_quantity: float
    target_quantity: float
    current_weight: float
    target_weight: float
    gross_notional: float
    estimated_transaction_cost: float
    net_notional: float
    capacity_utilization: float
    reason_codes: tuple[str, ...]
    optimization_fingerprint: str | None = None
    status: OrderIntentStatus = OrderIntentStatus.PROPOSED
    intent_id: str = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        symbol = _text(self.symbol, "symbol")
        try:
            side = OrderSide(self.side)
        except (TypeError, ValueError) as error:
            raise ValueError("side must be buy or sell.") from error
        try:
            status = OrderIntentStatus(self.status)
        except (TypeError, ValueError) as error:
            raise ValueError("status must be proposed.") from error
        price = _finite(
            self.reference_price,
            "reference_price",
            minimum=0.0,
            minimum_inclusive=False,
        )
        current_quantity = _finite(
            self.current_quantity,
            "current_quantity",
            minimum=0.0,
        )
        target_quantity = _finite(
            self.target_quantity,
            "target_quantity",
            minimum=0.0,
        )
        delta = target_quantity - current_quantity
        if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("An order intent must change the position quantity.")
        if (side is OrderSide.BUY and delta < 0.0) or (
            side is OrderSide.SELL and delta > 0.0
        ):
            raise ValueError("Order side differs from the quantity change.")
        current_weight = _finite(
            self.current_weight,
            "current_weight",
            minimum=0.0,
            maximum=1.0,
        )
        target_weight = _finite(
            self.target_weight,
            "target_weight",
            minimum=0.0,
            maximum=1.0,
        )
        gross = _finite(self.gross_notional, "gross_notional", minimum=0.0)
        expected_gross = abs(delta) * price
        if not math.isclose(gross, expected_gross, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("gross_notional differs from quantity delta and price.")
        cost = _finite(
            self.estimated_transaction_cost,
            "estimated_transaction_cost",
            minimum=0.0,
        )
        net = _finite(self.net_notional, "net_notional", minimum=0.0)
        expected_net = gross + cost if side is OrderSide.BUY else gross - cost
        if expected_net < 0.0 or not math.isclose(
            net,
            expected_net,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("net_notional differs from side, gross value and costs.")
        utilization = _finite(
            self.capacity_utilization,
            "capacity_utilization",
            minimum=0.0,
            maximum=1.0,
        )
        reasons = _names(self.reason_codes, "reason_codes", sort=True)
        optimization = (
            None
            if self.optimization_fingerprint is None
            else _sha256(
                self.optimization_fingerprint,
                "optimization_fingerprint",
            )
        )
        semantic_identity = {
            "lineage": self.lineage.data_fingerprint,
            "optimization": optimization,
            "symbol": symbol,
            "side": side.value,
            "reference_price": price,
            "current_quantity": current_quantity,
            "target_quantity": target_quantity,
            "current_weight": current_weight,
            "target_weight": target_weight,
            "gross_notional": gross,
            "estimated_transaction_cost": cost,
            "net_notional": net,
            "capacity_utilization": utilization,
            "reason_codes": reasons,
            "status": status.value,
        }
        intent_id = fingerprint(semantic_identity)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "reference_price", price)
        object.__setattr__(self, "current_quantity", current_quantity)
        object.__setattr__(self, "target_quantity", target_quantity)
        object.__setattr__(self, "current_weight", current_weight)
        object.__setattr__(self, "target_weight", target_weight)
        object.__setattr__(self, "gross_notional", gross)
        object.__setattr__(self, "estimated_transaction_cost", cost)
        object.__setattr__(self, "net_notional", net)
        object.__setattr__(self, "capacity_utilization", utilization)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "optimization_fingerprint", optimization)
        object.__setattr__(self, "intent_id", intent_id)
        object.__setattr__(self, "data_fingerprint", intent_id)

    @property
    def quantity_delta(self) -> float:
        return self.target_quantity - self.current_quantity

    @property
    def idempotency_key(self) -> str:
        """Return the stable broker-boundary deduplication key."""
        return self.intent_id


@dataclass(frozen=True, slots=True)
class OrderIntentResult:
    """Lightweight set of proposed intents from one optimization result."""

    lineage: PortfolioLineage
    optimization_fingerprint: str
    intents: tuple[OrderIntent, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        optimization = _sha256(
            self.optimization_fingerprint,
            "optimization_fingerprint",
        )
        if not isinstance(self.intents, tuple) or any(
            not isinstance(value, OrderIntent) for value in self.intents
        ):
            raise TypeError("intents must contain OrderIntent values.")
        if any(value.lineage != self.lineage for value in self.intents):
            raise ArtifactContractError(
                "Every order intent must retain the exact decision lineage."
            )
        if any(
            value.optimization_fingerprint not in {None, optimization}
            for value in self.intents
        ):
            raise ArtifactContractError(
                "Order-intent optimization lineage differs from its result."
            )
        intents = tuple(sorted(self.intents, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in intents)
        if len(symbols) != len(set(symbols)):
            raise ArtifactContractError("Order intents must contain unique symbols.")
        object.__setattr__(self, "optimization_fingerprint", optimization)
        object.__setattr__(self, "intents", intents)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "optimization": optimization,
                    "intents": tuple(value.data_fingerprint for value in intents),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class PortfolioDecisionResult:
    """Final lightweight references with no prediction or decision frames."""

    lineage: PortfolioLineage
    decision_reference: ArtifactReference
    order_intent_reference: ArtifactReference
    selected_symbols: tuple[str, ...]
    candidate_count: int
    rejected_count: int
    order_intent_count: int
    optimization_fingerprint: str
    request_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, PortfolioLineage):
            raise TypeError("lineage must be PortfolioLineage.")
        for value, name in (
            (self.decision_reference, "decision_reference"),
            (self.order_intent_reference, "order_intent_reference"),
        ):
            if (
                not isinstance(value, ArtifactReference)
                or value.stage is not ArtifactStage.PREDICTIONS
            ):
                raise ArtifactContractError(
                    f"{name} must identify a prediction-stage artifact."
                )
        selected = _names(
            self.selected_symbols,
            "selected_symbols",
            allow_empty=True,
            sort=True,
        )
        counts = {
            "candidate_count": _positive_integer(
                self.candidate_count,
                "candidate_count",
                allow_zero=True,
            ),
            "rejected_count": _positive_integer(
                self.rejected_count,
                "rejected_count",
                allow_zero=True,
            ),
            "order_intent_count": _positive_integer(
                self.order_intent_count,
                "order_intent_count",
                allow_zero=True,
            ),
        }
        if len(selected) > counts["candidate_count"]:
            raise ValueError("selected_symbols cannot exceed candidate_count.")
        optimization = _sha256(
            self.optimization_fingerprint,
            "optimization_fingerprint",
        )
        request = _sha256(self.request_fingerprint, "request_fingerprint")
        object.__setattr__(self, "selected_symbols", selected)
        object.__setattr__(self, "optimization_fingerprint", optimization)
        object.__setattr__(self, "request_fingerprint", request)
        for name, value in counts.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "lineage": self.lineage.data_fingerprint,
                    "decision": self.decision_reference.artifact_id,
                    "order_intents": self.order_intent_reference.artifact_id,
                    "selected": selected,
                    "counts": counts,
                    "optimization": optimization,
                    "request": request,
                }
            ),
        )

    @property
    def generation_reference(self) -> ArtifactReference | None:
        """Return the shared atomic generation, if both payloads use one."""
        if self.decision_reference == self.order_intent_reference:
            return self.decision_reference
        return None


__all__ = [
    "CandidateRejectionStage",
    "CandidateSelectionResult",
    "CombinedPortfolioCandidate",
    "ConstrainedPortfolioCandidate",
    "ConstraintEvaluationResult",
    "CovarianceSnapshot",
    "HoldingPosition",
    "HoldingsSnapshot",
    "HoldingsValidationResult",
    "HorizonCombinationResult",
    "MarkedHolding",
    "OptimizationConstraintSet",
    "OrderIntent",
    "OrderIntentResult",
    "OrderIntentStatus",
    "OrderSide",
    "PortfolioAllocation",
    "PortfolioCandidate",
    "PortfolioDecisionRequest",
    "PortfolioDecisionResult",
    "PortfolioLineage",
    "PortfolioOptimizationResult",
    "RejectedPortfolioCandidate",
    "RiskFilterResult",
    "TradabilityRecord",
    "TradabilitySnapshot",
]
