"""Causal fixed-horizon and optional independent portfolio exit policies."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from typing import Literal

import numpy as np
import pandas as pd

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN, SYMBOL_COLUMN
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint

from .configuration import BacktestConfig, ExitPolicyConfig
from .contracts import BacktestKey
from .execution_model import (
    ExecutionEvent,
    ExecutionFill,
    ExecutionOrder,
    ExecutionOrderKind,
)
from .market_data import (
    IS_LISTED,
    IS_OBSERVED,
    IS_SUSPENDED,
    IS_TRADABLE,
    BacktestMarketLookup,
    BacktestMarketPanel,
)
from .transaction_costs import TransactionSide


RANK = "Rank"
REPLACEMENT_AVAILABLE = "ReplacementAvailable"
RANK_REPLACEMENT_COLUMNS = (
    DATE_COLUMN,
    SYMBOL_COLUMN,
    RANK,
    REPLACEMENT_AVAILABLE,
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ExitTrigger(StrEnum):
    """Independent reasons capable of requesting a position exit."""

    FIXED_HORIZON = "fixed_horizon"
    PROFIT_TARGET = "profit_target"
    STOP_LOSS = "stop_loss"
    TRAILING_STOP = "trailing_stop"
    MAXIMUM_HOLDING = "maximum_holding"
    RANK_REPLACEMENT = "rank_replacement"


def _sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _nonblank(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank.")
    return normalized


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        normalized = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if (
        pd.isna(normalized)
        or normalized.tz is not None
        or normalized != normalized.normalize()
    ):
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return normalized


def _positive(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero.")
    return normalized


def _finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    return normalized


def _currency(value: str) -> str:
    normalized = _nonblank(value, "currency").upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise ValueError("currency must be a three-letter alphabetic code.")
    return normalized


@dataclass(frozen=True, slots=True)
class ExitPosition:
    """One independently timed position lot originating from an entry fill."""

    position_id: str
    symbol: str
    cohort_id: str
    entry_fill_id: str
    entry_date: pd.Timestamp | str
    entry_price: float
    quantity: float
    horizon: int
    currency: str
    source_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        position_id = _sha256(self.position_id, "position_id")
        symbol = _nonblank(self.symbol, "symbol")
        cohort = _nonblank(self.cohort_id, "cohort_id")
        entry_fill = _sha256(self.entry_fill_id, "entry_fill_id")
        entry_date = _normalized_date(self.entry_date, "entry_date")
        entry_price = _positive(self.entry_price, "entry_price")
        quantity = _positive(self.quantity, "quantity")
        if (
            not isinstance(self.horizon, int)
            or isinstance(self.horizon, bool)
            or self.horizon <= 0
        ):
            raise ValueError("horizon must be a positive integer.")
        currency = _currency(self.currency)
        source = _sha256(self.source_fingerprint, "source_fingerprint")
        object.__setattr__(self, "position_id", position_id)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "cohort_id", cohort)
        object.__setattr__(self, "entry_fill_id", entry_fill)
        object.__setattr__(self, "entry_date", entry_date)
        object.__setattr__(self, "entry_price", entry_price)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "source_fingerprint", source)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "position_id": position_id,
                    "symbol": symbol,
                    "cohort": cohort,
                    "entry_fill": entry_fill,
                    "entry_date": entry_date,
                    "entry_price": entry_price,
                    "quantity": quantity,
                    "horizon": self.horizon,
                    "currency": currency,
                    "source": source,
                }
            ),
        )

    @classmethod
    def from_entry_fill(
        cls,
        fill: ExecutionFill,
        *,
        horizon: int,
    ) -> "ExitPosition":
        """Create an independent position lot from one completed entry fill."""
        if not isinstance(fill, ExecutionFill):
            raise TypeError("fill must be ExecutionFill.")
        if (
            fill.order.kind is not ExecutionOrderKind.ENTRY
            or fill.order.side is not TransactionSide.BUY
        ):
            raise ValueError("Only buy entry fills can create an ExitPosition.")
        identity = sha256(f"{fill.fill_id}|h{horizon}".encode("utf-8")).hexdigest()
        return cls(
            position_id=identity,
            symbol=fill.order.symbol,
            cohort_id=fill.order.cohort_id,
            entry_fill_id=fill.fill_id,
            entry_date=fill.execution_date,
            entry_price=fill.costs.execution_price,
            quantity=fill.quantity,
            horizon=horizon,
            currency=fill.order.currency,
            source_fingerprint=fill.data_fingerprint,
        )


@dataclass(slots=True)
class ExitPositionState:
    """Incremental causal state for one open position.

    A state is advanced at most once per market session.  The three exit phases
    then read the cached observation instead of rebuilding the position history.
    """

    position_id: str
    holding_sessions: int = 0
    running_peak: float = 0.0
    last_session_date: pd.Timestamp | None = None
    tradable: bool = False
    close_price: float | None = None
    observed_return: float | None = None
    trailing_drawdown: float | None = None
    stop_touched: bool = False
    target_touched: bool = False
    barrier: tuple[ExitTrigger, tuple[ExitTrigger, ...], float] | None = None
    barrier_peak: float | None = None
    scheduled_timeout: tuple[ExitTrigger, ...] = ()
    observation_fingerprint: str = ""

    @classmethod
    def for_position(cls, position: ExitPosition) -> "ExitPositionState":
        if not isinstance(position, ExitPosition):
            raise TypeError("position must be ExitPosition.")
        return cls(
            position_id=position.position_id,
            running_peak=position.entry_price,
            observation_fingerprint=fingerprint(
                {"position": position.data_fingerprint, "observations": ()}
            ),
        )


@dataclass(frozen=True, slots=True)
class RankReplacementPanel:
    """After-close current-rank and replacement-availability observations."""

    key: BacktestKey
    values: pd.DataFrame
    source_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        source = _sha256(self.source_fingerprint, "source_fingerprint")
        frame = self.values.copy(deep=True) if isinstance(self.values, pd.DataFrame) else None
        if frame is None or frame.empty:
            raise ValueError("values must be a non-empty DataFrame.")
        frame.attrs = {}
        if (
            not frame.columns.is_unique
            or tuple(frame.columns) != RANK_REPLACEMENT_COLUMNS
            or not frame.index.equals(pd.RangeIndex(len(frame)))
        ):
            raise DataValidationError(
                "Rank replacement values differ from the canonical schema."
            )
        dates = frame[DATE_COLUMN]
        if (
            not pd.api.types.is_datetime64_any_dtype(dates.dtype)
            or dates.isna().any()
            or getattr(dates.dt, "tz", None) is not None
            or not dates.eq(dates.dt.normalize()).all()
        ):
            raise DataValidationError("Rank replacement dates are invalid.")
        symbols = frame[SYMBOL_COLUMN].astype("string").str.strip()
        if symbols.isna().any() or symbols.eq("").any():
            raise DataValidationError("Rank replacement symbols are invalid.")
        if frame.duplicated((DATE_COLUMN, SYMBOL_COLUMN)).any():
            raise DataValidationError("Rank replacement identities must be unique.")
        if (
            not pd.api.types.is_integer_dtype(frame[RANK].dtype)
            or frame[RANK].isna().any()
            or frame[RANK].le(0).any()
        ):
            raise DataValidationError("Rank values must be positive integers.")
        if (
            not pd.api.types.is_bool_dtype(frame[REPLACEMENT_AVAILABLE].dtype)
            or frame[REPLACEMENT_AVAILABLE].isna().any()
        ):
            raise DataValidationError("ReplacementAvailable must be non-null boolean.")
        frame[SYMBOL_COLUMN] = symbols
        ordered = frame.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        if not frame.loc[:, (DATE_COLUMN, SYMBOL_COLUMN)].equals(
            ordered.loc[:, (DATE_COLUMN, SYMBOL_COLUMN)]
        ):
            raise DataValidationError("Rank replacement values are not ordered.")
        object.__setattr__(self, "values", frame)
        object.__setattr__(self, "source_fingerprint", source)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "source": source,
                    "values": fingerprint(frame),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ExitDecision:
    """One causal exit decision and its execution-ready sell order."""

    position: ExitPosition
    primary_trigger: ExitTrigger | str
    triggered_policies: tuple[ExitTrigger | str, ...]
    observation_date: pd.Timestamp | str
    created_after_close: bool
    holding_sessions: int
    trigger_price: float
    return_from_entry: float
    peak_price: float
    trailing_drawdown: float
    current_rank: int | None
    replacement_available: bool | None
    order: ExecutionOrder
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.position, ExitPosition):
            raise TypeError("position must be ExitPosition.")
        try:
            primary = ExitTrigger(self.primary_trigger)
            triggered = tuple(ExitTrigger(value) for value in self.triggered_policies)
        except (TypeError, ValueError) as error:
            raise ValueError("Exit trigger values are unsupported.") from error
        if not triggered or len(triggered) != len(set(triggered)) or primary not in triggered:
            raise ValueError("triggered_policies must uniquely contain primary_trigger.")
        date = _normalized_date(self.observation_date, "observation_date")
        if not isinstance(self.created_after_close, bool):
            raise TypeError("created_after_close must be boolean.")
        if (
            not isinstance(self.holding_sessions, int)
            or isinstance(self.holding_sessions, bool)
            or self.holding_sessions <= 0
        ):
            raise ValueError("holding_sessions must be a positive integer.")
        trigger_price = _positive(self.trigger_price, "trigger_price")
        observed_return = _finite(self.return_from_entry, "return_from_entry")
        peak = _positive(self.peak_price, "peak_price")
        drawdown = _finite(self.trailing_drawdown, "trailing_drawdown")
        if drawdown < 0.0 or drawdown > 1.0:
            raise ValueError("trailing_drawdown must be within [0, 1].")
        expected_return = trigger_price / self.position.entry_price - 1.0
        expected_drawdown = max(peak - trigger_price, 0.0) / peak
        if not math.isclose(observed_return, expected_return, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("return_from_entry differs from prices.")
        if not math.isclose(drawdown, expected_drawdown, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("trailing_drawdown differs from prices.")
        if self.current_rank is not None and (
            not isinstance(self.current_rank, int)
            or isinstance(self.current_rank, bool)
            or self.current_rank <= 0
        ):
            raise ValueError("current_rank must be a positive integer when present.")
        if self.replacement_available is not None and not isinstance(
            self.replacement_available,
            bool,
        ):
            raise TypeError("replacement_available must be boolean when present.")
        if not isinstance(self.order, ExecutionOrder):
            raise TypeError("order must be ExecutionOrder.")
        if (
            self.order.kind is not ExecutionOrderKind.EXIT
            or self.order.side is not TransactionSide.SELL
            or self.order.symbol != self.position.symbol
            or self.order.cohort_id != self.position.cohort_id
            or self.order.currency != self.position.currency
            or not math.isclose(
                self.order.requested_quantity,
                self.position.quantity,
                rel_tol=1e-10,
                abs_tol=1e-8,
            )
            or self.order.created_date != date
        ):
            raise ValueError("Exit order differs from its position and decision.")
        if self.created_after_close != (self.order.earliest_execution_date > date):
            raise ValueError("Exit order timing differs from created_after_close.")
        scheduled = primary in (
            ExitTrigger.FIXED_HORIZON,
            ExitTrigger.MAXIMUM_HOLDING,
        )
        barrier = primary in (ExitTrigger.STOP_LOSS, ExitTrigger.PROFIT_TARGET)
        after_close = primary in (
            ExitTrigger.TRAILING_STOP,
            ExitTrigger.RANK_REPLACEMENT,
        )
        scheduled_triggers = {
            ExitTrigger.FIXED_HORIZON,
            ExitTrigger.MAXIMUM_HOLDING,
        }
        barrier_triggers = {ExitTrigger.STOP_LOSS, ExitTrigger.PROFIT_TARGET}
        after_close_triggers = {
            ExitTrigger.TRAILING_STOP,
            ExitTrigger.RANK_REPLACEMENT,
        }
        if scheduled and any(value not in scheduled_triggers for value in triggered):
            raise ValueError("Scheduled decisions cannot include after-close triggers.")
        if barrier and any(value not in barrier_triggers for value in triggered):
            raise ValueError("Intraday barrier decisions cannot mix trigger timings.")
        if after_close and any(value not in after_close_triggers for value in triggered):
            raise ValueError("After-close decisions cannot mix trigger timings.")
        if not (scheduled or barrier or after_close):
            raise ValueError("Exit decision has an unsupported trigger timing.")
        if self.created_after_close != after_close:
            raise ValueError("Exit order timing differs from its trigger event.")
        object.__setattr__(self, "primary_trigger", primary)
        object.__setattr__(self, "triggered_policies", triggered)
        object.__setattr__(self, "observation_date", date)
        object.__setattr__(self, "trigger_price", trigger_price)
        object.__setattr__(self, "return_from_entry", observed_return)
        object.__setattr__(self, "peak_price", peak)
        object.__setattr__(self, "trailing_drawdown", drawdown)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "position": self.position.data_fingerprint,
                    "primary": primary.value,
                    "triggered": tuple(value.value for value in triggered),
                    "observation_date": date,
                    "created_after_close": self.created_after_close,
                    "holding_sessions": self.holding_sessions,
                    "price": trigger_price,
                    "return": observed_return,
                    "peak": peak,
                    "drawdown": drawdown,
                    "rank": self.current_rank,
                    "replacement": self.replacement_available,
                    "order": self.order.data_fingerprint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ExitPolicyReport:
    """Reconciled policy coverage, trigger counts, and source lineage."""

    key: BacktestKey
    position_count: int
    decision_count: int
    unresolved_position_ids: tuple[str, ...]
    trigger_counts: tuple[tuple[ExitTrigger | str, int], ...]
    market_fingerprint: str
    configuration_fingerprint: str
    positions_fingerprint: str
    decisions_fingerprint: str
    ranking_fingerprint: str | None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        for name in ("position_count", "decision_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        unresolved = tuple(_sha256(value, "unresolved_position_id") for value in self.unresolved_position_ids)
        if len(unresolved) != len(set(unresolved)):
            raise ValueError("unresolved_position_ids must be unique.")
        if self.decision_count + len(unresolved) != self.position_count:
            raise ValueError("Decision and unresolved counts do not reconcile.")
        counts: list[tuple[ExitTrigger, int]] = []
        for raw_trigger, count in self.trigger_counts:
            trigger = ExitTrigger(raw_trigger)
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise ValueError("Trigger counts must be positive integers.")
            counts.append((trigger, count))
        if tuple(trigger.value for trigger, _ in counts) != tuple(
            sorted(trigger.value for trigger, _ in counts)
        ):
            raise ValueError("trigger_counts must be uniquely ordered by trigger.")
        if len(counts) != len({trigger for trigger, _ in counts}):
            raise ValueError("trigger_counts cannot repeat triggers.")
        digests = {
            name: _sha256(getattr(self, name), name)
            for name in (
                "market_fingerprint",
                "configuration_fingerprint",
                "positions_fingerprint",
                "decisions_fingerprint",
            )
        }
        ranking = (
            None
            if self.ranking_fingerprint is None
            else _sha256(self.ranking_fingerprint, "ranking_fingerprint")
        )
        object.__setattr__(self, "unresolved_position_ids", unresolved)
        object.__setattr__(self, "trigger_counts", tuple(counts))
        object.__setattr__(self, "ranking_fingerprint", ranking)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "positions": self.position_count,
                    "decisions": self.decision_count,
                    "unresolved": unresolved,
                    "trigger_counts": tuple((value.value, count) for value, count in counts),
                    **digests,
                    "ranking": ranking,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ExitPolicyResult:
    """Exit decisions and orders generated without portfolio-ledger mutation."""

    key: BacktestKey
    positions: tuple[ExitPosition, ...]
    decisions: tuple[ExitDecision, ...]
    report: ExitPolicyReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        positions = tuple(self.positions)
        decisions = tuple(self.decisions)
        if any(not isinstance(value, ExitPosition) for value in positions):
            raise TypeError("positions must contain ExitPosition values.")
        if any(not isinstance(value, ExitDecision) for value in decisions):
            raise TypeError("decisions must contain ExitDecision values.")
        position_ids = tuple(value.position_id for value in positions)
        decision_ids = tuple(value.position.position_id for value in decisions)
        if len(position_ids) != len(set(position_ids)):
            raise ValueError("positions cannot repeat position IDs.")
        if len(decision_ids) != len(set(decision_ids)) or not set(decision_ids).issubset(position_ids):
            raise ValueError("decisions must uniquely reference input positions.")
        if not isinstance(self.report, ExitPolicyReport) or self.report.key != self.key:
            raise ValueError("report differs from the exit-policy key.")
        expected_unresolved = tuple(
            value for value in position_ids if value not in set(decision_ids)
        )
        expected_counts = Counter(value.primary_trigger for value in decisions)
        expected_trigger_counts = tuple(
            sorted(expected_counts.items(), key=lambda item: item[0].value)
        )
        expected = {
            "position_count": len(positions),
            "decision_count": len(decisions),
            "unresolved_position_ids": expected_unresolved,
            "trigger_counts": expected_trigger_counts,
            "positions_fingerprint": fingerprint(
                tuple(value.data_fingerprint for value in positions)
            ),
            "decisions_fingerprint": fingerprint(
                tuple(value.data_fingerprint for value in decisions)
            ),
        }
        for name, value in expected.items():
            if getattr(self.report, name) != value:
                raise ValueError(f"Exit report field {name!r} is inconsistent.")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "decisions", decisions)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "positions": self.report.positions_fingerprint,
                    "decisions": self.report.decisions_fingerprint,
                    "report": self.report.data_fingerprint,
                }
            ),
        )

    @property
    def orders(self) -> tuple[ExecutionOrder, ...]:
        """Return execution-ready sell orders in position input order."""
        return tuple(value.order for value in self.decisions)


class ExitPolicyEngine:
    """Generate one causal exit order per position from independent policies."""

    _EARLY_PRIORITY = (
        ExitTrigger.STOP_LOSS,
        ExitTrigger.TRAILING_STOP,
        ExitTrigger.PROFIT_TARGET,
        ExitTrigger.RANK_REPLACEMENT,
    )

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")

    def generate(
        self,
        positions: tuple[ExitPosition, ...],
        market: BacktestMarketPanel,
        rankings: RankReplacementPanel | None = None,
        *,
        through_date: pd.Timestamp | str | None = None,
        timing: Literal["all", "intraday", "scheduled", "after_close"] = "all",
    ) -> ExitPolicyResult:
        """Evaluate positions chronologically and emit execution-ready exits."""
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        positions = tuple(positions)
        if any(not isinstance(value, ExitPosition) for value in positions):
            raise TypeError("positions must contain ExitPosition values.")
        position_ids = tuple(value.position_id for value in positions)
        if len(position_ids) != len(set(position_ids)):
            raise ValueError("positions cannot repeat position IDs.")
        self._validate_inputs(positions, market, rankings)
        if timing not in ("all", "intraday", "scheduled", "after_close"):
            raise ValueError(
                "timing must be 'all', 'intraday', 'scheduled' or 'after_close'."
            )
        cutoff = (
            market.calendar.end_date
            if through_date is None
            else _normalized_date(through_date, "through_date")
        )
        if not market.calendar.contains(cutoff):
            raise DataValidationError("through_date must belong to the market calendar.")
        rank_lookup = (
            None
            if rankings is None
            else rankings.values.set_index(
                [DATE_COLUMN, SYMBOL_COLUMN],
                drop=False,
            )
        )
        market_lookup = BacktestMarketLookup(market)
        decisions: list[ExitDecision] = []
        for position in positions:
            decision = self._evaluate_position(
                position,
                market,
                market_lookup,
                rank_lookup,
                cutoff=cutoff,
                timing=timing,
            )
            if decision is not None:
                decisions.append(decision)
        positions_fingerprint = fingerprint(
            tuple(value.data_fingerprint for value in positions)
        )
        decisions_fingerprint = fingerprint(
            tuple(value.data_fingerprint for value in decisions)
        )
        decision_ids = {value.position.position_id for value in decisions}
        unresolved = tuple(
            value.position_id for value in positions if value.position_id not in decision_ids
        )
        counts = Counter(value.primary_trigger for value in decisions)
        trigger_counts = tuple(sorted(counts.items(), key=lambda item: item[0].value))
        report = ExitPolicyReport(
            key=market.key,
            position_count=len(positions),
            decision_count=len(decisions),
            unresolved_position_ids=unresolved,
            trigger_counts=trigger_counts,
            market_fingerprint=market.data_fingerprint,
            configuration_fingerprint=configuration_fingerprint(self.config),
            positions_fingerprint=positions_fingerprint,
            decisions_fingerprint=decisions_fingerprint,
            ranking_fingerprint=None if rankings is None else rankings.data_fingerprint,
        )
        return ExitPolicyResult(
            key=market.key,
            positions=positions,
            decisions=tuple(decisions),
            report=report,
        )

    def _validate_inputs(
        self,
        positions: tuple[ExitPosition, ...],
        market: BacktestMarketPanel,
        rankings: RankReplacementPanel | None,
    ) -> None:
        key = market.key
        if (
            key.horizon not in self.config.horizons
            or key.partition is not self.config.partition
            or key.strategy_name != self.config.strategy_name
        ):
            raise ArtifactContractError(
                "Market key differs from the configured exit-policy slice."
            )
        symbols = set(market.source_references)
        for position in positions:
            if position.symbol not in symbols:
                raise DataValidationError(
                    f"Position symbol {position.symbol!r} is absent from market data."
                )
            if position.horizon != key.horizon:
                raise ArtifactContractError("Position horizon differs from the backtest key.")
            if position.currency != self.config.portfolio.currency:
                raise ArtifactContractError("Position currency differs from the portfolio.")
            if not market.calendar.contains(position.entry_date):
                raise DataValidationError("Position entry_date is outside the calendar.")
        rank_enabled = self.config.exit_policy.rank_replacement_max_rank is not None
        if rank_enabled != (rankings is not None):
            raise ValueError(
                "RankReplacementPanel is required exactly when rank replacement is enabled."
            )
        if rankings is not None and rankings.key != key:
            raise ArtifactContractError("Ranking and market backtest keys differ.")

    def _evaluate_position(
        self,
        position: ExitPosition,
        market: BacktestMarketPanel,
        market_lookup: BacktestMarketLookup,
        rank_lookup: pd.DataFrame | None,
        *,
        cutoff: pd.Timestamp,
        timing: Literal["all", "intraday", "scheduled", "after_close"],
    ) -> ExitDecision | None:
        state = ExitPositionState.for_position(position)
        symbol_rows = market_lookup.history(
            position.symbol, start=position.entry_date, end=cutoff
        )
        for _, row in symbol_rows.iterrows():
            self.advance_state(position, state, row)
            decision = self.decision_for_timing(
                position,
                state,
                market,
                rank_lookup,
                timing=timing,
            )
            if decision is not None:
                return decision
        return None

    def advance_state(
        self,
        position: ExitPosition,
        state: ExitPositionState,
        row: pd.Series,
    ) -> None:
        """Advance one position from only the current session observation."""
        if state.position_id != position.position_id:
            raise ArtifactContractError("Exit state belongs to a different position.")
        date = pd.Timestamp(row[DATE_COLUMN]).normalize()
        if state.last_session_date is not None:
            if date < state.last_session_date:
                raise DataValidationError("Exit state cannot move backwards in time.")
            if date == state.last_session_date:
                return
        state.last_session_date = date
        state.tradable = self._tradable(row)
        state.close_price = None
        state.observed_return = None
        state.trailing_drawdown = None
        state.stop_touched = False
        state.target_touched = False
        state.barrier = None
        state.barrier_peak = None
        state.scheduled_timeout = ()
        state.observation_fingerprint = fingerprint(
            {
                "previous": state.observation_fingerprint,
                "row": fingerprint(row.to_dict()),
            }
        )
        if not state.tradable:
            return
        policy = self.config.exit_policy
        state.holding_sessions += 1
        close_price = self._price(row, policy)
        state.close_price = close_price
        state.barrier = self._barrier_trigger(row, position.entry_price, policy)
        if state.barrier is not None:
            _, touched, trigger_price = state.barrier
            state.stop_touched = ExitTrigger.STOP_LOSS in touched
            state.target_touched = ExitTrigger.PROFIT_TARGET in touched
            state.barrier_peak = max(state.running_peak, trigger_price)
        state.running_peak = max(state.running_peak, close_price)
        state.observed_return = close_price / position.entry_price - 1.0
        state.trailing_drawdown = (
            max(state.running_peak - close_price, 0.0) / state.running_peak
        )
        state.scheduled_timeout = self._scheduled_triggers(
            state.holding_sessions, position.horizon, policy
        )

    def decision_for_timing(
        self,
        position: ExitPosition,
        state: ExitPositionState,
        market: BacktestMarketPanel,
        rank_lookup: pd.DataFrame | None,
        *,
        timing: Literal["all", "intraday", "scheduled", "after_close"],
    ) -> ExitDecision | None:
        """Read the current cached state and create at most one exit decision."""
        if timing not in ("all", "intraday", "scheduled", "after_close"):
            raise ValueError("Unsupported exit timing.")
        if not state.tradable or state.last_session_date is None:
            return None
        date = state.last_session_date
        policy = self.config.exit_policy
        if timing in ("all", "intraday") and state.barrier is not None:
            primary, triggered, trigger_price = state.barrier
            event_peak = float(state.barrier_peak)
            observed_return = trigger_price / position.entry_price - 1.0
            trailing = max(event_peak - trigger_price, 0.0) / event_peak
            return self._decision(
                position, market, primary, triggered, date, False,
                state.holding_sessions, trigger_price, observed_return,
                event_peak, trailing, None, None,
                observation_fingerprint=state.observation_fingerprint,
            )
        if timing in ("all", "scheduled") and state.scheduled_timeout:
            primary = (
                ExitTrigger.MAXIMUM_HOLDING
                if ExitTrigger.MAXIMUM_HOLDING in state.scheduled_timeout
                else ExitTrigger.FIXED_HORIZON
            )
            return self._decision(
                position, market, primary, state.scheduled_timeout, date, False,
                state.holding_sessions, float(state.close_price),
                float(state.observed_return), state.running_peak,
                float(state.trailing_drawdown), None, None,
                observation_fingerprint=state.observation_fingerprint,
            )
        if timing in ("all", "after_close"):
            current_rank, replacement = self._rank_observation(
                date, position.symbol, rank_lookup, policy
            )
            early = self._early_triggers(
                float(state.observed_return), float(state.trailing_drawdown),
                current_rank, replacement, policy,
            )
            if early:
                try:
                    market.calendar.offset(date, 1)
                except (KeyError, IndexError):
                    return None
                primary = next(value for value in self._EARLY_PRIORITY if value in early)
                return self._decision(
                    position, market, primary, early, date, True,
                    state.holding_sessions, float(state.close_price),
                    float(state.observed_return), state.running_peak,
                    float(state.trailing_drawdown), current_rank, replacement,
                    observation_fingerprint=state.observation_fingerprint,
                )
        return None

    @staticmethod
    def _scheduled_triggers(
        holding_sessions: int,
        horizon: int,
        policy: ExitPolicyConfig,
    ) -> tuple[ExitTrigger, ...]:
        triggers: list[ExitTrigger] = []
        if holding_sessions >= horizon:
            triggers.append(ExitTrigger.FIXED_HORIZON)
        maximum = policy.maximum_holding_sessions
        if maximum is not None and holding_sessions >= maximum:
            triggers.append(ExitTrigger.MAXIMUM_HOLDING)
        return tuple(triggers)

    @staticmethod
    def _early_triggers(
        observed_return: float,
        trailing_drawdown: float,
        current_rank: int | None,
        replacement_available: bool | None,
        policy: ExitPolicyConfig,
    ) -> tuple[ExitTrigger, ...]:
        triggers: list[ExitTrigger] = []
        if (
            policy.trailing_stop_drawdown is not None
            and trailing_drawdown >= policy.trailing_stop_drawdown
        ):
            triggers.append(ExitTrigger.TRAILING_STOP)
        if (
            policy.rank_replacement_max_rank is not None
            and current_rank is not None
            and current_rank > policy.rank_replacement_max_rank
            and (
                replacement_available is True
                or not policy.rank_replacement_requires_candidate
            )
        ):
            triggers.append(ExitTrigger.RANK_REPLACEMENT)
        return tuple(triggers)

    @staticmethod
    def _barrier_trigger(
        row: pd.Series,
        entry_price: float,
        policy: ExitPolicyConfig,
    ) -> tuple[ExitTrigger, tuple[ExitTrigger, ...], float] | None:
        """Resolve Open gaps first, then daily High/Low touches conservatively."""
        if policy.stop_loss_return is None and policy.profit_target_return is None:
            return None
        prices = {
            name: float(row[name])
            for name in (OPEN, HIGH, LOW)
            if isinstance(row[name], (int, float, np.number))
            and not isinstance(row[name], bool)
            and math.isfinite(float(row[name]))
            and float(row[name]) > 0.0
        }
        if len(prices) != 3:
            raise DataValidationError("Tradable barrier evaluation requires Open/High/Low.")
        open_price, high_price, low_price = (
            prices[OPEN],
            prices[HIGH],
            prices[LOW],
        )
        stop_price = (
            None
            if policy.stop_loss_return is None
            else entry_price * (1.0 - policy.stop_loss_return)
        )
        target_price = (
            None
            if policy.profit_target_return is None
            else entry_price * (1.0 + policy.profit_target_return)
        )
        if stop_price is not None and open_price <= stop_price:
            return ExitTrigger.STOP_LOSS, (ExitTrigger.STOP_LOSS,), open_price
        if target_price is not None and open_price >= target_price:
            return ExitTrigger.PROFIT_TARGET, (ExitTrigger.PROFIT_TARGET,), open_price
        stop_touched = stop_price is not None and low_price <= stop_price
        target_touched = target_price is not None and high_price >= target_price
        if not stop_touched and not target_touched:
            return None
        triggered = tuple(
            value
            for value, touched in (
                (ExitTrigger.STOP_LOSS, stop_touched),
                (ExitTrigger.PROFIT_TARGET, target_touched),
            )
            if touched
        )
        if stop_touched:
            return ExitTrigger.STOP_LOSS, triggered, float(stop_price)
        return ExitTrigger.PROFIT_TARGET, triggered, float(target_price)

    def _decision(
        self,
        position: ExitPosition,
        market: BacktestMarketPanel,
        primary: ExitTrigger,
        triggered: tuple[ExitTrigger, ...],
        date: pd.Timestamp,
        created_after_close: bool,
        holding_sessions: int,
        trigger_price: float,
        observed_return: float,
        peak_price: float,
        trailing_drawdown: float,
        current_rank: int | None,
        replacement_available: bool | None,
        *,
        observation_fingerprint: str,
    ) -> ExitDecision:
        earliest = market.calendar.offset(date, 1) if created_after_close else date
        source = fingerprint(
            {
                "position": position.data_fingerprint,
                "market_observations": observation_fingerprint,
                "configuration": configuration_fingerprint(self.config.exit_policy),
                "primary": primary.value,
                "triggered": tuple(value.value for value in triggered),
                "observation_date": date,
                "earliest": earliest,
                "current_rank": current_rank,
                "replacement_available": replacement_available,
            }
        )
        order_id = sha256(
            f"{position.position_id}|{primary.value}|{date.isoformat()}|{earliest.isoformat()}".encode(
                "utf-8"
            )
        ).hexdigest()
        order = ExecutionOrder(
            order_id=order_id,
            symbol=position.symbol,
            cohort_id=position.cohort_id,
            kind=ExecutionOrderKind.EXIT,
            side=TransactionSide.SELL,
            created_date=date,
            earliest_execution_date=earliest,
            requested_quantity=position.quantity,
            price_column=self.config.execution.exit_price_column,
            time_to_live_sessions=(
                self.config.execution.maximum_exit_delay_sessions + 1
            ),
            currency=position.currency,
            source_fingerprint=source,
            execution_event={
                ExitTrigger.STOP_LOSS: ExecutionEvent.STOP_LOSS,
                ExitTrigger.PROFIT_TARGET: ExecutionEvent.TAKE_PROFIT,
                ExitTrigger.FIXED_HORIZON: ExecutionEvent.TIMEOUT_CLOSE,
                ExitTrigger.MAXIMUM_HOLDING: ExecutionEvent.TIMEOUT_CLOSE,
                ExitTrigger.TRAILING_STOP: ExecutionEvent.AFTER_CLOSE,
                ExitTrigger.RANK_REPLACEMENT: ExecutionEvent.AFTER_CLOSE,
            }[primary],
            reference_price=(
                trigger_price
                if primary in (ExitTrigger.STOP_LOSS, ExitTrigger.PROFIT_TARGET)
                else None
            ),
        )
        return ExitDecision(
            position=position,
            primary_trigger=primary,
            triggered_policies=triggered,
            observation_date=date,
            created_after_close=created_after_close,
            holding_sessions=holding_sessions,
            trigger_price=trigger_price,
            return_from_entry=observed_return,
            peak_price=peak_price,
            trailing_drawdown=trailing_drawdown,
            current_rank=current_rank,
            replacement_available=replacement_available,
            order=order,
        )

    @staticmethod
    def _tradable(row: pd.Series) -> bool:
        return all(
            not pd.isna(row[name]) and bool(row[name])
            for name in (IS_OBSERVED, IS_LISTED, IS_TRADABLE)
        ) and not bool(row[IS_SUSPENDED])

    @staticmethod
    def _price(row: pd.Series, policy: ExitPolicyConfig) -> float:
        raw = row[policy.trigger_price_column]
        if not isinstance(raw, (int, float, np.number)) or isinstance(raw, bool):
            raise DataValidationError("Exit trigger price must be numeric.")
        value = float(raw)
        if not math.isfinite(value) or value <= 0.0:
            raise DataValidationError("Exit trigger price must be finite and positive.")
        return value

    @staticmethod
    def _rank_observation(
        date: pd.Timestamp,
        symbol: str,
        rank_lookup: pd.DataFrame | None,
        policy: ExitPolicyConfig,
    ) -> tuple[int | None, bool | None]:
        if policy.rank_replacement_max_rank is None:
            return None, None
        if rank_lookup is None or (date, symbol) not in rank_lookup.index:
            raise DataValidationError(
                f"Rank replacement lacks {date.date().isoformat()}/{symbol}."
            )
        row = rank_lookup.loc[(date, symbol)]
        return int(row[RANK]), bool(row[REPLACEMENT_AVAILABLE])


__all__ = [
    "RANK",
    "RANK_REPLACEMENT_COLUMNS",
    "REPLACEMENT_AVAILABLE",
    "ExitDecision",
    "ExitPolicyEngine",
    "ExitPolicyReport",
    "ExitPolicyResult",
    "ExitPosition",
    "ExitPositionState",
    "ExitTrigger",
    "RankReplacementPanel",
]
