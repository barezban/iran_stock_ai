"""Validated policies for realistic, leakage-safe portfolio backtesting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from config.constants import BUY_K, CLOSE, FINAL, FORECAST_HORIZONS, OPEN, TOP_K
from config.settings import Settings
from src.models.predictions import PredictionPartition


SignalAvailability = Literal["after_close"]
EntryPolicy = Literal["next_session_open"]
ExitPolicy = Literal["fixed_horizon"]
ExitTiming = Literal["holding_period_close"]
BarrierPricePolicy = Literal["daily_high_low"]
SameCandleBarrierPolicy = Literal["stop_first"]
CohortAllocationPolicy = Literal["equal_horizon_sleeves"]
LockedLimitFillPolicy = Literal["no_fill"]
CorporateActionPolicy = Literal["reject_unadjusted", "unavailable"]
ExecutionMetadataPolicy = Literal["require_explicit", "observed_ohlcv_proxy"]
BenchmarkKind = Literal["equal_weight_universe", "explicit_artifact"]
BenchmarkMissingPricePolicy = Literal["carry_last_price"]
AnnualizationPolicy = Literal["observed_calendar"]
BacktestErrorPolicy = Literal["raise", "collect"]
OOFOverlapPolicy = Literal["raise", "earliest_fold_per_date"]


def _integer(
    name: str,
    value: Any,
    *,
    minimum: int = 1,
    allow_zero: bool = False,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    effective_minimum = 0 if allow_zero else minimum
    if value < effective_minimum:
        relation = "non-negative" if allow_zero else f"at least {minimum}"
        raise ValueError(f"{name} must be {relation}.")
    return value


def _finite(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None:
        invalid = normalized < minimum if minimum_inclusive else normalized <= minimum
        if invalid:
            relation = "at least" if minimum_inclusive else "greater than"
            raise ValueError(f"{name} must be {relation} {minimum}.")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return normalized


def _unit_interval(name: str, value: Any) -> float:
    return _finite(name, value, minimum=0.0, maximum=1.0)


def _optional_finite(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _finite(name, value, minimum=minimum, maximum=maximum)


def _nonblank(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank.")
    return normalized


def _choice(name: str, value: Any, supported: tuple[str, ...]) -> str:
    if value not in supported:
        choices = ", ".join(repr(item) for item in supported)
        raise ValueError(f"{name} must be one of: {choices}.")
    return str(value)


def _positive_horizons(values: Any) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("horizons must be an iterable of integers.")
    try:
        normalized = tuple(values)
    except TypeError as error:
        raise TypeError("horizons must be an iterable of integers.") from error
    if (
        not normalized
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in normalized
        )
        or tuple(sorted(set(normalized))) != normalized
    ):
        raise ValueError("horizons must contain unique increasing positive integers.")
    return normalized


def _normalized_date(
    value: pd.Timestamp | str,
    name: str,
) -> pd.Timestamp:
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


@dataclass(frozen=True, slots=True)
class SignalPolicyConfig:
    """Stage-B candidate selection followed by Stage-A risk filtering."""

    candidate_count: int = TOP_K
    selection_count: int = BUY_K
    ranking_score_column: str = "RankingScore"
    minimum_return_probability: float = 0.0
    minimum_drawdown_safety_probability: float = 0.0
    minimum_pessimistic_return: float | None = None
    maximum_quantile_width: float | None = None
    maximum_median_time_to_peak: float | None = None
    forecast_score_epsilon: float = 1e-8
    require_complete_forecasts: bool = True
    oof_overlap_policy: OOFOverlapPolicy = "raise"
    maximum_collision_examples: int = 20

    def __post_init__(self) -> None:
        candidates = _integer("candidate_count", self.candidate_count)
        selections = _integer("selection_count", self.selection_count)
        if selections > candidates:
            raise ValueError("selection_count cannot exceed candidate_count.")
        object.__setattr__(self, "candidate_count", candidates)
        object.__setattr__(self, "selection_count", selections)
        object.__setattr__(
            self,
            "ranking_score_column",
            _nonblank("ranking_score_column", self.ranking_score_column),
        )
        if self.ranking_score_column != "RankingScore":
            raise ValueError(
                "The persisted Stage-B schema requires ranking_score_column='RankingScore'."
            )
        object.__setattr__(
            self,
            "minimum_return_probability",
            _unit_interval(
                "minimum_return_probability",
                self.minimum_return_probability,
            ),
        )
        object.__setattr__(
            self,
            "minimum_drawdown_safety_probability",
            _unit_interval(
                "minimum_drawdown_safety_probability",
                self.minimum_drawdown_safety_probability,
            ),
        )
        object.__setattr__(
            self,
            "minimum_pessimistic_return",
            _optional_finite(
                "minimum_pessimistic_return",
                self.minimum_pessimistic_return,
                minimum=-1.0,
            ),
        )
        object.__setattr__(
            self,
            "maximum_quantile_width",
            _optional_finite(
                "maximum_quantile_width",
                self.maximum_quantile_width,
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "maximum_median_time_to_peak",
            _optional_finite(
                "maximum_median_time_to_peak",
                self.maximum_median_time_to_peak,
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "forecast_score_epsilon",
            _finite(
                "forecast_score_epsilon",
                self.forecast_score_epsilon,
                minimum=0.0,
                minimum_inclusive=False,
            ),
        )
        if not isinstance(self.require_complete_forecasts, bool):
            raise TypeError("require_complete_forecasts must be boolean.")
        if self.oof_overlap_policy not in {"raise", "earliest_fold_per_date"}:
            raise ValueError("Unsupported oof_overlap_policy.")
        object.__setattr__(
            self,
            "maximum_collision_examples",
            _integer(
                "maximum_collision_examples",
                self.maximum_collision_examples,
            ),
        )


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    """Capital, cohort, concentration, and lot-size constraints."""

    initial_capital: float = 1_000_000_000.0
    currency: str = "IRR"
    maximum_positions: int = 30
    maximum_symbol_weight: float = 0.10
    maximum_sector_weight: float = 0.30
    minimum_cash_reserve: float = 0.0
    cohort_allocation_policy: CohortAllocationPolicy = "equal_horizon_sleeves"
    allow_fractional_shares: bool = False
    round_lot_size: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "initial_capital",
            _finite(
                "initial_capital",
                self.initial_capital,
                minimum=0.0,
                minimum_inclusive=False,
            ),
        )
        currency = _nonblank("currency", self.currency).upper()
        if len(currency) != 3 or not currency.isalpha():
            raise ValueError("currency must be a three-letter alphabetic code.")
        object.__setattr__(self, "currency", currency)
        object.__setattr__(
            self,
            "maximum_positions",
            _integer("maximum_positions", self.maximum_positions),
        )
        symbol_weight = _unit_interval(
            "maximum_symbol_weight",
            self.maximum_symbol_weight,
        )
        sector_weight = _unit_interval(
            "maximum_sector_weight",
            self.maximum_sector_weight,
        )
        if symbol_weight == 0.0 or sector_weight == 0.0:
            raise ValueError("Maximum exposure weights must be greater than zero.")
        if sector_weight < symbol_weight:
            raise ValueError(
                "maximum_sector_weight cannot be below maximum_symbol_weight."
            )
        object.__setattr__(self, "maximum_symbol_weight", symbol_weight)
        object.__setattr__(self, "maximum_sector_weight", sector_weight)
        object.__setattr__(
            self,
            "minimum_cash_reserve",
            _unit_interval("minimum_cash_reserve", self.minimum_cash_reserve),
        )
        if self.minimum_cash_reserve == 1.0:
            raise ValueError("minimum_cash_reserve must be below one.")
        object.__setattr__(
            self,
            "cohort_allocation_policy",
            _choice(
                "cohort_allocation_policy",
                self.cohort_allocation_policy,
                ("equal_horizon_sleeves",),
            ),
        )
        if not isinstance(self.allow_fractional_shares, bool):
            raise TypeError("allow_fractional_shares must be boolean.")
        object.__setattr__(
            self,
            "round_lot_size",
            _integer("round_lot_size", self.round_lot_size),
        )
        if self.allow_fractional_shares and self.round_lot_size != 1:
            raise ValueError(
                "round_lot_size must be one when fractional shares are enabled."
            )


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Chronology and fill behavior for the supported daily-candle baseline."""

    signal_availability: SignalAvailability = "after_close"
    entry_policy: EntryPolicy = "next_session_open"
    entry_lag: int = 1
    entry_price_column: str = OPEN
    exit_price_column: str = CLOSE
    valuation_price_column: str = FINAL
    allow_partial_fills: bool = True
    entry_order_ttl_sessions: int = 1
    maximum_exit_delay_sessions: int = 20

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "signal_availability",
            _choice(
                "signal_availability",
                self.signal_availability,
                ("after_close",),
            ),
        )
        object.__setattr__(
            self,
            "entry_policy",
            _choice(
                "entry_policy",
                self.entry_policy,
                ("next_session_open",),
            ),
        )
        lag = _integer("entry_lag", self.entry_lag)
        if lag != 1:
            raise ValueError("The supported next-open baseline requires entry_lag=1.")
        object.__setattr__(self, "entry_lag", lag)
        entry_column = _nonblank("entry_price_column", self.entry_price_column)
        if entry_column != OPEN:
            raise ValueError("The supported entry policy requires the Open column.")
        object.__setattr__(self, "entry_price_column", entry_column)
        exit_column = _nonblank("exit_price_column", self.exit_price_column)
        valuation_column = _nonblank(
            "valuation_price_column",
            self.valuation_price_column,
        )
        allowed_closing_columns = (CLOSE, FINAL)
        if exit_column not in allowed_closing_columns:
            raise ValueError("exit_price_column must be Close or Final.")
        if valuation_column not in allowed_closing_columns:
            raise ValueError("valuation_price_column must be Close or Final.")
        object.__setattr__(self, "exit_price_column", exit_column)
        object.__setattr__(self, "valuation_price_column", valuation_column)
        if not isinstance(self.allow_partial_fills, bool):
            raise TypeError("allow_partial_fills must be boolean.")
        object.__setattr__(
            self,
            "entry_order_ttl_sessions",
            _integer(
                "entry_order_ttl_sessions",
                self.entry_order_ttl_sessions,
            ),
        )
        object.__setattr__(
            self,
            "maximum_exit_delay_sessions",
            _integer(
                "maximum_exit_delay_sessions",
                self.maximum_exit_delay_sessions,
            ),
        )


@dataclass(frozen=True, slots=True)
class LiquidityConfig:
    """Trailing eligibility and execution-capacity constraints."""

    lookback_sessions: int = 20
    minimum_history_sessions: int = 10
    minimum_average_daily_volume: float = 0.0
    minimum_average_daily_value: float = 0.0
    maximum_volume_participation: float = 0.10
    maximum_value_participation: float = 0.10
    minimum_fill_fraction: float = 0.0

    def __post_init__(self) -> None:
        lookback = _integer("lookback_sessions", self.lookback_sessions)
        minimum_history = _integer(
            "minimum_history_sessions",
            self.minimum_history_sessions,
        )
        if minimum_history > lookback:
            raise ValueError(
                "minimum_history_sessions cannot exceed lookback_sessions."
            )
        object.__setattr__(self, "lookback_sessions", lookback)
        object.__setattr__(self, "minimum_history_sessions", minimum_history)
        for name in (
            "minimum_average_daily_volume",
            "minimum_average_daily_value",
        ):
            object.__setattr__(
                self,
                name,
                _finite(name, getattr(self, name), minimum=0.0),
            )
        for name in (
            "maximum_volume_participation",
            "maximum_value_participation",
        ):
            value = _unit_interval(name, getattr(self, name))
            if value == 0.0:
                raise ValueError(f"{name} must be greater than zero.")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "minimum_fill_fraction",
            _unit_interval("minimum_fill_fraction", self.minimum_fill_fraction),
        )


@dataclass(frozen=True, slots=True)
class TransactionCostSchedule:
    """One effective-date interval of explicit execution-cost assumptions.

    The defaults are transparent non-zero research assumptions, not a claim
    about any historical or current Iranian exchange tariff. Production runs
    should supply verified, effective-dated schedules.
    """

    name: str = "generic_assumption_v1"
    effective_from: pd.Timestamp | str = "1900-01-01"
    effective_to: pd.Timestamp | str | None = None
    buy_brokerage_bps: float = 10.0
    sell_brokerage_bps: float = 10.0
    buy_exchange_fee_bps: float = 0.0
    sell_exchange_fee_bps: float = 0.0
    buy_tax_bps: float = 0.0
    sell_tax_bps: float = 50.0
    buy_slippage_bps: float = 10.0
    sell_slippage_bps: float = 10.0
    stop_loss_sell_slippage_bps: float | None = None
    take_profit_sell_slippage_bps: float | None = 0.0
    timeout_sell_slippage_bps: float | None = None
    delayed_exit_sell_slippage_bps: float | None = None
    minimum_brokerage: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _nonblank("name", self.name))
        start = _normalized_date(self.effective_from, "effective_from")
        end = (
            None
            if self.effective_to is None
            else _normalized_date(self.effective_to, "effective_to")
        )
        if end is not None and end < start:
            raise ValueError("effective_to cannot precede effective_from.")
        object.__setattr__(self, "effective_from", start)
        object.__setattr__(self, "effective_to", end)
        for name in (
            "buy_brokerage_bps",
            "sell_brokerage_bps",
            "buy_exchange_fee_bps",
            "sell_exchange_fee_bps",
            "buy_tax_bps",
            "sell_tax_bps",
            "buy_slippage_bps",
            "sell_slippage_bps",
        ):
            object.__setattr__(
                self,
                name,
                _finite(
                    name,
                    getattr(self, name),
                    minimum=0.0,
                    maximum=10_000.0,
                ),
            )
        for name in (
            "stop_loss_sell_slippage_bps",
            "take_profit_sell_slippage_bps",
            "timeout_sell_slippage_bps",
            "delayed_exit_sell_slippage_bps",
        ):
            raw = getattr(self, name)
            if raw is not None:
                value = _finite(name, raw, minimum=0.0, maximum=10_000.0)
                if value >= 10_000.0:
                    raise ValueError(f"{name} must be below 10,000.")
                object.__setattr__(self, name, value)
        if self.buy_slippage_bps >= 10_000.0:
            raise ValueError("buy_slippage_bps must be below 10,000.")
        if self.sell_slippage_bps >= 10_000.0:
            raise ValueError("sell_slippage_bps must be below 10,000.")
        buy_explicit_bps = (
            self.buy_brokerage_bps
            + self.buy_exchange_fee_bps
            + self.buy_tax_bps
        )
        sell_explicit_bps = (
            self.sell_brokerage_bps
            + self.sell_exchange_fee_bps
            + self.sell_tax_bps
        )
        if buy_explicit_bps >= 10_000.0:
            raise ValueError(
                "Aggregate buy brokerage, fees and taxes must be below 10,000 bps."
            )
        if sell_explicit_bps >= 10_000.0:
            raise ValueError(
                "Aggregate sell brokerage, fees and taxes must be below 10,000 bps."
            )
        object.__setattr__(
            self,
            "minimum_brokerage",
            _finite(
                "minimum_brokerage",
                self.minimum_brokerage,
                minimum=0.0,
            ),
        )


@dataclass(frozen=True, slots=True)
class TransactionCostConfig:
    """Non-overlapping, temporally versioned cost schedules."""

    schedules: tuple[TransactionCostSchedule, ...] = field(
        default_factory=lambda: (TransactionCostSchedule(),)
    )
    charge_entry_costs: bool = True
    charge_exit_costs: bool = True

    def __post_init__(self) -> None:
        schedules = tuple(self.schedules)
        if not schedules or any(
            not isinstance(value, TransactionCostSchedule) for value in schedules
        ):
            raise ValueError("schedules must contain TransactionCostSchedule values.")
        starts = tuple(value.effective_from for value in schedules)
        if starts != tuple(sorted(set(starts))):
            raise ValueError(
                "Cost schedules must have unique increasing effective_from dates."
            )
        names = tuple(value.name for value in schedules)
        if len(names) != len(set(names)):
            raise ValueError("Cost schedule names must be unique.")
        for previous, current in zip(schedules, schedules[1:], strict=False):
            if previous.effective_to is None:
                raise ValueError("Only the final cost schedule may be open-ended.")
            if previous.effective_to >= current.effective_from:
                raise ValueError("Cost schedules cannot overlap.")
        for name in ("charge_entry_costs", "charge_exit_costs"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        if not self.charge_entry_costs and not self.charge_exit_costs:
            raise ValueError("At least one transaction-cost side must be charged.")
        object.__setattr__(self, "schedules", schedules)


@dataclass(frozen=True, slots=True)
class TradingConstraintConfig:
    """Conservative handling of unavailable and structurally ambiguous trades."""

    require_explicit_tradability: bool = True
    enforce_price_limits: bool = True
    locked_limit_fill_policy: LockedLimitFillPolicy = "no_fill"
    corporate_action_policy: CorporateActionPolicy = "reject_unadjusted"
    execution_metadata_policy: ExecutionMetadataPolicy = "require_explicit"
    delay_unfilled_exits: bool = True

    def __post_init__(self) -> None:
        for name in (
            "require_explicit_tradability",
            "enforce_price_limits",
            "delay_unfilled_exits",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        object.__setattr__(
            self,
            "locked_limit_fill_policy",
            _choice(
                "locked_limit_fill_policy",
                self.locked_limit_fill_policy,
                ("no_fill",),
            ),
        )
        object.__setattr__(
            self,
            "corporate_action_policy",
            _choice(
                "corporate_action_policy",
                self.corporate_action_policy,
                ("reject_unadjusted", "unavailable"),
            ),
        )
        object.__setattr__(
            self,
            "execution_metadata_policy",
            _choice(
                "execution_metadata_policy",
                self.execution_metadata_policy,
                ("require_explicit", "observed_ohlcv_proxy"),
            ),
        )
        if self.execution_metadata_policy == "observed_ohlcv_proxy":
            if self.corporate_action_policy != "unavailable":
                raise ValueError(
                    "observed_ohlcv_proxy requires corporate_action_policy='unavailable'."
                )
            if self.require_explicit_tradability:
                raise ValueError(
                    "observed_ohlcv_proxy requires require_explicit_tradability=False."
                )
        if not self.delay_unfilled_exits:
            raise ValueError(
                "The fixed-horizon baseline requires delayed unfilled exits."
            )


@dataclass(frozen=True, slots=True)
class ExitPolicyConfig:
    """Fixed-horizon baseline with independently optional exit overlays."""

    policy: ExitPolicy = "fixed_horizon"
    exit_timing: ExitTiming = "holding_period_close"
    count_tradable_sessions_only: bool = True
    trigger_price_column: str = FINAL
    barrier_price_policy: BarrierPricePolicy = "daily_high_low"
    same_candle_barrier_policy: SameCandleBarrierPolicy = "stop_first"
    profit_target_return: float | None = None
    stop_loss_return: float | None = None
    trailing_stop_drawdown: float | None = None
    maximum_holding_sessions: int | None = None
    rank_replacement_max_rank: int | None = None
    rank_replacement_requires_candidate: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "policy",
            _choice("policy", self.policy, ("fixed_horizon",)),
        )
        object.__setattr__(
            self,
            "exit_timing",
            _choice(
                "exit_timing",
                self.exit_timing,
                ("holding_period_close",),
            ),
        )
        if not isinstance(self.count_tradable_sessions_only, bool):
            raise TypeError("count_tradable_sessions_only must be boolean.")
        if not self.count_tradable_sessions_only:
            raise ValueError("Fixed-horizon exits must count tradable sessions only.")
        trigger_column = _nonblank(
            "trigger_price_column",
            self.trigger_price_column,
        )
        if trigger_column not in (CLOSE, FINAL):
            raise ValueError("trigger_price_column must be Close or Final.")
        object.__setattr__(self, "trigger_price_column", trigger_column)
        object.__setattr__(
            self,
            "barrier_price_policy",
            _choice(
                "barrier_price_policy",
                self.barrier_price_policy,
                ("daily_high_low",),
            ),
        )
        object.__setattr__(
            self,
            "same_candle_barrier_policy",
            _choice(
                "same_candle_barrier_policy",
                self.same_candle_barrier_policy,
                ("stop_first",),
            ),
        )
        for name in (
            "profit_target_return",
            "stop_loss_return",
            "trailing_stop_drawdown",
        ):
            raw = getattr(self, name)
            if raw is None:
                continue
            maximum = None if name == "profit_target_return" else 1.0
            value = _finite(
                name,
                raw,
                minimum=0.0,
                maximum=maximum,
                minimum_inclusive=False,
            )
            object.__setattr__(self, name, value)
        for name in ("maximum_holding_sessions", "rank_replacement_max_rank"):
            raw = getattr(self, name)
            if raw is not None:
                object.__setattr__(self, name, _integer(name, raw))
        if not isinstance(self.rank_replacement_requires_candidate, bool):
            raise TypeError("rank_replacement_requires_candidate must be boolean.")
        if (
            self.rank_replacement_max_rank is None
            and not self.rank_replacement_requires_candidate
        ):
            raise ValueError(
                "rank_replacement_requires_candidate is only meaningful when rank "
                "replacement is enabled."
            )

    @property
    def allow_early_exit(self) -> bool:
        """Return whether any optional overlay can exit before the horizon."""
        return any(
            value is not None
            for value in (
                self.profit_target_return,
                self.stop_loss_return,
                self.trailing_stop_drawdown,
                self.maximum_holding_sessions,
                self.rank_replacement_max_rank,
            )
        )

    @property
    def enabled_policies(self) -> tuple[str, ...]:
        """Return deterministic policy names represented by this configuration."""
        names = ["fixed_horizon"]
        for name, value in (
            ("profit_target", self.profit_target_return),
            ("stop_loss", self.stop_loss_return),
            ("trailing_stop", self.trailing_stop_drawdown),
            ("maximum_holding", self.maximum_holding_sessions),
            ("rank_replacement", self.rank_replacement_max_rank),
        ):
            if value is not None:
                names.append(name)
        return tuple(names)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Benchmark construction and valuation policy."""

    kind: BenchmarkKind = "equal_weight_universe"
    price_column: str = FINAL
    rebalance_daily: bool = True
    include_transaction_costs: bool = False
    base_value: float = 1.0
    membership_lag_sessions: int = 1
    minimum_constituents: int = 1
    missing_price_policy: BenchmarkMissingPricePolicy = "carry_last_price"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "kind",
            _choice(
                "kind",
                self.kind,
                ("equal_weight_universe", "explicit_artifact"),
            ),
        )
        price_column = _nonblank("price_column", self.price_column)
        if price_column not in (CLOSE, FINAL):
            raise ValueError("Benchmark price_column must be Close or Final.")
        object.__setattr__(self, "price_column", price_column)
        for name in ("rebalance_daily", "include_transaction_costs"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        if self.kind == "equal_weight_universe" and not self.rebalance_daily:
            raise ValueError("The initial equal-weight benchmark must rebalance daily.")
        if self.include_transaction_costs:
            raise ValueError("Benchmark transaction costs are not implemented yet.")
        object.__setattr__(
            self,
            "base_value",
            _finite(
                "base_value",
                self.base_value,
                minimum=0.0,
                minimum_inclusive=False,
            ),
        )
        lag = _integer("membership_lag_sessions", self.membership_lag_sessions)
        if lag != 1:
            raise ValueError(
                "Point-in-time benchmark membership requires a one-session lag."
            )
        object.__setattr__(self, "membership_lag_sessions", lag)
        object.__setattr__(
            self,
            "minimum_constituents",
            _integer("minimum_constituents", self.minimum_constituents),
        )
        object.__setattr__(
            self,
            "missing_price_policy",
            _choice(
                "missing_price_policy",
                self.missing_price_policy,
                ("carry_last_price",),
            ),
        )


@dataclass(frozen=True, slots=True)
class BacktestMetricsConfig:
    """Portfolio metric and diagnostic computation policy."""

    annualization_policy: AnnualizationPolicy = "observed_calendar"
    minimum_sessions: int = 20
    annual_risk_free_rate: float = 0.0
    include_regime_diagnostics: bool = True
    include_sector_diagnostics: bool = True
    regime_column: str = "MarketRegime"
    sector_column: str = "Sector"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "annualization_policy",
            _choice(
                "annualization_policy",
                self.annualization_policy,
                ("observed_calendar",),
            ),
        )
        object.__setattr__(
            self,
            "minimum_sessions",
            _integer("minimum_sessions", self.minimum_sessions, minimum=2),
        )
        object.__setattr__(
            self,
            "annual_risk_free_rate",
            _finite(
                "annual_risk_free_rate",
                self.annual_risk_free_rate,
                minimum=-1.0,
            ),
        )
        for name in (
            "include_regime_diagnostics",
            "include_sector_diagnostics",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        regime = _nonblank("regime_column", self.regime_column)
        sector = _nonblank("sector_column", self.sector_column)
        if regime == sector:
            raise ValueError("regime_column and sector_column must differ.")
        object.__setattr__(self, "regime_column", regime)
        object.__setattr__(self, "sector_column", sector)


@dataclass(frozen=True, slots=True)
class BacktestAcceptanceConfig:
    """Independent realized-strategy acceptance thresholds.

    These research defaults are intentionally explicit and should be reviewed
    before a production promotion decision.  The gate records evidence; it does
    not suppress publication of a failed backtest.
    """

    minimum_closed_trades: int = 30
    minimum_total_return: float = 0.0
    minimum_excess_return: float = 0.0
    minimum_sharpe_ratio: float = 0.0
    maximum_drawdown: float = 0.25
    minimum_profit_factor: float = 1.0
    minimum_order_fill_rate: float = 0.80
    maximum_total_cost_drag: float = 0.10
    maximum_unresolved_positions: int = 0
    allow_observed_ohlcv_proxy: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "minimum_closed_trades",
            _integer("minimum_closed_trades", self.minimum_closed_trades),
        )
        object.__setattr__(
            self,
            "maximum_unresolved_positions",
            _integer(
                "maximum_unresolved_positions",
                self.maximum_unresolved_positions,
                allow_zero=True,
            ),
        )
        for name in (
            "minimum_total_return",
            "minimum_excess_return",
            "minimum_sharpe_ratio",
        ):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        object.__setattr__(
            self,
            "maximum_drawdown",
            _unit_interval("maximum_drawdown", self.maximum_drawdown),
        )
        object.__setattr__(
            self,
            "minimum_profit_factor",
            _finite(
                "minimum_profit_factor",
                self.minimum_profit_factor,
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "minimum_order_fill_rate",
            _unit_interval("minimum_order_fill_rate", self.minimum_order_fill_rate),
        )
        object.__setattr__(
            self,
            "maximum_total_cost_drag",
            _unit_interval("maximum_total_cost_drag", self.maximum_total_cost_drag),
        )
        if not isinstance(self.allow_observed_ohlcv_proxy, bool):
            raise TypeError("allow_observed_ohlcv_proxy must be boolean.")


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Complete configuration for horizon-specific held-out backtests."""

    horizons: tuple[int, ...] = FORECAST_HORIZONS
    partition: PredictionPartition = PredictionPartition.TEST
    strategy_name: str = "stage_a_b_top3"
    signal: SignalPolicyConfig = field(default_factory=SignalPolicyConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    liquidity: LiquidityConfig = field(default_factory=LiquidityConfig)
    transaction_costs: TransactionCostConfig = field(
        default_factory=TransactionCostConfig
    )
    constraints: TradingConstraintConfig = field(
        default_factory=TradingConstraintConfig
    )
    exit_policy: ExitPolicyConfig = field(default_factory=ExitPolicyConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    metrics: BacktestMetricsConfig = field(default_factory=BacktestMetricsConfig)
    acceptance: BacktestAcceptanceConfig = field(
        default_factory=BacktestAcceptanceConfig
    )
    error_policy: BacktestErrorPolicy = "raise"
    schema_version: str = "1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "horizons", _positive_horizons(self.horizons))
        try:
            partition = PredictionPartition(self.partition)
        except (TypeError, ValueError) as error:
            raise ValueError("partition is unsupported.") from error
        if partition is not PredictionPartition.TEST:
            raise ValueError(
                "The production backtest baseline accepts test OOF predictions only."
            )
        object.__setattr__(self, "partition", partition)
        strategy = _nonblank("strategy_name", self.strategy_name)
        if any(
            not (character.isalnum() or character in "._-") for character in strategy
        ):
            raise ValueError(
                "strategy_name may contain only letters, digits, '.', '_' and '-'."
            )
        object.__setattr__(self, "strategy_name", strategy)
        nested = (
            ("signal", self.signal, SignalPolicyConfig),
            ("portfolio", self.portfolio, PortfolioConfig),
            ("execution", self.execution, ExecutionConfig),
            ("liquidity", self.liquidity, LiquidityConfig),
            ("transaction_costs", self.transaction_costs, TransactionCostConfig),
            ("constraints", self.constraints, TradingConstraintConfig),
            ("exit_policy", self.exit_policy, ExitPolicyConfig),
            ("benchmark", self.benchmark, BenchmarkConfig),
            ("metrics", self.metrics, BacktestMetricsConfig),
            ("acceptance", self.acceptance, BacktestAcceptanceConfig),
        )
        for name, value, expected_type in nested:
            if not isinstance(value, expected_type):
                raise TypeError(f"{name} has an invalid configuration type.")
        if self.portfolio.maximum_positions < self.signal.selection_count:
            raise ValueError(
                "maximum_positions cannot be below signal selection_count."
            )
        if self.constraints.execution_metadata_policy == "observed_ohlcv_proxy":
            if self.portfolio.maximum_sector_weight != 1.0:
                raise ValueError(
                    "observed_ohlcv_proxy requires maximum_sector_weight=1.0 because "
                    "sector metadata is unavailable."
                )
            if self.metrics.include_sector_diagnostics:
                raise ValueError(
                    "observed_ohlcv_proxy requires include_sector_diagnostics=False."
                )
        maximum_time = self.signal.maximum_median_time_to_peak
        if maximum_time is not None and maximum_time > max(self.horizons):
            raise ValueError(
                "maximum_median_time_to_peak cannot exceed the largest horizon."
            )
        if self.error_policy not in ("raise", "collect"):
            raise ValueError("error_policy must be 'raise' or 'collect'.")
        object.__setattr__(
            self,
            "schema_version",
            _nonblank("schema_version", self.schema_version),
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        **overrides: Any,
    ) -> BacktestConfig:
        """Derive horizons and selection sizes from application settings."""
        if not isinstance(settings, Settings):
            raise TypeError("settings must be Settings.")
        if "horizons" in overrides:
            raise TypeError("horizons cannot be overridden when using from_settings().")
        signal = overrides.pop(
            "signal",
            SignalPolicyConfig(
                candidate_count=settings.top_k,
                selection_count=settings.buy_k,
            ),
        )
        portfolio = overrides.pop(
            "portfolio",
            PortfolioConfig(
                maximum_positions=settings.buy_k * max(settings.forecast_horizons),
            ),
        )
        execution = overrides.pop(
            "execution",
            ExecutionConfig(
                entry_order_ttl_sessions=20,
                maximum_exit_delay_sessions=20,
            ),
        )
        exit_policy = overrides.pop(
            "exit_policy",
            ExitPolicyConfig(
                trigger_price_column=CLOSE,
                profit_target_return=0.10,
                stop_loss_return=0.03,
                barrier_price_policy="daily_high_low",
                same_candle_barrier_policy="stop_first",
            ),
        )
        return cls(
            horizons=settings.forecast_horizons,
            signal=signal,
            portfolio=portfolio,
            execution=execution,
            exit_policy=exit_policy,
            **overrides,
        )


__all__ = [
    "AnnualizationPolicy",
    "BacktestConfig",
    "BacktestAcceptanceConfig",
    "BacktestErrorPolicy",
    "BarrierPricePolicy",
    "BacktestMetricsConfig",
    "BenchmarkConfig",
    "BenchmarkKind",
    "BenchmarkMissingPricePolicy",
    "CohortAllocationPolicy",
    "CorporateActionPolicy",
    "EntryPolicy",
    "ExecutionMetadataPolicy",
    "ExecutionConfig",
    "ExitPolicy",
    "ExitPolicyConfig",
    "ExitTiming",
    "LiquidityConfig",
    "LockedLimitFillPolicy",
    "OOFOverlapPolicy",
    "PortfolioConfig",
    "SignalAvailability",
    "SameCandleBarrierPolicy",
    "SignalPolicyConfig",
    "TradingConstraintConfig",
    "TransactionCostConfig",
    "TransactionCostSchedule",
]
