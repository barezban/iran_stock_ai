"""Point-in-time-safe, event-driven corporate-action adjustment."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Literal, cast

import pandas as pd

from config.constants import CLOSE, DATE_COLUMN, FINAL, HIGH, LOW, OPEN, VALUE, VOLUME
from src.core.stock_data import StockData

from .base import StockDataPreprocessor
from .exceptions import CorporateActionError


ActionType = Literal[
    "split",
    "capital_increase",
    "cash_dividend",
    "rights_issue",
    "other",
]
ACTION_TYPES: frozenset[str] = frozenset(
    {"split", "capital_increase", "cash_dividend", "rights_issue", "other"}
)
CORPORATE_ACTION_REPORT_ATTR = "iran_stock_ai.corporate_action_report"
PRICE_ADJUSTMENT_FACTOR = "PriceAdjustmentFactor"
VOLUME_ADJUSTMENT_FACTOR = "VolumeAdjustmentFactor"
VALUE_ADJUSTMENT_FACTOR = "ValueAdjustmentFactor"


def _normalize_date(value: pd.Timestamp | str, field_name: str) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a valid date.") from error
    if pd.isna(timestamp):
        raise ValueError(f"{field_name} cannot be missing.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp.normalize()


def _normalize_symbol(symbol: str) -> str:
    return unicodedata.normalize("NFC", symbol).strip().casefold()


@dataclass(frozen=True, slots=True)
class CorporateAction:
    """One externally supplied, auditable adjustment event."""

    action_id: str
    symbol: str
    action_type: ActionType
    announced_at: pd.Timestamp | str
    effective_date: pd.Timestamp | str
    price_factor: float
    volume_factor: float = 1.0
    value_factor: float = 1.0

    def __post_init__(self) -> None:
        action_id = self.action_id.strip()
        symbol = unicodedata.normalize("NFC", self.symbol).strip()
        if not action_id:
            raise ValueError("action_id cannot be blank.")
        if not symbol:
            raise ValueError("Corporate-action symbol cannot be blank.")
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"Unknown corporate action type: {self.action_type!r}.")
        announced_at = _normalize_date(self.announced_at, "announced_at")
        effective_date = _normalize_date(self.effective_date, "effective_date")
        if announced_at > effective_date:
            raise ValueError("announced_at cannot be after effective_date.")
        factors = (self.price_factor, self.volume_factor, self.value_factor)
        if any(not math.isfinite(factor) or factor <= 0 for factor in factors):
            raise ValueError("Corporate-action factors must be finite and positive.")
        object.__setattr__(self, "action_id", action_id)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "announced_at", announced_at)
        object.__setattr__(self, "effective_date", effective_date)
        object.__setattr__(self, "price_factor", float(self.price_factor))
        object.__setattr__(self, "volume_factor", float(self.volume_factor))
        object.__setattr__(self, "value_factor", float(self.value_factor))


@dataclass(frozen=True, slots=True)
class CorporateActionConfig:
    """Adjustment events and the point-in-time knowledge cutoff."""

    actions: tuple[CorporateAction, ...] = ()
    as_of_date: pd.Timestamp | str | None = None
    strict_symbol_match: bool = True

    def __post_init__(self) -> None:
        actions = tuple(self.actions)
        if len({action.action_id for action in actions}) != len(actions):
            raise ValueError("Corporate-action IDs must be unique.")
        if actions and self.as_of_date is None:
            raise ValueError(
                "as_of_date is required when corporate actions are configured."
            )
        cutoff = (
            _normalize_date(self.as_of_date, "as_of_date")
            if self.as_of_date is not None
            else None
        )
        object.__setattr__(
            self,
            "actions",
            tuple(
                sorted(
                    actions,
                    key=lambda action: (
                        action.effective_date,
                        action.announced_at,
                        action.action_id,
                    ),
                )
            ),
        )
        object.__setattr__(self, "as_of_date", cutoff)


@dataclass(frozen=True, slots=True)
class CorporateActionReport:
    """Audit summary attached to an adjusted stock frame."""

    symbol: str | None
    as_of_date: pd.Timestamp | None
    applied_action_ids: tuple[str, ...]
    ignored_action_ids: tuple[str, ...]
    adjusted_rows: int


class CorporateActionAdjuster(StockDataPreprocessor):
    """Backward-adjust prices and quantities using known external events."""

    def __init__(self, config: CorporateActionConfig | None = None) -> None:
        self.config = config or CorporateActionConfig()
        super().__init__(
            name="corporate_action_adjuster",
            cache_config={
                "actions": self.config.actions,
                "as_of_date": self.config.as_of_date,
                "strict_symbol_match": self.config.strict_symbol_match,
            },
        )

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self._adjust(frame, symbol=None)

    def transform_frame_for_stock(
        self,
        frame: pd.DataFrame,
        stock: StockData,
    ) -> pd.DataFrame:
        return self._adjust(frame, symbol=stock.symbol)

    def _adjust(self, frame: pd.DataFrame, *, symbol: str | None) -> pd.DataFrame:
        if not self.config.actions:
            return frame
        factor_columns = (
            PRICE_ADJUSTMENT_FACTOR,
            VOLUME_ADJUSTMENT_FACTOR,
            VALUE_ADJUSTMENT_FACTOR,
        )
        existing = [column for column in factor_columns if column in frame]
        if existing:
            raise CorporateActionError(
                f"Corporate-action adjustment is not idempotent; factor columns "
                f"already exist: {existing}."
            )
        if symbol is None and self.config.strict_symbol_match:
            raise CorporateActionError(
                "Strict symbol matching requires a StockData input."
            )

        normalized_symbol = _normalize_symbol(symbol) if symbol is not None else None
        matching: list[CorporateAction] = []
        mismatched: list[str] = []
        for action in self.config.actions:
            if normalized_symbol is not None and _normalize_symbol(action.symbol) != normalized_symbol:
                mismatched.append(action.action_id)
            else:
                matching.append(action)
        if mismatched and self.config.strict_symbol_match:
            raise CorporateActionError(
                f"Corporate actions do not match symbol {symbol!r}: {mismatched}."
            )

        configured_cutoff = self.config.as_of_date
        if configured_cutoff is None:  # Defensive guard; config rejects this state.
            raise CorporateActionError(
                "Corporate-action adjustment requires an as_of_date."
            )
        cutoff = cast(pd.Timestamp, configured_cutoff)
        applied = [
            action
            for action in matching
            if cast(pd.Timestamp, action.announced_at) <= cutoff
            and cast(pd.Timestamp, action.effective_date) <= cutoff
        ]
        applied_ids = {action.action_id for action in applied}
        ignored_ids = tuple(
            action.action_id
            for action in self.config.actions
            if action.action_id not in applied_ids
        )

        result = frame.copy()
        dates = pd.to_datetime(result[DATE_COLUMN], errors="raise")
        price_factors = pd.Series(1.0, index=result.index)
        volume_factors = pd.Series(1.0, index=result.index)
        value_factors = pd.Series(1.0, index=result.index)
        for action in applied:
            prior_rows = dates < cast(pd.Timestamp, action.effective_date)
            price_factors.loc[prior_rows] *= action.price_factor
            volume_factors.loc[prior_rows] *= action.volume_factor
            value_factors.loc[prior_rows] *= action.value_factor

        for column in (OPEN, HIGH, LOW, CLOSE, FINAL):
            result[column] = result[column].astype(float) * price_factors
        result[VOLUME] = result[VOLUME].astype(float) * volume_factors
        result[VALUE] = result[VALUE].astype(float) * value_factors
        result[PRICE_ADJUSTMENT_FACTOR] = price_factors
        result[VOLUME_ADJUSTMENT_FACTOR] = volume_factors
        result[VALUE_ADJUSTMENT_FACTOR] = value_factors
        result.attrs[CORPORATE_ACTION_REPORT_ATTR] = CorporateActionReport(
            symbol=symbol,
            as_of_date=cutoff,
            applied_action_ids=tuple(action.action_id for action in applied),
            ignored_action_ids=ignored_ids,
            adjusted_rows=int(
                (
                    (price_factors != 1.0)
                    | (volume_factors != 1.0)
                    | (value_factors != 1.0)
                ).sum()
            ),
        )
        return result
