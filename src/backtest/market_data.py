"""Checksum-verified processed market-data assembly for portfolio backtests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

import numpy as np
import pandas as pd

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    LOW,
    OPEN,
    SYMBOL_COLUMN,
    VALUE,
    VOLUME,
)
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.preprocessing import (
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    ProcessedDataReader,
)

from .calendar import TradingSessionCalendar
from .configuration import BacktestConfig
from .contracts import BacktestInputBundle, BacktestKey


SESSION_NUMBER = "SessionNumber"
IS_TRADABLE = "IsTradable"
IS_SUSPENDED = "IsSuspended"
LOWER_PRICE_LIMIT = "LowerPriceLimit"
UPPER_PRICE_LIMIT = "UpperPriceLimit"
IS_PRICE_ADJUSTED = "IsPriceAdjusted"
HAS_CORPORATE_ACTION = "HasCorporateAction"
SECTOR = "Sector"
UNAVAILABLE_SECTOR = "UNAVAILABLE"
MARKET_PRICE_COLUMNS = (OPEN, HIGH, LOW, CLOSE, FINAL)
MARKET_ACTIVITY_COLUMNS = (VOLUME, VALUE)
MARKET_LIMIT_COLUMNS = (LOWER_PRICE_LIMIT, UPPER_PRICE_LIMIT)
MARKET_STATUS_COLUMNS = (
    IS_TRADABLE,
    IS_SUSPENDED,
    IS_PRICE_ADJUSTED,
    HAS_CORPORATE_ACTION,
)
MARKET_SOURCE_COLUMNS = (
    *MARKET_PRICE_COLUMNS,
    *MARKET_ACTIVITY_COLUMNS,
    *MARKET_STATUS_COLUMNS,
    *MARKET_LIMIT_COLUMNS,
    SECTOR,
)
MARKET_PANEL_COLUMNS = (
    DATE_COLUMN,
    SYMBOL_COLUMN,
    SESSION_NUMBER,
    *MARKET_SOURCE_COLUMNS,
    IS_OBSERVED,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
)


class _ProcessedReader(Protocol):
    def read(self, reference: ArtifactReference) -> object: ...


@dataclass(frozen=True, slots=True)
class SymbolMarketCoverage:
    """Execution-data coverage and source lineage for one symbol."""

    symbol: str
    reference: ArtifactReference
    listing_date: pd.Timestamp | str
    source_end_date: pd.Timestamp | str
    calendar_sessions: int
    observed_sessions: int
    pre_listing_sessions: int
    missing_observations: int
    tradable_observations: int
    suspended_observations: int
    corporate_action_observations: int
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be a non-blank string.")
        symbol = self.symbol.strip()
        reference = self.reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.PROCESSED
            or reference.name != symbol
        ):
            raise ArtifactContractError(
                "reference must identify the matching processed symbol."
            )
        listing = _normalized_date(self.listing_date, "listing_date")
        end = _normalized_date(self.source_end_date, "source_end_date")
        if listing > end:
            raise ValueError("listing_date cannot follow source_end_date.")
        counts = {
            name: getattr(self, name)
            for name in (
                "calendar_sessions",
                "observed_sessions",
                "pre_listing_sessions",
                "missing_observations",
                "tradable_observations",
                "suspended_observations",
                "corporate_action_observations",
            )
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        ):
            raise ValueError("Market coverage counts must be non-negative integers.")
        if self.calendar_sessions <= 0 or self.observed_sessions <= 0:
            raise ValueError("Calendar and observed session counts must be positive.")
        if (
            self.observed_sessions
            + self.pre_listing_sessions
            + self.missing_observations
            != self.calendar_sessions
        ):
            raise ValueError("Market coverage counts do not reconcile.")
        if any(
            value > self.observed_sessions
            for value in (
                self.tradable_observations,
                self.suspended_observations,
                self.corporate_action_observations,
            )
        ):
            raise ValueError("Execution counts cannot exceed observed sessions.")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "listing_date", listing)
        object.__setattr__(self, "source_end_date", end)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "symbol": symbol,
                    "reference": reference.artifact_id,
                    "listing": listing,
                    "end": end,
                    "counts": counts,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class MarketDataReport:
    """DataFrame-free audit of one complete aligned market panel."""

    key: BacktestKey
    calendar: TradingSessionCalendar
    coverage: tuple[SymbolMarketCoverage, ...]
    rows: int
    output_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if not isinstance(self.calendar, TradingSessionCalendar):
            raise TypeError("calendar must be TradingSessionCalendar.")
        coverage = tuple(self.coverage)
        if not coverage or any(
            not isinstance(value, SymbolMarketCoverage) for value in coverage
        ):
            raise ValueError("coverage cannot be empty.")
        coverage = tuple(sorted(coverage, key=lambda value: value.symbol))
        symbols = tuple(value.symbol for value in coverage)
        if len(symbols) != len(set(symbols)):
            raise ValueError("coverage cannot repeat symbols.")
        expected_rows = len(self.calendar.sessions) * len(coverage)
        if (
            not isinstance(self.rows, int)
            or isinstance(self.rows, bool)
            or self.rows != expected_rows
        ):
            raise ValueError("rows must equal sessions multiplied by symbols.")
        output = _sha256(self.output_fingerprint, "output_fingerprint")
        object.__setattr__(self, "coverage", coverage)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "calendar": self.calendar.data_fingerprint,
                    "coverage": tuple(value.data_fingerprint for value in coverage),
                    "rows": self.rows,
                    "output": output,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BacktestMarketPanel:
    """Canonical session-aligned market data with complete source lineage."""

    key: BacktestKey
    values: pd.DataFrame
    calendar: TradingSessionCalendar
    source_references: Mapping[str, ArtifactReference]
    report: MarketDataReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if not isinstance(self.calendar, TradingSessionCalendar):
            raise TypeError("calendar must be TradingSessionCalendar.")
        references = dict(self.source_references)
        if not references or any(
            not isinstance(symbol, str)
            or not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.PROCESSED
            or reference.name != symbol
            for symbol, reference in references.items()
        ):
            raise ArtifactContractError("source_references are invalid.")
        references = dict(sorted(references.items()))
        if (
            not isinstance(self.report, MarketDataReport)
            or self.report.key != self.key
            or self.report.calendar != self.calendar
            or tuple(references)
            != tuple(value.symbol for value in self.report.coverage)
        ):
            raise ValueError("report differs from market-panel lineage.")
        frame = _validated_market_panel(self.values, self.calendar, tuple(references))
        if (
            len(frame) != self.report.rows
            or fingerprint(frame) != self.report.output_fingerprint
        ):
            raise DataValidationError("Market values differ from the input report.")
        object.__setattr__(self, "values", frame)
        object.__setattr__(self, "source_references", MappingProxyType(references))
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "calendar": self.calendar.data_fingerprint,
                    "sources": tuple(
                        reference.artifact_id for reference in references.values()
                    ),
                    "report": self.report.data_fingerprint,
                    "values": self.report.output_fingerprint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BacktestMarketLookup:
    """Pre-indexed read-only views used by the chronological simulator.

    Construct this once per simulation.  ``by_identity`` serves constant-time
    ``(Date, Symbol)`` observations, while ``by_symbol`` avoids rebuilding and
    filtering a symbol's complete history in exit-policy code.
    """

    panel: BacktestMarketPanel
    by_identity: pd.DataFrame = field(init=False, repr=False)
    by_symbol: Mapping[str, pd.DataFrame] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.panel, BacktestMarketPanel):
            raise TypeError("panel must be BacktestMarketPanel.")
        identity = self.panel.values.set_index(
            [DATE_COLUMN, SYMBOL_COLUMN], drop=False
        ).sort_index(kind="stable")
        histories = {
            str(symbol): group.set_index(DATE_COLUMN, drop=False).sort_index(
                kind="stable"
            )
            for symbol, group in self.panel.values.groupby(
                SYMBOL_COLUMN, sort=False, observed=True
            )
        }
        if tuple(sorted(histories)) != tuple(self.panel.source_references):
            raise DataValidationError("Market lookup does not cover the full universe.")
        object.__setattr__(self, "by_identity", identity)
        object.__setattr__(self, "by_symbol", MappingProxyType(histories))

    def row(self, date: pd.Timestamp | str, symbol: str) -> pd.Series:
        """Return one uniquely indexed market observation."""
        key = (pd.Timestamp(date).normalize(), symbol)
        try:
            row = self.by_identity.loc[key]
        except KeyError as exc:
            raise DataValidationError(
                f"Market observation is missing for {key[0].date()}/{symbol}."
            ) from exc
        if not isinstance(row, pd.Series):
            raise DataValidationError("Market observation identity is not unique.")
        return row

    def history(
        self,
        symbol: str,
        *,
        start: pd.Timestamp | str | None = None,
        end: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Return the already indexed history slice for one symbol."""
        try:
            values = self.by_symbol[symbol]
        except KeyError as exc:
            raise DataValidationError(f"Unknown market symbol {symbol!r}.") from exc
        if start is None and end is None:
            return values
        lower = values.index.min() if start is None else pd.Timestamp(start).normalize()
        upper = values.index.max() if end is None else pd.Timestamp(end).normalize()
        return values.loc[lower:upper]


class BacktestMarketDataReader:
    """Read every explicit processed artifact and construct a full market panel."""

    def __init__(
        self,
        calendar: TradingSessionCalendar,
        config: BacktestConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        processed_reader: _ProcessedReader | None = None,
    ) -> None:
        if not isinstance(calendar, TradingSessionCalendar):
            raise TypeError("calendar must be TradingSessionCalendar.")
        self.calendar = calendar
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.processed_reader = processed_reader or ProcessedDataReader(paths)
        if not callable(getattr(self.processed_reader, "read", None)):
            raise TypeError("processed_reader must provide read().")

    def read(self, inputs: BacktestInputBundle) -> BacktestMarketPanel:
        """Load, validate, align, and audit the complete referenced universe."""
        self._validate_inputs(inputs)
        frames: list[pd.DataFrame] = []
        coverage: list[SymbolMarketCoverage] = []
        for symbol, reference in inputs.processed_market_references.items():
            loaded = self.processed_reader.read(reference)
            if (
                getattr(loaded, "reference", None) != reference
                or getattr(loaded, "symbol", None) != symbol
            ):
                raise ArtifactContractError(
                    "Processed reader returned a different artifact generation."
                )
            source = getattr(loaded, "dataframe", None)
            if not isinstance(source, pd.DataFrame):
                raise ArtifactContractError(
                    "Processed reader returned an invalid market frame."
                )
            validated = self._validate_source(source, symbol)
            aligned, symbol_coverage = self._align(validated, symbol, reference)
            frames.append(aligned)
            coverage.append(symbol_coverage)

        values = pd.concat(frames, ignore_index=True, copy=False).sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        values = _validated_market_panel(
            values,
            self.calendar,
            tuple(inputs.processed_market_references),
        )
        output_fingerprint = fingerprint(values)
        report = MarketDataReport(
            key=inputs.key,
            calendar=self.calendar,
            coverage=tuple(coverage),
            rows=len(values),
            output_fingerprint=output_fingerprint,
        )
        return BacktestMarketPanel(
            key=inputs.key,
            values=values,
            calendar=self.calendar,
            source_references=inputs.processed_market_references,
            report=report,
        )

    def _validate_inputs(self, inputs: BacktestInputBundle) -> None:
        if not isinstance(inputs, BacktestInputBundle):
            raise TypeError("inputs must be BacktestInputBundle.")
        if inputs.configuration_fingerprint != configuration_fingerprint(self.config):
            raise ArtifactContractError(
                "Backtest input configuration differs from the market reader."
            )
        if (
            inputs.key.horizon not in self.config.horizons
            or inputs.key.partition is not self.config.partition
            or inputs.key.strategy_name != self.config.strategy_name
        ):
            raise ArtifactContractError(
                "Backtest key differs from the configured market slice."
            )

    def _validate_source(self, value: pd.DataFrame, symbol: str) -> pd.DataFrame:
        frame = value.copy(deep=True)
        frame.attrs = {}
        missing = [column for column in MARKET_SOURCE_COLUMNS if column not in frame]
        if missing:
            if self.config.constraints.execution_metadata_policy == "require_explicit":
                raise DataValidationError(
                    f"Processed market data for {symbol!r} lacks execution fields: {missing}."
                )
            execution_columns = {
                *MARKET_STATUS_COLUMNS,
                *MARKET_LIMIT_COLUMNS,
                SECTOR,
            }
            present = execution_columns.intersection(frame.columns)
            if present:
                raise DataValidationError(
                    f"Processed market data for {symbol!r} contains partial execution "
                    f"metadata and cannot use observed_ohlcv_proxy: {sorted(present)}."
                )
            frame = self._derive_observed_ohlcv_proxy(frame)
        dates = frame[DATE_COLUMN]
        if (
            not pd.api.types.is_datetime64_any_dtype(dates.dtype)
            or dates.isna().any()
            or getattr(dates.dt, "tz", None) is not None
            or not dates.eq(dates.dt.normalize()).all()
            or dates.duplicated().any()
            or not dates.is_monotonic_increasing
        ):
            raise DataValidationError(
                f"Processed market dates for {symbol!r} are invalid."
            )
        outside = dates.loc[~dates.isin(self.calendar.index)]
        if not outside.empty:
            examples = tuple(value.date().isoformat() for value in outside.iloc[:5])
            raise DataValidationError(
                f"Processed observations for {symbol!r} fall outside calendar "
                f"{self.calendar.name!r}: {examples}."
            )
        numeric_columns = (*MARKET_PRICE_COLUMNS, *MARKET_ACTIVITY_COLUMNS)
        if any(
            not pd.api.types.is_numeric_dtype(frame[name]) for name in numeric_columns
        ):
            raise DataValidationError(
                f"Processed OHLCV/Value fields for {symbol!r} must be numeric."
            )
        numeric = frame.loc[:, numeric_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise DataValidationError(
                f"Processed OHLCV/Value fields for {symbol!r} must be finite."
            )
        if (frame.loc[:, MARKET_ACTIVITY_COLUMNS] < 0.0).any().any():
            raise DataValidationError(
                f"Processed Volume/Value fields for {symbol!r} cannot be negative."
            )
        for name in MARKET_STATUS_COLUMNS:
            if (
                not pd.api.types.is_bool_dtype(frame[name].dtype)
                or frame[name].isna().any()
            ):
                raise DataValidationError(
                    f"Execution status {name!r} for {symbol!r} must be non-null boolean."
                )
        if (frame[IS_TRADABLE] & frame[IS_SUSPENDED]).any():
            raise DataValidationError(
                f"Symbol {symbol!r} cannot be tradable and suspended simultaneously."
            )
        if self.config.constraints.corporate_action_policy == "reject_unadjusted":
            if not frame[IS_PRICE_ADJUSTED].all():
                raise DataValidationError(
                    f"Symbol {symbol!r} contains explicitly unadjusted observations."
                )
            if (frame[HAS_CORPORATE_ACTION] & ~frame[IS_PRICE_ADJUSTED]).any():
                raise DataValidationError(
                    f"Symbol {symbol!r} has an unadjusted corporate-action row."
                )
        limits = frame.loc[:, MARKET_LIMIT_COLUMNS]
        if any(not pd.api.types.is_numeric_dtype(limits[name]) for name in limits):
            raise DataValidationError(
                f"Price-limit fields for {symbol!r} must be numeric."
            )
        limit_values = limits.to_numpy(dtype=np.float64)
        if not np.isfinite(limit_values).all() or (limit_values <= 0.0).any():
            raise DataValidationError(
                f"Price limits for {symbol!r} must be finite and positive."
            )
        if (frame[LOWER_PRICE_LIMIT] > frame[UPPER_PRICE_LIMIT]).any():
            raise DataValidationError(
                f"Lower price limits exceed upper limits for {symbol!r}."
            )
        lower_tolerance = (
            np.maximum(frame[LOWER_PRICE_LIMIT].abs(), 1.0)
            * np.finfo(np.float64).eps
            * 16.0
        )
        upper_tolerance = (
            np.maximum(frame[UPPER_PRICE_LIMIT].abs(), 1.0)
            * np.finfo(np.float64).eps
            * 16.0
        )
        if (frame[LOW] < frame[LOWER_PRICE_LIMIT] - lower_tolerance).any() or (
            frame[HIGH] > frame[UPPER_PRICE_LIMIT] + upper_tolerance
        ).any():
            raise DataValidationError(
                f"Observed prices for {symbol!r} violate configured daily limits."
            )
        sectors = frame[SECTOR].astype("string")
        if sectors.isna().any() or sectors.str.strip().eq("").any():
            raise DataValidationError(
                f"Sector values for {symbol!r} must be explicit and non-blank."
            )
        frame[SECTOR] = sectors.str.strip()
        return frame

    @staticmethod
    def _derive_observed_ohlcv_proxy(frame: pd.DataFrame) -> pd.DataFrame:
        """Derive explicit, auditable research proxies from observed daily bars.

        These values are not substitutes for exchange status, regulatory price
        limits, corporate-action records, or sector reference data. The
        acceptance gate remains inconclusive whenever this policy is active.
        """
        required = (*MARKET_PRICE_COLUMNS, *MARKET_ACTIVITY_COLUMNS)
        missing = [column for column in required if column not in frame]
        if missing:
            raise DataValidationError(
                f"OHLCV proxy derivation lacks required fields: {missing}."
            )
        activity = frame[VOLUME].gt(0.0) & frame[VALUE].gt(0.0)
        frame[IS_TRADABLE] = activity.astype(bool)
        frame[IS_SUSPENDED] = (~activity).astype(bool)
        frame[IS_PRICE_ADJUSTED] = False
        frame[HAS_CORPORATE_ACTION] = False
        frame[LOWER_PRICE_LIMIT] = frame.loc[:, MARKET_PRICE_COLUMNS].min(axis=1)
        frame[UPPER_PRICE_LIMIT] = frame.loc[:, MARKET_PRICE_COLUMNS].max(axis=1)
        frame[SECTOR] = UNAVAILABLE_SECTOR
        return frame

    def _align(
        self,
        source: pd.DataFrame,
        symbol: str,
        reference: ArtifactReference,
    ) -> tuple[pd.DataFrame, SymbolMarketCoverage]:
        dates = pd.DatetimeIndex(source[DATE_COLUMN])
        listing_date = pd.Timestamp(dates.min())
        source_end = pd.Timestamp(dates.max())
        aligned = (
            source.loc[:, (DATE_COLUMN, *MARKET_SOURCE_COLUMNS)]
            .set_index(DATE_COLUMN)
            .reindex(self.calendar.index)
        )
        aligned.index.name = DATE_COLUMN
        aligned.reset_index(inplace=True)
        observed = aligned[DATE_COLUMN].isin(dates)
        listed = aligned[DATE_COLUMN].ge(listing_date)
        missing = listed & ~observed
        aligned.insert(1, SYMBOL_COLUMN, symbol)
        aligned.insert(
            2,
            SESSION_NUMBER,
            np.arange(len(aligned), dtype=np.int64),
        )
        aligned[IS_OBSERVED] = observed.to_numpy(dtype=bool)
        aligned[IS_LISTED] = listed.to_numpy(dtype=bool)
        aligned[IS_MISSING_OBSERVATION] = missing.to_numpy(dtype=bool)
        for name in MARKET_STATUS_COLUMNS:
            aligned[name] = aligned[name].astype("boolean")
        aligned[SECTOR] = aligned[SECTOR].astype("string").ffill()
        aligned = aligned.loc[:, MARKET_PANEL_COLUMNS]
        coverage = SymbolMarketCoverage(
            symbol=symbol,
            reference=reference,
            listing_date=listing_date,
            source_end_date=source_end,
            calendar_sessions=len(aligned),
            observed_sessions=int(observed.sum()),
            pre_listing_sessions=int((~listed).sum()),
            missing_observations=int(missing.sum()),
            tradable_observations=int(source[IS_TRADABLE].sum()),
            suspended_observations=int(source[IS_SUSPENDED].sum()),
            corporate_action_observations=int(source[HAS_CORPORATE_ACTION].sum()),
        )
        return aligned, coverage


def _validated_market_panel(
    value: pd.DataFrame,
    calendar: TradingSessionCalendar,
    symbols: tuple[str, ...],
) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame) or value.empty:
        raise ValueError("Market values must be a non-empty DataFrame.")
    frame = value.copy(deep=True)
    frame.attrs = {}
    expected_symbols = tuple(sorted(symbols))
    if (
        not frame.columns.is_unique
        or tuple(frame.columns) != MARKET_PANEL_COLUMNS
        or not frame.index.equals(pd.RangeIndex(len(frame)))
        or tuple(sorted(frame[SYMBOL_COLUMN].unique())) != expected_symbols
    ):
        raise DataValidationError("Market panel differs from the canonical schema.")
    if len(frame) != len(calendar.sessions) * len(expected_symbols):
        raise DataValidationError("Market panel is not a complete session-symbol grid.")
    identity = [DATE_COLUMN, SYMBOL_COLUMN]
    if frame.duplicated(identity).any():
        raise DataValidationError("Market panel contains duplicate observations.")
    ordered = frame.sort_values(identity, kind="stable", ignore_index=True)
    if not frame.loc[:, identity].equals(ordered.loc[:, identity]):
        raise DataValidationError("Market panel is not canonically ordered.")
    for symbol, group in frame.groupby(SYMBOL_COLUMN, sort=False):
        if (
            not group[DATE_COLUMN]
            .reset_index(drop=True)
            .equals(pd.Series(calendar.index, name=DATE_COLUMN))
        ):
            raise DataValidationError(
                f"Symbol {symbol!r} is not aligned to every calendar session."
            )
        expected_ordinals = np.arange(len(calendar.sessions), dtype=np.int64)
        if not np.array_equal(
            group[SESSION_NUMBER].to_numpy(dtype=np.int64),
            expected_ordinals,
        ):
            raise DataValidationError(
                "SessionNumber is inconsistent with the calendar."
            )
    for name in (IS_OBSERVED, IS_LISTED, IS_MISSING_OBSERVATION):
        if not pd.api.types.is_bool_dtype(frame[name].dtype):
            raise DataValidationError(f"{name} must use boolean dtype.")
    if (frame[IS_OBSERVED] & frame[IS_MISSING_OBSERVATION]).any():
        raise DataValidationError("Observed rows cannot be marked missing.")
    if (frame[IS_MISSING_OBSERVATION] & ~frame[IS_LISTED]).any():
        raise DataValidationError("Pre-listing rows cannot be missing observations.")
    unavailable = ~frame[IS_OBSERVED]
    unavailable_columns = (
        *MARKET_PRICE_COLUMNS,
        *MARKET_ACTIVITY_COLUMNS,
        *MARKET_LIMIT_COLUMNS,
        *MARKET_STATUS_COLUMNS,
    )
    if frame.loc[unavailable, unavailable_columns].notna().any().any():
        raise DataValidationError(
            "Unobserved sessions cannot contain fabricated execution values."
        )
    observed = frame[IS_OBSERVED]
    if frame.loc[observed, MARKET_SOURCE_COLUMNS].isna().any().any():
        raise DataValidationError("Observed sessions contain missing execution values.")
    return frame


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


def _sha256(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


__all__ = [
    "HAS_CORPORATE_ACTION",
    "IS_LISTED",
    "IS_MISSING_OBSERVATION",
    "IS_OBSERVED",
    "IS_PRICE_ADJUSTED",
    "IS_SUSPENDED",
    "IS_TRADABLE",
    "LOWER_PRICE_LIMIT",
    "MARKET_PANEL_COLUMNS",
    "MARKET_SOURCE_COLUMNS",
    "SECTOR",
    "SESSION_NUMBER",
    "UPPER_PRICE_LIMIT",
    "UNAVAILABLE_SECTOR",
    "BacktestMarketDataReader",
    "BacktestMarketPanel",
    "MarketDataReport",
    "SymbolMarketCoverage",
]
