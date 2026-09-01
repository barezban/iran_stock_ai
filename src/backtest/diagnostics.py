"""Regime, sector, and unified backtest analytics coordination."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.evaluation import DiagnosticContextFrame

from .benchmark import BenchmarkResult
from .configuration import BacktestConfig
from .contracts import BacktestKey
from .market_data import SECTOR, BacktestMarketPanel
from .metrics import (
    GROSS_EXPOSURE,
    PORTFOLIO_RETURN,
    BacktestMetricsEngine,
    BacktestMetricsResult,
)
from .portfolio_simulator import PortfolioSimulationResult


REGIME_DIAGNOSTIC_COLUMNS = (
    "Regime",
    "Sessions",
    "TotalReturn",
    "AnnualizedReturn",
    "AnnualizedVolatility",
    "SharpeRatio",
    "MaximumDrawdown",
    "AverageGrossExposure",
)

SECTOR_DIAGNOSTIC_COLUMNS = (
    SECTOR,
    "ClosedTrades",
    "WinningTrades",
    "RealizedPnL",
    "HitRate",
    "AverageTradeReturn",
    "AveragePortfolioWeight",
    "MaximumPortfolioWeight",
)


@dataclass(frozen=True, slots=True)
class BacktestDiagnosticsResult:
    """Canonical regime and sector diagnostic slices."""

    key: BacktestKey
    regime: pd.DataFrame
    sector: pd.DataFrame
    metrics_fingerprint: str
    simulation_fingerprint: str
    market_fingerprint: str
    context_fingerprint: str | None
    configuration_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        regime = _validated_table(self.regime, REGIME_DIAGNOSTIC_COLUMNS)
        sector = _validated_table(self.sector, SECTOR_DIAGNOSTIC_COLUMNS)
        digests = {
            name: _digest(getattr(self, name), name)
            for name in (
                "metrics_fingerprint",
                "simulation_fingerprint",
                "market_fingerprint",
                "configuration_fingerprint",
            )
        }
        context = (
            None
            if self.context_fingerprint is None
            else _digest(self.context_fingerprint, "context_fingerprint")
        )
        object.__setattr__(self, "regime", regime)
        object.__setattr__(self, "sector", sector)
        object.__setattr__(self, "context_fingerprint", context)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "regime": fingerprint(regime),
                    "sector": fingerprint(sector),
                    "context": context,
                    **digests,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BacktestAnalyticsResult:
    """Unified output consumed by the future persistence layer."""

    key: BacktestKey
    metrics: BacktestMetricsResult
    diagnostics: BacktestDiagnosticsResult
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if not isinstance(self.metrics, BacktestMetricsResult):
            raise TypeError("metrics must be BacktestMetricsResult.")
        if not isinstance(self.diagnostics, BacktestDiagnosticsResult):
            raise TypeError("diagnostics must be BacktestDiagnosticsResult.")
        if self.metrics.key != self.key or self.diagnostics.key != self.key:
            raise ArtifactContractError("Analytics component keys differ.")
        if self.diagnostics.metrics_fingerprint != self.metrics.data_fingerprint:
            raise ArtifactContractError("Diagnostics do not reference these metrics.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "metrics": self.metrics.data_fingerprint,
                    "diagnostics": self.diagnostics.data_fingerprint,
                }
            ),
        )


class BacktestDiagnosticsEngine:
    """Aggregate causal portfolio outputs by point-in-time regime and sector."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")

    def evaluate(
        self,
        metrics: BacktestMetricsResult,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
        context: DiagnosticContextFrame | None = None,
    ) -> BacktestDiagnosticsResult:
        """Compute configured diagnostic slices without accessing future rows."""
        self._validate_inputs(metrics, simulation, market, context)
        regime = (
            self._regime(metrics, market, context)
            if self.config.metrics.include_regime_diagnostics
            else pd.DataFrame(columns=REGIME_DIAGNOSTIC_COLUMNS)
        )
        sector = (
            self._sector(metrics, simulation, market)
            if self.config.metrics.include_sector_diagnostics
            else pd.DataFrame(columns=SECTOR_DIAGNOSTIC_COLUMNS)
        )
        return BacktestDiagnosticsResult(
            key=metrics.key,
            regime=regime,
            sector=sector,
            metrics_fingerprint=metrics.data_fingerprint,
            simulation_fingerprint=simulation.data_fingerprint,
            market_fingerprint=market.data_fingerprint,
            context_fingerprint=(
                None if context is None else context.data_fingerprint
            ),
            configuration_fingerprint=configuration_fingerprint(self.config.metrics),
        )

    def _validate_inputs(
        self,
        metrics: BacktestMetricsResult,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
        context: DiagnosticContextFrame | None,
    ) -> None:
        if not isinstance(metrics, BacktestMetricsResult):
            raise TypeError("metrics must be BacktestMetricsResult.")
        if not isinstance(simulation, PortfolioSimulationResult):
            raise TypeError("simulation must be PortfolioSimulationResult.")
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        if metrics.key != simulation.key or metrics.key != market.key:
            raise ArtifactContractError("Diagnostic input keys differ.")
        if (
            metrics.simulation_fingerprint != simulation.data_fingerprint
            or metrics.market_fingerprint != market.data_fingerprint
        ):
            raise ArtifactContractError("Diagnostic input generations differ.")
        if self.config.metrics.include_regime_diagnostics:
            if not isinstance(context, DiagnosticContextFrame):
                raise ArtifactContractError(
                    "Regime diagnostics require DiagnosticContextFrame."
                )
            if context.regime_column != self.config.metrics.regime_column:
                raise ArtifactContractError(
                    "Diagnostic regime column differs from configuration."
                )
        elif context is not None and not isinstance(context, DiagnosticContextFrame):
            raise TypeError("context must be DiagnosticContextFrame or None.")

    def _regime(
        self,
        metrics: BacktestMetricsResult,
        market: BacktestMarketPanel,
        context: DiagnosticContextFrame | None,
    ) -> pd.DataFrame:
        assert context is not None
        column = context.regime_column
        relevant = context.values.loc[
            context.values[DATE_COLUMN].isin(market.calendar.index),
            (DATE_COLUMN, column),
        ]
        ambiguity = relevant.groupby(DATE_COLUMN, sort=False)[column].nunique()
        if ambiguity.gt(1).any():
            raise DataValidationError(
                "Market regime must be unique across symbols within each date."
            )
        daily_regime = relevant.drop_duplicates(DATE_COLUMN).set_index(DATE_COLUMN)[column]
        missing = market.calendar.index.difference(daily_regime.index)
        if not missing.empty:
            raise DataValidationError(
                "Diagnostic context does not cover every backtest session."
            )
        values = metrics.daily.copy(deep=True)
        values["Regime"] = values[DATE_COLUMN].map(daily_regime)
        rows: list[dict[str, object]] = []
        annualization = metrics.portfolio.annualization_factor
        for regime, group in values.groupby("Regime", sort=True):
            returns = group[PORTFOLIO_RETURN].to_numpy(dtype=np.float64)
            total = float(np.prod(1.0 + returns) - 1.0)
            periods = max(len(returns), 1)
            annualized = float((1.0 + total) ** (annualization / periods) - 1.0)
            volatility = _annualized_std(returns, annualization)
            rows.append(
                {
                    "Regime": str(regime),
                    "Sessions": len(group),
                    "TotalReturn": total,
                    "AnnualizedReturn": annualized,
                    "AnnualizedVolatility": volatility,
                    "SharpeRatio": _ratio(returns, annualization),
                    "MaximumDrawdown": _maximum_drawdown(returns),
                    "AverageGrossExposure": float(group[GROSS_EXPOSURE].mean()),
                }
            )
        return pd.DataFrame(rows, columns=REGIME_DIAGNOSTIC_COLUMNS).astype(
            {"Sessions": "int64"}
        )

    def _sector(
        self,
        metrics: BacktestMetricsResult,
        simulation: PortfolioSimulationResult,
        market: BacktestMarketPanel,
    ) -> pd.DataFrame:
        lookup = market.values.set_index([DATE_COLUMN, SYMBOL_COLUMN])
        sectors = tuple(sorted(market.values[SECTOR].dropna().astype(str).unique()))
        weights: dict[str, list[float]] = {value: [] for value in sectors}
        for snapshot in simulation.snapshots:
            exposure = {value: 0.0 for value in sectors}
            for position in snapshot.positions:
                sector = str(
                    lookup.loc[(snapshot.snapshot_date, position.symbol), SECTOR]
                )
                exposure[sector] += position.market_value / snapshot.equity
            for sector in sectors:
                weights[sector].append(exposure[sector])
        trades = metrics.trade_records
        rows: list[dict[str, object]] = []
        for sector in sectors:
            sector_trades = trades.loc[trades[SECTOR].eq(sector)]
            winners = sector_trades["RealizedPnL"].gt(0.0)
            rows.append(
                {
                    SECTOR: sector,
                    "ClosedTrades": len(sector_trades),
                    "WinningTrades": int(winners.sum()),
                    "RealizedPnL": float(sector_trades["RealizedPnL"].sum()),
                    "HitRate": (
                        np.nan if sector_trades.empty else float(winners.mean())
                    ),
                    "AverageTradeReturn": (
                        np.nan
                        if sector_trades.empty
                        else float(sector_trades["TradeReturn"].mean())
                    ),
                    "AveragePortfolioWeight": float(np.mean(weights[sector])),
                    "MaximumPortfolioWeight": float(max(weights[sector], default=0.0)),
                }
            )
        return pd.DataFrame(rows, columns=SECTOR_DIAGNOSTIC_COLUMNS).astype(
            {"ClosedTrades": "int64", "WinningTrades": "int64"}
        )


class BacktestAnalyticsEngine:
    """Coordinate metrics first, then diagnostics over the same generations."""

    def __init__(
        self,
        config: BacktestConfig | None = None,
        *,
        metrics_engine: BacktestMetricsEngine | None = None,
        diagnostics_engine: BacktestDiagnosticsEngine | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        self.metrics_engine = metrics_engine or BacktestMetricsEngine(self.config)
        self.diagnostics_engine = diagnostics_engine or BacktestDiagnosticsEngine(
            self.config
        )
        if (
            self.metrics_engine.config != self.config
            or self.diagnostics_engine.config != self.config
        ):
            raise ArtifactContractError("Analytics component configurations differ.")

    def evaluate(
        self,
        simulation: PortfolioSimulationResult,
        benchmark: BenchmarkResult,
        market: BacktestMarketPanel,
        context: DiagnosticContextFrame | None = None,
    ) -> BacktestAnalyticsResult:
        """Return complete analytics with common input lineage."""
        metrics = self.metrics_engine.evaluate(simulation, benchmark, market)
        diagnostics = self.diagnostics_engine.evaluate(
            metrics,
            simulation,
            market,
            context,
        )
        return BacktestAnalyticsResult(simulation.key, metrics, diagnostics)


def _annualized_std(values: np.ndarray, annualization: float) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1) * math.sqrt(annualization))


def _ratio(values: np.ndarray, annualization: float) -> float:
    if len(values) < 2:
        return 0.0
    scale = float(np.std(values, ddof=1))
    if scale <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.mean(values) / scale * math.sqrt(annualization))


def _maximum_drawdown(returns: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + returns)
    if wealth.size == 0:
        return 0.0
    return float(np.max(1.0 - wealth / np.maximum.accumulate(wealth)))


def _validated_table(value: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError("Diagnostic output must be a DataFrame.")
    frame = value.copy(deep=True)
    frame.attrs = {}
    if (
        tuple(frame.columns) != columns
        or not frame.columns.is_unique
        or not frame.index.equals(pd.RangeIndex(len(frame)))
    ):
        raise DataValidationError("Diagnostic table differs from its canonical schema.")
    return frame


def _digest(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


__all__ = [
    "REGIME_DIAGNOSTIC_COLUMNS",
    "SECTOR_DIAGNOSTIC_COLUMNS",
    "BacktestAnalyticsEngine",
    "BacktestAnalyticsResult",
    "BacktestDiagnosticsEngine",
    "BacktestDiagnosticsResult",
]
