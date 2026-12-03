"""Unified orchestration for one complete realistic portfolio backtest."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import DiagnosticContextFrame, DiagnosticContextLoader
from src.utils.progress import ProgressReporter

from .benchmark import BenchmarkEngine, BenchmarkResult
from .acceptance import (
    BacktestAcceptanceEvaluator,
    BacktestAcceptanceResult,
)
from .calendar import TradingSessionCalendar
from .configuration import BacktestConfig
from .contracts import BacktestInputBundle, BacktestKey, BacktestRunReference
from .diagnostics import BacktestAnalyticsEngine, BacktestAnalyticsResult
from .exit_policy import RankReplacementPanel
from .market_data import BacktestMarketDataReader, BacktestMarketPanel
from .persistence import BacktestArtifactWriter
from .portfolio_simulator import (
    EventDrivenPortfolioSimulator,
    PortfolioSimulationResult,
)
from .position_tracker import CorporateActionEvent
from .signal_builder import SignalBuildResult, SignalBuilder
from .signal_reader import BacktestSignalPanel, BacktestSignalReader


class _SignalReader(Protocol):
    def read(self, inputs: BacktestInputBundle) -> BacktestSignalPanel: ...


class _MarketReader(Protocol):
    def read(self, inputs: BacktestInputBundle) -> BacktestMarketPanel: ...


class _SignalBuilder(Protocol):
    def build(
        self,
        signals: BacktestSignalPanel,
        market: BacktestMarketPanel,
    ) -> SignalBuildResult: ...


class _BenchmarkEngine(Protocol):
    def build_from_inputs(
        self,
        market: BacktestMarketPanel,
        inputs: BacktestInputBundle,
    ) -> BenchmarkResult: ...


class _ContextLoader(Protocol):
    def load(
        self,
        reference: object,
        *,
        regime_column: str,
        sector_column: str | None = None,
    ) -> DiagnosticContextFrame: ...


class _Simulator(Protocol):
    def simulate(
        self,
        signals: SignalBuildResult,
        market: BacktestMarketPanel,
        *,
        rankings: RankReplacementPanel | None = None,
        corporate_actions: tuple[CorporateActionEvent, ...] = (),
    ) -> PortfolioSimulationResult: ...


class _AnalyticsEngine(Protocol):
    def evaluate(
        self,
        simulation: PortfolioSimulationResult,
        benchmark: BenchmarkResult,
        market: BacktestMarketPanel,
        context: DiagnosticContextFrame | None = None,
    ) -> BacktestAnalyticsResult: ...


class _ArtifactWriter(Protocol):
    def publish(
        self,
        inputs: BacktestInputBundle,
        simulation: PortfolioSimulationResult,
        analytics: BacktestAnalyticsResult,
        *,
        code_version: str,
        acceptance: BacktestAcceptanceResult | None = None,
    ) -> BacktestRunReference: ...


class _AcceptanceEvaluator(Protocol):
    def evaluate(
        self,
        analytics: BacktestAnalyticsResult,
        simulation: PortfolioSimulationResult,
    ) -> BacktestAcceptanceResult: ...


@dataclass(frozen=True, slots=True)
class BacktestExecutionSummary:
    """DataFrame-free audit retained after heavy run state is released."""

    key: BacktestKey
    reference: BacktestRunReference
    signal_rows: int
    signal_dates: int
    selected_entry_orders: int
    sessions: int
    total_orders: int
    fills: int
    closed_trades: int
    final_open_positions: int
    signal_fingerprint: str
    market_fingerprint: str
    simulation_fingerprint: str
    analytics_fingerprint: str
    acceptance_status: str
    acceptance_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if not isinstance(self.reference, BacktestRunReference):
            raise TypeError("reference must be BacktestRunReference.")
        if self.reference.key != self.key:
            raise ArtifactContractError("Summary reference and key differ.")
        counts = {
            name: getattr(self, name)
            for name in (
                "signal_rows",
                "signal_dates",
                "selected_entry_orders",
                "sessions",
                "total_orders",
                "fills",
                "closed_trades",
                "final_open_positions",
            )
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        ):
            raise ValueError("Backtest execution counts must be non-negative integers.")
        if self.signal_rows <= 0 or self.signal_dates <= 0 or self.sessions <= 0:
            raise ValueError("Signal and session coverage must be positive.")
        if self.acceptance_status not in ("pass", "fail", "inconclusive"):
            raise ValueError("acceptance_status is unsupported.")
        for name in (
            "signal_fingerprint",
            "market_fingerprint",
            "simulation_fingerprint",
            "analytics_fingerprint",
            "acceptance_fingerprint",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")


class BacktestCoordinator:
    """Validate, simulate, evaluate, publish and release one backtest run.

    The coordinator deliberately stores no DataFrames or engine outputs after
    ``run`` returns.  Only :attr:`last_summary`, which contains scalar counts,
    fingerprints and the lightweight artifact reference, is retained.
    """

    def __init__(
        self,
        calendar: TradingSessionCalendar,
        config: BacktestConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        signal_reader: _SignalReader | None = None,
        market_reader: _MarketReader | None = None,
        signal_builder: _SignalBuilder | None = None,
        benchmark_engine: _BenchmarkEngine | None = None,
        context_loader: _ContextLoader | None = None,
        simulator: _Simulator | None = None,
        analytics_engine: _AnalyticsEngine | None = None,
        acceptance_evaluator: _AcceptanceEvaluator | None = None,
        artifact_writer: _ArtifactWriter | None = None,
        memory_releaser: Callable[[], object] | None = None,
        logger: logging.Logger | None = None,
        progress: ProgressReporter | None = None,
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
        self.signal_reader = signal_reader or BacktestSignalReader(
            self.config,
            paths,
        )
        self.market_reader = market_reader or BacktestMarketDataReader(
            calendar,
            self.config,
            paths,
        )
        self.signal_builder = signal_builder or SignalBuilder(self.config)
        self.benchmark_engine = benchmark_engine or BenchmarkEngine(
            self.config,
            paths,
        )
        self.context_loader = context_loader or DiagnosticContextLoader(paths)
        self.simulator = simulator or EventDrivenPortfolioSimulator(
            self.config, progress=progress
        )
        self.analytics_engine = analytics_engine or BacktestAnalyticsEngine(
            self.config
        )
        self.acceptance_evaluator = (
            acceptance_evaluator or BacktestAcceptanceEvaluator(self.config)
        )
        self.artifact_writer = artifact_writer or BacktestArtifactWriter(paths)
        self.memory_releaser = memory_releaser or gc.collect
        self.logger = logger or logging.getLogger(__name__)
        if not isinstance(self.logger, logging.Logger):
            raise TypeError("logger must be logging.Logger.")
        self._validate_dependencies()
        self._run_lock = Lock()
        self.last_summary: BacktestExecutionSummary | None = None

    def run(
        self,
        inputs: BacktestInputBundle,
        *,
        code_version: str,
        rankings: RankReplacementPanel | None = None,
        corporate_actions: Sequence[CorporateActionEvent] = (),
    ) -> BacktestRunReference:
        """Execute the complete causal workflow and return its artifact reference."""
        self._validate_run_inputs(
            inputs,
            code_version,
            rankings,
            corporate_actions,
        )
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This BacktestCoordinator is already running.")
        signal_panel: BacktestSignalPanel | None = None
        market: BacktestMarketPanel | None = None
        signals: SignalBuildResult | None = None
        benchmark: BenchmarkResult | None = None
        context: DiagnosticContextFrame | None = None
        simulation: PortfolioSimulationResult | None = None
        analytics: BacktestAnalyticsResult | None = None
        acceptance: BacktestAcceptanceResult | None = None
        self.last_summary = None
        try:
            self.logger.info("Reading accepted OOF backtest signals for %s", inputs.key.name)
            signal_panel = self.signal_reader.read(inputs)
            self._require_output(signal_panel, BacktestSignalPanel, inputs.key, "signals")

            self.logger.info("Reading and aligning backtest market data")
            market = self.market_reader.read(inputs)
            self._require_output(market, BacktestMarketPanel, inputs.key, "market")
            if market.calendar != self.calendar:
                raise ArtifactContractError(
                    "Market reader returned a different trading calendar."
                )

            self.logger.info("Constructing risk-filtered portfolio signals")
            signals = self.signal_builder.build(signal_panel, market)
            self._require_output(signals, SignalBuildResult, inputs.key, "builder")

            self.logger.info("Building the point-in-time benchmark")
            benchmark = self.benchmark_engine.build_from_inputs(market, inputs)
            self._require_output(benchmark, BenchmarkResult, inputs.key, "benchmark")

            if self.config.metrics.include_regime_diagnostics:
                self.logger.info("Reading point-in-time diagnostic context")
                context = self.context_loader.load(
                    inputs.diagnostic_context_reference,
                    regime_column=self.config.metrics.regime_column,
                    sector_column=None,
                )
                if not isinstance(context, DiagnosticContextFrame):
                    raise ArtifactContractError(
                        "Context loader returned an invalid diagnostic frame."
                    )
                if context.source_reference != inputs.diagnostic_context_reference:
                    raise ArtifactContractError(
                        "Diagnostic context differs from the declared input artifact."
                    )

            self.logger.info("Running the chronological portfolio simulation")
            simulation = self.simulator.simulate(
                signals,
                market,
                rankings=rankings,
                corporate_actions=tuple(corporate_actions),
            )
            self._require_output(
                simulation,
                PortfolioSimulationResult,
                inputs.key,
                "simulator",
            )

            self.logger.info("Computing portfolio analytics and diagnostics")
            analytics = self.analytics_engine.evaluate(
                simulation,
                benchmark,
                market,
                context,
            )
            self._require_output(
                analytics,
                BacktestAnalyticsResult,
                inputs.key,
                "analytics",
            )

            self.logger.info("Evaluating the independent backtest acceptance gate")
            acceptance = self.acceptance_evaluator.evaluate(analytics, simulation)
            if not isinstance(acceptance, BacktestAcceptanceResult):
                raise ArtifactContractError(
                    "Backtest acceptance evaluator returned an invalid result."
                )

            self.logger.info("Publishing the immutable backtest artifact")
            reference = self.artifact_writer.publish(
                inputs,
                simulation,
                analytics,
                code_version=code_version.strip(),
                acceptance=acceptance,
            )
            if not isinstance(reference, BacktestRunReference):
                raise ArtifactContractError(
                    "Backtest artifact writer returned no valid run reference."
                )
            if reference.key != inputs.key:
                raise ArtifactContractError(
                    "Published backtest reference differs from the requested key."
                )
            self.last_summary = BacktestExecutionSummary(
                key=inputs.key,
                reference=reference,
                signal_rows=signal_panel.report.rows,
                signal_dates=signal_panel.report.dates,
                selected_entry_orders=signals.report.order_rows,
                sessions=simulation.report.session_count,
                total_orders=len(simulation.orders),
                fills=len(simulation.fills),
                closed_trades=analytics.metrics.trades.closed_trades,
                final_open_positions=simulation.report.final_open_positions,
                signal_fingerprint=signal_panel.data_fingerprint,
                market_fingerprint=market.data_fingerprint,
                simulation_fingerprint=simulation.data_fingerprint,
                analytics_fingerprint=analytics.data_fingerprint,
                acceptance_status=acceptance.status.value,
                acceptance_fingerprint=acceptance.data_fingerprint,
            )
            return reference
        finally:
            analytics = None
            acceptance = None
            simulation = None
            context = None
            benchmark = None
            signals = None
            market = None
            signal_panel = None
            try:
                self.memory_releaser()
            finally:
                self._run_lock.release()

    def _validate_run_inputs(
        self,
        inputs: BacktestInputBundle,
        code_version: str,
        rankings: RankReplacementPanel | None,
        corporate_actions: Sequence[CorporateActionEvent],
    ) -> None:
        if not isinstance(inputs, BacktestInputBundle):
            raise TypeError("inputs must be BacktestInputBundle.")
        if inputs.configuration_fingerprint != configuration_fingerprint(self.config):
            raise ArtifactContractError(
                "Backtest input configuration differs from the coordinator policy."
            )
        key = inputs.key
        if (
            key.strategy_name != self.config.strategy_name
            or key.horizon not in self.config.horizons
            or key.partition is not self.config.partition
        ):
            raise ArtifactContractError(
                "Backtest key differs from the coordinator configuration."
            )
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version cannot be blank.")
        if rankings is not None and not isinstance(rankings, RankReplacementPanel):
            raise TypeError("rankings must be RankReplacementPanel or None.")
        if not isinstance(corporate_actions, Sequence) or isinstance(
            corporate_actions,
            (str, bytes),
        ):
            raise TypeError("corporate_actions must be a sequence of events.")
        actions = tuple(corporate_actions)
        if any(not isinstance(value, CorporateActionEvent) for value in actions):
            raise TypeError("corporate_actions contains an invalid event.")
        rank_enabled = self.config.exit_policy.rank_replacement_max_rank is not None
        if rank_enabled != (rankings is not None):
            raise ArtifactContractError(
                "Rank-replacement input differs from the configured exit policy."
            )
        if inputs.diagnostic_context_reference.stage is not ArtifactStage.FEATURES:
            raise ArtifactContractError(
                "Diagnostic context must identify a feature artifact."
            )

    def _validate_dependencies(self) -> None:
        requirements = {
            "signal_reader": "read",
            "market_reader": "read",
            "signal_builder": "build",
            "benchmark_engine": "build_from_inputs",
            "context_loader": "load",
            "simulator": "simulate",
            "analytics_engine": "evaluate",
            "acceptance_evaluator": "evaluate",
            "artifact_writer": "publish",
        }
        for name, method in requirements.items():
            component = getattr(self, name)
            if not callable(getattr(component, method, None)):
                raise TypeError(f"{name} must provide {method}().")
            component_config = getattr(component, "config", self.config)
            if component_config != self.config:
                raise ArtifactContractError(
                    f"{name} configuration differs from the coordinator."
                )
        reader_calendar = getattr(self.market_reader, "calendar", self.calendar)
        if reader_calendar != self.calendar:
            raise ArtifactContractError(
                "market_reader calendar differs from the coordinator."
            )
        if not callable(self.memory_releaser):
            raise TypeError("memory_releaser must be callable.")

    @staticmethod
    def _require_output(
        value: object,
        expected_type: type,
        key: BacktestKey,
        component: str,
    ) -> None:
        if not isinstance(value, expected_type) or getattr(value, "key", None) != key:
            raise ArtifactContractError(
                f"{component} returned an invalid or mismatched backtest result."
            )


__all__ = [
    "BacktestCoordinator",
    "BacktestExecutionSummary",
]
