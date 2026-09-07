"""Orchestration-only coordinator for daily portfolio decisions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference

from .artifact_writer import PortfolioArtifactWriter
from .candidate_selector import PortfolioCandidateSelector
from .configuration import PortfolioConfig
from .constraints import PortfolioConstraintEvaluator
from .contracts import (
    CandidateSelectionResult,
    ConstraintEvaluationResult,
    CovarianceSnapshot,
    HoldingsSnapshot,
    HoldingsValidationResult,
    HorizonCombinationResult,
    OrderIntentResult,
    PortfolioDecisionRequest,
    PortfolioDecisionResult,
    PortfolioOptimizationResult,
    RiskFilterResult,
    TradabilitySnapshot,
)
from .holdings import PortfolioHoldingsValidator
from .horizon_combiner import PortfolioHorizonCombiner
from .optimizer import DeterministicPortfolioOptimizer
from .order_intents import PortfolioOrderIntentBuilder
from .prediction_input import (
    PortfolioPredictionInputValidator,
    ValidatedPortfolioPredictionInput,
)
from .risk_filter import PortfolioRiskFilter


class _PredictionReader(Protocol):
    def read(
        self,
        request: PortfolioDecisionRequest,
    ) -> ValidatedPortfolioPredictionInput: ...


class _HoldingsValidator(Protocol):
    def validate(
        self,
        snapshot: HoldingsSnapshot,
        *,
        trading_date: pd.Timestamp | str,
        trading_sessions: Sequence[pd.Timestamp | str] | None = None,
    ) -> HoldingsValidationResult: ...


class _CandidateSelector(Protocol):
    def select(
        self,
        predictions: ValidatedPortfolioPredictionInput,
    ) -> CandidateSelectionResult: ...


class _RiskFilter(Protocol):
    def apply(self, selection: CandidateSelectionResult) -> RiskFilterResult: ...


class _HorizonCombiner(Protocol):
    def combine(self, filtered: RiskFilterResult) -> HorizonCombinationResult: ...


class _ConstraintEvaluator(Protocol):
    def evaluate(
        self,
        combination: HorizonCombinationResult,
        tradability: TradabilitySnapshot,
    ) -> ConstraintEvaluationResult: ...


class _Optimizer(Protocol):
    def optimize(
        self,
        constrained: ConstraintEvaluationResult,
        holdings: HoldingsValidationResult,
        covariance: CovarianceSnapshot | None = None,
    ) -> PortfolioOptimizationResult: ...


class _OrderIntentBuilder(Protocol):
    def build(
        self,
        optimization: PortfolioOptimizationResult,
        holdings: HoldingsValidationResult,
    ) -> OrderIntentResult: ...


class _ArtifactWriter(Protocol):
    def publish(
        self,
        decisions: PortfolioOptimizationResult,
        order_intents: OrderIntentResult,
        *,
        code_version: str,
    ) -> ArtifactReference: ...


class PortfolioDecisionCoordinator:
    """Run the fixed prediction-to-order-intent portfolio graph.

    The coordinator owns no selection, filtering, combination, constraint,
    optimization, order-construction, or persistence policy.  Every phase is a
    replaceable typed dependency, and the prediction artifact is always explicit.
    """

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: PortfolioConfig | None = None,
        prediction_reader: _PredictionReader | None = None,
        holdings_validator: _HoldingsValidator | None = None,
        candidate_selector: _CandidateSelector | None = None,
        risk_filter: _RiskFilter | None = None,
        horizon_combiner: _HorizonCombiner | None = None,
        constraint_evaluator: _ConstraintEvaluator | None = None,
        optimizer: _Optimizer | None = None,
        order_intent_builder: _OrderIntentBuilder | None = None,
        artifact_writer: _ArtifactWriter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")
        self.prediction_reader = prediction_reader or PortfolioPredictionInputValidator(
            paths,
            config=self.config,
        )
        self.holdings_validator = holdings_validator or PortfolioHoldingsValidator(
            self.config
        )
        self.candidate_selector = candidate_selector or PortfolioCandidateSelector(
            self.config
        )
        self.risk_filter = risk_filter or PortfolioRiskFilter(self.config)
        self.horizon_combiner = horizon_combiner or PortfolioHorizonCombiner(
            self.config
        )
        self.constraint_evaluator = (
            constraint_evaluator or PortfolioConstraintEvaluator(self.config)
        )
        self.optimizer = optimizer or DeterministicPortfolioOptimizer(self.config)
        self.order_intent_builder = (
            order_intent_builder or PortfolioOrderIntentBuilder(self.config)
        )
        self.artifact_writer = artifact_writer or PortfolioArtifactWriter(
            paths,
            config=self.config,
        )

    def run(
        self,
        request: PortfolioDecisionRequest,
        *,
        tradability: TradabilitySnapshot,
        covariance: CovarianceSnapshot | None = None,
        trading_sessions: Sequence[pd.Timestamp | str] | None = None,
        code_version: str,
    ) -> PortfolioDecisionResult:
        """Execute each decision phase once and return only lightweight metadata."""
        if not isinstance(request, PortfolioDecisionRequest):
            raise TypeError("request must be PortfolioDecisionRequest.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version must be non-blank.")
        predictions = holdings = selection = filtered = combined = None
        constrained = optimized = intents = None
        try:
            predictions = self.prediction_reader.read(request)
            holdings = self.holdings_validator.validate(
                request.holdings,
                trading_date=predictions.trading_date,
                trading_sessions=trading_sessions,
            )
            selection = self.candidate_selector.select(predictions)

            # No later phase consumes the potentially large prediction frame.
            predictions = None

            filtered = self.risk_filter.apply(selection)
            combined = self.horizon_combiner.combine(filtered)
            constrained = self.constraint_evaluator.evaluate(
                combined,
                tradability,
            )
            optimized = self.optimizer.optimize(
                constrained,
                holdings,
                covariance,
            )
            intents = self.order_intent_builder.build(optimized, holdings)
            reference = self.artifact_writer.publish(
                optimized,
                intents,
                code_version=code_version.strip(),
            )
            rejected_count = (
                len(filtered.rejected)
                + len(combined.rejected)
                + len(constrained.rejected)
            )
            return PortfolioDecisionResult(
                lineage=optimized.lineage,
                decision_reference=reference,
                order_intent_reference=reference,
                selected_symbols=optimized.selected_symbols,
                candidate_count=selection.source_symbol_count,
                rejected_count=rejected_count,
                order_intent_count=len(intents.intents),
                optimization_fingerprint=optimized.data_fingerprint,
                request_fingerprint=request.data_fingerprint,
            )
        finally:
            # Explicitly release the loaded prediction frame and all run-local
            # intermediates.  Returned contracts retain only compact lineage.
            predictions = None
            intents = optimized = constrained = combined = filtered = selection = None
            holdings = None


PortfolioCoordinator = PortfolioDecisionCoordinator


__all__ = ["PortfolioCoordinator", "PortfolioDecisionCoordinator"]
