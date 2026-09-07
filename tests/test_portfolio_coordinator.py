"""Tests for orchestration-only portfolio decision coordination."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pandas as pd
import pytest

from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.portfolio import (
    CovarianceSnapshot,
    HoldingsSnapshot,
    PortfolioConfig,
    PortfolioDecisionCoordinator,
    PortfolioDecisionRequest,
    PortfolioLineage,
    TradabilityRecord,
    TradabilitySnapshot,
)


DATE = pd.Timestamp("2026-09-07")


def _digest(value: str) -> str:
    return fingerprint(value)


def _reference(stage: ArtifactStage, name: str) -> ArtifactReference:
    artifact_id = _digest(name)
    return ArtifactReference(
        artifact_id=artifact_id,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{artifact_id}/manifest.json",
        manifest_sha256=_digest(f"manifest:{name}"),
        schema_version="1",
    )


def _inputs(config: PortfolioConfig):
    holdings = HoldingsSnapshot(
        snapshot_id=_digest("holdings"),
        as_of_date=DATE,
        cash=1_000_000.0,
    )
    request = PortfolioDecisionRequest(
        prediction_reference=_reference(ArtifactStage.PREDICTIONS, "prediction"),
        holdings=holdings,
        position_count=3,
    )
    lineage = PortfolioLineage(
        trading_date=DATE,
        prediction_reference=request.prediction_reference,
        prediction_data_fingerprint=_digest("prediction-data"),
        feature_reference=_reference(ArtifactStage.FEATURES, "features"),
        feature_data_fingerprint=_digest("feature-data"),
        champion_bundle_id=_digest("bundle"),
        champion_generation=3,
        champion_event_id=_digest("event"),
        holdings_snapshot_id=holdings.snapshot_id,
        holdings_data_fingerprint=holdings.data_fingerprint,
        configuration_fingerprint=config.configuration_fingerprint,
        output_schema_fingerprint=config.output_schema_fingerprint,
        requested_position_count=request.position_count,
    )
    tradability = TradabilitySnapshot(
        trading_date=DATE,
        source_reference=_reference(ArtifactStage.PROCESSED, "market-state"),
        source_data_fingerprint=_digest("market-data"),
        records=(
            TradabilityRecord(
                symbol="AAA",
                sector="A",
                reference_price=1_000.0,
                average_daily_value=1_000_000.0,
                tradable=True,
                suspended=False,
            ),
        ),
    )
    covariance = CovarianceSnapshot(
        as_of_date=DATE,
        symbols=("AAA",),
        covariance_matrix=((0.01,),),
        observation_count=60,
        shrinkage=0.10,
        source_reference=_reference(ArtifactStage.PROCESSED, "returns"),
        source_data_fingerprint=_digest("return-data"),
    )
    return request, lineage, tradability, covariance


class _PipelineDoubles:
    def __init__(
        self,
        lineage: PortfolioLineage,
        generation: ArtifactReference,
        *,
        fail_publish: bool = False,
    ) -> None:
        self.lineage = lineage
        self.generation = generation
        self.fail_publish = fail_publish
        self.calls: list[str] = []
        self.frame_reference: weakref.ReferenceType[pd.DataFrame] | None = None
        self.holdings_result = object()
        self.selection = SimpleNamespace(
            candidates=(object(), object()),
            source_symbol_count=7,
        )
        self.filtered = SimpleNamespace(rejected=(object(),))
        self.combined = SimpleNamespace(rejected=(object(),))
        self.constrained = SimpleNamespace(rejected=(object(),))
        self.optimized = SimpleNamespace(
            lineage=lineage,
            selected_symbols=("AAA", "BBB", "CCC"),
            data_fingerprint=_digest("optimization"),
        )
        self.intents = SimpleNamespace(intents=(object(), object()))

    def read(self, request):
        self.calls.append("read_prediction")
        frame = pd.DataFrame({"value": [1.0]})
        self.frame_reference = weakref.ref(frame)
        return SimpleNamespace(trading_date=DATE, dataframe=frame, request=request)

    def validate(
        self,
        snapshot,
        *,
        trading_date,
        trading_sessions=None,
    ):
        self.calls.append("validate_holdings")
        assert snapshot.snapshot_id == self.lineage.holdings_snapshot_id
        assert trading_date == DATE
        assert trading_sessions == (DATE,)
        return self.holdings_result

    def select(self, predictions):
        self.calls.append("select_candidates")
        assert isinstance(predictions.dataframe, pd.DataFrame)
        return self.selection

    def apply(self, selection):
        self.calls.append("filter_risk")
        assert selection is self.selection
        return self.filtered

    def combine(self, filtered):
        self.calls.append("combine_horizons")
        assert filtered is self.filtered
        return self.combined

    def evaluate(self, combined, tradability):
        self.calls.append("evaluate_constraints")
        assert combined is self.combined
        assert isinstance(tradability, TradabilitySnapshot)
        return self.constrained

    def optimize(self, constrained, holdings, covariance=None):
        self.calls.append("optimize")
        assert constrained is self.constrained
        assert holdings is self.holdings_result
        assert isinstance(covariance, CovarianceSnapshot)
        return self.optimized

    def build(self, optimized, holdings):
        self.calls.append("build_intents")
        assert optimized is self.optimized
        assert holdings is self.holdings_result
        return self.intents

    def publish(self, decisions, order_intents, *, code_version):
        self.calls.append("publish")
        assert decisions is self.optimized
        assert order_intents is self.intents
        assert code_version == "version-1"
        if self.fail_publish:
            raise RuntimeError("publication failed")
        return self.generation


def _coordinator(
    paths: Paths,
    config: PortfolioConfig,
    doubles: _PipelineDoubles,
) -> PortfolioDecisionCoordinator:
    return PortfolioDecisionCoordinator(
        paths,
        config=config,
        prediction_reader=doubles,
        holdings_validator=doubles,
        candidate_selector=doubles,
        risk_filter=doubles,
        horizon_combiner=doubles,
        constraint_evaluator=doubles,
        optimizer=doubles,
        order_intent_builder=doubles,
        artifact_writer=doubles,
    )


def test_coordinator_runs_only_the_ordered_decision_graph(tmp_path) -> None:
    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    request, lineage, tradability, covariance = _inputs(config)
    generation = _reference(ArtifactStage.PREDICTIONS, "portfolio-generation")
    doubles = _PipelineDoubles(lineage, generation)
    coordinator = _coordinator(paths, config, doubles)

    result = coordinator.run(
        request,
        tradability=tradability,
        covariance=covariance,
        trading_sessions=(DATE,),
        code_version=" version-1 ",
    )

    assert doubles.calls == [
        "read_prediction",
        "validate_holdings",
        "select_candidates",
        "filter_risk",
        "combine_horizons",
        "evaluate_constraints",
        "optimize",
        "build_intents",
        "publish",
    ]
    assert result.generation_reference == generation
    assert result.decision_reference == result.order_intent_reference
    assert result.selected_symbols == ("AAA", "BBB", "CCC")
    assert result.candidate_count == 7
    assert result.rejected_count == 3
    assert result.order_intent_count == 2
    assert result.optimization_fingerprint == doubles.optimized.data_fingerprint
    assert result.request_fingerprint == request.data_fingerprint
    gc.collect()
    assert doubles.frame_reference is not None
    assert doubles.frame_reference() is None


def test_coordinator_releases_prediction_frame_when_publication_fails(
    tmp_path,
) -> None:
    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    request, lineage, tradability, covariance = _inputs(config)
    doubles = _PipelineDoubles(
        lineage,
        _reference(ArtifactStage.PREDICTIONS, "portfolio-generation"),
        fail_publish=True,
    )

    with pytest.raises(RuntimeError, match="publication failed"):
        _coordinator(paths, config, doubles).run(
            request,
            tradability=tradability,
            covariance=covariance,
            trading_sessions=(DATE,),
            code_version="version-1",
        )

    gc.collect()
    assert doubles.frame_reference is not None
    assert doubles.frame_reference() is None


def test_coordinator_rejects_invalid_request_and_code_version(tmp_path) -> None:
    coordinator = PortfolioDecisionCoordinator(Paths(project_root=tmp_path))

    with pytest.raises(TypeError, match="PortfolioDecisionRequest"):
        coordinator.run(
            object(),
            tradability=object(),
            code_version="version-1",
        )
    request, _, tradability, _ = _inputs(coordinator.config)
    with pytest.raises(ValueError, match="code_version"):
        coordinator.run(request, tradability=tradability, code_version=" ")
