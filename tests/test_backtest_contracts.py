"""Tests for portfolio-backtest storage and identity foundations."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from src.backtest import (
    BACKTEST_PAYLOAD_NAMES,
    BacktestInputBundle,
    BacktestKey,
    BacktestRun,
    BacktestRunReference,
)
from src.core import ArtifactContractError, ArtifactReference, ArtifactStage
from src.evaluation import (
    AcceptanceStatus,
    EvaluationRunReference,
)
from src.models.predictions import PredictionPartition


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = marker * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{name}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _evaluation(
    status: AcceptanceStatus = AcceptanceStatus.PASS,
) -> EvaluationRunReference:
    return EvaluationRunReference(
        _reference(ArtifactStage.EVALUATION, "model_evaluation", "1"),
        "2" * 64,
        status,
    )


def _key() -> BacktestKey:
    return BacktestKey(
        strategy_name="stage_a_b_top3",
        horizon=5,
        partition=PredictionPartition.TEST,
        fold_ids=(0, 1),
    )


def _inputs() -> BacktestInputBundle:
    return BacktestInputBundle(
        key=_key(),
        evaluation_reference=_evaluation(),
        processed_market_references={
            "B": _reference(ArtifactStage.PROCESSED, "B", "4"),
            "A": _reference(ArtifactStage.PROCESSED, "A", "3"),
        },
        diagnostic_context_reference=_reference(
            ArtifactStage.FEATURES,
            "market_cross_sectional",
            "5",
        ),
        benchmark_reference=_reference(
            ArtifactStage.PROCESSED,
            "market_index",
            "6",
        ),
        configuration_fingerprint="7" * 64,
    )


def test_backtest_stage_and_key_are_canonical() -> None:
    key = _key()

    assert ArtifactStage.BACKTEST.value == "backtest"
    assert key.name == "stage_a_b_top3:h5:test:f0-1"
    assert key.artifact_name == "portfolio_backtest:stage_a_b_top3:h5:test:f0-1"
    assert len(key.data_fingerprint) == 64


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("strategy_name", "bad name", "strategy_name"),
        ("horizon", 0, "horizon"),
        ("partition", "training", "partition"),
        ("fold_ids", (1, 0), "fold_ids"),
        ("fold_ids", (0, 0), "fold_ids"),
    ),
)
def test_backtest_key_rejects_invalid_identity(field, value, message) -> None:
    values = {
        "strategy_name": "strategy",
        "horizon": 5,
        "partition": PredictionPartition.TEST,
        "fold_ids": (0, 1),
    }
    values[field] = value

    with pytest.raises((TypeError, ValueError), match=message):
        BacktestKey(**values)


def test_backtest_inputs_freeze_and_order_complete_lineage() -> None:
    inputs = _inputs()

    assert isinstance(inputs.processed_market_references, MappingProxyType)
    assert tuple(inputs.processed_market_references) == ("A", "B")
    assert tuple(value.stage for value in inputs.source_artifacts) == (
        ArtifactStage.EVALUATION,
        ArtifactStage.PROCESSED,
        ArtifactStage.PROCESSED,
        ArtifactStage.FEATURES,
        ArtifactStage.PROCESSED,
    )
    assert len(inputs.data_fingerprint) == 64
    with pytest.raises(TypeError):
        inputs.processed_market_references["C"] = _reference(  # type: ignore[index]
            ArtifactStage.PROCESSED,
            "C",
            "8",
        )


def test_backtest_inputs_require_accepted_evaluation_and_processed_market() -> None:
    common = {
        "key": _key(),
        "processed_market_references": {
            "A": _reference(ArtifactStage.PROCESSED, "A", "3")
        },
        "diagnostic_context_reference": _reference(
            ArtifactStage.FEATURES,
            "market_cross_sectional",
            "5",
        ),
        "configuration_fingerprint": "7" * 64,
    }

    with pytest.raises(ArtifactContractError, match="passed"):
        BacktestInputBundle(
            evaluation_reference=_evaluation(AcceptanceStatus.FAIL),
            **common,
        )
    with pytest.raises(ArtifactContractError, match="processed"):
        BacktestInputBundle(
            evaluation_reference=_evaluation(),
            **{
                **common,
                "processed_market_references": {
                    "A": _reference(ArtifactStage.FEATURES, "A", "3")
                },
            },
        )


def test_backtest_run_and_reference_validate_published_identity() -> None:
    payloads = {
        name: f"{index:x}" * 64
        for index, name in enumerate(BACKTEST_PAYLOAD_NAMES, start=1)
    }
    run = BacktestRun(
        inputs=_inputs(),
        start_date="2025-01-01",
        end_date="2025-01-10",
        sessions=7,
        order_count=10,
        fill_count=8,
        trade_count=4,
        payload_fingerprints=payloads,
    )
    reference = BacktestRunReference(
        key=run.key,
        reference=_reference(
            ArtifactStage.BACKTEST,
            run.key.artifact_name,
            "e",
        ),
        backtest_fingerprint=run.data_fingerprint,
    )

    assert reference.backtest_fingerprint == run.data_fingerprint
    assert isinstance(run.payload_fingerprints, MappingProxyType)
    assert run.start_date.isoformat() == "2025-01-01T00:00:00"


def test_backtest_run_requires_complete_payload_fingerprints() -> None:
    with pytest.raises(ValueError, match="every canonical"):
        BacktestRun(
            inputs=_inputs(),
            start_date="2025-01-01",
            end_date="2025-01-10",
            sessions=7,
            order_count=0,
            fill_count=0,
            trade_count=0,
            payload_fingerprints={"metrics": "a" * 64},
        )
