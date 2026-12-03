"""Tests for atomic, immutable and checksum-verified backtest persistence."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from config.paths import Paths
from src.backtest import (
    DAILY_PORTFOLIO_COLUMNS,
    EXPOSURE_COLUMNS,
    FILL_COLUMNS,
    ORDER_COLUMNS,
    POSITION_COLUMNS,
    TRADE_COLUMNS,
    BacktestArtifactPayloads,
    BacktestArtifactReader,
    BacktestArtifactWriter,
    BacktestInputBundle,
    BacktestKey,
    create_backtest_run,
)
from src.core import (
    ArtifactContractError,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.evaluation import AcceptanceStatus, EvaluationRunReference
from src.models.predictions import PredictionPartition


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _publish_source(
    paths: Paths,
    *,
    stage: ArtifactStage,
    name: str,
    marker: str,
    acceptance: str | None = None,
) -> tuple[ArtifactReference, str]:
    root = Path(paths.data_dir) / "test_sources" / marker
    root.mkdir(parents=True)
    payload = root / "payload.json"
    payload.write_text('{"ok": true}', encoding="utf-8")
    data_fingerprint = _digest(f"data:{marker}")
    manifest = ArtifactManifest.create(
        stage=stage,
        name=name,
        schema_version="1",
        storage_format="json",
        format_version="1",
        producer="test",
        configuration_fingerprint=_digest(f"config:{marker}"),
        data_fingerprint=data_fingerprint,
        code_version="test",
        partitions=(
            ArtifactPartition(
                relative_path=payload.name,
                sha256=sha256_file(payload),
                size_bytes=payload.stat().st_size,
                rows=1,
                partition_values={},
            ),
        ),
        rows=1,
        attributes=(
            {} if acceptance is None else {"acceptance_status": acceptance}
        ),
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return (
        manifest.reference(
            manifest_path=manifest_path.relative_to(paths.data_dir).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        ),
        data_fingerprint,
    )


def _inputs(paths: Paths) -> BacktestInputBundle:
    evaluation, evaluation_fingerprint = _publish_source(
        paths,
        stage=ArtifactStage.EVALUATION,
        name="model_evaluation:run",
        marker="evaluation",
        acceptance="pass",
    )
    processed, _ = _publish_source(
        paths,
        stage=ArtifactStage.PROCESSED,
        name="A",
        marker="processed-a",
    )
    context, _ = _publish_source(
        paths,
        stage=ArtifactStage.FEATURES,
        name="market_context",
        marker="context",
    )
    key = BacktestKey(
        strategy_name="stage_a_b_top3",
        horizon=5,
        partition=PredictionPartition.TEST,
        fold_ids=(0, 1),
    )
    return BacktestInputBundle(
        key=key,
        evaluation_reference=EvaluationRunReference(
            evaluation,
            evaluation_fingerprint,
            AcceptanceStatus.PASS,
        ),
        processed_market_references={"A": processed},
        diagnostic_context_reference=context,
        configuration_fingerprint=_digest("backtest-config"),
    )


def _payloads() -> BacktestArtifactPayloads:
    daily = pd.DataFrame(
        [
            {
                "Date": pd.Timestamp("2025-01-01"),
                "Equity": 1_000.0,
                "PortfolioReturn": 0.0,
                "BenchmarkReturn": 0.0,
                "ActiveReturn": 0.0,
                "Drawdown": 0.0,
                "CashWeight": 1.0,
                "GrossExposure": 0.0,
                "NetExposure": 0.0,
                "PositionCount": 0,
                "DailyTurnover": 0.0,
                "DailyTransactionCost": 0.0,
            },
            {
                "Date": pd.Timestamp("2025-01-02"),
                "Equity": 1_010.0,
                "PortfolioReturn": 0.01,
                "BenchmarkReturn": 0.005,
                "ActiveReturn": 0.005,
                "Drawdown": 0.0,
                "CashWeight": 1.0,
                "GrossExposure": 0.0,
                "NetExposure": 0.0,
                "PositionCount": 0,
                "DailyTurnover": 0.0,
                "DailyTransactionCost": 0.0,
            },
        ],
        columns=DAILY_PORTFOLIO_COLUMNS,
    )
    return BacktestArtifactPayloads(
        daily_portfolio=daily,
        orders=pd.DataFrame(columns=ORDER_COLUMNS),
        fills=pd.DataFrame(columns=FILL_COLUMNS),
        trades=pd.DataFrame(columns=TRADE_COLUMNS),
        positions=pd.DataFrame(columns=POSITION_COLUMNS),
        exposures=pd.DataFrame(columns=EXPOSURE_COLUMNS),
        metrics={
            "portfolio": {},
            "trades": {},
            "execution": {},
            "capacity": {},
            "execution_reasons": [],
            "acceptance": {
                "status": "not_evaluated",
                "rules": [],
                "data_fingerprint": None,
            },
            "lineage": {},
        },
        diagnostics={"regime": [], "sector": [], "lineage": {}},
    )


def _pickle_writer(frame: pd.DataFrame, path: Path) -> None:
    frame.to_pickle(path)


def _pickle_reader(path: Path) -> pd.DataFrame:
    return pd.read_pickle(path)


def test_backtest_publication_is_atomic_reusable_and_checksum_verified(
    tmp_path: Path,
) -> None:
    paths = Paths(project_root=tmp_path)
    inputs = _inputs(paths)
    payloads = _payloads()
    run = create_backtest_run(inputs, payloads)
    writer = BacktestArtifactWriter(paths, parquet_writer=_pickle_writer)

    first = writer.write(run, payloads, code_version="test-v1")
    second = writer.write(run, payloads, code_version="test-v1")
    reader = BacktestArtifactReader(paths, parquet_reader=_pickle_reader)
    latest = reader.latest(run.key)
    loaded = reader.read(latest)

    assert not first.reused
    assert second.reused
    assert first.reference == second.reference == latest
    assert loaded.run == run
    assert loaded.payloads.payload_fingerprints == payloads.payload_fingerprints
    assert first.artifact_dir.name == first.manifest.artifact_id
    assert set(first.artifact_dir.iterdir()) == {
        first.artifact_dir / "manifest.json",
        *(
            first.artifact_dir / value.relative_path
            for value in first.manifest.partitions
        ),
    }

    daily_path = first.artifact_dir / "daily_portfolio.parquet"
    daily_path.write_bytes(daily_path.read_bytes() + b"corrupt")
    with pytest.raises(ArtifactContractError, match="size mismatch"):
        reader.read(latest)


def test_failed_publication_never_activates_partial_generation(tmp_path: Path) -> None:
    paths = Paths(project_root=tmp_path)
    inputs = _inputs(paths)
    payloads = _payloads()
    run = create_backtest_run(inputs, payloads)
    calls = 0

    def fail_after_first(frame: pd.DataFrame, path: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected persistence failure")
        frame.to_pickle(path)

    writer = BacktestArtifactWriter(paths, parquet_writer=fail_after_first)
    with pytest.raises(RuntimeError, match="injected"):
        writer.write(run, payloads, code_version="test-v1")

    root = writer.key_root(run.key)
    assert not (root / "LATEST.json").exists()
    assert not tuple(root.glob(".tmp-*"))
    assert not tuple(
        value for value in root.iterdir() if value.is_dir() and not value.name.startswith(".")
    )
