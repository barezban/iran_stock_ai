"""Tests for deterministic, non-executable portfolio order intents."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    HoldingPosition,
    HoldingsSnapshot,
    OrderIntentReason,
    OrderIntentResult,
    OrderSide,
    PortfolioArtifactReader,
    PortfolioArtifactWriter,
    PortfolioAllocation,
    PortfolioConfig,
    PortfolioHoldingsValidator,
    PortfolioLineage,
    PortfolioOptimizationResult,
    PortfolioOrderIntentBuilder,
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


def _position(
    symbol: str,
    quantity: float,
    *,
    available: float | None = None,
    tradable: bool = True,
    price: float = 1_000.0,
) -> HoldingPosition:
    return HoldingPosition(
        symbol=symbol,
        quantity=quantity,
        available_quantity=quantity if available is None else available,
        average_cost=price,
        reference_price=price,
        sector=symbol,
        tradable=tradable,
    )


def _holdings(
    config: PortfolioConfig,
    *,
    cash: float,
    positions: tuple[HoldingPosition, ...],
):
    snapshot = HoldingsSnapshot(
        snapshot_id=_digest("holdings"),
        as_of_date=DATE,
        cash=cash,
        positions=positions,
    )
    return PortfolioHoldingsValidator(config).validate(snapshot, trading_date=DATE)


def _lineage(config: PortfolioConfig, holdings) -> PortfolioLineage:
    return PortfolioLineage(
        trading_date=DATE,
        prediction_reference=_reference(ArtifactStage.PREDICTIONS, "predictions"),
        prediction_data_fingerprint=_digest("prediction-data"),
        feature_reference=_reference(ArtifactStage.FEATURES, "features"),
        feature_data_fingerprint=_digest("feature-data"),
        champion_bundle_id=_digest("bundle"),
        champion_generation=2,
        champion_event_id=_digest("event"),
        holdings_snapshot_id=holdings.snapshot.snapshot_id,
        holdings_data_fingerprint=holdings.snapshot.data_fingerprint,
        configuration_fingerprint=config.configuration_fingerprint,
        output_schema_fingerprint=config.output_schema_fingerprint,
        requested_position_count=3,
    )


def _allocation(
    holdings,
    symbol: str,
    target_quantity: float,
    *,
    price: float = 1_000.0,
    capacity: float = 1_000_000.0,
) -> PortfolioAllocation:
    marked = next(
        (value for value in holdings.positions if value.symbol == symbol),
        None,
    )
    current_quantity = 0.0 if marked is None else marked.position.quantity
    current_weight = 0.0 if marked is None else marked.current_weight
    return PortfolioAllocation(
        symbol=symbol,
        sector=symbol,
        reference_price=price,
        current_quantity=current_quantity,
        target_quantity=target_quantity,
        current_weight=current_weight,
        target_weight=target_quantity * price / holdings.nav,
        expected_return=0.10,
        estimated_capacity=capacity,
        utility_contribution=0.01,
    )


def _optimization(
    config: PortfolioConfig,
    holdings,
    allocations: tuple[PortfolioAllocation, ...],
    *,
    solver: str = "test_solver",
) -> PortfolioOptimizationResult:
    turnover = sum(abs(value.weight_delta) for value in allocations)
    rate = config.objective.estimated_transaction_cost_bps / 10_000.0
    cost = sum(
        abs(value.quantity_delta) * value.reference_price * rate
        for value in allocations
    )
    target_value = sum(
        value.target_quantity * value.reference_price for value in allocations
    )
    return PortfolioOptimizationResult(
        lineage=_lineage(config, holdings),
        source_constraint_fingerprint=_digest("constraints"),
        allocations=allocations,
        portfolio_value=holdings.nav,
        cash_before=holdings.cash,
        target_cash=max(holdings.nav - target_value - cost, 0.0),
        turnover=turnover,
        estimated_transaction_cost=cost,
        objective_value=0.01,
        solver=solver,
        converged=True,
    )


def test_builds_buy_and_sell_intents_with_costs_and_stable_keys() -> None:
    base = PortfolioConfig()
    config = replace(
        base,
        constraints=replace(base.constraints, round_lot_size=10),
    )
    holdings = _holdings(
        config,
        cash=500_000.0,
        positions=(_position("AAA", 100.0),),
    )
    optimization = _optimization(
        config,
        holdings,
        (
            _allocation(holdings, "AAA", 80.0),
            _allocation(holdings, "BBB", 100.0),
        ),
    )
    builder = PortfolioOrderIntentBuilder(config)

    first = builder.build(optimization, holdings)
    repeated = builder.build(optimization, holdings)
    by_symbol = {value.symbol: value for value in first.intents}

    assert first.data_fingerprint == repeated.data_fingerprint
    assert tuple(value.idempotency_key for value in first.intents) == tuple(
        value.idempotency_key for value in repeated.intents
    )
    assert by_symbol["AAA"].side is OrderSide.SELL
    assert by_symbol["AAA"].quantity_delta == -20.0
    assert by_symbol["BBB"].side is OrderSide.BUY
    assert by_symbol["BBB"].quantity_delta == 100.0
    assert by_symbol["BBB"].estimated_transaction_cost == 1_000.0
    assert by_symbol["BBB"].net_notional == 101_000.0
    assert all(
        value.optimization_fingerprint == optimization.data_fingerprint
        for value in first.intents
    )


def test_rounds_trade_quantity_down_to_lots_and_records_reason() -> None:
    base = PortfolioConfig()
    config = replace(
        base,
        constraints=replace(base.constraints, round_lot_size=10),
    )
    holdings = _holdings(config, cash=1_000_000.0, positions=())
    optimization = _optimization(
        config,
        holdings,
        (_allocation(holdings, "AAA", 17.0),),
    )

    result = PortfolioOrderIntentBuilder(config).build(optimization, holdings)

    assert len(result.intents) == 1
    intent = result.intents[0]
    assert intent.quantity_delta == 10.0
    assert intent.target_quantity == 10.0
    assert OrderIntentReason.LOT_SIZE_ADJUSTED.value in intent.reason_codes


def test_suppresses_trade_below_minimum_value() -> None:
    base = PortfolioConfig()
    config = replace(
        base,
        constraints=replace(
            base.constraints,
            minimum_order_value=10_000.0,
        ),
    )
    holdings = _holdings(config, cash=1_000_000.0, positions=())
    optimization = _optimization(
        config,
        holdings,
        (_allocation(holdings, "AAA", 5.0),),
    )

    result = PortfolioOrderIntentBuilder(config).build(optimization, holdings)

    assert result.intents == ()


def test_sell_is_capped_by_available_quantity() -> None:
    base = PortfolioConfig()
    config = replace(
        base,
        constraints=replace(base.constraints, round_lot_size=10),
    )
    holdings = _holdings(
        config,
        cash=200_000.0,
        positions=(_position("AAA", 100.0, available=30.0),),
    )
    optimization = _optimization(
        config,
        holdings,
        (_allocation(holdings, "AAA", 0.0),),
    )

    result = PortfolioOrderIntentBuilder(config).build(optimization, holdings)
    intent = result.intents[0]

    assert intent.side is OrderSide.SELL
    assert intent.quantity_delta == -30.0
    assert intent.target_quantity == 70.0
    assert (
        OrderIntentReason.AVAILABLE_QUANTITY_LIMITED.value
        in intent.reason_codes
    )


def test_nontradable_or_zero_available_position_does_not_generate_sell() -> None:
    config = PortfolioConfig()
    holdings = _holdings(
        config,
        cash=200_000.0,
        positions=(_position("AAA", 100.0, tradable=False),),
    )
    optimization = _optimization(
        config,
        holdings,
        (_allocation(holdings, "AAA", 0.0),),
    )

    result = PortfolioOrderIntentBuilder(config).build(optimization, holdings)

    assert result.intents == ()


def test_buy_is_capped_by_estimated_capacity() -> None:
    config = PortfolioConfig()
    holdings = _holdings(config, cash=1_000_000.0, positions=())
    optimization = _optimization(
        config,
        holdings,
        (_allocation(holdings, "AAA", 100.0, capacity=40_000.0),),
    )

    intent = PortfolioOrderIntentBuilder(config).build(
        optimization,
        holdings,
    ).intents[0]

    assert intent.quantity_delta == 40.0
    assert intent.capacity_utilization == 1.0
    assert OrderIntentReason.CAPACITY_LIMITED.value in intent.reason_codes


def test_idempotency_key_is_scoped_to_optimization_fingerprint() -> None:
    config = PortfolioConfig()
    holdings = _holdings(config, cash=1_000_000.0, positions=())
    allocations = (_allocation(holdings, "AAA", 100.0),)
    first_optimization = _optimization(
        config,
        holdings,
        allocations,
        solver="solver-a",
    )
    second_optimization = _optimization(
        config,
        holdings,
        allocations,
        solver="solver-b",
    )
    builder = PortfolioOrderIntentBuilder(config)

    first = builder.build(first_optimization, holdings).intents[0]
    second = builder.build(second_optimization, holdings).intents[0]

    assert first.idempotency_key != second.idempotency_key


def test_rejects_holdings_lineage_drift() -> None:
    config = PortfolioConfig()
    holdings = _holdings(config, cash=1_000_000.0, positions=())
    optimization = _optimization(
        config,
        holdings,
        (_allocation(holdings, "AAA", 100.0),),
    )
    other = _holdings(config, cash=900_000.0, positions=())

    with pytest.raises(ArtifactContractError, match="holdings"):
        PortfolioOrderIntentBuilder(config).build(optimization, other)


def test_available_sell_limit_cannot_finance_unsafe_buys() -> None:
    config = PortfolioConfig()
    holdings = _holdings(
        config,
        cash=0.0,
        positions=(_position("OLD", 1_000.0, available=0.0),),
    )
    optimization = _optimization(
        config,
        holdings,
        (
            _allocation(holdings, "OLD", 0.0),
            _allocation(holdings, "NEW", 500.0),
        ),
    )

    with pytest.raises(ArtifactContractError, match="cash reserve"):
        PortfolioOrderIntentBuilder(config).build(optimization, holdings)


def _publishable_generation(config: PortfolioConfig):
    holdings = _holdings(
        config,
        cash=500_000.0,
        positions=(_position("AAA", 100.0),),
    )
    optimization = _optimization(
        config,
        holdings,
        (
            _allocation(holdings, "AAA", 80.0),
            _allocation(holdings, "BBB", 100.0),
        ),
    )
    intents = PortfolioOrderIntentBuilder(config).build(optimization, holdings)
    return optimization, intents


def test_atomically_publishes_decisions_and_intents_in_one_generation(
    tmp_path,
) -> None:
    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    optimization, intents = _publishable_generation(config)
    writer = PortfolioArtifactWriter(paths, config=config)

    reference = writer.publish(
        optimization,
        intents,
        code_version="test-version",
    )
    generation = reference.resolve(paths.data_dir).parent

    assert generation.parent.name == DATE.date().isoformat()
    assert generation.parent.parent.name == "portfolio"
    assert {value.name for value in generation.iterdir()} == {
        "decisions.joblib",
        "order_intents.joblib",
        "manifest.json",
    }
    loaded = PortfolioArtifactReader(paths).read(reference)
    assert loaded.optimization == optimization
    assert loaded.order_intents == intents
    assert loaded.manifest.attributes["prediction_artifact_id"] == (
        optimization.lineage.prediction_reference.artifact_id
    )
    assert loaded.manifest.attributes["champion_bundle_id"] == (
        optimization.lineage.champion_bundle_id
    )
    assert loaded.manifest.attributes["champion_event_id"] == (
        optimization.lineage.champion_event_id
    )
    assert loaded.manifest.attributes["champion_generation"] == 2
    assert loaded.manifest.attributes["feature_artifact_id"] == (
        optimization.lineage.feature_reference.artifact_id
    )
    assert loaded.manifest.attributes["holdings_snapshot_id"] == (
        optimization.lineage.holdings_snapshot_id
    )
    assert loaded.manifest.configuration_fingerprint == (
        config.configuration_fingerprint
    )


def test_repeated_publication_is_idempotent(tmp_path) -> None:
    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    optimization, intents = _publishable_generation(config)
    writer = PortfolioArtifactWriter(paths, config=config)

    first = writer.publish(optimization, intents, code_version="same-version")
    second = writer.publish(optimization, intents, code_version="same-version")

    assert first == second
    date_root = paths.prediction_data_dir / "portfolio" / DATE.date().isoformat()
    assert [value.name for value in date_root.iterdir()] == [first.artifact_id]


def test_interrupted_payload_write_never_exposes_partial_generation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.portfolio.artifact_writer as writer_module

    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    optimization, intents = _publishable_generation(config)
    original_dump = writer_module.joblib.dump
    calls = 0

    def interrupted_dump(value, path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("interrupted intent payload")
        return original_dump(value, path)

    monkeypatch.setattr(writer_module.joblib, "dump", interrupted_dump)

    with pytest.raises(OSError, match="interrupted intent"):
        PortfolioArtifactWriter(paths, config=config).publish(
            optimization,
            intents,
            code_version="test-version",
        )

    root = paths.prediction_data_dir / "portfolio"
    assert not tuple(root.glob(f"{DATE.date().isoformat()}/*/manifest.json"))
    assert not tuple((root / ".staging").iterdir())


def test_interrupted_atomic_rename_never_exposes_partial_generation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.portfolio.artifact_writer as writer_module

    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    optimization, intents = _publishable_generation(config)

    def interrupted_replace(*_args, **_kwargs):
        raise OSError("interrupted publication")

    monkeypatch.setattr(writer_module.os, "replace", interrupted_replace)

    with pytest.raises(OSError, match="interrupted publication"):
        PortfolioArtifactWriter(paths, config=config).publish(
            optimization,
            intents,
            code_version="test-version",
        )

    root = paths.prediction_data_dir / "portfolio"
    assert not tuple(root.glob(f"{DATE.date().isoformat()}/*/manifest.json"))
    assert not tuple((root / ".staging").iterdir())


def test_reader_detects_corrupted_generation_payload(tmp_path) -> None:
    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    optimization, intents = _publishable_generation(config)
    reference = PortfolioArtifactWriter(paths, config=config).publish(
        optimization,
        intents,
        code_version="test-version",
    )
    payload = reference.resolve(paths.data_dir).parent / "order_intents.joblib"
    payload.write_bytes(b"corrupted")

    with pytest.raises(ArtifactContractError, match="size mismatch|checksum"):
        PortfolioArtifactReader(paths).read(reference)


def test_writer_rejects_mismatched_optimization_lineage(tmp_path) -> None:
    config = PortfolioConfig()
    paths = Paths(project_root=tmp_path)
    optimization, intents = _publishable_generation(config)
    mismatched = OrderIntentResult(
        lineage=optimization.lineage,
        optimization_fingerprint=_digest("different-optimization"),
        intents=(),
    )

    with pytest.raises(ArtifactContractError, match="not generated"):
        PortfolioArtifactWriter(paths, config=config).publish(
            optimization,
            mismatched,
            code_version="test-version",
        )
