"""End-to-end and fail-closed tests for daily portfolio construction."""

from __future__ import annotations

import socket
from dataclasses import replace
from pathlib import Path

import joblib
import pandas as pd
import pytest

from config.paths import Paths
from src.core.artifacts import (
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.inference import (
    DAILY_INFERENCE_FORMAT_VERSION,
    DAILY_PREDICTION_PAYLOAD,
    DailyInferenceConfig,
)
from src.portfolio import (
    DECISION_AUDIT_SCHEMA_FINGERPRINT,
    DECISION_AUDIT_SCHEMA_VERSION,
    CandidateSelectionConfig,
    ConstraintRejectionReason,
    CovarianceSnapshot,
    HoldingPosition,
    HoldingsSnapshot,
    HorizonRejectionReason,
    PortfolioArtifactReader,
    PortfolioCandidateSelector,
    PortfolioConfig,
    PortfolioConstraintConfig,
    PortfolioConstraintEvaluator,
    PortfolioDecisionCoordinator,
    PortfolioDecisionAuditAssembler,
    PortfolioDecisionRequest,
    PortfolioHoldingsValidator,
    PortfolioHorizonCombiner,
    PortfolioObjectiveConfig,
    PortfolioRiskFilter,
    PortfolioPredictionInputValidator,
    RiskRejectionReason,
    HorizonDecisionStatus,
    SymbolDecisionStatus,
    TradabilityRecord,
    TradabilitySnapshot,
)


DATE = pd.Timestamp("2026-09-07")
SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")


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


def _lineage_columns(key, config: DailyInferenceConfig) -> tuple[str, str]:
    prefix = config.lineage_prefix(key)
    return f"{prefix}ModelArtifactId", f"{prefix}FeatureSchemaFingerprint"


def _artifact_columns(frame: pd.DataFrame) -> tuple[ArtifactColumn, ...]:
    identity = {"Date", "Symbol", "Horizon"}
    lineage = {
        name
        for name in frame.columns
        if name.endswith("ArtifactId")
        or name.endswith("Fingerprint")
        or name.startswith("Champion")
    }
    return tuple(
        ArtifactColumn(
            name,
            str(frame[name].dtype),
            bool(frame[name].isna().any()),
            (
                "identity"
                if name in identity
                else "lineage"
                if name in lineage
                else "prediction"
            ),
        )
        for name in frame.columns
    )


def _scores(symbols: tuple[str, ...]) -> dict[int, dict[str, float]]:
    base = {
        "AAA": 1.00,
        "BBB": 1.00,
        "CCC": 0.90,
        "DDD": 0.80,
        "EEE": 0.70,
        "FFF": 0.60,
    }
    return {horizon: {symbol: base[symbol] for symbol in symbols} for horizon in (5, 10)}


def _prediction_artifact(
    paths: Paths,
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    horizons: tuple[int, ...] = (5, 10),
    overrides: dict[tuple[str, int], dict[str, float]] | None = None,
    target_schema_version: str = "1",
) -> tuple[ArtifactReference, dict[str, object]]:
    """Publish one inference-compatible prediction generation for integration tests."""
    inference = DailyInferenceConfig(target_schema_version=target_schema_version)
    score_by_horizon = _scores(symbols)
    override_values = overrides or {}
    rows: list[dict[str, object]] = []
    for horizon in horizons:
        ordered = sorted(
            symbols,
            key=lambda symbol: (-score_by_horizon[horizon][symbol], symbol),
        )
        ranks = {symbol: index + 1 for index, symbol in enumerate(ordered)}
        for symbol in symbols:
            values = {
                "expected_return": 0.12,
                "downside_risk": 0.06,
                "uncertainty": 0.12,
                "return_probability": 0.80,
                "drawdown_safety_probability": 0.85,
                "time_to_peak": 3.0,
            }
            values.update(override_values.get((symbol, horizon), {}))
            q50 = values["expected_return"]
            q10 = q50 - values["downside_risk"]
            q90 = q10 + values["uncertainty"]
            if not q10 <= q50 <= q90:
                raise ValueError("Test prediction overrides must define valid quantiles.")
            row: dict[str, object] = {
                "Date": DATE,
                "Symbol": symbol,
                "Horizon": horizon,
                "MaximumReturnRawQ10": q10,
                "MaximumReturnRawQ50": q50,
                "MaximumReturnRawQ90": q90,
                "MaximumReturnQ10": q10,
                "MaximumReturnQ50": q50,
                "MaximumReturnQ90": q90,
                "MaximumReturnQuantileCrossingCorrected": False,
                "TimeToPeakRawQ10": max(values["time_to_peak"] - 1.0, 0.0),
                "TimeToPeakRawQ50": values["time_to_peak"],
                "TimeToPeakRawQ90": values["time_to_peak"] + 1.0,
                "TimeToPeakQ10": max(values["time_to_peak"] - 1.0, 0.0),
                "TimeToPeakQ50": values["time_to_peak"],
                "TimeToPeakQ90": values["time_to_peak"] + 1.0,
                "TimeToPeakQuantileCrossingCorrected": False,
                "RankingScore": score_by_horizon[horizon][symbol],
                "DailyRank": ranks[symbol],
                "ExpectedReturn": q50,
                "UpsidePotential": q90 - q50,
                "DownsideRisk": q50 - q10,
                "Uncertainty": q90 - q10,
                "SkewnessProxy": (q90 - q50) - (q50 - q10),
                "RiskAdjustedForecastScore": q50 / (q90 - q10 + 1e-8),
            }
            pre_peak_prefix = (
                "MaximumDrawdown"
                if target_schema_version == "1"
                else "PrePeakDrawdown"
            )
            downside_routes = [(pre_peak_prefix, (0.01, 0.03, 0.05))]
            if target_schema_version == "2":
                downside_routes.append(
                    ("MaximumAdverseExcursion", (0.02, 0.06, 0.10))
                )
            for prefix, quantiles in downside_routes:
                for level, value in zip((10, 50, 90), quantiles, strict=True):
                    row[f"{prefix}RawQ{level}"] = value
                    row[f"{prefix}Q{level}"] = value
                row[f"{prefix}QuantileCrossingCorrected"] = False
            for _, prefix in inference.classification_target_routes:
                probability = (
                    values["return_probability"]
                    if prefix.startswith("ReturnAtLeast")
                    else values["drawdown_safety_probability"]
                )
                row[f"{prefix}RawProbability"] = probability
                row[f"{prefix}CalibratedProbability"] = probability
            rows.append(row)
    frame = pd.DataFrame(rows)

    bundle = _reference(ArtifactStage.MODELS, "champion-bundle")
    event = _reference(ArtifactStage.MODELS, "champion-event")
    feature = _reference(ArtifactStage.FEATURES, "daily-feature")
    common = {
        "ChampionBundleId": bundle.artifact_id,
        "ChampionGeneration": 7,
        "ChampionEventId": event.artifact_id,
        "FeatureArtifactId": feature.artifact_id,
        "FeatureDataFingerprint": _digest("daily-feature-data"),
        "InferenceConfigurationFingerprint": inference.configuration_fingerprint,
    }
    for name, value in common.items():
        frame[name] = value

    attributes: dict[str, object] = {
        "artifact_kind": "daily_champion_predictions",
        "champion_bundle_id": bundle.artifact_id,
        "champion_bundle_fingerprint": _digest("champion-bundle-data"),
        "champion_event_id": event.artifact_id,
        "champion_generation": 7,
        "feature_artifact_id": feature.artifact_id,
        "feature_manifest_path": feature.manifest_path,
        "feature_manifest_sha256": feature.manifest_sha256,
        "feature_schema_version": feature.schema_version,
        "feature_data_fingerprint": _digest("daily-feature-data"),
        "selected_trading_date": DATE.date().isoformat(),
        "inference_date": DATE.date().isoformat(),
        "output_schema_version": inference.output.schema_version,
        "inference_configuration_fingerprint": inference.configuration_fingerprint,
        "training_configuration_fingerprint": _digest("training-config"),
        "row_count": len(frame),
        "symbol_count": len(symbols),
        "horizon_count": len(horizons),
        "model_count": len(inference.expected_model_keys()),
        "feature_schema_count": len(inference.expected_model_keys()),
    }
    model_sources: list[ArtifactReference] = []
    for key in inference.expected_model_keys():
        model = _reference(ArtifactStage.MODELS, f"model:{key.name}")
        schema = _digest(f"schema:{key.name}")
        model_column, schema_column = _lineage_columns(key, inference)
        if model_column not in frame:
            frame[model_column] = model.artifact_id
            frame[schema_column] = schema
        rows_for_horizon = frame["Horizon"] == key.horizon
        frame.loc[rows_for_horizon, model_column] = model.artifact_id
        frame.loc[rows_for_horizon, schema_column] = schema
        attributes[f"model_artifact_id:{key.name}"] = model.artifact_id
        attributes[f"feature_schema_fingerprint:{key.name}"] = schema
        model_sources.append(model)

    frame = frame.loc[:, list(inference.output.columns)]
    staging = Path(paths.data_dir) / "test-staging"
    staging.mkdir(parents=True, exist_ok=True)
    payload = staging / DAILY_PREDICTION_PAYLOAD
    joblib.dump(frame, payload)
    partition = ArtifactPartition(
        relative_path=DAILY_PREDICTION_PAYLOAD,
        sha256=sha256_file(payload),
        size_bytes=payload.stat().st_size,
        rows=len(frame),
    )
    sources = tuple(
        sorted(
            (bundle, event, feature, *model_sources),
            key=lambda value: value.artifact_id,
        )
    )
    manifest = ArtifactManifest.create(
        stage=ArtifactStage.PREDICTIONS,
        name=f"daily_champion_predictions:{DATE.date().isoformat()}",
        schema_version=inference.output.schema_version,
        storage_format="joblib",
        format_version=DAILY_INFERENCE_FORMAT_VERSION,
        producer="portfolio-end-to-end-test",
        configuration_fingerprint=inference.configuration_fingerprint,
        data_fingerprint=fingerprint(frame),
        code_version="test-version",
        source_artifacts=sources,
        columns=_artifact_columns(frame),
        partitions=(partition,),
        rows=len(frame),
        attributes=attributes,
    )
    generation = (
        Path(paths.prediction_data_dir)
        / "daily"
        / DATE.date().isoformat()
        / manifest.artifact_id
    )
    generation.mkdir(parents=True)
    payload.replace(generation / DAILY_PREDICTION_PAYLOAD)
    manifest_path = generation / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return (
        manifest.reference(
            manifest_path=manifest_path.relative_to(paths.data_dir).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        ),
        attributes,
    )


def _config(
    *,
    top_k: int = 3,
    constraints: PortfolioConstraintConfig | None = None,
    objective: PortfolioObjectiveConfig | None = None,
    target_schema_version: str = "1",
) -> PortfolioConfig:
    base = PortfolioConfig(target_schema_version=target_schema_version)
    return replace(
        base,
        candidate_selection=CandidateSelectionConfig(top_k=top_k),
        constraints=constraints
        or replace(
            base.constraints,
            maximum_position_weight=0.35,
            maximum_sector_weight=0.50,
            minimum_cash_reserve=0.15,
            maximum_turnover=2.0,
            minimum_average_daily_value=100_000.0,
            maximum_value_participation=0.10,
            minimum_order_value=10_000.0,
        ),
        objective=objective or base.objective,
    )


def _holdings(
    *,
    date: pd.Timestamp = DATE,
    cash: float = 900_000.0,
    positions: tuple[HoldingPosition, ...] | None = None,
) -> HoldingsSnapshot:
    if positions is None:
        positions = (
            HoldingPosition(
                symbol="AAA",
                quantity=100.0,
                available_quantity=100.0,
                average_cost=1_000.0,
                reference_price=1_000.0,
                sector="Shared",
            ),
        )
    return HoldingsSnapshot(
        snapshot_id=_digest(f"holdings:{date.date()}:{cash}:{positions}"),
        as_of_date=date,
        cash=cash,
        positions=positions,
    )


def _tradability(
    *,
    unsafe: dict[str, dict[str, object]] | None = None,
) -> TradabilitySnapshot:
    overrides = unsafe or {}
    records = []
    for symbol in SYMBOLS:
        values: dict[str, object] = {
            "sector": "Shared" if symbol in {"AAA", "BBB"} else symbol,
            "reference_price": 1_000.0,
            "average_daily_value": 10_000_000.0,
            "tradable": True,
            "suspended": False,
        }
        values.update(overrides.get(symbol, {}))
        records.append(TradabilityRecord(symbol=symbol, **values))
    return TradabilitySnapshot(
        trading_date=DATE,
        source_reference=_reference(ArtifactStage.PROCESSED, "daily-market-state"),
        source_data_fingerprint=_digest("daily-market-state-data"),
        records=tuple(records),
    )


def _covariance(
    symbols: tuple[str, ...],
    variances: tuple[float, ...],
    *,
    shrinkage: float = 0.10,
) -> CovarianceSnapshot:
    matrix = tuple(
        tuple(
            variance if row == column else 0.0
            for column in range(len(symbols))
        )
        for row, variance in enumerate(variances)
    )
    return CovarianceSnapshot(
        as_of_date=DATE,
        symbols=symbols,
        covariance_matrix=matrix,
        observation_count=60,
        shrinkage=shrinkage,
        source_reference=_reference(ArtifactStage.PROCESSED, "daily-covariance"),
        source_data_fingerprint=_digest("daily-covariance-data"),
    )


class _PipelineProbe:
    """Delegate to real stages while retaining their lightweight contracts."""

    def __init__(self, config: PortfolioConfig) -> None:
        self.selector = PortfolioCandidateSelector(config)
        self.risk_filter = PortfolioRiskFilter(config)
        self.combiner = PortfolioHorizonCombiner(config)
        self.constraints = PortfolioConstraintEvaluator(config)
        self.selection = None
        self.filtered = None
        self.combined = None
        self.constrained = None

    def select(self, predictions):
        self.selection = self.selector.select(predictions)
        return self.selection

    def apply(self, selection):
        self.filtered = self.risk_filter.apply(selection)
        return self.filtered

    def combine(self, filtered):
        self.combined = self.combiner.combine(filtered)
        return self.combined

    def evaluate(self, combination, tradability):
        self.constrained = self.constraints.evaluate(combination, tradability)
        return self.constrained


def _coordinator(
    paths: Paths,
    config: PortfolioConfig,
    *,
    probe: _PipelineProbe | None = None,
) -> PortfolioDecisionCoordinator:
    return PortfolioDecisionCoordinator(
        paths,
        config=config,
        candidate_selector=probe,
        risk_filter=probe,
        horizon_combiner=probe,
        constraint_evaluator=probe,
    )


def _audit(
    paths: Paths,
    config: PortfolioConfig,
    request: PortfolioDecisionRequest,
    tradability: TradabilitySnapshot,
    probe: _PipelineProbe,
    generation,
):
    assert probe.selection is not None
    assert probe.filtered is not None
    assert probe.combined is not None
    assert probe.constrained is not None
    validated = PortfolioPredictionInputValidator(paths, config=config).read(request)
    holdings = PortfolioHoldingsValidator(config).validate(
        request.holdings,
        trading_date=validated.trading_date,
    )
    loaded = PortfolioArtifactReader(paths).read(generation)
    return PortfolioDecisionAuditAssembler(config).assemble(
        predictions=validated,
        holdings=holdings,
        selection=probe.selection,
        risk_filter=probe.filtered,
        combination=probe.combined,
        constraints=probe.constrained,
        optimization=loaded.optimization,
        order_intents=loaded.order_intents,
        tradability=tradability,
    )


def test_complete_two_horizon_funnel_is_deterministic_and_auditable(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise top-k, covariance, limits, persistence, and the broker boundary."""
    paths = Paths(project_root=tmp_path)
    base = PortfolioConfig()
    config = _config(
        objective=replace(
            base.objective,
            covariance_risk_penalty=10.0,
            turnover_penalty=0.0,
            transaction_cost_penalty=0.0,
        )
    )
    prediction, attributes = _prediction_artifact(paths)
    holdings = _holdings()
    request = PortfolioDecisionRequest(prediction, holdings, position_count=3)
    tradability = _tradability(
        unsafe={"AAA": {"average_daily_value": 1_500_000.0}}
    )
    covariance = _covariance(("AAA", "BBB", "CCC"), (0.01, 0.01, 1.0))
    probe = _PipelineProbe(config)
    coordinator = _coordinator(paths, config, probe=probe)

    def reject_network(*_args, **_kwargs):
        raise AssertionError("Portfolio construction attempted a network/broker call.")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    first = coordinator.run(
        request,
        tradability=tradability,
        covariance=covariance,
        code_version="portfolio-e2e-v1",
    )
    repeated = coordinator.run(
        request,
        tradability=tradability,
        covariance=covariance,
        code_version="portfolio-e2e-v1",
    )

    assert first == repeated
    assert first.generation_reference == repeated.generation_reference
    assert len(first.selected_symbols) == 3
    assert probe.selection is not None
    selected_by_horizon = {
        horizon: tuple(
            value.symbol
            for value in probe.selection.candidates
            if value.horizon == horizon
        )
        for horizon in config.horizons
    }
    assert selected_by_horizon == {
        5: ("AAA", "BBB", "CCC"),
        10: ("AAA", "BBB", "CCC"),
    }

    loaded = PortfolioArtifactReader(paths).read(first.generation_reference)
    optimization = loaded.optimization
    allocations = {value.symbol: value for value in optimization.allocations}
    assert optimization.used_covariance
    assert not optimization.fallback_used
    assert allocations["CCC"].target_weight < allocations["BBB"].target_weight
    assert all(
        value.target_weight <= config.constraints.maximum_position_weight + 1e-8
        for value in allocations.values()
    )
    assert (
        allocations["AAA"].target_weight + allocations["BBB"].target_weight
        <= config.constraints.maximum_sector_weight + 1e-8
    )
    assert (
        (
            allocations["AAA"].target_quantity
            - allocations["AAA"].current_quantity
        )
        * allocations["AAA"].reference_price
        <= allocations["AAA"].estimated_capacity + 1e-8
    )
    assert optimization.target_cash >= (
        config.constraints.minimum_cash_reserve * optimization.portfolio_value
    )
    assert optimization.turnover <= config.constraints.maximum_turnover + 1e-8
    assert optimization.turnover > 0.0
    assert optimization.estimated_transaction_cost > 0.0
    assert len(loaded.order_intents.intents) > 0
    assert all(
        value.estimated_transaction_cost > 0.0
        for value in loaded.order_intents.intents
    )

    lineage = optimization.lineage
    assert lineage.prediction_reference == prediction
    assert lineage.champion_bundle_id == attributes["champion_bundle_id"]
    assert lineage.champion_event_id == attributes["champion_event_id"]
    assert lineage.champion_generation == attributes["champion_generation"]
    assert loaded.manifest.attributes["prediction_artifact_id"] == prediction.artifact_id
    assert loaded.manifest.attributes["champion_bundle_id"] == lineage.champion_bundle_id
    assert loaded.manifest.attributes["champion_event_id"] == lineage.champion_event_id

    audit = _audit(
        paths,
        config,
        request,
        tradability,
        probe,
        first.generation_reference,
    )
    repeated_audit = _audit(
        paths,
        config,
        request,
        tradability,
        probe,
        repeated.generation_reference,
    )
    assert audit.data_fingerprint == repeated_audit.data_fingerprint
    assert audit.schema_version == DECISION_AUDIT_SCHEMA_VERSION
    assert audit.schema_fingerprint == DECISION_AUDIT_SCHEMA_FINGERPRINT
    assert len(audit.horizon_records) == len(SYMBOLS) * len(config.horizons)
    assert audit.selected_symbols == tuple(sorted(first.selected_symbols))
    horizon_by_identity = {
        (value.symbol, value.horizon): value for value in audit.horizon_records
    }
    assert horizon_by_identity[("AAA", 5)].status is (
        HorizonDecisionStatus.RISK_APPROVED
    )
    assert horizon_by_identity[("DDD", 5)].status is (
        HorizonDecisionStatus.NOT_IN_TOP_K
    )
    assert horizon_by_identity[("AAA", 5)].return_raw_probability == 0.80
    assert horizon_by_identity[("AAA", 5)].return_calibrated_probability == 0.80
    assert horizon_by_identity[("AAA", 5)].pre_peak_drawdown_q50 == 0.03
    assert horizon_by_identity[("AAA", 5)].maximum_adverse_excursion_q50 is None
    assert (
        horizon_by_identity[("AAA", 5)].downside_safety_target
        == "Target_DrawdownAtMost5Pct"
    )
    symbol_by_name = {value.symbol: value for value in audit.symbol_records}
    assert symbol_by_name["AAA"].status is SymbolDecisionStatus.SELECTED
    assert symbol_by_name["DDD"].status is SymbolDecisionStatus.NOT_IN_TOP_K
    assert symbol_by_name["AAA"].combined_expected_return == 0.12
    assert symbol_by_name["AAA"].sector == "Shared"
    assert symbol_by_name["AAA"].estimated_capacity == 150_000.0
    assert symbol_by_name["AAA"].order_intent_id is not None


def test_schema_v2_portfolio_audit_keeps_pre_peak_and_mae_evidence(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = _config(top_k=3, target_schema_version="2")
    prediction, _ = _prediction_artifact(
        paths,
        target_schema_version="2",
    )
    request = PortfolioDecisionRequest(
        prediction,
        _holdings(),
        position_count=2,
    )
    tradability = _tradability()
    probe = _PipelineProbe(config)

    result = _coordinator(paths, config, probe=probe).run(
        request,
        tradability=tradability,
        code_version="schema-v2-test",
    )
    assert result.generation_reference is not None
    loaded = PortfolioArtifactReader(paths).read(result.generation_reference)
    audit = _audit(
        paths,
        config,
        request,
        tradability,
        probe,
        result.generation_reference,
    )

    assert loaded.manifest.schema_version == "2"
    assert loaded.manifest.attributes["target_schema_version"] == "2"
    assert audit.lineage.target_schema_version == "2"
    assert audit.horizon_records
    record = audit.horizon_records[0]
    assert record.pre_peak_drawdown_q50 == pytest.approx(0.03)
    assert record.maximum_adverse_excursion_q50 == pytest.approx(0.06)
    assert (
        record.downside_safety_target
        == "Target_MaxAdverseExcursionAtMost5Pct"
    )
    assert record.downside_calibrated_safety_probability == pytest.approx(0.85)
    assert {
        value.downside_safety_target for value in audit.symbol_records
    } == {"Target_MaxAdverseExcursionAtMost5Pct"}


@pytest.mark.parametrize("position_count", (1, 2, 4))
def test_user_request_determines_final_position_count(
    tmp_path,
    position_count: int,
) -> None:
    paths = Paths(project_root=tmp_path)
    config = _config(top_k=6)
    prediction, _ = _prediction_artifact(paths)
    request = PortfolioDecisionRequest(
        prediction,
        _holdings(cash=1_000_000.0, positions=()),
        position_count=position_count,
    )

    result = _coordinator(paths, config).run(
        request,
        tradability=_tradability(),
        code_version="portfolio-user-cardinality-v1",
    )

    assert len(result.selected_symbols) == position_count
    loaded = PortfolioArtifactReader(paths).read(result.generation_reference)
    assert loaded.optimization.lineage.requested_position_count == position_count
    assert loaded.manifest.attributes["requested_position_count"] == position_count


def test_funnel_records_all_failures_and_holds_cash_when_candidates_are_unsafe(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    base = PortfolioConfig()
    constraints = replace(
        base.constraints,
        maximum_position_weight=0.35,
        maximum_sector_weight=0.60,
        minimum_cash_reserve=0.10,
        maximum_turnover=2.0,
        minimum_average_daily_value=1_000_000.0,
        maximum_value_participation=0.10,
        minimum_order_value=50_000.0,
    )
    config = _config(top_k=6, constraints=constraints)
    unsafe_risk = {
        ("CCC", horizon): {
            "expected_return": -0.01,
            "downside_risk": 0.20,
            "uncertainty": 0.30,
            "return_probability": 0.10,
            "drawdown_safety_probability": 0.10,
        }
        for horizon in config.horizons
    }
    unsafe_risk[("DDD", 10)] = {"return_probability": 0.10}
    prediction, _ = _prediction_artifact(paths, overrides=unsafe_risk)
    request = PortfolioDecisionRequest(
        prediction,
        _holdings(cash=1_000_000.0, positions=()),
        position_count=3,
    )
    tradability = _tradability(
        unsafe={
            "EEE": {"tradable": False},
            "FFF": {"average_daily_value": 100_000.0},
        }
    )
    probe = _PipelineProbe(config)

    result = _coordinator(paths, config, probe=probe).run(
        request,
        tradability=tradability,
        code_version="portfolio-e2e-v1",
    )

    assert probe.filtered is not None
    ccc_rejections = [
        value for value in probe.filtered.rejected if value.symbol == "CCC"
    ]
    assert len(ccc_rejections) == 2
    expected_risk_reasons = {
        RiskRejectionReason.EXPECTED_RETURN_BELOW_MINIMUM.value,
        RiskRejectionReason.RETURN_PROBABILITY_BELOW_MINIMUM.value,
        RiskRejectionReason.DRAWDOWN_SAFETY_PROBABILITY_BELOW_MINIMUM.value,
        RiskRejectionReason.DOWNSIDE_RISK_ABOVE_MAXIMUM.value,
        RiskRejectionReason.UNCERTAINTY_ABOVE_MAXIMUM.value,
    }
    assert all(set(value.reason_codes) == expected_risk_reasons for value in ccc_rejections)

    assert probe.combined is not None
    combined_rejections = {value.symbol: value for value in probe.combined.rejected}
    assert combined_rejections["DDD"].reason_codes == (
        HorizonRejectionReason.INCOMPLETE_HORIZON_COVERAGE.value,
    )

    assert probe.constrained is not None
    constraint_rejections = {
        value.symbol: set(value.reason_codes) for value in probe.constrained.rejected
    }
    assert ConstraintRejectionReason.NOT_TRADABLE.value in constraint_rejections["EEE"]
    assert (
        ConstraintRejectionReason.BELOW_MINIMUM_AVERAGE_DAILY_VALUE.value
        in constraint_rejections["FFF"]
    )
    assert result.selected_symbols == ()
    assert result.order_intent_count == 0
    loaded = PortfolioArtifactReader(paths).read(result.generation_reference)
    assert loaded.optimization.allocations == ()
    assert loaded.optimization.target_cash == request.holdings.cash

    audit = _audit(
        paths,
        config,
        request,
        tradability,
        probe,
        result.generation_reference,
    )
    symbol_by_name = {value.symbol: value for value in audit.symbol_records}
    assert symbol_by_name["CCC"].status is SymbolDecisionStatus.RISK_REJECTED
    assert set(symbol_by_name["CCC"].reason_codes).issuperset(
        expected_risk_reasons
    )
    assert symbol_by_name["DDD"].status is SymbolDecisionStatus.RISK_REJECTED
    assert symbol_by_name["EEE"].status is SymbolDecisionStatus.CONSTRAINT_REJECTED
    assert symbol_by_name["FFF"].status is SymbolDecisionStatus.CONSTRAINT_REJECTED


def test_missing_prediction_horizon_is_rejected_before_portfolio_construction(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    prediction, _ = _prediction_artifact(paths, horizons=(5,))
    request = PortfolioDecisionRequest(prediction, _holdings(), position_count=3)

    with pytest.raises(ArtifactContractError, match="horizon coverage"):
        _coordinator(paths, _config()).run(
            request,
            tradability=_tradability(),
            code_version="portfolio-e2e-v1",
        )

    assert not (
        Path(paths.prediction_data_dir) / "portfolio" / DATE.date().isoformat()
    ).exists()


def test_stale_holdings_are_rejected_using_explicit_trading_sessions(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    prediction, _ = _prediction_artifact(paths)
    stale_date = DATE - pd.Timedelta(days=4)
    request = PortfolioDecisionRequest(
        prediction,
        _holdings(date=stale_date, cash=1_000_000.0, positions=()),
        position_count=3,
    )

    with pytest.raises(ArtifactContractError, match="2 trading sessions old"):
        _coordinator(paths, _config()).run(
            request,
            tradability=_tradability(),
            trading_sessions=(stale_date, DATE - pd.Timedelta(days=1), DATE),
            code_version="portfolio-e2e-v1",
        )


def test_cost_and_turnover_penalties_reduce_end_to_end_rebalancing(tmp_path) -> None:
    positions = tuple(
        HoldingPosition(
            symbol=symbol,
            quantity=200.0,
            available_quantity=200.0,
            average_cost=1_000.0,
            reference_price=1_000.0,
            sector="Shared" if symbol in {"AAA", "BBB"} else symbol,
        )
        for symbol in ("AAA", "BBB", "CCC")
    )
    base = PortfolioConfig()
    common_constraints = replace(
        base.constraints,
        maximum_position_weight=0.35,
        maximum_sector_weight=0.50,
        minimum_cash_reserve=0.10,
        maximum_turnover=2.0,
        minimum_average_daily_value=100_000.0,
        maximum_value_participation=0.10,
        minimum_order_value=1_000.0,
    )
    low_objective = replace(
        base.objective,
        covariance_risk_penalty=1.0,
        turnover_penalty=0.0,
        transaction_cost_penalty=0.0,
    )
    high_objective = replace(
        low_objective,
        turnover_penalty=10.0,
        transaction_cost_penalty=1_000.0,
    )

    observed = []
    for label, objective in (("low", low_objective), ("high", high_objective)):
        paths = Paths(project_root=tmp_path / label)
        config = _config(constraints=common_constraints, objective=objective)
        prediction, _ = _prediction_artifact(paths)
        holdings = _holdings(cash=400_000.0, positions=positions)
        result = _coordinator(paths, config).run(
            PortfolioDecisionRequest(prediction, holdings, position_count=3),
            tradability=_tradability(),
            covariance=_covariance(("AAA", "BBB", "CCC"), (0.01, 0.01, 0.01)),
            code_version="portfolio-e2e-v1",
        )
        observed.append(
            PortfolioArtifactReader(paths).read(result.generation_reference).optimization
        )

    low, high = observed
    assert low.used_covariance and high.used_covariance
    assert high.turnover < low.turnover
    assert high.estimated_transaction_cost < low.estimated_transaction_cost


def test_interrupted_atomic_publication_exposes_no_portfolio_generation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.portfolio.artifact_writer as writer_module

    paths = Paths(project_root=tmp_path)
    prediction, _ = _prediction_artifact(paths)
    request = PortfolioDecisionRequest(prediction, _holdings(), position_count=3)

    def interrupt(*_args, **_kwargs):
        raise OSError("simulated interrupted atomic publication")

    monkeypatch.setattr(writer_module.os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted atomic publication"):
        _coordinator(paths, _config()).run(
            request,
            tradability=_tradability(),
            code_version="portfolio-e2e-v1",
        )

    root = Path(paths.prediction_data_dir) / "portfolio"
    assert not tuple(root.glob(f"{DATE.date().isoformat()}/*/manifest.json"))
    assert not tuple((root / ".staging").iterdir())
