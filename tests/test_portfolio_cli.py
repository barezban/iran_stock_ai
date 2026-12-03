"""Operational CLI contract for explicit daily portfolio construction."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from config.paths import Paths
from config.settings import Settings
from scripts import build_portfolio
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    CovarianceSnapshot,
    HoldingPosition,
    HoldingsSnapshot,
    PortfolioDecisionRequest,
    PortfolioDecisionResult,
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


def _holdings() -> HoldingsSnapshot:
    return HoldingsSnapshot(
        snapshot_id=_digest("holdings"),
        as_of_date=DATE,
        cash=500_000.0,
        positions=(
            HoldingPosition(
                symbol="AAA",
                quantity=100.0,
                available_quantity=80.0,
                average_cost=900.0,
                reference_price=1_000.0,
                sector="A",
            ),
        ),
    )


def _tradability() -> TradabilitySnapshot:
    return TradabilitySnapshot(
        trading_date=DATE,
        source_reference=_reference(ArtifactStage.PROCESSED, "market-state"),
        source_data_fingerprint=_digest("market-data"),
        records=(
            TradabilityRecord(
                symbol="AAA",
                sector="A",
                reference_price=1_000.0,
                average_daily_value=10_000_000.0,
                tradable=True,
                suspended=False,
            ),
        ),
    )


def _covariance() -> CovarianceSnapshot:
    return CovarianceSnapshot(
        as_of_date=DATE,
        symbols=("AAA",),
        covariance_matrix=((0.01,),),
        observation_count=60,
        shrinkage=0.10,
        source_reference=_reference(ArtifactStage.PROCESSED, "returns"),
        source_data_fingerprint=_digest("return-data"),
    )


def _snapshot_payload(snapshot: HoldingsSnapshot) -> dict[str, object]:
    return {
        "snapshot_id": snapshot.snapshot_id,
        "as_of_date": snapshot.as_of_date.date().isoformat(),
        "cash": snapshot.cash,
        "currency": snapshot.currency,
        "positions": [
            {
                "symbol": value.symbol,
                "quantity": value.quantity,
                "available_quantity": value.available_quantity,
                "average_cost": value.average_cost,
                "reference_price": value.reference_price,
                "sector": value.sector,
                "tradable": value.tradable,
            }
            for value in snapshot.positions
        ],
        "data_fingerprint": snapshot.data_fingerprint,
    }


def _tradability_payload(snapshot: TradabilitySnapshot) -> dict[str, object]:
    return {
        "trading_date": snapshot.trading_date.date().isoformat(),
        "source_reference": snapshot.source_reference.to_dict(),
        "source_data_fingerprint": snapshot.source_data_fingerprint,
        "records": [
            {
                "symbol": value.symbol,
                "sector": value.sector,
                "reference_price": value.reference_price,
                "average_daily_value": value.average_daily_value,
                "tradable": value.tradable,
                "suspended": value.suspended,
            }
            for value in snapshot.records
        ],
        "data_fingerprint": snapshot.data_fingerprint,
    }


def _covariance_payload(snapshot: CovarianceSnapshot) -> dict[str, object]:
    return {
        "as_of_date": snapshot.as_of_date.date().isoformat(),
        "symbols": list(snapshot.symbols),
        "covariance_matrix": [list(row) for row in snapshot.covariance_matrix],
        "observation_count": snapshot.observation_count,
        "shrinkage": snapshot.shrinkage,
        "source_reference": snapshot.source_reference.to_dict(),
        "source_data_fingerprint": snapshot.source_data_fingerprint,
        "data_fingerprint": snapshot.data_fingerprint,
    }


def _result(
    request: PortfolioDecisionRequest,
    settings: Settings,
) -> PortfolioDecisionResult:
    config = build_portfolio.config_from_settings(settings)
    lineage = PortfolioLineage(
        trading_date=DATE,
        prediction_reference=request.prediction_reference,
        prediction_data_fingerprint=_digest("prediction-data"),
        feature_reference=_reference(ArtifactStage.FEATURES, "features"),
        feature_data_fingerprint=_digest("feature-data"),
        champion_bundle_id=_digest("bundle"),
        champion_generation=3,
        champion_event_id=_digest("event"),
        holdings_snapshot_id=request.holdings.snapshot_id,
        holdings_data_fingerprint=request.holdings.data_fingerprint,
        configuration_fingerprint=config.configuration_fingerprint,
        output_schema_fingerprint=config.output_schema_fingerprint,
        requested_position_count=request.position_count,
    )
    generation = _reference(ArtifactStage.PREDICTIONS, "portfolio-generation")
    return PortfolioDecisionResult(
        lineage=lineage,
        decision_reference=generation,
        order_intent_reference=generation,
        selected_symbols=("AAA", "BBB", "CCC"),
        candidate_count=7,
        rejected_count=2,
        order_intent_count=3,
        optimization_fingerprint=_digest("optimization"),
        request_fingerprint=request.data_fingerprint,
    )


def test_json_input_readers_preserve_explicit_snapshots(tmp_path) -> None:
    prediction = _reference(ArtifactStage.PREDICTIONS, "prediction")
    holdings = _holdings()
    tradability = _tradability()
    covariance = _covariance()
    prediction_path = tmp_path / "prediction.json"
    holdings_path = tmp_path / "holdings.json"
    tradability_path = tmp_path / "tradability.json"
    covariance_path = tmp_path / "covariance.json"
    prediction_path.write_text(
        json.dumps({"prediction_reference": prediction.to_dict()}),
        encoding="utf-8",
    )
    holdings_path.write_text(
        json.dumps({"holdings": _snapshot_payload(holdings)}),
        encoding="utf-8",
    )
    tradability_path.write_text(
        json.dumps({"tradability": _tradability_payload(tradability)}),
        encoding="utf-8",
    )
    covariance_path.write_text(
        json.dumps({"covariance": _covariance_payload(covariance)}),
        encoding="utf-8",
    )

    assert build_portfolio.read_prediction_reference(prediction_path) == prediction
    assert build_portfolio.read_holdings_snapshot(holdings_path) == holdings
    assert build_portfolio.read_tradability_snapshot(tradability_path) == tradability
    assert build_portfolio.read_covariance_snapshot(covariance_path) == covariance


def test_build_portfolio_delegates_to_coordinator(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    settings = Settings(paths=paths)
    prediction = _reference(ArtifactStage.PREDICTIONS, "prediction")
    request = PortfolioDecisionRequest(prediction, _holdings(), position_count=3)
    expected = _result(request, settings)
    observed: dict[str, object] = {}
    runtime_config = build_portfolio.config_from_settings(settings)

    class Coordinator:
        config = runtime_config

        def run(self, value, **kwargs):
            observed.update(request=value, **kwargs)
            return expected

    result = build_portfolio.build_portfolio(
        request,
        tradability=_tradability(),
        covariance=_covariance(),
        trading_sessions=(DATE,),
        paths=paths,
        settings=settings,
        code_version="release-1",
        coordinator=Coordinator(),  # type: ignore[arg-type]
    )

    assert result == expected
    assert observed["request"] == request
    assert observed["code_version"] == "release-1"
    assert observed["trading_sessions"] == (DATE,)


def test_cli_target_schema_option_builds_matching_portfolio_policy(tmp_path) -> None:
    settings = Settings(paths=Paths(project_root=tmp_path))
    config = build_portfolio.config_from_settings(
        settings,
        target_schema_version="2",
    )
    args = build_portfolio.build_parser().parse_args(
        [
            "--prediction-reference",
            "prediction.json",
            "--holdings-reference",
            "holdings.json",
            "--position-count",
            "2",
            "--tradability-snapshot",
            "tradability.json",
            "--target-schema-version",
            "2",
        ]
    )

    assert args.target_schema_version == "2"
    assert config.target_schema_version == "2"
    assert config.output.schema_version == "2"


def test_cli_emits_atomic_decision_reference_and_summary(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    prediction = _reference(ArtifactStage.PREDICTIONS, "prediction")
    holdings = _holdings()
    tradability = _tradability()
    covariance = _covariance()
    files = {
        "prediction": tmp_path / "prediction.json",
        "holdings": tmp_path / "holdings.json",
        "tradability": tmp_path / "tradability.json",
        "covariance": tmp_path / "covariance.json",
    }
    files["prediction"].write_text(prediction.to_json(), encoding="utf-8")
    files["holdings"].write_text(
        json.dumps(_snapshot_payload(holdings)), encoding="utf-8"
    )
    files["tradability"].write_text(
        json.dumps(_tradability_payload(tradability)), encoding="utf-8"
    )
    files["covariance"].write_text(
        json.dumps(_covariance_payload(covariance)), encoding="utf-8"
    )
    observed: dict[str, object] = {}

    def run(request, **kwargs):
        observed.update(request=request, **kwargs)
        settings = Settings(paths=kwargs["paths"])
        return _result(request, settings)

    monkeypatch.setattr(build_portfolio, "build_portfolio", run)

    status = build_portfolio.main(
        [
            "--project-root",
            str(tmp_path),
            "--prediction-reference",
            str(files["prediction"]),
            "--holdings-reference",
            str(files["holdings"]),
            "--position-count",
            "4",
            "--tradability-snapshot",
            str(files["tradability"]),
            "--covariance-snapshot",
            str(files["covariance"]),
            "--symbol",
            "BBB",
            "--symbol",
            "AAA",
            "--code-version",
            "release-1",
        ]
    )

    assert status == 0
    request = observed["request"]
    assert isinstance(request, PortfolioDecisionRequest)
    assert request.prediction_reference == prediction
    assert request.holdings == holdings
    assert request.position_count == 4
    assert request.approved_symbols == ("AAA", "BBB")
    assert observed["tradability"] == tradability
    assert observed["covariance"] == covariance
    assert observed["target_schema_version"] == "1"
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision_artifact_id"] == _digest("portfolio-generation")
    assert payload["decision_reference"]["artifact_id"] == (
        _digest("portfolio-generation")
    )
    assert payload["selected_symbols"] == ["AAA", "BBB", "CCC"]
    assert payload["candidate_count"] == 7
    assert payload["rejected_count"] == 2
    assert payload["order_intent_count"] == 3
    assert payload["champion_generation"] == 3
    assert payload["target_schema_version"] == "1"
    assert payload["requested_position_count"] == 4
    assert payload["trading_date"] == "2026-09-07"


def test_cli_requires_explicit_prediction_holdings_and_tradability() -> None:
    parser = build_portfolio.build_parser()
    with pytest.raises(SystemExit) as captured:
        parser.parse_args([])
    assert captured.value.code == 2


def test_holdings_reader_rejects_fingerprint_drift(tmp_path) -> None:
    value = _snapshot_payload(_holdings())
    value["cash"] = 1.0
    path = tmp_path / "holdings.json"
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ArtifactContractError, match="fingerprint"):
        build_portfolio.read_holdings_snapshot(path)
