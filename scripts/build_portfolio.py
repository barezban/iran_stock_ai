"""Build and atomically publish one daily portfolio decision generation.

Run from the repository root with explicit immutable inputs::

    python -m scripts.build_portfolio \
        --prediction-reference prediction-reference.json \
        --holdings-reference holdings.json \
        --position-count 3 \
        --tradability-snapshot tradability.json

The command emits one JSON object and never discovers a latest prediction or
holdings state implicitly.  It creates order intents only; it cannot submit
broker orders.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from config.logging_config import setup_logger
from config.paths import Paths
from config.settings import Settings
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.portfolio import (
    CovarianceSnapshot,
    HoldingPosition,
    HoldingsSnapshot,
    PortfolioConfig,
    PortfolioDecisionCoordinator,
    PortfolioDecisionRequest,
    PortfolioDecisionResult,
    TradabilityRecord,
    TradabilitySnapshot,
)

from ._production_registry import runtime_paths, source_fingerprint


def build_parser() -> argparse.ArgumentParser:
    """Build the explicit portfolio-construction command contract."""
    parser = argparse.ArgumentParser(
        description=(
            "Build non-executable order intents from one immutable daily "
            "prediction generation and one explicit holdings snapshot."
        )
    )
    parser.add_argument(
        "--prediction-reference",
        type=Path,
        required=True,
        help="ArtifactReference JSON, or predict_today JSON output.",
    )
    parser.add_argument(
        "--holdings-reference",
        type=Path,
        required=True,
        help="Explicit immutable HoldingsSnapshot JSON file.",
    )
    parser.add_argument(
        "--position-count",
        type=int,
        required=True,
        help="User-selected number of final portfolio positions.",
    )
    parser.add_argument(
        "--tradability-snapshot",
        type=Path,
        required=True,
        help="Explicit point-in-time TradabilitySnapshot JSON file.",
    )
    parser.add_argument(
        "--covariance-snapshot",
        type=Path,
        default=None,
        help="Optional point-in-time CovarianceSnapshot JSON file.",
    )
    parser.add_argument(
        "--trading-sessions",
        type=Path,
        default=None,
        help=(
            "Optional JSON array of trading dates, required when holdings predate "
            "the prediction session."
        ),
    )
    parser.add_argument(
        "--symbol",
        action="append",
        dest="symbols",
        default=None,
        metavar="SYMBOL",
        help="Restrict the approved universe; repeat for multiple symbols.",
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument(
        "--code-version",
        default=None,
        help="Version recorded in the atomic manifest; defaults to a source hash.",
    )
    parser.add_argument(
        "--target-schema-version",
        choices=("1", "2"),
        default="1",
        help=(
            "Target schema required from the immutable prediction artifact; "
            "schema 2 uses pre-peak drawdown plus maximum adverse excursion."
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
    )
    return parser


def config_from_settings(
    settings: Settings,
    *,
    target_schema_version: str = "1",
) -> PortfolioConfig:
    """Create the portfolio-owned runtime policy."""
    if not isinstance(settings, Settings):
        raise TypeError("settings must be Settings.")
    return PortfolioConfig(
        horizons=settings.forecast_horizons,
        target_schema_version=target_schema_version,
    )


def portfolio_implementation_fingerprint() -> str:
    """Return a deterministic default version for portfolio implementation code."""
    root = Path(__file__).resolve().parents[1] / "src" / "portfolio"
    return source_fingerprint(root)


def _object(path: Path, name: str) -> dict[str, Any]:
    if not isinstance(path, Path):
        raise TypeError(f"{name} path must be pathlib.Path.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactContractError(f"{name} JSON cannot be read.") from error
    if not isinstance(value, dict):
        raise ArtifactContractError(f"{name} JSON root must be an object.")
    return value


def _unwrap(value: dict[str, Any], key: str) -> dict[str, Any]:
    nested = value.get(key)
    if nested is None:
        return value
    if not isinstance(nested, dict):
        raise ArtifactContractError(f"{key} must be a JSON object.")
    return nested


def _reference(value: object, name: str) -> ArtifactReference:
    if not isinstance(value, Mapping):
        raise ArtifactContractError(f"{name} must be an ArtifactReference object.")
    try:
        return ArtifactReference.from_json(
            json.dumps(dict(value), ensure_ascii=False)
        )
    except (TypeError, ValueError, ArtifactContractError) as error:
        raise ArtifactContractError(f"{name} is invalid.") from error


def read_prediction_reference(path: Path) -> ArtifactReference:
    """Read the required prediction reference without resolving latest state."""
    value = _unwrap(_object(path, "prediction reference"), "prediction_reference")
    reference = _reference(value, "prediction_reference")
    if reference.stage is not ArtifactStage.PREDICTIONS:
        raise ArtifactContractError(
            "prediction_reference must identify a prediction artifact."
        )
    return reference


def read_holdings_snapshot(path: Path) -> HoldingsSnapshot:
    """Read and integrity-check one immutable holdings snapshot."""
    value = _unwrap(_object(path, "holdings reference"), "holdings")
    expected_fingerprint = value.get("data_fingerprint")
    positions = value.get("positions", [])
    if not isinstance(positions, list):
        raise ArtifactContractError("holdings positions must be a JSON array.")
    allowed_position_fields = {
        "symbol",
        "quantity",
        "available_quantity",
        "average_cost",
        "reference_price",
        "sector",
        "tradable",
    }
    try:
        parsed_positions = tuple(
            HoldingPosition(
                **{
                    key: item[key]
                    for key in allowed_position_fields
                    if key in item
                }
            )
            for item in positions
            if isinstance(item, dict)
        )
        if len(parsed_positions) != len(positions):
            raise TypeError("position entry is not an object")
        snapshot = HoldingsSnapshot(
            snapshot_id=value["snapshot_id"],
            as_of_date=value["as_of_date"],
            cash=value["cash"],
            positions=parsed_positions,
            currency=value.get("currency", "IRR"),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("holdings reference is invalid.") from error
    if (
        expected_fingerprint is not None
        and expected_fingerprint != snapshot.data_fingerprint
    ):
        raise ArtifactContractError("Holdings data fingerprint does not match.")
    return snapshot


def read_tradability_snapshot(path: Path) -> TradabilitySnapshot:
    """Read one explicit point-in-time tradability snapshot."""
    value = _unwrap(_object(path, "tradability snapshot"), "tradability")
    expected_fingerprint = value.get("data_fingerprint")
    records = value.get("records", [])
    if not isinstance(records, list):
        raise ArtifactContractError("tradability records must be a JSON array.")
    allowed_record_fields = {
        "symbol",
        "sector",
        "reference_price",
        "average_daily_value",
        "tradable",
        "suspended",
    }
    try:
        parsed_records = tuple(
            TradabilityRecord(
                **{
                    key: item[key]
                    for key in allowed_record_fields
                    if key in item
                }
            )
            for item in records
            if isinstance(item, dict)
        )
        if len(parsed_records) != len(records):
            raise TypeError("tradability entry is not an object")
        snapshot = TradabilitySnapshot(
            trading_date=value["trading_date"],
            source_reference=_reference(
                value["source_reference"],
                "tradability source_reference",
            ),
            source_data_fingerprint=value["source_data_fingerprint"],
            records=parsed_records,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("tradability snapshot is invalid.") from error
    if (
        expected_fingerprint is not None
        and expected_fingerprint != snapshot.data_fingerprint
    ):
        raise ArtifactContractError("Tradability data fingerprint does not match.")
    return snapshot


def read_covariance_snapshot(path: Path) -> CovarianceSnapshot:
    """Read one explicit point-in-time covariance snapshot."""
    value = _unwrap(_object(path, "covariance snapshot"), "covariance")
    expected_fingerprint = value.get("data_fingerprint")
    try:
        symbols = tuple(value["symbols"])
        matrix = tuple(tuple(row) for row in value["covariance_matrix"])
        snapshot = CovarianceSnapshot(
            as_of_date=value["as_of_date"],
            symbols=symbols,
            covariance_matrix=matrix,
            observation_count=value["observation_count"],
            shrinkage=value["shrinkage"],
            source_reference=_reference(
                value["source_reference"],
                "covariance source_reference",
            ),
            source_data_fingerprint=value["source_data_fingerprint"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("covariance snapshot is invalid.") from error
    if (
        expected_fingerprint is not None
        and expected_fingerprint != snapshot.data_fingerprint
    ):
        raise ArtifactContractError("Covariance data fingerprint does not match.")
    return snapshot


def read_trading_sessions(path: Path) -> tuple[pd.Timestamp, ...]:
    """Read an explicit ordered trading-session JSON array."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactContractError("trading sessions JSON cannot be read.") from error
    if isinstance(value, dict):
        value = value.get("trading_sessions")
    if not isinstance(value, list):
        raise ArtifactContractError("trading sessions must be a JSON array.")
    try:
        sessions = tuple(pd.Timestamp(item) for item in value)
    except (TypeError, ValueError) as error:
        raise ArtifactContractError("trading sessions contain invalid dates.") from error
    if (
        not sessions
        or any(
            pd.isna(item) or item.tz is not None or item != item.normalize()
            for item in sessions
        )
        or tuple(sorted(set(sessions))) != sessions
    ):
        raise ArtifactContractError(
            "trading sessions must be unique normalized increasing dates."
        )
    return sessions


def build_portfolio(
    request: PortfolioDecisionRequest,
    *,
    tradability: TradabilitySnapshot,
    paths: Paths,
    settings: Settings,
    covariance: CovarianceSnapshot | None = None,
    trading_sessions: Sequence[pd.Timestamp | str] | None = None,
    code_version: str | None = None,
    coordinator: PortfolioDecisionCoordinator | None = None,
    target_schema_version: str = "1",
) -> PortfolioDecisionResult:
    """Run one explicit portfolio request through the decision coordinator."""
    if not isinstance(request, PortfolioDecisionRequest):
        raise TypeError("request must be PortfolioDecisionRequest.")
    if not isinstance(tradability, TradabilitySnapshot):
        raise TypeError("tradability must be TradabilitySnapshot.")
    if not isinstance(paths, Paths):
        raise TypeError("paths must be Paths.")
    config = config_from_settings(
        settings,
        target_schema_version=target_schema_version,
    )
    engine = coordinator or PortfolioDecisionCoordinator(paths, config=config)
    if engine.config != config:
        raise ValueError("Injected coordinator configuration differs from settings.")
    version = (
        portfolio_implementation_fingerprint()
        if code_version is None
        else code_version.strip()
    )
    if not version:
        raise ValueError("code_version cannot be blank.")
    return engine.run(
        request,
        tradability=tradability,
        covariance=covariance,
        trading_sessions=trading_sessions,
        code_version=version,
    )


def result_payload(result: PortfolioDecisionResult) -> dict[str, object]:
    """Return the stable JSON result containing generation reference and summary."""
    if not isinstance(result, PortfolioDecisionResult):
        raise TypeError("result must be PortfolioDecisionResult.")
    generation = result.generation_reference
    if generation is None:
        raise ArtifactContractError(
            "Operational portfolio output must use one atomic generation."
        )
    lineage = result.lineage
    return {
        "candidate_count": result.candidate_count,
        "champion_bundle_id": lineage.champion_bundle_id,
        "champion_event_id": lineage.champion_event_id,
        "champion_generation": lineage.champion_generation,
        "configuration_fingerprint": lineage.configuration_fingerprint,
        "target_schema_version": lineage.target_schema_version,
        "decision_artifact_id": generation.artifact_id,
        "decision_fingerprint": result.data_fingerprint,
        "decision_reference": generation.to_dict(),
        "feature_artifact_id": lineage.feature_reference.artifact_id,
        "holdings_snapshot_id": lineage.holdings_snapshot_id,
        "optimization_fingerprint": result.optimization_fingerprint,
        "order_intent_count": result.order_intent_count,
        "prediction_artifact_id": lineage.prediction_reference.artifact_id,
        "rejected_count": result.rejected_count,
        "request_fingerprint": result.request_fingerprint,
        "requested_position_count": lineage.requested_position_count,
        "selected_symbols": list(result.selected_symbols),
        "trading_date": lineage.trading_date.date().isoformat(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run portfolio construction and return a process exit status."""
    args = build_parser().parse_args(argv)
    paths = runtime_paths(args.project_root)
    settings = Settings.from_env(paths=paths)
    logger = setup_logger(
        "IranStockAI.PortfolioCLI",
        paths,
        getattr(logging, args.log_level),
    )
    try:
        request = PortfolioDecisionRequest(
            prediction_reference=read_prediction_reference(
                args.prediction_reference
            ),
            holdings=read_holdings_snapshot(args.holdings_reference),
            position_count=args.position_count,
            approved_symbols=(
                None if args.symbols is None else tuple(args.symbols)
            ),
        )
        tradability = read_tradability_snapshot(args.tradability_snapshot)
        covariance = (
            None
            if args.covariance_snapshot is None
            else read_covariance_snapshot(args.covariance_snapshot)
        )
        trading_sessions = (
            None
            if args.trading_sessions is None
            else read_trading_sessions(args.trading_sessions)
        )
        result = build_portfolio(
            request,
            tradability=tradability,
            covariance=covariance,
            trading_sessions=trading_sessions,
            paths=paths,
            settings=settings,
            code_version=args.code_version,
            target_schema_version=args.target_schema_version,
        )
    except Exception:
        logger.exception("Portfolio construction failed.")
        return 1
    print(json.dumps(result_payload(result), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
