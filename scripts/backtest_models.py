"""Run one explicit accepted-model portfolio backtest.

Run from the repository root with:

    python -m scripts.backtest_models path/to/backtest-request.json

The request identifies an accepted evaluation generation, processed market
artifacts, diagnostic context, optional benchmark, and an explicit trading
calendar. Runtime paths and settings use the existing IRAN_STOCK_AI variables.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from config.logging_config import setup_logger
from config.paths import Paths
from config.settings import Settings
from src.backtest import (
    BacktestConfig,
    BacktestCoordinator,
    BacktestExecutionRequest,
    BacktestRunReference,
    backtest_implementation_fingerprint,
)
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line contract without reading runtime state."""
    parser = argparse.ArgumentParser(
        description=(
            "Backtest accepted held-out model predictions using explicit market "
            "artifacts and a leakage-safe trading calendar."
        )
    )
    parser.add_argument(
        "request",
        type=Path,
        help="Path to a BacktestExecutionRequest JSON file.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help=(
            "Project root containing data/. Defaults to "
            "IRAN_STOCK_AI_PROJECT_ROOT or the repository root."
        ),
    )
    parser.add_argument(
        "--code-version",
        default=None,
        help=(
            "Non-blank backtest implementation version recorded in the artifact. "
            "Defaults to a SHA-256 of src/backtest."
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
        help="Console and rotating-file logging level.",
    )
    return parser


def backtest_request(
    request: BacktestExecutionRequest,
    *,
    paths: Paths,
    settings: Settings,
    code_version: str | None = None,
    coordinator: BacktestCoordinator | None = None,
) -> BacktestRunReference:
    """Execute one validated request through the production coordinator."""
    if not isinstance(request, BacktestExecutionRequest):
        raise TypeError("request must be BacktestExecutionRequest.")
    if not isinstance(paths, Paths):
        raise TypeError("paths must be Paths.")
    if not isinstance(settings, Settings):
        raise TypeError("settings must be Settings.")
    config = BacktestConfig.from_settings(settings)
    if request.inputs.configuration_fingerprint != configuration_fingerprint(config):
        raise ArtifactContractError(
            "Backtest request configuration differs from runtime settings."
        )
    engine = coordinator or BacktestCoordinator(
        request.calendar,
        config,
        paths,
    )
    if engine.config != config:
        raise ValueError(
            "Injected coordinator configuration differs from runtime settings."
        )
    if engine.calendar != request.calendar:
        raise ValueError("Injected coordinator calendar differs from the request.")
    effective_version = (
        backtest_implementation_fingerprint()
        if code_version is None
        else code_version.strip()
    )
    if not effective_version:
        raise ValueError("code_version cannot be blank.")
    return engine.run(
        request.inputs,
        code_version=effective_version,
    )


def result_payload(reference: BacktestRunReference) -> dict[str, object]:
    """Return the stable machine-readable CLI result."""
    if not isinstance(reference, BacktestRunReference):
        raise TypeError("reference must be BacktestRunReference.")
    return {
        "artifact_id": reference.reference.artifact_id,
        "backtest_fingerprint": reference.backtest_fingerprint,
        "horizon": reference.key.horizon,
        "manifest_path": reference.reference.manifest_path,
        "partition": reference.key.partition.value,
        "strategy_name": reference.key.strategy_name,
        "fold_ids": list(reference.key.fold_ids),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit status."""
    args = build_parser().parse_args(argv)
    paths = (
        Paths(project_root=args.project_root)
        if args.project_root is not None
        else Paths.from_env()
    )
    settings = Settings.from_env(paths=paths)
    logger = setup_logger(
        "IranStockAI.BacktestCLI",
        paths,
        getattr(logging, args.log_level),
    )
    try:
        request = BacktestExecutionRequest.read(args.request)
        reference = backtest_request(
            request,
            paths=paths,
            settings=settings,
            code_version=args.code_version,
        )
    except Exception:
        logger.exception("Portfolio backtest failed.")
        return 1
    print(json.dumps(result_payload(reference), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
