"""Build a production candidate without implicitly promoting it."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from config.logging_config import setup_logger
from config.paths import Paths
from config.settings import Settings
from src.models import ModelTrainingConfig
from src.execution.refit import ProductionModelRefitCoordinator, ProductionRefitCandidate
from src.execution.refit_request import ProductionRefitExecutionRequest
from src.refit import (
    ProductionRefitConfig,
)
from src.registry import RegistryDecisionStatus, bundle_reference_to_dict
from src.targets import TargetConfig

from ._production_registry import default_code_version, runtime_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Refit all production model families and publish an unpromoted candidate bundle."
    )
    parser.add_argument("request", type=Path, help="ProductionRefitExecutionRequest JSON file.")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--code-version", default=None)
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
) -> ProductionRefitConfig:
    if not isinstance(settings, Settings):
        raise TypeError("settings must be Settings.")
    return ProductionRefitConfig(
        target=TargetConfig(
            horizons=settings.forecast_horizons,
            schema_version=target_schema_version,
        ),
        model=ModelTrainingConfig.from_settings(settings),
        max_workers=(os.cpu_count() or 1) if settings.n_jobs == -1 else settings.n_jobs,
    )


def refit_request(
    request: ProductionRefitExecutionRequest,
    *,
    paths: Paths,
    settings: Settings,
    code_version: str | None = None,
    coordinator: ProductionModelRefitCoordinator | None = None,
) -> ProductionRefitCandidate:
    if not isinstance(request, ProductionRefitExecutionRequest):
        raise TypeError("request must be ProductionRefitExecutionRequest.")
    config = config_from_settings(
        settings,
        target_schema_version=request.request.target_reference.schema_version,
    )
    refitter = coordinator or ProductionModelRefitCoordinator(config, paths)
    if refitter.config != config:
        raise ValueError("Injected coordinator configuration differs from runtime settings.")
    version = default_code_version() if code_version is None else code_version.strip()
    if not version:
        raise ValueError("code_version cannot be blank.")
    return refitter.run(request.request, code_version=version)


def result_payload(candidate: ProductionRefitCandidate) -> dict[str, object]:
    accepted = candidate.acceptance.decision.status is RegistryDecisionStatus.APPROVED
    return {
        "accepted": accepted,
        "bundle_artifact_id": candidate.bundle_reference.reference.artifact_id,
        "bundle_fingerprint": candidate.bundle_reference.bundle_fingerprint,
        "bundle_reference": bundle_reference_to_dict(candidate.bundle_reference),
        "candidate_fingerprint": candidate.data_fingerprint,
        "completed_phases": list(candidate.completed_phases),
        "model_count": len(candidate.run.references),
        "promoted": candidate.champion is not None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = runtime_paths(args.project_root)
    settings = Settings.from_env(paths=paths)
    logger = setup_logger("IranStockAI.ProductionRefitCLI", paths, getattr(logging, args.log_level))
    try:
        request = ProductionRefitExecutionRequest.read(args.request)
        candidate = refit_request(
            request,
            paths=paths,
            settings=settings,
            code_version=args.code_version,
        )
    except Exception:
        logger.exception("Production refit failed.")
        return 1
    print(json.dumps(result_payload(candidate), ensure_ascii=False, sort_keys=True))
    return (
        0
        if candidate.acceptance.decision.status is RegistryDecisionStatus.APPROVED
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
