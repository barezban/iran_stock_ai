"""Evaluate one explicit completed model-training run.

Run from the repository root with:

    python -m scripts.evaluate_models path/to/evaluation-request.json

Runtime settings and path overrides use the existing IRAN_STOCK_AI environment
variables. The request must identify the exact training run, target artifact,
and cross-sectional feature artifact being evaluated.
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
from src.evaluation import (
    AcceptanceStatus,
    EvaluationConfig,
    EvaluationRunReference,
    ModelEvaluationCoordinator,
    ModelEvaluationRequest,
    evaluation_implementation_fingerprint,
)
from src.models import ModelTrainingConfig


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line contract without reading runtime state."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate validation/test predictions from one explicit, fingerprinted "
            "model-training run."
        ),
    )
    parser.add_argument(
        "request",
        type=Path,
        help="Path to a ModelEvaluationRequest JSON file.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help=(
            "Project root containing data/. Defaults to IRAN_STOCK_AI_PROJECT_ROOT "
            "or the repository root."
        ),
    )
    parser.add_argument(
        "--code-version",
        default=None,
        help=(
            "Non-blank evaluator version recorded in the artifact. Defaults to a "
            "SHA-256 of src/evaluation."
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
        help="Console and rotating-file logging level.",
    )
    parser.add_argument(
        "--fail-on-rejection",
        action="store_true",
        help="Return exit status 2 when model acceptance does not pass.",
    )
    return parser


def evaluate_request(
    request: ModelEvaluationRequest,
    *,
    paths: Paths,
    settings: Settings,
    code_version: str | None = None,
    coordinator: ModelEvaluationCoordinator | None = None,
) -> EvaluationRunReference:
    """Execute a validated request through the production evaluator."""
    if not isinstance(request, ModelEvaluationRequest):
        raise TypeError("request must be ModelEvaluationRequest.")
    if not isinstance(paths, Paths):
        raise TypeError("paths must be Paths.")
    if not isinstance(settings, Settings):
        raise TypeError("settings must be Settings.")
    model_config = ModelTrainingConfig.from_settings(settings)
    evaluation_config = EvaluationConfig.from_settings(
        settings,
        model_config=model_config,
    )
    evaluator = coordinator or ModelEvaluationCoordinator(
        evaluation_config,
        paths,
    )
    if evaluator.config != evaluation_config:
        raise ValueError(
            "Injected coordinator configuration differs from runtime settings."
        )
    effective_version = (
        evaluation_implementation_fingerprint()
        if code_version is None
        else code_version.strip()
    )
    if not effective_version:
        raise ValueError("code_version cannot be blank.")
    return evaluator.run(
        request.inputs,
        diagnostic_context_reference=request.diagnostic_context_reference,
        code_version=effective_version,
    )


def result_payload(reference: EvaluationRunReference) -> dict[str, str]:
    """Return the stable machine-readable CLI result."""
    if not isinstance(reference, EvaluationRunReference):
        raise TypeError("reference must be EvaluationRunReference.")
    return {
        "acceptance_status": reference.acceptance_status.value,
        "artifact_id": reference.reference.artifact_id,
        "evaluation_fingerprint": reference.evaluation_fingerprint,
        "manifest_path": reference.reference.manifest_path,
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
        "IranStockAI.EvaluationCLI",
        paths,
        getattr(logging, args.log_level),
    )
    try:
        request = ModelEvaluationRequest.read(args.request)
        reference = evaluate_request(
            request,
            paths=paths,
            settings=settings,
            code_version=args.code_version,
        )
    except Exception:
        logger.exception("Model evaluation failed.")
        return 1
    print(json.dumps(result_payload(reference), sort_keys=True))
    if (
        args.fail_on_rejection
        and reference.acceptance_status is not AcceptanceStatus.PASS
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
