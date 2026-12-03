"""Run one champion-pinned daily inference generation.

Run from the repository root with:

    python -m scripts.predict_today

The command requires the immutable cross-sectional feature reference produced by
daily preparation and selects its latest complete date by default. Model
selection always comes from the single pinned ``CHAMPION.json`` snapshot read by
:class:`src.inference.DailyInferenceCoordinator`.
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
from src.core.artifacts import ArtifactReference
from src.inference import (
    DailyInferenceConfig,
    DailyInferenceCoordinator,
    DailyInferenceRequest,
    DailyInferenceResult,
)

from ._production_registry import runtime_paths, source_fingerprint


def build_parser() -> argparse.ArgumentParser:
    """Build the scoring-only command-line contract."""
    parser = argparse.ArgumentParser(
        description=(
            "Score the latest complete feature cross-section with one pinned "
            "production champion and atomically publish daily predictions."
        )
    )
    parser.add_argument(
        "--as-of-date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Latest permitted trading date. Defaults to the latest available date.",
    )
    parser.add_argument(
        "--feature-reference",
        type=Path,
        required=True,
        help=(
            "ArtifactReference JSON for an immutable cross-sectional feature "
            "generation produced by daily preparation."
        ),
    )
    parser.add_argument(
        "--symbol",
        action="append",
        dest="symbols",
        default=None,
        metavar="SYMBOL",
        help="Restrict scoring to a symbol. Repeat this option for multiple symbols.",
    )
    parser.add_argument(
        "--target-schema-version",
        choices=("1", "2"),
        default="1",
        help=(
            "Target schema expected from the promoted champion. Schema 1 requires "
            "3+2+1 models per horizon; schema 2 requires 4+2+1."
        ),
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
            "Non-blank inference implementation version recorded in the artifact. "
            "Defaults to a SHA-256 of src/inference."
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
        help="Console and rotating-file logging level.",
    )
    return parser


def config_from_settings(
    settings: Settings,
    *,
    target_schema_version: str = "1",
) -> DailyInferenceConfig:
    """Create the inference-owned policy from operational horizon settings."""
    if not isinstance(settings, Settings):
        raise TypeError("settings must be Settings.")
    return DailyInferenceConfig(
        horizons=settings.forecast_horizons,
        quantiles=settings.quantiles,
        target_schema_version=target_schema_version,
    )


def inference_implementation_fingerprint() -> str:
    """Return a deterministic default version for daily inference code."""
    root = Path(__file__).resolve().parents[1] / "src" / "inference"
    return source_fingerprint(root)


def read_feature_reference(path: Path) -> ArtifactReference:
    """Read the required immutable daily feature artifact reference."""
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path.")
    return ArtifactReference.from_json(path.read_text(encoding="utf-8"))


def predict_today(
    request: DailyInferenceRequest,
    *,
    paths: Paths,
    settings: Settings,
    code_version: str | None = None,
    coordinator: DailyInferenceCoordinator | None = None,
    target_schema_version: str = "1",
) -> DailyInferenceResult:
    """Score one explicit daily feature artifact through the inference coordinator."""
    if not isinstance(request, DailyInferenceRequest):
        raise TypeError("request must be DailyInferenceRequest.")
    if not isinstance(paths, Paths):
        raise TypeError("paths must be Paths.")
    config = config_from_settings(
        settings,
        target_schema_version=target_schema_version,
    )
    engine = coordinator or DailyInferenceCoordinator(paths, config=config)
    if engine.config != config:
        raise ValueError("Injected coordinator configuration differs from settings.")
    version = (
        inference_implementation_fingerprint()
        if code_version is None
        else code_version.strip()
    )
    if not version:
        raise ValueError("code_version cannot be blank.")
    return engine.run(request, code_version=version)


def result_payload(result: DailyInferenceResult) -> dict[str, object]:
    """Return the stable machine-readable CLI result."""
    if not isinstance(result, DailyInferenceResult):
        raise TypeError("result must be DailyInferenceResult.")
    return {
        "champion_bundle_id": result.champion_bundle_id,
        "champion_event_id": result.champion_event_id,
        "champion_generation": result.champion_generation,
        "configuration_fingerprint": result.configuration_fingerprint,
        "feature_artifact_id": result.feature_reference.artifact_id,
        "feature_reference": result.feature_reference.to_dict(),
        "horizons": list(result.horizons),
        "inference_date": result.inference_date.date().isoformat(),
        "inference_fingerprint": result.data_fingerprint,
        "prediction_artifact_id": result.prediction_reference.artifact_id,
        "prediction_reference": result.prediction_reference.to_dict(),
        "request_fingerprint": result.request_fingerprint,
        "row_count": result.row_count,
        "symbol_count": result.symbol_count,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run daily inference and return a process exit status."""
    args = build_parser().parse_args(argv)
    paths = runtime_paths(args.project_root).for_daily_inference()
    settings = Settings.from_env(paths=paths)
    logger = setup_logger(
        "IranStockAI.DailyInferenceCLI",
        paths,
        getattr(logging, args.log_level),
    )
    try:
        request = DailyInferenceRequest(
            as_of_date=args.as_of_date,
            feature_reference=read_feature_reference(args.feature_reference),
            symbols=None if args.symbols is None else tuple(args.symbols),
        )
        result = predict_today(
            request,
            paths=paths,
            settings=settings,
            code_version=args.code_version,
            target_schema_version=args.target_schema_version,
        )
    except Exception:
        logger.exception("Daily inference failed.")
        return 1
    print(json.dumps(result_payload(result), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
