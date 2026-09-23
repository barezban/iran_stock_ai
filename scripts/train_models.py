"""Run the canonical raw-data-to-fold-model training pipeline.

Run from the repository root with::

    python -m scripts.train_models

This command stops after fold-model publication. Evaluation, backtesting,
production refitting, and registry promotion remain separate operations.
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
from src.execution import FoldModelTrainingResult, ProductionExecutionCoordinator
from src.features.candlestick import CandlestickFeatures
from src.features.consecutive import ConsecutiveFeatures
from src.features.expansion_contraction import ExpansionContractionFeatures
from src.features.gap import GapFeatures
from src.features.ichimoku import IchimokuFeatures
from src.features.momentum import MomentumFeatures
from src.features.moving_average import MovingAverageFeatures
from src.features.price_action import PriceActionFeatures
from src.features.risk import RiskFeatures
from src.features.rolling_position import RollingPositionFeatures
from src.features.statistical import StatisticalFeatures
from src.features.support_resistance import SupportResistanceFeatures
from src.features.swing_structure import SwingStructureFeatures
from src.features.time_features import TimeFeatures
from src.features.trend import TrendFeatures
from src.features.volatility import VolatilityFeatures
from src.features.volume import VolumeFeatures


PRODUCTION_FEATURE_GENERATOR_FACTORIES = (
    PriceActionFeatures,
    ConsecutiveFeatures,
    StatisticalFeatures,
    ExpansionContractionFeatures,
    GapFeatures,
    RollingPositionFeatures,
    SwingStructureFeatures,
    VolumeFeatures,
    TrendFeatures,
    MomentumFeatures,
    MovingAverageFeatures,
    IchimokuFeatures,
    SupportResistanceFeatures,
    VolatilityFeatures,
    RiskFeatures,
    CandlestickFeatures,
    TimeFeatures,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line contract without reading runtime state."""
    parser = argparse.ArgumentParser(
        description=(
            "Ingest the market universe and run the canonical pipeline through "
            "walk-forward fold-model training."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root containing data/. Defaults to environment configuration.",
    )
    parser.add_argument(
        "--raw-source",
        type=Path,
        default=None,
        help="Optional raw CSV directory; defaults to the configured raw-data path.",
    )
    parser.add_argument(
        "--code-version",
        default=None,
        help="Model implementation version; defaults to a SHA-256 of src/models.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
    )
    return parser


def train_models(
    *,
    paths: Paths,
    settings: Settings,
    raw_source: Path | None = None,
    code_version: str | None = None,
    coordinator: ProductionExecutionCoordinator | None = None,
) -> FoldModelTrainingResult:
    """Run only the nine-stage fold-training workflow."""
    if not isinstance(paths, Paths):
        raise TypeError("paths must be Paths.")
    if not isinstance(settings, Settings):
        raise TypeError("settings must be Settings.")
    if code_version is not None and not code_version.strip():
        raise ValueError("code_version cannot be blank.")
    executor = coordinator or ProductionExecutionCoordinator(
        generator_factories=PRODUCTION_FEATURE_GENERATOR_FACTORIES,
        paths=paths,
        settings=settings,
        model_code_version=code_version,
    )
    if executor.paths.data_dir != paths.data_dir:
        raise ValueError("Injected coordinator uses a different runtime data root.")
    if (
        code_version is not None
        and executor.model_code_version != code_version.strip()
    ):
        raise ValueError("Injected coordinator uses a different model code version.")
    return executor.run_fold_training(raw_source)


def result_payload(result: FoldModelTrainingResult) -> dict[str, object]:
    """Return the stable machine-readable training summary."""
    if not isinstance(result, FoldModelTrainingResult):
        raise TypeError("result must be FoldModelTrainingResult.")
    return {
        "run_id": result.run_id,
        "run_reference": (
            result.run_reference.to_dict() if result.run_reference is not None else None
        ),
        "model_training_fingerprint": result.model_training.data_fingerprint,
        "model_count": len(result.model_references),
        "prediction_count": len(result.prediction_references),
        "processed_symbol_count": len(result.processed_artifacts),
        "dataset_count": len(result.dataset_artifacts),
        "cross_sectional_artifact_id": result.cross_sectional_reference.artifact_id,
        "target_dataset_id": result.target_reference.dataset_id,
        "stages": [
            {
                "name": stage.name,
                "duration_seconds": stage.duration_seconds,
            }
            for stage in result.report.stages
        ],
        "duration_seconds": result.report.duration_seconds,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run fold-model training and return a process exit status."""
    args = build_parser().parse_args(argv)
    paths = (
        Paths(project_root=args.project_root)
        if args.project_root is not None
        else Paths.from_env()
    )
    settings = Settings.from_env(paths=paths)
    logger = setup_logger(
        "IranStockAI.FoldModelTrainingCLI",
        paths,
        getattr(logging, args.log_level),
    )
    try:
        result = train_models(
            paths=paths,
            settings=settings,
            raw_source=args.raw_source,
            code_version=args.code_version,
        )
    except Exception:
        logger.exception("Fold-model training failed.")
        return 1
    print(json.dumps(result_payload(result), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
