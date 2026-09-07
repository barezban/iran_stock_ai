"""Resolve and display the complete active production champion."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from config.logging_config import setup_logger
from src.registry import (
    ChampionPointerReader,
    ResolvedChampion,
    champion_reference_to_dict,
)

from ._production_registry import runtime_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify and display CHAMPION.json.")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"), default="INFO")
    return parser


def result_payload(resolved: ResolvedChampion) -> dict[str, object]:
    bundle = resolved.bundle.bundle
    return {
        "activated_at_utc": resolved.champion.activated_at_utc.isoformat(),
        "bundle_artifact_id": resolved.bundle.reference.reference.artifact_id,
        "bundle_fingerprint": resolved.bundle.reference.bundle_fingerprint,
        "champion": champion_reference_to_dict(resolved.champion),
        "champion_fingerprint": resolved.champion.data_fingerprint,
        "event_artifact_id": resolved.event.reference.artifact_id,
        "generation": resolved.champion.generation,
        "horizons": list(bundle.key.horizons),
        "models": [
            {
                "artifact_id": value.reference.artifact_id,
                "family": value.key.family.value,
                "horizon": value.key.horizon,
                "target": value.key.target_name,
            }
            for value in bundle.model_references
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = runtime_paths(args.project_root)
    logger = setup_logger("IranStockAI.ShowChampionCLI", paths, getattr(logging, args.log_level))
    try:
        resolved = ChampionPointerReader(paths).pin()
    except Exception:
        logger.exception("Champion resolution failed.")
        return 1
    print(json.dumps(result_payload(resolved), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
