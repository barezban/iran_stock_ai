"""Explicitly roll the registry back to a previously promoted bundle."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from config.logging_config import setup_logger
from config.paths import Paths
from src.registry import (
    ChampionReference,
    ProductionModelBundleReference,
    RollbackManager,
    champion_reference_to_dict,
    read_bundle_reference,
    read_champion_reference,
)

from ._production_registry import default_code_version, runtime_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rollback to a previously promoted bundle.")
    parser.add_argument("bundle", type=Path, help="Historic bundle-reference JSON.")
    expected = parser.add_mutually_exclusive_group(required=True)
    expected.add_argument("--expected-champion", type=Path)
    expected.add_argument("--expected-current", action="store_true")
    parser.add_argument("--operator", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--code-version", default=None)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"), default="INFO")
    return parser


def rollback_bundle(
    bundle: ProductionModelBundleReference,
    *,
    paths: Paths,
    expected_champion: ChampionReference,
    operator: str,
    reason: str,
    code_version: str | None = None,
    manager: RollbackManager | None = None,
) -> ChampionReference:
    service = manager or RollbackManager(paths)
    version = default_code_version() if code_version is None else code_version.strip()
    if not version:
        raise ValueError("code_version cannot be blank.")
    return service.rollback(
        bundle,
        expected_champion=expected_champion,
        operator=operator,
        reason=reason,
        code_version=version,
    )


def result_payload(champion: ChampionReference) -> dict[str, object]:
    return {
        "bundle_artifact_id": champion.bundle_reference.reference.artifact_id,
        "champion": champion_reference_to_dict(champion),
        "champion_fingerprint": champion.data_fingerprint,
        "event_artifact_id": champion.event_reference.artifact_id,
        "generation": champion.generation,
        "rollback": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = runtime_paths(args.project_root)
    logger = setup_logger("IranStockAI.RollbackBundleCLI", paths, getattr(logging, args.log_level))
    try:
        bundle = read_bundle_reference(args.bundle)
        service = RollbackManager(paths)
        expected = (
            read_champion_reference(args.expected_champion)
            if args.expected_champion is not None
            else service.read_current()
        )
        if expected is None:
            raise ValueError("Rollback requires an existing expected champion.")
        champion = rollback_bundle(
            bundle,
            paths=paths,
            expected_champion=expected,
            operator=args.operator,
            reason=args.reason,
            code_version=args.code_version,
            manager=service,
        )
    except Exception:
        logger.exception("Bundle rollback failed.")
        return 1
    print(json.dumps(result_payload(champion), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
