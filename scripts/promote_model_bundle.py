"""Explicitly promote one immutable production candidate using CAS."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from config.logging_config import setup_logger
from config.paths import Paths
from src.registry import (
    ChampionPromoter,
    ChampionReference,
    ProductionModelBundleReference,
    champion_reference_to_dict,
    read_bundle_reference,
    read_champion_reference,
)

from ._production_registry import default_code_version, runtime_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Promote an accepted production bundle.")
    parser.add_argument("candidate", type=Path, help="Bundle-reference JSON or refit CLI output.")
    expected = parser.add_mutually_exclusive_group(required=True)
    expected.add_argument("--expected-champion", type=Path)
    expected.add_argument("--expected-current", action="store_true")
    expected.add_argument("--expect-empty", action="store_true")
    parser.add_argument("--operator", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--code-version", default=None)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"), default="INFO")
    return parser


def promote_bundle(
    candidate: ProductionModelBundleReference,
    *,
    paths: Paths,
    expected_champion: ChampionReference | None,
    operator: str,
    reason: str,
    code_version: str | None = None,
    promoter: ChampionPromoter | None = None,
) -> ChampionReference:
    service = promoter or ChampionPromoter(paths)
    version = default_code_version() if code_version is None else code_version.strip()
    if not version:
        raise ValueError("code_version cannot be blank.")
    return service.promote(
        candidate,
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
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = runtime_paths(args.project_root)
    logger = setup_logger("IranStockAI.PromoteBundleCLI", paths, getattr(logging, args.log_level))
    try:
        candidate = read_bundle_reference(args.candidate)
        service = ChampionPromoter(paths)
        expected = (
            read_champion_reference(args.expected_champion)
            if args.expected_champion is not None
            else service.read_current() if args.expected_current else None
        )
        champion = promote_bundle(
            candidate,
            paths=paths,
            expected_champion=expected,
            operator=args.operator,
            reason=args.reason,
            code_version=args.code_version,
            promoter=service,
        )
    except Exception:
        logger.exception("Bundle promotion failed.")
        return 1
    print(json.dumps(result_payload(champion), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
