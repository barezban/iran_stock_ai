"""Shared helpers for production refit and registry command-line tools."""

from __future__ import annotations

import hashlib
from pathlib import Path

from config.paths import Paths


def runtime_paths(project_root: Path | None) -> Paths:
    return Paths(project_root=project_root) if project_root is not None else Paths.from_env()


def source_fingerprint(*directories: Path) -> str:
    """Hash relevant Python sources into a reproducible default code version."""
    digest = hashlib.sha256()
    files = sorted(
        path
        for directory in directories
        for path in directory.rglob("*.py")
        if path.is_file()
    )
    if not files:
        raise ValueError("No implementation sources were found for versioning.")
    common = Path(__file__).resolve().parents[1]
    for path in files:
        digest.update(path.resolve().relative_to(common).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def default_code_version() -> str:
    root = Path(__file__).resolve().parents[1] / "src"
    return source_fingerprint(root / "refit", root / "registry", root / "execution")


__all__ = ["default_code_version", "runtime_paths", "source_fingerprint"]
