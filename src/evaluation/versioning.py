"""Implementation identities for reproducible evaluation persistence."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


def evaluation_implementation_fingerprint() -> str:
    """Hash every Python source participating in the evaluation package."""
    root = Path(__file__).resolve().parent
    sources = tuple(sorted(root.rglob("*.py")))
    if not sources:
        raise RuntimeError("Cannot fingerprint an empty evaluation implementation.")
    digest = sha256()
    for source in sources:
        digest.update(source.relative_to(root).as_posix().encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


__all__ = ["evaluation_implementation_fingerprint"]
