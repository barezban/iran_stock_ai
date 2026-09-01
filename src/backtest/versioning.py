"""Implementation identity for reproducible backtest publication."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


def backtest_implementation_fingerprint() -> str:
    """Hash every Python source participating in the backtest package."""
    root = Path(__file__).resolve().parent
    sources = tuple(sorted(root.rglob("*.py")))
    if not sources:
        raise RuntimeError("Cannot fingerprint an empty backtest implementation.")
    digest = sha256()
    for source in sources:
        digest.update(source.relative_to(root).as_posix().encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


__all__ = ["backtest_implementation_fingerprint"]
