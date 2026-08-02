"""Guardrails for the single production cache contract."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

from src.core.cache import CacheIdentity, CacheManager


LOADERS_DIRECTORY = Path(__file__).resolve().parents[1] / "src" / "loaders"


def test_independent_loader_cache_module_has_been_removed() -> None:
    assert importlib.util.find_spec("src.loaders.cache_loader") is None
    assert not (LOADERS_DIRECTORY / "cache_loader.py").exists()


def test_loader_modules_do_not_call_joblib_persistence_directly() -> None:
    violations: list[str] = []
    for module_path in LOADERS_DIRECTORY.glob("*.py"):
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imported_modules = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                )
                if any(name == "joblib" or name.startswith("joblib.") for name in imported_modules):
                    violations.append(module_path.name)

    assert violations == []


def test_core_cache_identity_is_the_loader_cache_contract(tmp_path: Path) -> None:
    manager = CacheManager(tmp_path / "loader-cache")
    identity = CacheIdentity.create(
        namespace="loader",
        name="stock_csv",
        version="1",
        input_data={"source_sha256": "abc123"},
        config={"encoding": "utf-8"},
    )

    manager.save(identity, {"symbol": "FOLD"})

    assert manager.exists(identity)
    assert manager.load(identity) == {"symbol": "FOLD"}
    assert manager.metadata(identity).identity == identity
