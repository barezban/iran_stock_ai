"""Structural tests enforcing feature insertion through the base contract."""

from __future__ import annotations

import ast
from pathlib import Path


FEATURE_ROOT = Path(__file__).resolve().parents[1] / "src" / "features"


def _assignment_targets(
    node: ast.Assign | ast.AnnAssign | ast.AugAssign,
) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return node.targets
    return [node.target]


def _is_dataframe_column_assignment(
    node: ast.Assign | ast.AnnAssign | ast.AugAssign,
) -> bool:
    return any(
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "df"
        for target in _assignment_targets(node)
    )


def test_generators_add_features_through_base_contract() -> None:
    violations: list[str] = []

    for path in sorted(FEATURE_ROOT.glob("*.py")):
        if path.name == "base.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(
            f"{path.name}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign))
            and _is_dataframe_column_assignment(node)
        )

    assert violations == []
