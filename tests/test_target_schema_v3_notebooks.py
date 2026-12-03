"""Keep production notebooks pinned to target-schema-v3 contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


NOTEBOOK_ROOT = Path(__file__).resolve().parents[1] / "notebooks"
AFFECTED_NOTEBOOKS = (
    "target_generator.ipynb",
    "target_explatory_analysis.ipynb",
    "persisted_target_analysis.ipynb",
    "feature_selector.ipynb",
    "walk_forward_datasets_builder.ipynb",
    "model_training.ipynb",
    "model_evaluation.ipynb",
)


def _notebook(name: str) -> dict[str, object]:
    return json.loads((NOTEBOOK_ROOT / name).read_text(encoding="utf-8"))


def _code(name: str) -> str:
    notebook = _notebook(name)
    return "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )


def _code_cells(name: str) -> list[str]:
    notebook = _notebook(name)
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


@pytest.mark.parametrize("name", AFFECTED_NOTEBOOKS)
def test_affected_notebook_code_cells_compile(name: str) -> None:
    notebook = _notebook(name)
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        compile("".join(cell["source"]), f"{name}:cell-{index}", "exec")


def test_target_generation_explicitly_uses_schema_v3() -> None:
    generation = _code("target_generator.ipynb")
    exploratory = _code("target_explatory_analysis.ipynb")

    assert "schema_version=TARGET_SCHEMA_V3_VERSION" in generation
    assert "schema_version=TARGET_SCHEMA_V3_VERSION" in exploratory
    assert "relevance_formula_version=RELEVANCE_FORMULA_V3_VERSION" in generation
    assert "relevance_formula_version=RELEVANCE_FORMULA_V3_VERSION" in exploratory
    assert "MaxAdverseExcursion" in exploratory
    assert "missing_schema_v3_fields" in exploratory
    assert "'prepeakdrawdown': horizon_schema.pre_peak_drawdown" not in exploratory
    assert "'timetopeak': horizon_schema.time_to_peak" not in exploratory
    assert "target_names = ['MaxReturn', 'MaxDrawdown']" not in exploratory


@pytest.mark.parametrize(
    "name",
    (
        "feature_selector.ipynb",
        "walk_forward_datasets_builder.ipynb",
        "model_training.ipynb",
        "model_evaluation.ipynb",
    ),
)
def test_production_downstream_notebooks_fail_closed_on_non_v3_inputs(name: str) -> None:
    code = _code(name)

    assert "TARGET_SCHEMA_V3_VERSION" in code
    assert "schema_version != TARGET_SCHEMA_V3_VERSION" in code
    assert "RELEVANCE_FORMULA_V3_VERSION" in code
    assert "relevance_formula_version != RELEVANCE_FORMULA_V3_VERSION" in code


def test_model_notebooks_derive_five_model_coverage_from_schema() -> None:
    training = _code("model_training.ipynb")
    evaluation = _code("model_evaluation.ipynb")

    for code in (training, evaluation):
        assert "expected_models_per_group" in code
        assert "TargetNameSchema" in code
        assert "6 per horizon/fold" not in code


def test_feature_selection_resolves_ids_only_in_explicit_mode() -> None:
    input_cell = _code_cells("feature_selector.ipynb")[1]

    explicit_branch = input_cell.index("if input_mode == 'explicit':")
    feature_path = input_cell.index("feature_manifest_path = (")
    target_path = input_cell.index("target_manifest_path = (")
    assert explicit_branch < feature_path < target_path
    assert "feature_id and target_id must be None" in input_cell


def test_persisted_target_analysis_keeps_explicit_legacy_inspection() -> None:
    code = _code("persisted_target_analysis.ipynb")

    assert "if hasattr(horizon_schema, 'maximum_adverse_excursion')" in code
    assert "if hasattr(horizon_schema, 'time_to_peak')" in code
    assert "if hasattr(horizon_schema, 'pre_peak_drawdown')" in code
    assert "Historical schema-v1 datasets remain explicitly inspectable" in code
    assert "maximum_adverse_excursion" in code


def test_persisted_target_summary_is_version_aware() -> None:
    summary_cell = _code_cells("persisted_target_analysis.ipynb")[-1]

    assert "if hasattr(horizon_columns, 'maximum_adverse_excursion')" in summary_cell
    assert "if hasattr(horizon_columns, 'time_to_peak')" in summary_cell
    assert "horizon_columns.loss_magnitude_targets" in summary_cell
    assert "target_schema_version" in summary_cell
