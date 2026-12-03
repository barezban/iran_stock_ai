"""Static contracts for the production-refit operations notebook."""

from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "refit_production_models.ipynb"
)


def _notebook() -> dict[str, object]:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_refit_notebook_cells_compile_and_ship_without_stale_outputs() -> None:
    notebook = _notebook()
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        compile("".join(cell["source"]), f"{NOTEBOOK}:cell-{number}", "exec")
        assert cell["execution_count"] is None
        assert cell["outputs"] == []


def test_refit_notebook_pins_inputs_reports_progress_and_never_promotes() -> None:
    notebook = _notebook()
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert "input_mode = 'latest_compatible'" in source
    assert "explicit_evaluation_dataset_id" in source
    assert "explicit_backtest_dataset_ids" in source
    assert "expected_folds_by_horizon" in source
    assert "ProductionRefitRequest(" in source
    assert "promotion=None" in source
    assert "NotebookProgressReporter(" in source
    assert "ProductionModelRefitCoordinator(" in source
    assert "progress=refit_progress" in source

