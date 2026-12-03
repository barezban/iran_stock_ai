"""Guard the read-only persisted model-dataset extraction notebook cell."""

from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "persisted_datasets_analysis.ipynb"
)


def _extraction_cell() -> str:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    matches = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("id") == "extract-persisted-model-dataset"
    ]
    assert len(matches) == 1
    return matches[0]


def test_persisted_dataset_extraction_cell_compiles() -> None:
    source = _extraction_cell()
    compile(source, str(NOTEBOOK), "exec")


def test_persisted_dataset_extraction_is_pinned_read_only_and_tabular() -> None:
    source = _extraction_cell()

    assert "dataset_id = None" in source
    assert "target = 'Relevance'" in source
    assert "Horizon = 10" in source
    assert "fold = 5" in source
    assert "LATEST_COMPLETED.json" in source
    assert "ModelDatasetArtifactReader" in source
    assert "completed_references(" in source
    assert "ModelDatasetKey(resolved_target, Horizon, fold)" in source
    assert "extract_reader.read(selected_dataset_reference)" in source
    assert "persisted_train" in source
    assert "persisted_validation" in source
    assert "persisted_test" in source
    assert "persisted_dataset_frame" in source
    assert "persisted_dataset_summary" in source

    assert "ModelDatasetArtifactWriter" not in source
    assert ".write(" not in source
    assert "joblib.load" not in source
    assert "shutil" not in source
