"""Guard the read-only, in-memory feature-selection exploration workflow."""

from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "feature_selection_explatory_analysis.ipynb"
)


def _code_cell() -> str:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    assert len(code_cells) == 1
    return code_cells[0]


def test_exploratory_selection_cell_compiles() -> None:
    compile(_code_cell(), str(NOTEBOOK), "exec")


def test_exploratory_selection_runs_both_stages_without_persistence() -> None:
    source = _code_cell()

    assert "features_dataset_id = None" in source
    assert "targets_dataset_id = None" in source
    assert "target = " in source
    assert "Horizon = 10" in source
    assert "fold = " in source
    assert "fold is not None" in source
    assert "UnsupervisedFeatureSelectionPipeline" in source
    assert "SupervisedFeatureSelectionPipeline" in source
    assert "pin_symbol_collection" in source
    assert "feature_run_reference, per_symbol_references" in source
    assert "'latest_completed_per_symbol_collection'" in source
    assert "feature_panel.storage_format == 'parquet'" in source
    assert "pipeline.fit_blocks" in source
    assert "pipeline.fit(" in source
    assert "selected_features_table" in source
    assert "in_memory_selection_summary" in source
    assert "'persisted': False" in source
    assert "'ranking_target_fingerprint'" in source
    assert "'ranking_group_fingerprint'" in source
    assert "fingerprint(relevance_grade)" in source
    assert "fingerprint(qid)" in source

    assert "TwoStageFeatureSelectionCoordinator(" not in source
    assert "FeatureSelectionArtifactWriter" not in source
    assert "selection_writer" not in source
    assert "write_pipeline(" not in source
    assert "RunManifestStore(" not in source
