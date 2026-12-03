"""Restart-safe cross-sectional input discovery without feature computation."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from config.paths import Paths
from src.features.artifact_io import FeatureDataReader
from src.features.progress import CrossSectionalGroupProgressReporter
from src.utils.progress import NullProgressReporter
from src.utils.notebook_inputs import pin_notebook_input
from src.utils import notebook_inputs


@pytest.mark.parametrize("mode", ["disk", "memory", "missing", "stale"])
def test_cross_sectional_cell_resolves_persisted_inputs(tmp_path, monkeypatch, mode):
    path = Path(__file__).resolve().parents[1] / "notebooks/feature_generator.ipynb"
    notebook = json.loads(path.read_text())
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for source in cells:
        compile(source, str(path), "exec")
    source = cells[3].split("panel = DiskBackedCrossSectionalCoordinator(")[0]
    source = source.replace(
        "cross_sectional_input_mode = 'latest_completed'",
        "cross_sectional_input_mode = 'explicit'"
        if mode == "memory" else "cross_sectional_input_mode = 'latest_completed'",
    )
    source = source.replace(
        "explicit_feature_references = None",
        "explicit_feature_references = '" + "a" * 64 + "'"
        if mode == "memory" else "explicit_feature_references = None",
    )
    processed = NS(name="A")
    manifest = NS(source_artifacts=(processed,) if mode != "stale" else (), rows=100)
    feature = NS(name="A", load=lambda root: manifest)
    reads = []
    def latest(self):
        reads.append(1)
        return () if mode == "missing" else (feature,)
    monkeypatch.setattr(FeatureDataReader, "latest_references", latest)
    collection_ids = []
    def pin_collection(*args, **kwargs):
        run_id = kwargs.get("run_id")
        collection_ids.append(run_id)
        references = (feature,) if run_id is not None else latest(None)
        return NS(run_id=run_id), references
    monkeypatch.setattr(notebook_inputs, "pin_symbol_collection", pin_collection)
    monkeypatch.setattr(notebook_inputs, "display_upstream_inputs", lambda **k: None)
    namespace = dict(paths=Paths(project_root=tmp_path), expected={"A"},
                     processed_refs=(processed,),
                     pin_notebook_input=pin_notebook_input,
                     NotebookProgressReporter=lambda **kwargs: NullProgressReporter(),
                     CrossSectionalGroupProgressReporter=CrossSectionalGroupProgressReporter)
    if mode == "memory":
        namespace["per_symbol"] = NS(report=NS(success=True), run_reference=object(), artifacts={"A": feature})
    else:
        # Latest mode ignores stale kernel state, even if present.
        namespace["per_symbol"] = NS(report=NS(success=False))
    if mode in ("missing", "stale"):
        with pytest.raises(RuntimeError):
            exec(source, namespace)
    else:
        exec(source, namespace)
        assert namespace["feature_refs"] == (feature,)
        assert namespace["expected_feature_rows"] == 100
    assert len(reads) == (0 if mode == "memory" else 1)
    assert collection_ids == (["a" * 64] if mode == "memory" else [None])
