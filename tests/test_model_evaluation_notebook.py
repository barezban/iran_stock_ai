"""Validate notebook structure and summary rendering without market evaluation."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/whole_market_model_evaluation.ipynb"


def test_notebook_cells_compile_with_valid_execution_metadata():
    notebook = json.loads(NOTEBOOK.read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), str(NOTEBOOK), "exec")
            assert cell["execution_count"] is None or isinstance(cell["execution_count"], int)
            assert isinstance(cell["outputs"], list)


def test_summary_cells_display_numeric_metrics_and_rejection_evidence():
    notebook = json.loads(NOTEBOOK.read_text())
    codes = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    model = NS(family=NS(value="quantile"), target_name="Target_MaxReturn", horizon=5, fold_id=0)
    metric = NS(name="effective_mean_pinball_loss", value=0.031,
                direction=NS(value="minimize"), observations=100, groups=None, undefined_reason=None)
    undefined = NS(name="coverage", value=None, direction=NS(value="none"),
                   observations=100, groups=None, undefined_reason="fixture unavailable")
    metrics = NS(rows=100, dates=10, start_date="2024-01-01", end_date="2024-01-10",
                 metrics={metric.name: metric, undefined.name: undefined})
    key = NS(model_key=model, partition=NS(value="test"))
    rule = NS(rule_name="baseline", metric_name=metric.name, status=NS(value="FAIL"),
              observed=0.031, operator=NS(value="<="), threshold=0.02, message="Worse than baseline")
    decision = NS(phase=NS(value="final"), status=NS(value="FAIL"), rules=(rule,))
    run = NS(model_results=(NS(key=key, metrics=metrics),), pooled_results=(),
             failures=(), acceptance=decision, candidate_acceptance=None)
    displayed = []
    namespace = dict(pd=pd, display=displayed.append, evaluation_run=run,
                     evaluation_training_run=NS(references=(model,)),
                     evaluation_coordinator=NS(last_summary=None))
    exec(codes[-2], namespace)
    exec(codes[-1], namespace)
    assert namespace["metrics_table"].iloc[0]["value"] == 0.031
    assert namespace["undefined"].iloc[0]["undefined_reason"] == "fixture unavailable"
    assert namespace["acceptance_rules"].iloc[0]["status"] == "FAIL"
    assert namespace["coverage_table"].iloc[0]["rows"] == 100
    assert len(displayed) >= 6
