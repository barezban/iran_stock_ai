"""Static contract for the production event-driven backtesting notebook."""

from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "backtesing.ipynb"


def test_backtesing_notebook_is_clean_compilable_and_restart_safe() -> None:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = payload["cells"]
    code = [cell for cell in cells if cell["cell_type"] == "code"]

    assert code
    assert all(cell["execution_count"] is None for cell in code)
    assert all(cell["outputs"] == [] for cell in code)
    for number, cell in enumerate(code, start=1):
        compile("".join(cell["source"]), f"{NOTEBOOK}:cell-{number}", "exec")


def test_backtesing_notebook_exposes_lineage_policy_and_results() -> None:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell["source"])
        for cell in payload["cells"]
        if cell["cell_type"] == "code"
    )

    for contract in (
        "input_mode = 'latest_completed'",
        "explicit_evaluation_dataset_id",
        "explicit_preprocessing_run_id",
        "target_reference.load(Path(paths.data_dir))",
        "processed_market_lineage",
        "oof_overlap_policy = 'earliest_fold_per_date'",
        "execution_metadata_policy = 'observed_ohlcv_proxy'",
        "allow_observed_ohlcv_proxy_for_acceptance = True",
        "take_profit_return =",
        "stop_loss_return =",
        "same_candle_barrier_policy='stop_first'",
        "BacktestCoordinator",
        "backtest_implementation_fingerprint",
        "BacktestArtifactReader(paths).read(backtest_reference)",
        "acceptance_evidence",
        "ExecutionEvent",
        "Strategy equity versus benchmark",
    ):
        assert contract in source
