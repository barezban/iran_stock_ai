"""Static contracts for the champion-pinned daily operations notebook."""

from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "daily_inference.ipynb"


def _notebook() -> dict[str, object]:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_daily_inference_notebook_compiles_without_stale_outputs() -> None:
    notebook = _notebook()
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        compile("".join(cell["source"]), f"{NOTEBOOK}:cell-{number}", "exec")
        assert cell["execution_count"] is None
        assert cell["outputs"] == []


def test_daily_inference_notebook_preserves_operational_boundaries() -> None:
    notebook = _notebook()
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert "Paths.from_env().for_daily_inference()" not in source
    assert "base_paths.for_daily_inference()" in source
    assert "ChampionPointerReader(base_paths).pin()" in source
    assert "DailyPreparationCoordinator(" in source
    assert "prepare_processed(raw_directory)" in source
    assert "ingestion_failure_policy = 'skip'" in source
    assert "StockDirectoryLoaderConfig(" in source
    assert "error_policy=ingestion_failure_policy" in source
    assert "ingestion_failure_rows" in source
    assert "generate_per_symbol_features(" in source
    assert "generate_cross_sectional_from_collection(" in source
    assert source.index("prepare_processed(raw_directory)") < source.index(
        "generate_per_symbol_features("
    ) < source.index(
        "generate_cross_sectional_from_collection("
    )
    assert "cross_sectional_input_mode = 'latest_completed'" in source
    assert "'in_memory', 'latest_completed', 'explicit'" in source
    assert "explicit_per_symbol_collection_id = None" in source
    assert "pin_symbol_collection(" in source
    assert "in_memory mode requires daily_per_symbol_features" in source
    assert "generate_cross_sectional_features(" in source
    assert "liquidity_feature_columns=('VOL_AmihudIlliquidity20',)" in source
    assert "PRODUCTION_FEATURE_GENERATOR_FACTORIES" in source
    assert "daily_preparation.run_reference.manifest_path" in source
    assert "daily_preparation.run_reference.reference" not in source
    assert "DailyInferenceCoordinator(" in source
    assert "feature_reference=daily_feature_reference" in source
    assert "target_schema_version=champion_schema_version" in source
    assert "PortfolioDecisionCoordinator(" in source
    assert "PortfolioDecisionRequest(" in source
    assert "observed_ohlcv_proxy" in source
    assert "portfolio_cash = None" in source
    assert "OrderIntentStatus" not in source
    assert "broker" not in source.lower() or "not contacted a broker" in source.lower()
