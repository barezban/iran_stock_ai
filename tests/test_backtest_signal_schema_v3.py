"""Characterization tests for the schema-v3 event-driven signal panel."""

from config.constants import TARGET_MAX_ADVERSE_EXCURSION, TARGET_MAX_RETURN
from src.backtest import candidate_columns, signal_prediction_columns, signal_derived_columns
from src.targets import TargetConfig, TargetNameSchema


def test_v3_signal_panel_contains_mae_and_no_removed_time_to_peak_route() -> None:
    config = TargetConfig(
        horizons=(10,),
        schema_version="3",
        relevance_formula_version="3",
    )

    prediction_columns = signal_prediction_columns(config, 10)
    candidate = candidate_columns(config, 10)

    assert all(
        f"MaximumReturn_{suffix}" in prediction_columns
        for suffix in ("Raw_Q10", "Raw_Q50", "Raw_Q90", "Q10", "Q50", "Q90")
    )
    assert all(
        f"MaximumAdverseExcursion_{suffix}" in prediction_columns
        for suffix in ("Raw_Q10", "Raw_Q50", "Raw_Q90", "Q10", "Q50", "Q90")
    )
    assert "TimeToPeak_Q50" not in prediction_columns
    assert "PassTimeToPeak" not in candidate
    assert "PassTimeToPeak" not in signal_derived_columns(config, 10)
    assert TargetNameSchema(config).for_horizon(10).quantile_regression == (
        TARGET_MAX_RETURN,
        TARGET_MAX_ADVERSE_EXCURSION,
    )

