"""Validate notebook structure and summary rendering without market evaluation."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/model_evaluation.ipynb"


def test_notebook_cells_compile_with_valid_execution_metadata():
    notebook = json.loads(NOTEBOOK.read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), str(NOTEBOOK), "exec")
            assert cell["execution_count"] is None or isinstance(cell["execution_count"], int)
            assert isinstance(cell["outputs"], list)


def test_threshold_override_preserves_pinned_request_policy_for_validation():
    notebook = json.loads(NOTEBOOK.read_text())
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("id") == "evaluation-2"
    )

    base = source.index("base_evaluation_config = evaluation_config")
    pre_threshold = source.index(
        "pre_threshold_evaluation_config = replace("
    )
    override = source.index(
        "evaluation_config = replace(\n    pre_threshold_evaluation_config,"
    )
    validation = source.index("allowed_policies = set()")

    assert base < pre_threshold < override < validation
    assert "pre_threshold_diagnostic_config" in source
    assert "pre_threshold_evaluation_config, evaluation_config" in source


def test_summary_cells_display_numeric_metrics_and_rejection_evidence():
    notebook = json.loads(NOTEBOOK.read_text())
    codes = {
        c.get("id"): "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    }
    model = NS(family=NS(value="quantile"), target_name="Target_MaxReturn", horizon=5, fold_id=0)
    metric = NS(name="effective_mean_pinball_loss", value=0.031,
                direction=NS(value="minimize"), observations=100, groups=None, undefined_reason=None)
    undefined = NS(name="coverage", value=None, direction=NS(value="none"),
                   observations=100, groups=None, undefined_reason="fixture unavailable")
    metrics = NS(rows=100, dates=10, start_date="2024-01-01", end_date="2024-01-10",
                 metrics={metric.name: metric, undefined.name: undefined})
    key = NS(model_key=model, partition=NS(value="validation"))
    rule = NS(rule_name="baseline", metric_name=metric.name, status=NS(value="FAIL"),
              observed=0.031, operator=NS(value="<="), threshold=0.02, message="Worse than baseline")
    candidate_rule = NS(
        rule_name="candidate_quantile_threshold",
        metric_name=metric.name,
        family=NS(value="quantile"),
        target_names=(),
        horizons=(),
        kind="absolute",
        scope="fold",
        aggregation="worst",
        operator="lte",
        threshold=0.02,
    )
    decision = NS(phase=NS(value="final"), status=NS(value="FAIL"), rules=(rule,))
    run = NS(model_results=(NS(key=key, metrics=metrics),), pooled_results=(),
             failures=(), acceptance=decision, candidate_acceptance=None)
    displayed = []
    namespace = dict(pd=pd, display=displayed.append, evaluation_run=run,
                     evaluation_training_run=NS(references=(model,)),
                     evaluation_coordinator=NS(last_summary=None),
                     evaluation_config=NS(
                         acceptance=NS(candidate_rules=(candidate_rule,))
                     ))
    exec(codes["evaluation-6"], namespace)
    exec(codes["evaluation-7"], namespace)
    assert namespace["metrics_table"].iloc[0]["value"] == 0.031
    assert namespace["undefined"].iloc[0]["undefined_reason"] == "fixture unavailable"
    assert namespace["acceptance_rules"].iloc[0]["status"] == "FAIL"
    detail = namespace["detailed_candidate_evidence"]
    formal = detail[detail["formal_gate_component"]].iloc[0]
    assert formal["target"] == "Target_MaxReturn"
    assert formal["horizon"] == 5
    assert formal["status"] == "fail"
    assert set(detail["component"]) == {"Mean (formal gate)", "Q10", "Q50", "Q90"}
    assert namespace["coverage_table"].iloc[0]["rows"] == 100
    assert len(displayed) >= 6


def test_horizon_comparison_respects_metric_direction_and_comparability():
    notebook = json.loads(NOTEBOOK.read_text())
    code = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("id") == "evaluation-horizon-comparison"
    )
    rows = []
    fixtures = (
        ("quantile", "Target_MaxReturn", "effective_mean_pinball_loss", "minimize", 0.02, 0.03),
        ("quantile", "Target_MaxReturn", "effective_calibration_error_q10", "minimize", 0.02, 0.01),
        ("classification", "Target_ReturnAtLeast10Pct", "calibrated_roc_auc", "maximize", 0.70, 0.80),
        ("ranking", "Target_Relevance", "ndcg_at_10", "maximize", 0.30, 0.25),
    )
    for family, target, metric, direction, horizon_5, horizon_10 in fixtures:
        for horizon, value in ((5, horizon_5), (10, horizon_10)):
            rows.append(
                dict(
                    scope="pooled",
                    family=family,
                    target=target,
                    horizon=horizon,
                    partition="test",
                    folds="0,1",
                    metric=metric,
                    value=value,
                    direction=direction,
                    observations=100,
                    groups=None,
                    undefined_reason=None,
                )
            )
    displayed = []
    namespace = dict(pd=pd, metrics_table=pd.DataFrame(rows), display=displayed.append)

    exec(code, namespace)

    comparison = namespace["horizon_metric_comparison"].set_index("metric")
    assert comparison.loc["effective_mean_pinball_loss", "better_horizon"] == "horizon_5"
    assert comparison.loc["effective_mean_pinball_loss", "comparability"] == "target_scale_sensitive"
    assert comparison.loc["effective_calibration_error_q10", "better_horizon"] == "horizon_10"
    assert comparison.loc["calibrated_roc_auc", "better_horizon"] == "horizon_10"
    assert comparison.loc["ndcg_at_10", "better_horizon"] == "horizon_5"
    assert len(displayed) == 2


def test_final_rule_detail_marks_conditional_gate_as_diagnostic():
    notebook = json.loads(NOTEBOOK.read_text())
    code = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("id") == "evaluation-detailed-final-evidence"
    )
    rows = []
    improvements = {
        5: {
            "effective_mean_pinball_loss": 0.01,
            "effective_pinball_loss_q10": -0.01,
            "effective_pinball_loss_q50": 0.02,
            "effective_pinball_loss_q90": 0.01,
        },
        10: {
            "effective_mean_pinball_loss": -0.02,
            "effective_pinball_loss_q10": -0.03,
            "effective_pinball_loss_q50": -0.01,
            "effective_pinball_loss_q90": 0.01,
        },
    }
    for horizon, metrics in improvements.items():
        for metric, improvement in metrics.items():
            model_value = 0.10
            baseline_value = model_value + improvement
            for name, value in (
                (metric, model_value),
                (f"baseline__{metric}", baseline_value),
                (f"improvement__{metric}", improvement),
            ):
                rows.append(
                    dict(
                        scope="fold",
                        family="quantile",
                        target="Target_MaxReturn",
                        horizon=horizon,
                        partition="test",
                        folds="0",
                        metric=name,
                        value=value,
                        direction="maximize" if name.startswith("improvement__") else "minimize",
                        observations=100,
                        groups=None,
                        undefined_reason=None,
                    )
                )
    final_rule = NS(
        rule_name="final_quantile_beats_baseline",
        metric_name="effective_mean_pinball_loss",
        family=NS(value="quantile"),
        target_names=(),
        horizons=(),
        kind="baseline_improvement",
        scope="fold",
        aggregation="worst",
        operator="gte",
        threshold=0.0,
    )
    candidate_decision = NS(phase=NS(value="candidate"), status=NS(value="fail"))
    namespace = dict(
        pd=pd,
        metrics_table=pd.DataFrame(rows),
        display=lambda value: None,
        evaluation_config=NS(acceptance=NS(final_rules=(final_rule,))),
        evaluation_run=NS(acceptance=candidate_decision, candidate_acceptance=None),
    )

    exec(code, namespace)

    detail = namespace["detailed_final_evidence"]
    assert not detail["recorded_final_gate"].any()
    assert set(detail["decision_context"]) == {"diagnostic_only_candidate_fail"}
    formal = detail[detail["formal_gate_component"]].set_index("horizon")
    assert formal.loc[5, "status"] == "pass"
    assert formal.loc[10, "status"] == "fail"
    q10_h5 = detail[
        detail["horizon"].eq(5) & detail["component"].eq("Q10")
    ].iloc[0]
    assert q10_h5["status"] == "fail"


def test_top_k_quantile_analysis_covers_both_schema_v3_continuous_targets():
    notebook = json.loads(NOTEBOOK.read_text())
    code = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("id") == "evaluation-top-k-quantile-forecasts"
    )

    assert "TARGET_MAX_RETURN: 'MaxReturn'" in code
    assert "TARGET_MAX_ADVERSE_EXCURSION: 'MaxAdverseExcursion'" in code
    assert "TARGET_PRE_PEAK_DRAWDOWN: 'PrePeakDrawdown'" not in code
    assert "[*identity_columns, 'Q10', 'Q50', 'Q90']" in code
    assert "evaluation_request.inputs.target_reference" in code
    assert "top_k_empirical_quantiles_by_horizon" in code
    assert "realized.quantile(0.10)" in code
    assert "realized.quantile(0.50)" in code
    assert "realized.quantile(0.90)" in code
    assert "predicted_max_return_q50_filter =" in code
    assert "predicted_max_adverse_excursion_q50_filter =" in code
    assert "predicted_pre_peak_drawdown_q50_filter =" not in code
    assert "MaxReturn_Q50'].ge" in code
    assert "MaxAdverseExcursion_Q50'" in code and ".le(" in code
    assert "PrePeakDrawdown_Q50'].le" not in code
    assert "top_k_empirical_filter_summary" in code
    assert "realized_horizon_exit_price_column = 'Close'" in code
    assert "HorizonExitPrice" in code
    assert "RealizedEndOfHorizonReturn" in code
    assert "top_k_empirical_end_of_horizon_return_quantiles" in code
    assert "empirical_max_return_upper_filter =" in code
    assert "].lt(" in code
    assert "top_k_end_of_horizon_filter_summary" in code
    assert "future information" in code
