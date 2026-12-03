"""Focused tests for compact Top-K signal simulation and evaluation."""

from __future__ import annotations

from hashlib import sha256

import pandas as pd
import pytest

from config.constants import TARGET_MAX_RETURN
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.evaluation import (
    EvaluationConfig,
    EvaluationKey,
    PredictionLabelAligner,
    REALIZED_RETURN_COLUMN,
    SIGNAL_IDENTITY_COLUMNS,
    SignalOutcomeFrame,
    TopKSignalEvaluationConfig,
    TopKSignalEvaluator,
    simulate_top_k_signal,
)
from src.models import ModelFamily, ModelKey, ModelPredictionSet, ModelStage
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import TargetConfig, TargetDatasetReference


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _target_reference() -> TargetDatasetReference:
    return TargetDatasetReference(
        dataset_id=_digest("signal-targets"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("signal-target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("signal-target-data"),
    )


def _aligned_quantile_scores(tmp_path):
    key = ModelKey(
        ModelStage.STAGE_A,
        ModelFamily.QUANTILE,
        TARGET_MAX_RETURN,
        5,
        0,
        quantiles=(0.1, 0.5, 0.9),
    )
    predictions = expected_prediction_columns(key)
    score_rows = (
        ("2024-01-01", "AAA", 0.30, 0.03),
        ("2024-01-01", "BBB", 0.20, 0.02),
        ("2024-01-01", "CCC", 0.10, 0.01),
        ("2024-01-02", "AAA", 0.10, 0.01),
        ("2024-01-02", "BBB", 0.30, 0.04),
        ("2024-01-02", "CCC", 0.20, -0.02),
        ("2024-01-03", "AAA", 0.10, -0.01),
        ("2024-01-03", "BBB", 0.20, 0.02),
        ("2024-01-03", "CCC", 0.30, 0.05),
    )
    prediction_rows: list[dict[str, object]] = []
    for partition in PredictionPartition:
        for raw_date, symbol, score, _ in score_rows:
            prediction_rows.append(
                {
                    "Date": pd.Timestamp(raw_date),
                    "Symbol": symbol,
                    "Horizon": 5,
                    "Fold": 0,
                    "Partition": partition.value,
                    "Target": TARGET_MAX_RETURN,
                    "ModelFamily": ModelFamily.QUANTILE.value,
                    "Raw_Q10": score - 0.05,
                    "Raw_Q50": score,
                    "Raw_Q90": score + 0.05,
                    "Q10": score - 0.05,
                    "Q50": score,
                    "Q90": score + 0.05,
                    "QuantileProjected": False,
                }
            )
    prediction_set = ModelPredictionSet(
        key=key,
        values=pd.DataFrame(prediction_rows).loc[:, (*IDENTITY_COLUMNS, *predictions)],
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            "signal-model",
        ),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{TARGET_MAX_RETURN}:h5:f0",
            "signal-dataset",
        ),
        dataset_fingerprint=_digest("signal-dataset-values"),
    )
    targets = pd.DataFrame(
        [
            {
                "Date": pd.Timestamp(raw_date),
                "Symbol": symbol,
                "Horizon": 5,
                "EntryDate": pd.Timestamp(raw_date) + pd.Timedelta(days=1),
                "EntryPrice": 100.0,
                "LabelEndDate": pd.Timestamp(raw_date) + pd.Timedelta(days=5),
                "LabelAvailable": True,
                TARGET_MAX_RETURN: realized,
            }
            for raw_date, symbol, _, realized in score_rows
        ]
    )
    targets[TARGET_MAX_RETURN] = targets[TARGET_MAX_RETURN].astype("float32")
    return PredictionLabelAligner(Paths(project_root=tmp_path)).align_loaded(
        EvaluationKey(key, PredictionPartition.VALIDATION),
        prediction_set,
        targets,
        prediction_reference=_reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{key.name}",
            "signal-predictions",
        ),
        target_reference=_target_reference(),
        target_config=TargetConfig(),
    )


def _simulation_frame() -> pd.DataFrame:
    rows = (
        ("2024-01-01", "AAA", 3.0, 0.10),
        ("2024-01-01", "BBB", 2.0, 0.00),
        ("2024-01-01", "CCC", 1.0, -0.10),
        ("2024-01-02", "AAA", 1.0, -0.20),
        ("2024-01-02", "BBB", 3.0, 0.10),
        ("2024-01-02", "CCC", 2.0, 0.00),
        ("2024-01-03", "AAA", 1.0, -0.10),
        ("2024-01-03", "BBB", 2.0, 0.00),
        ("2024-01-03", "CCC", 3.0, 0.20),
    )
    return pd.DataFrame(rows, columns=["Date", "Symbol", "Score", "Return"]).assign(
        Date=lambda value: pd.to_datetime(value["Date"])
    )


def test_simulator_selects_deterministic_equal_weight_portfolios_and_costs() -> None:
    result = simulate_top_k_signal(
        _simulation_frame(),
        score_column="Score",
        return_column="Return",
        k=2,
        horizon=5,
        semantics="holding_return",
        transaction_cost_bps=100.0,
    )

    assert [value.selected_symbols for value in result.daily] == [
        ("AAA", "BBB"),
        ("BBB", "CCC"),
        ("CCC", "BBB"),
    ]
    assert [value.gross_return for value in result.daily] == pytest.approx(
        [0.05, 0.05, 0.10]
    )
    assert [value.turnover for value in result.daily] == pytest.approx([1.0, 0.5, 0.0])
    assert [value.transaction_cost for value in result.daily] == pytest.approx(
        [0.01, 0.005, 0.0]
    )
    assert [value.net_return for value in result.daily] == pytest.approx(
        [0.04, 0.045, 0.10]
    )


def test_simulator_is_row_order_invariant_and_uses_symbol_tie_breaks() -> None:
    frame = _simulation_frame()
    frame.loc[frame["Date"].eq(pd.Timestamp("2024-01-01")), "Score"] = 1.0
    expected = simulate_top_k_signal(
        frame,
        score_column="Score",
        return_column="Return",
        k=2,
        horizon=5,
        semantics="holding_return",
    )
    permuted = simulate_top_k_signal(
        frame.sample(frac=1.0, random_state=9).reset_index(drop=True),
        score_column="Score",
        return_column="Return",
        k=2,
        horizon=5,
        semantics="holding_return",
    )

    assert expected.daily == permuted.daily
    assert expected.daily[0].selected_symbols == ("AAA", "BBB")


def test_evaluator_names_maximum_return_proxy_metrics_honestly(tmp_path) -> None:
    observations = _aligned_quantile_scores(tmp_path)
    config = EvaluationConfig(
        top_k_signal=TopKSignalEvaluationConfig(
            k_values=(2,),
            transaction_cost_bps=100.0,
        )
    )

    result = TopKSignalEvaluator(config).evaluate(observations)

    assert result.semantics == "maximum_return_proxy"
    assert set(result.simulations) == {2}
    assert "top_2_maximum_return_proxy_mean_net" in result.metrics.metrics
    assert "top_2_holding_return_mean_net" not in result.metrics.metrics
    assert result.simulations[2].daily[0].selected_symbols == ("AAA", "BBB")
    assert result.metrics.metrics[
        "top_2_maximum_return_proxy_mean_transaction_cost"
    ].value == pytest.approx(0.005)
    for suffix in (
        "cumulative_net",
        "maximum_drawdown",
        "annualized_sharpe",
        "annualized_information_ratio",
    ):
        metric = result.metrics.metrics[f"top_2_maximum_return_proxy_{suffix}"]
        assert metric.value is None
        assert "not realized holding-period returns" in metric.undefined_reason


def test_maximum_return_proxy_does_not_compound_long_outcome_series() -> None:
    dates = pd.date_range("2000-01-01", periods=5_000, freq="D")
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Symbol": "AAA",
            "Score": 1.0,
            "Return": 0.20,
        }
    )
    simulation = simulate_top_k_signal(
        frame,
        score_column="Score",
        return_column="Return",
        k=1,
        horizon=10,
        semantics="maximum_return_proxy",
        charge_initial_turnover=False,
    )
    metrics = {}

    TopKSignalEvaluator._simulation_metrics(
        metrics,
        simulation,
        TopKSignalEvaluationConfig(k_values=(1,)),
    )

    assert metrics["top_1_maximum_return_proxy_mean_net"].value == pytest.approx(0.20)
    assert metrics["top_1_maximum_return_proxy_cumulative_net"].value is None
    assert metrics["top_1_maximum_return_proxy_maximum_drawdown"].value is None


def test_holding_return_metrics_remain_stable_for_large_log_wealth() -> None:
    dates = pd.date_range("2000-01-01", periods=5_000, freq="D")
    returns = pd.Series(0.20, index=dates)
    returns.iloc[-1] = -0.10
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Symbol": "AAA",
            "Score": 1.0,
            "Return": returns.to_numpy(),
        }
    )
    simulation = simulate_top_k_signal(
        frame,
        score_column="Score",
        return_column="Return",
        k=1,
        horizon=10,
        semantics="holding_return",
        charge_initial_turnover=False,
    )
    metrics = {}

    TopKSignalEvaluator._simulation_metrics(
        metrics,
        simulation,
        TopKSignalEvaluationConfig(k_values=(1,)),
    )

    cumulative = metrics["top_1_holding_return_cumulative_net"]
    assert cumulative.value is None
    assert "finite float64 reporting range" in cumulative.undefined_reason
    assert metrics["top_1_holding_return_maximum_drawdown"].value == pytest.approx(0.10)


def test_evaluator_accepts_explicit_holding_return_contract(tmp_path) -> None:
    observations = _aligned_quantile_scores(tmp_path)
    outcomes = observations.values.loc[:, SIGNAL_IDENTITY_COLUMNS].copy(deep=True)
    outcomes[REALIZED_RETURN_COLUMN] = [
        0.01,
        0.02,
        0.03,
        -0.01,
        0.04,
        0.02,
        0.00,
        0.01,
        0.05,
    ]
    outcome_frame = SignalOutcomeFrame(
        key=observations.key,
        values=outcomes,
        semantics="holding_return",
        source_fingerprint=_digest("true-holding-returns"),
    )
    config = EvaluationConfig(top_k_signal=TopKSignalEvaluationConfig(k_values=(2,)))

    result = TopKSignalEvaluator(config).evaluate(observations, outcome_frame)

    assert result.semantics == "holding_return"
    assert "top_2_holding_return_cumulative_net" in result.metrics.metrics
    assert (
        result.metrics.metrics["top_2_holding_return_annualized_sharpe"].value
        is not None
    )
    assert (
        result.metrics.metrics[
            "top_2_holding_return_annualized_information_ratio"
        ].value
        is not None
    )


def test_evaluator_rejects_non_exact_outcome_alignment(tmp_path) -> None:
    observations = _aligned_quantile_scores(tmp_path)
    outcomes = observations.values.loc[:, SIGNAL_IDENTITY_COLUMNS].copy(deep=True)
    outcomes[REALIZED_RETURN_COLUMN] = 0.01
    outcomes.loc[0, "Symbol"] = "ZZZ"
    outcome_frame = SignalOutcomeFrame(
        key=observations.key,
        values=outcomes.sort_values(
            ["Date", "Symbol", "Horizon", "Fold"], ignore_index=True
        ),
        semantics="holding_return",
        source_fingerprint=_digest("misaligned-returns"),
    )

    with pytest.raises(DataValidationError, match="do not align exactly"):
        TopKSignalEvaluator().evaluate(observations, outcome_frame)


def test_evaluator_requires_maximum_return_labels_for_implicit_outcomes(
    tmp_path,
) -> None:
    observations = _aligned_quantile_scores(tmp_path)
    object.__setattr__(observations, "label_column", "Target_TimeToPeak")

    with pytest.raises(ArtifactContractError, match="Target_MaxReturn"):
        TopKSignalEvaluator().evaluate(observations)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"transaction_cost_bps": 10_001.0}, ValueError),
        ({"annual_trading_periods": 0}, ValueError),
        ({"charge_initial_turnover": 1}, TypeError),
    ],
)
def test_signal_configuration_rejects_invalid_policy(kwargs, error) -> None:
    with pytest.raises(error):
        TopKSignalEvaluationConfig(**kwargs)


def test_simulator_rejects_impossible_returns_and_incomplete_schema() -> None:
    invalid = _simulation_frame()
    invalid.loc[0, "Return"] = -1.0
    with pytest.raises(DataValidationError, match="greater than -100%"):
        simulate_top_k_signal(
            invalid,
            score_column="Score",
            return_column="Return",
            k=2,
            horizon=5,
            semantics="holding_return",
        )
    with pytest.raises(DataValidationError, match="incomplete"):
        simulate_top_k_signal(
            _simulation_frame().drop(columns="Score"),
            score_column="Score",
            return_column="Return",
            k=2,
            horizon=5,
            semantics="holding_return",
        )
