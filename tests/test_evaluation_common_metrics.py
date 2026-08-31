"""Focused tests for family-neutral evaluation metric utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import DataValidationError
from src.evaluation import MetricDirection
from src.evaluation.metrics import (
    MetricArrayPair,
    MetricComputation,
    average_precision_at_k,
    daily_metric_groups,
    macro_average,
    metric_value,
    ndcg_at_k,
    pearson_correlation,
    safe_divide,
    select_top_k,
    spearman_correlation,
    stable_descending_order,
    top_k_overlap_precision,
    weighted_mean,
)


def test_metric_array_pair_owns_read_only_aligned_vectors() -> None:
    observed = np.array([1.0, 2.0, 3.0])
    pair = MetricArrayPair(observed, [1.5, 2.5, 3.5], [0.0, 1.0, 2.0])
    observed[0] = 99.0

    assert pair.observed.tolist() == [1.0, 2.0, 3.0]
    assert pair.observations == 3
    assert pair.sample_weight.tolist() == [0.0, 1.0, 2.0]
    assert pair.observed.flags.writeable is False
    assert len(pair.data_fingerprint) == 64
    with pytest.raises(ValueError):
        pair.predicted[0] = 9.0


@pytest.mark.parametrize(
    "observed,predicted,weights,message",
    [
        ([1.0], [1.0, 2.0], None, "same number"),
        ([1.0, np.nan], [1.0, 2.0], None, "finite"),
        ([1.0, 2.0], [1.0, 2.0], [1.0], "align exactly"),
        ([1.0, 2.0], [1.0, 2.0], [0.0, 0.0], "positive total"),
        ([1.0, 2.0], [1.0, 2.0], [1.0, -1.0], "non-negative"),
    ],
)
def test_metric_array_pair_rejects_invalid_numeric_inputs(
    observed,
    predicted,
    weights,
    message,
) -> None:
    with pytest.raises(DataValidationError, match=message):
        MetricArrayPair(observed, predicted, weights)


def test_weighted_mean_and_safe_divide_have_explicit_edge_semantics() -> None:
    assert weighted_mean([1.0, 3.0]) == pytest.approx(2.0)
    assert weighted_mean([1.0, 3.0], [1.0, 3.0]) == pytest.approx(2.5)
    assert safe_divide(3.0, 2.0, zero_reason="zero").value == pytest.approx(1.5)

    undefined = safe_divide(3.0, 0.0, zero_reason="No denominator.")
    assert undefined.value is None
    assert undefined.undefined_reason == "No denominator."


def test_correlations_are_tie_aware_and_explain_degenerate_inputs() -> None:
    assert pearson_correlation([1, 2, 3], [2, 4, 6]).value == pytest.approx(1.0)
    assert spearman_correlation([1, 2, 2, 4], [10, 20, 20, 40]).value == pytest.approx(
        1.0
    )
    assert spearman_correlation([1, 2, 3], [3, 2, 1]).value == pytest.approx(-1.0)

    constant = spearman_correlation([1, 1, 1], [1, 2, 3])
    assert constant.value is None
    assert "constant" in constant.undefined_reason
    assert pearson_correlation([1], [2]).value is None


def test_daily_groups_use_date_then_symbol_order_and_audit_small_dates() -> None:
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2024-01-02", "2024-01-01", "2024-01-01", "2024-01-03"]
            ),
            "Symbol": ["BBB", "BBB", "AAA", "AAA"],
        }
    )

    groups = daily_metric_groups(frame, minimum_group_size=2)
    repeated = daily_metric_groups(frame, minimum_group_size=2)

    assert groups.total_dates == 3
    assert groups.total_rows == 4
    assert groups.eligible_dates == 1
    assert groups.eligible_rows == 2
    assert groups.excluded_dates == 2
    assert groups.excluded_rows == 2
    assert groups.groups[0].symbols == ("AAA", "BBB")
    assert groups.groups[0].positions.tolist() == [2, 1]
    assert groups.data_fingerprint == repeated.data_fingerprint


def test_daily_groups_reject_duplicate_or_non_string_observation_keys() -> None:
    duplicate = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "Symbol": ["AAA", "AAA"],
        }
    )
    numeric_symbol = pd.DataFrame(
        {"Date": pd.to_datetime(["2024-01-01"]), "Symbol": [123]}
    )

    with pytest.raises(DataValidationError, match="unique"):
        daily_metric_groups(duplicate)
    with pytest.raises(DataValidationError, match="strings"):
        daily_metric_groups(numeric_symbol)


def test_stable_top_k_uses_symbols_to_resolve_equal_scores() -> None:
    order = stable_descending_order([1.0, 1.0, 2.0], ["BBB", "AAA", "CCC"])
    selection = select_top_k([1.0, 1.0, 2.0], 5, ["BBB", "AAA", "CCC"])

    assert order.tolist() == [2, 1, 0]
    assert selection.positions.tolist() == [2, 1, 0]
    assert selection.requested_k == 5
    assert selection.effective_k == 3
    with pytest.raises(DataValidationError, match="unique"):
        stable_descending_order([1.0, 2.0], ["AAA", "AAA"])


def test_ndcg_is_deterministic_and_all_zero_relevance_is_undefined() -> None:
    symbols = ["AAA", "BBB", "CCC"]
    perfect = ndcg_at_k(
        [3, 2, 1],
        [0.9, 0.8, 0.7],
        3,
        symbols,
        exponential_gain=True,
    )
    reversed_score = ndcg_at_k(
        [3, 2, 1],
        [0.1, 0.2, 0.3],
        3,
        symbols,
        exponential_gain=True,
    )
    undefined = ndcg_at_k(
        [0, 0, 0],
        [0.3, 0.2, 0.1],
        3,
        symbols,
        exponential_gain=True,
    )

    assert perfect.value == pytest.approx(1.0)
    assert 0.0 < reversed_score.value < 1.0
    assert undefined.value is None
    assert "ideal discounted gain" in undefined.undefined_reason
    with pytest.raises(DataValidationError, match="through 31"):
        ndcg_at_k([32, 1], [2, 1], 2, ["A", "B"], exponential_gain=True)


def test_top_k_overlap_and_average_precision_use_realized_top_k_membership() -> None:
    relevance = [4, 3, 2, 1]
    scores = [4, 2, 3, 1]
    symbols = ["A", "B", "C", "D"]

    precision = top_k_overlap_precision(relevance, scores, 2, symbols)
    average_precision = average_precision_at_k(relevance, scores, 2, symbols)

    assert precision.value == pytest.approx(0.5)
    assert average_precision.value == pytest.approx(0.5)


def test_macro_aggregation_and_metric_contract_preserve_defined_group_count() -> None:
    aggregate = macro_average(
        (
            MetricComputation(1.0),
            MetricComputation(None, "constant"),
            MetricComputation(3.0),
        ),
        undefined_reason="No groups were defined.",
    )
    metric = metric_value(
        "spearman",
        MetricDirection.MAXIMIZE,
        aggregate,
        observations=20,
    )

    assert aggregate.computation.value == pytest.approx(2.0)
    assert aggregate.total_groups == 3
    assert aggregate.defined_groups == 2
    assert metric.value == pytest.approx(2.0)
    assert metric.groups == 2

    no_values = macro_average(
        (MetricComputation(None, "constant"),),
        undefined_reason="No eligible correlations.",
    )
    undefined_metric = metric_value(
        "spearman",
        MetricDirection.MAXIMIZE,
        no_values,
        observations=10,
    )
    assert undefined_metric.value is None
    assert undefined_metric.groups == 0
    assert undefined_metric.undefined_reason == "No eligible correlations."
