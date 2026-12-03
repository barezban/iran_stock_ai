"""Evaluation route and baseline coverage for target schema v3."""

from __future__ import annotations

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_RETURN,
    TARGET_RELEVANCE,
)
from src.evaluation import expected_evaluation_routes
from src.models import ModelFamily
from src.targets import TargetConfig, TargetNameSchema


def test_schema_v3_evaluation_routes_have_two_quantiles_two_classifiers_and_ranker() -> None:
    config = TargetConfig(horizons=(5,), schema_version="3", relevance_formula_version="3")

    routes = expected_evaluation_routes(config, 5)

    assert routes == (
        (ModelFamily.QUANTILE, TARGET_MAX_RETURN),
        (ModelFamily.QUANTILE, TARGET_MAX_ADVERSE_EXCURSION),
        (ModelFamily.CLASSIFICATION, "Target_ReturnAtLeast10Pct"),
        (ModelFamily.CLASSIFICATION, "Target_MaxAdverseExcursionAtMost5Pct"),
        (ModelFamily.RANKING, TARGET_RELEVANCE),
    )
    assert len([route for route in routes if route[0] is ModelFamily.QUANTILE]) == 2
    assert len([route for route in routes if route[0] is ModelFamily.CLASSIFICATION]) == 2
    assert not any("PrePeak" in target or "TimeToPeak" in target for _, target in routes)


def test_schema_v3_baseline_targets_are_the_same_routes_as_evaluation() -> None:
    config = TargetConfig(horizons=(10,), schema_version="3", relevance_formula_version="3")
    columns = TargetNameSchema(config).for_horizon(10)

    assert columns.quantile_regression == (
        TARGET_MAX_RETURN,
        TARGET_MAX_ADVERSE_EXCURSION,
    )
    assert columns.classification == (
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
    )
    assert tuple(target for _, target in expected_evaluation_routes(config, 10))[-1] == TARGET_RELEVANCE
