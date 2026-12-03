"""Focused tests for target configuration and naming contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from config.settings import Settings
from src.targets import (
    LEGACY_TARGET_SCHEMA_VERSION,
    PERCENTAGE_POINTS_PER_RATIO,
    RELEVANCE_FORMULA_V2_VERSION,
    RELEVANCE_FORMULA_V3_VERSION,
    RELEVANCE_FORMULA_VERSION,
    SUPPORTED_TARGET_SCHEMA_VERSIONS,
    TARGET_SCHEMA_V2_VERSION,
    TARGET_SCHEMA_V3_VERSION,
    TARGET_SCHEMA_VERSION,
    TargetColumnsV2,
    TargetColumnsV3,
    TargetConfig,
    TargetNameSchema,
)


def test_target_config_has_production_defaults() -> None:
    config = TargetConfig()

    assert config.horizons == (5, 10)
    assert config.entry_lag == 1
    assert config.required_price_columns == ("Open", "High", "Low")
    assert config.include_peak_candle_in_drawdown is True
    assert config.return_threshold == pytest.approx(0.10)
    assert config.maximum_drawdown_threshold == pytest.approx(0.05)
    assert config.relevance_return_power == pytest.approx(1.5)
    assert config.relevance_time_decay == pytest.approx(0.001)
    assert config.relevance_drawdown_weight == pytest.approx(0.2)
    assert config.relevance_grade_count == 32
    assert (
        config.relevance_formula_version
        == RELEVANCE_FORMULA_VERSION
        == RELEVANCE_FORMULA_V2_VERSION
        == "2"
    )
    assert RELEVANCE_FORMULA_V3_VERSION == "3"
    assert config.relevance_input_scale == pytest.approx(
        PERCENTAGE_POINTS_PER_RATIO
    )
    assert config.float_dtype == "float32"


def test_target_config_is_immutable() -> None:
    config = TargetConfig()

    with pytest.raises(FrozenInstanceError):
        config.entry_lag = 2  # type: ignore[misc]


@pytest.mark.parametrize(
    ("overrides", "exception", "message"),
    [
        ({"horizons": ()}, ValueError, "at least one"),
        ({"horizons": (10, 5)}, ValueError, "strictly increasing"),
        ({"horizons": (5, 5)}, ValueError, "strictly increasing"),
        ({"horizons": (5, True)}, TypeError, "integers"),
        ({"entry_lag": 0}, ValueError, "positive"),
        ({"entry_price_column": "  "}, ValueError, "blank"),
        ({"peak_price_column": "Open"}, ValueError, "must be distinct"),
        ({"include_peak_candle_in_drawdown": 1}, TypeError, "boolean"),
        ({"return_threshold": float("inf")}, ValueError, "finite"),
        ({"maximum_drawdown_threshold": 1.01}, ValueError, "at most"),
        ({"relevance_return_power": 0.0}, ValueError, "greater than"),
        ({"relevance_time_decay": -0.1}, ValueError, "at least"),
        ({"relevance_grade_count": 1}, ValueError, "at least 2"),
        ({"relevance_formula_version": "4"}, ValueError, "Unsupported"),
        ({"schema_version": "4"}, ValueError, "Unsupported"),
        ({"float_dtype": "int32"}, ValueError, "float_dtype"),
        ({"schema_version": ""}, ValueError, "blank"),
    ],
)
def test_invalid_target_configuration_is_rejected(
    overrides: dict[str, object],
    exception: type[Exception],
    message: str,
) -> None:
    with pytest.raises(exception, match=message):
        TargetConfig(**overrides)


def test_target_config_can_inherit_application_horizons() -> None:
    settings = Settings(forecast_horizons=(3, 7))

    config = TargetConfig.from_settings(settings, entry_lag=2)

    assert config.horizons == (3, 7)
    assert config.entry_lag == 2


def test_schema_generates_stable_long_format_names() -> None:
    schema = TargetNameSchema(TargetConfig())
    horizon_five = schema.for_horizon(5)

    assert horizon_five.quantile_regression == (
        "Target_MaxReturn",
        "Target_MaxDrawdown",
        "Target_TimeToPeak",
    )
    assert horizon_five.classification == (
        "Target_ReturnAtLeast10Pct",
        "Target_DrawdownAtMost5Pct",
    )
    assert horizon_five.loss_magnitude_targets == ("Target_MaxDrawdown",)
    assert horizon_five.ranking == ("Target_Relevance",)
    assert len(horizon_five.all) == len(set(horizon_five.all)) == 6


def test_schema_v2_expands_continuous_and_binary_target_names() -> None:
    schema = TargetNameSchema(TargetConfig(schema_version="2"))
    horizon_five = schema.for_horizon(5)

    assert isinstance(horizon_five, TargetColumnsV2)
    assert horizon_five.quantile_regression == (
        "Target_MaxReturn",
        "Target_PrePeakDrawdown",
        "Target_MaxAdverseExcursion",
        "Target_TimeToPeak",
    )
    assert horizon_five.classification == (
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
    )
    assert horizon_five.loss_magnitude_targets == (
        "Target_PrePeakDrawdown",
        "Target_MaxAdverseExcursion",
    )
    assert horizon_five.ranking == ("Target_Relevance",)
    assert len(horizon_five.all) == len(set(horizon_five.all)) == 7
    assert "Target_MaxDrawdown" not in horizon_five.all
    assert "Target_DrawdownAtMost5Pct" not in horizon_five.all


def test_schema_v2_complete_column_groups_have_stable_order() -> None:
    schema = TargetNameSchema(TargetConfig(schema_version="2"))

    assert (
        schema.version
        == TARGET_SCHEMA_VERSION
        == TARGET_SCHEMA_V2_VERSION
        == "2"
    )
    assert TARGET_SCHEMA_V3_VERSION == "3"
    assert LEGACY_TARGET_SCHEMA_VERSION == "1"
    assert SUPPORTED_TARGET_SCHEMA_VERSIONS == frozenset({"1", "2", "3"})
    assert schema.all_target_columns == (
        "Target_MaxReturn",
        "Target_PrePeakDrawdown",
        "Target_MaxAdverseExcursion",
        "Target_TimeToPeak",
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
        "Target_Relevance",
    )
    assert schema.forward_path_columns == (
        *schema.identity_columns,
        *schema.all_target_columns[:4],
    )
    assert schema.binary_outcome_columns == (
        *schema.forward_path_columns,
        *schema.all_target_columns[4:6],
    )
    assert schema.dataset_columns == (
        *schema.identity_columns,
        *schema.all_target_columns,
    )
    assert len(schema.dataset_columns) == len(set(schema.dataset_columns)) == 14


def test_schema_v3_reduces_to_five_target_routes() -> None:
    schema = TargetNameSchema(
        TargetConfig(
            schema_version=TARGET_SCHEMA_V3_VERSION,
            relevance_formula_version=RELEVANCE_FORMULA_V3_VERSION,
        )
    )
    horizon_five = schema.for_horizon(5)

    assert isinstance(horizon_five, TargetColumnsV3)
    assert horizon_five.quantile_regression == (
        "Target_MaxReturn",
        "Target_MaxAdverseExcursion",
    )
    assert horizon_five.classification == (
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
    )
    assert horizon_five.loss_magnitude_targets == (
        "Target_MaxAdverseExcursion",
    )
    assert horizon_five.ranking == ("Target_Relevance",)
    assert horizon_five.all == (
        "Target_MaxReturn",
        "Target_MaxAdverseExcursion",
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
        "Target_Relevance",
    )
    assert "Target_PrePeakDrawdown" not in horizon_five.all
    assert "Target_TimeToPeak" not in horizon_five.all


def test_schema_v3_complete_column_groups_have_stable_order() -> None:
    schema = TargetNameSchema(
        TargetConfig(
            schema_version="3",
            relevance_formula_version="3",
        )
    )

    assert schema.forward_path_columns == (
        *schema.identity_columns,
        "Target_MaxReturn",
        "Target_MaxAdverseExcursion",
    )
    assert schema.binary_outcome_columns == (
        *schema.forward_path_columns,
        "Target_ReturnAtLeast10Pct",
        "Target_MaxAdverseExcursionAtMost5Pct",
    )
    assert schema.dataset_columns == (
        *schema.identity_columns,
        *schema.all_target_columns,
    )
    assert len(schema.dataset_columns) == len(set(schema.dataset_columns)) == 12
    assert schema.prediction_task(5, "Target_MaxReturn") == "regression"
    assert schema.prediction_task(5, "Target_MaxAdverseExcursion") == "regression"
    assert schema.prediction_task(5, "Target_ReturnAtLeast10Pct") == "classification"
    assert schema.prediction_task(
        5, "Target_MaxAdverseExcursionAtMost5Pct"
    ) == "classification"
    assert schema.prediction_task(5, "Target_Relevance") == "ranking"


@pytest.mark.parametrize(
    ("schema_version", "target_name", "expected_route"),
    [
        ("1", "Target_MaxReturn", "quantile"),
        ("1", "Target_MaxDrawdown", "quantile"),
        ("1", "Target_TimeToPeak", "quantile"),
        ("1", "Target_ReturnAtLeast10Pct", "classification"),
        ("1", "Target_DrawdownAtMost5Pct", "classification"),
        ("1", "Target_Relevance", "ranking"),
        ("2", "Target_MaxReturn", "quantile"),
        ("2", "Target_PrePeakDrawdown", "quantile"),
        ("2", "Target_MaxAdverseExcursion", "quantile"),
        ("2", "Target_TimeToPeak", "quantile"),
        ("2", "Target_ReturnAtLeast10Pct", "classification"),
        ("2", "Target_MaxAdverseExcursionAtMost5Pct", "classification"),
        ("2", "Target_Relevance", "ranking"),
        ("3", "Target_MaxReturn", "quantile"),
        ("3", "Target_MaxAdverseExcursion", "quantile"),
        ("3", "Target_ReturnAtLeast10Pct", "classification"),
        ("3", "Target_MaxAdverseExcursionAtMost5Pct", "classification"),
        ("3", "Target_Relevance", "ranking"),
    ],
)
def test_target_route_is_version_aware(
    schema_version: str,
    target_name: str,
    expected_route: str,
) -> None:
    schema = TargetNameSchema(
        TargetConfig(
            horizons=(5,),
            schema_version=schema_version,
            relevance_formula_version=(
                "3" if schema_version == "3" else RELEVANCE_FORMULA_V2_VERSION
            ),
        )
    )

    assert schema.route_for_target(5, target_name) == expected_route


@pytest.mark.parametrize(
    "legacy_target",
    ("Target_MaxDrawdown", "Target_DrawdownAtMost5Pct"),
)
def test_schema_v2_route_rejects_legacy_downside_names(legacy_target: str) -> None:
    schema = TargetNameSchema(TargetConfig(horizons=(5,), schema_version="2"))

    with pytest.raises(ValueError, match="is not defined by target schema"):
        schema.route_for_target(5, legacy_target)


def test_schema_rejects_unknown_version() -> None:
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        TargetConfig(schema_version="4")


def test_schema_v3_configuration_builds_runtime_column_contract() -> None:
    config = TargetConfig(
        schema_version=TARGET_SCHEMA_V3_VERSION,
        relevance_formula_version=RELEVANCE_FORMULA_V3_VERSION,
    )

    schema = TargetNameSchema(config)

    assert schema.version == TARGET_SCHEMA_V3_VERSION
    assert len(schema.all_target_columns) == 5


def test_schema_encodes_non_integer_thresholds_without_punctuation() -> None:
    schema = TargetNameSchema(
        TargetConfig(
            horizons=(5,),
            return_threshold=0.075,
            maximum_drawdown_threshold=0.025,
        )
    )

    columns = schema.for_horizon(5)

    assert columns.return_at_least_threshold == "Target_ReturnAtLeast7p5Pct"
    assert columns.drawdown_at_most_threshold == "Target_DrawdownAtMost2p5Pct"


def test_schema_rejects_unconfigured_horizon() -> None:
    schema = TargetNameSchema(TargetConfig(horizons=(5, 10)))

    with pytest.raises(ValueError, match="not configured"):
        schema.for_horizon(7)


def test_complete_schema_is_ordered_and_globally_unique() -> None:
    schema = TargetNameSchema(TargetConfig(horizons=(5, 10)))

    assert schema.identity_columns == (
        "Date",
        "Symbol",
        "Horizon",
        "EntryDate",
        "EntryPrice",
        "LabelEndDate",
        "LabelAvailable",
    )
    assert len(schema.all_target_columns) == 6
    assert len(schema.dataset_columns) == len(set(schema.dataset_columns))
    assert schema.version == "1"
    assert schema.forward_path_columns == (
        *schema.identity_columns,
        "Target_MaxReturn",
        "Target_MaxDrawdown",
        "Target_TimeToPeak",
    )


def test_horizon_is_a_row_key_not_part_of_target_names() -> None:
    schema = TargetNameSchema(TargetConfig(horizons=(5, 10)))

    five = schema.for_horizon(5)
    ten = schema.for_horizon(10)

    assert five.all == ten.all
    assert five.horizon == 5
    assert ten.horizon == 10
    assert "Horizon" in schema.identity_columns


def test_quantiles_are_model_objectives_not_duplicate_target_columns() -> None:
    columns = TargetNameSchema(TargetConfig(horizons=(5,))).for_horizon(5)

    assert columns.quantile_regression == columns.all[:3]
    assert not any("Q10" in name or "Q50" in name or "Q90" in name for name in columns.all)
