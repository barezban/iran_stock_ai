"""Focused tests for target configuration and naming contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from config.settings import Settings
from src.targets import TargetConfig, TargetNameSchema


def test_target_config_has_production_defaults() -> None:
    config = TargetConfig()

    assert config.horizons == (5, 10)
    assert config.entry_lag == 1
    assert config.required_price_columns == ("Open", "High", "Low")
    assert config.include_peak_candle_in_drawdown is True
    assert config.return_threshold == pytest.approx(0.10)
    assert config.maximum_drawdown_threshold == pytest.approx(0.05)
    assert config.relevance_return_power == pytest.approx(1.5)
    assert config.relevance_time_decay == pytest.approx(0.05)
    assert config.relevance_drawdown_weight == pytest.approx(1.0)
    assert config.relevance_grade_count == 32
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
    assert horizon_five.ranking == ("Target_Relevance",)
    assert len(horizon_five.all) == len(set(horizon_five.all)) == 6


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
