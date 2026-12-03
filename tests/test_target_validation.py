"""Focused tests for the authoritative TargetSet validation contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError
from src.targets import (
    BinaryOutcomeGenerator,
    ForwardPathCalculator,
    RelevanceScoreGenerator,
    TargetConfig,
    TargetColumnsV2,
    TargetSet,
    TargetSetValidator,
    ValidatedTargetArraysV1,
    ValidatedTargetArraysV2,
    ValidatedTargetArraysV3,
)


def _prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: [92.0, 102.0, 110.0, 108.0, 112.0, 111.0, 113.0],
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=pd.date_range("2024-01-01", periods=7, freq="D", name="Date"),
    )


def _stages(
    config: TargetConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TargetConfig]:
    selected = config or TargetConfig(horizons=(2, 3))
    forward = ForwardPathCalculator(selected).calculate(_prices(), symbol="TEST")
    binary = BinaryOutcomeGenerator(selected).generate(forward)
    complete = RelevanceScoreGenerator(selected).generate(binary)
    return forward, binary, complete, selected


def _v2_stages(
    prices: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TargetConfig]:
    config = TargetConfig(horizons=(3,), schema_version="2")
    forward = ForwardPathCalculator(config).calculate(
        _prices() if prices is None else prices,
        symbol="TEST",
    )
    validator = TargetSetValidator(config)
    columns = validator.schema.for_horizon(3)
    assert isinstance(columns, TargetColumnsV2)
    available = forward["LabelAvailable"].to_numpy(dtype=bool, copy=False)

    binary = forward.copy(deep=True)
    return_values = pd.array([pd.NA] * len(binary), dtype="Int8")
    return_values[available] = (
        forward.loc[available, columns.maximum_return].to_numpy()
        >= float(np.asarray(config.return_threshold, dtype=config.float_dtype))
    ).astype(np.int8)
    adverse_values = pd.array([pd.NA] * len(binary), dtype="Int8")
    adverse_values[available] = (
        forward.loc[
            available,
            columns.maximum_adverse_excursion,
        ].to_numpy()
        <= float(
            np.asarray(
                config.maximum_drawdown_threshold,
                dtype=config.float_dtype,
            )
        )
    ).astype(np.int8)
    binary[columns.return_at_least_threshold] = pd.Series(
        return_values,
        index=binary.index,
    )
    binary[columns.maximum_adverse_excursion_at_most_threshold] = pd.Series(
        adverse_values,
        index=binary.index,
    )

    complete = binary.copy(deep=True)
    relevance = np.full(len(complete), np.nan, dtype=np.float64)
    relevance[available] = validator.calculate_relevance(
        forward.loc[available, columns.maximum_return].to_numpy(dtype=np.float64),
        forward.loc[available, columns.pre_peak_drawdown].to_numpy(dtype=np.float64),
        forward.loc[available, columns.time_to_peak].to_numpy(dtype=np.float64),
    )
    complete[columns.relevance_score] = relevance.astype(
        config.float_dtype,
        copy=False,
    )
    return forward, binary, complete, config


def test_validator_supports_all_three_lifecycle_stages() -> None:
    forward, binary, complete, config = _stages()
    validator = TargetSetValidator(config)

    forward_report = validator.validate(forward, stage="forward_path")
    binary_report = validator.validate(binary, stage="binary")
    complete_report = validator.validate(complete, stage="complete")

    assert forward_report.stage == "forward_path"
    assert binary_report.stage == "binary"
    assert complete_report.stage == "complete"
    assert complete_report.rows == 14
    assert complete_report.symbols == ("TEST",)
    assert complete_report.horizons == (2, 3)
    assert complete_report.available_rows == int(complete["LabelAvailable"].sum())
    assert complete_report.unavailable_rows == 5
    assert complete_report.availability_rate == pytest.approx(9 / 14)
    assert len(complete_report.data_fingerprint) == 64


def test_v1_validated_arrays_expose_pre_peak_compatibility_view() -> None:
    forward, _, _, config = _stages()
    arrays = TargetSetValidator(config).validate_arrays(
        forward,
        stage="forward_path",
    )

    assert arrays.maximum_adverse_excursion is None
    assert np.array_equal(
        arrays.pre_peak_drawdown,
        arrays.maximum_drawdown,
        equal_nan=True,
    )


def test_target_set_owns_and_validates_complete_data() -> None:
    _, _, complete, config = _stages()
    expected = complete.copy(deep=True)

    target_set = TargetSet(complete, config)
    complete.loc[0, "Target_Relevance"] = -1.0

    pdt.assert_frame_equal(target_set.dataframe, expected)
    assert target_set.available_rows == 9
    assert target_set.unavailable_rows == 5
    assert len(target_set) == 14
    assert target_set.symbols == ("TEST",)
    assert target_set.horizons == (2, 3)
    assert target_set.schema.dataset_columns == tuple(target_set.dataframe.columns)
    assert target_set.data_fingerprint == target_set.validation.data_fingerprint
    assert not target_set.available_frame().isna().any().any()


@pytest.mark.parametrize(
    "stage",
    ["forward_path", "binary", "complete"],
)
def test_stage_requires_exact_schema(stage: str) -> None:
    forward, binary, complete, config = _stages()
    source = {"forward_path": forward, "binary": binary, "complete": complete}[stage]
    malformed = source.drop(columns=[source.columns[-1]])

    with pytest.raises(DataValidationError, match="Missing required"):
        TargetSetValidator(config).validate(malformed, stage=stage)  # type: ignore[arg-type]


def test_rejects_noncanonical_column_order_and_extras() -> None:
    _, _, complete, config = _stages()
    reordered = complete.loc[:, list(reversed(complete.columns))]

    with pytest.raises(DataValidationError, match="canonical schema order"):
        TargetSetValidator(config).validate(reordered)

    with pytest.raises(DataValidationError, match="Unexpected target columns"):
        TargetSetValidator(config).validate(complete.assign(Unexpected=1))


def test_rejects_duplicate_index_and_target_identity() -> None:
    _, _, complete, config = _stages()
    duplicate_index = complete.copy()
    duplicate_index.index = [0] * len(duplicate_index)
    with pytest.raises(DataValidationError, match="index must be unique"):
        TargetSetValidator(config).validate(duplicate_index)

    duplicate_key = complete.copy()
    duplicate_key.loc[1, ["Date", "Symbol", "Horizon"]] = duplicate_key.loc[
        0,
        ["Date", "Symbol", "Horizon"],
    ].to_numpy()
    with pytest.raises(DataValidationError, match="unique by Date"):
        TargetSetValidator(config).validate(duplicate_key)


@pytest.mark.parametrize("kind", ["string", "intraday", "timezone"])
def test_rejects_invalid_decision_dates(kind: str) -> None:
    _, _, complete, config = _stages()
    malformed = complete.copy()
    if kind == "string":
        malformed["Date"] = malformed["Date"].dt.strftime("%Y-%m-%d")
    elif kind == "intraday":
        malformed["Date"] += pd.Timedelta(hours=1)
    else:
        malformed["Date"] = malformed["Date"].dt.tz_localize("Asia/Tehran")

    with pytest.raises(DataValidationError):
        TargetSetValidator(config).validate(malformed)


def test_rejects_noncanonical_symbols_and_horizons() -> None:
    _, _, complete, config = _stages()
    bad_symbol = complete.copy()
    bad_symbol["Symbol"] = " TEST "
    with pytest.raises(DataValidationError, match="stripped NFC"):
        TargetSetValidator(config).validate(bad_symbol)

    bad_horizon = complete.copy()
    bad_horizon["Horizon"] = 7
    with pytest.raises(DataValidationError, match="must belong"):
        TargetSetValidator(config).validate(bad_horizon)


def test_rejects_nonchronological_group_and_availability_gaps() -> None:
    _, _, complete, config = _stages()
    group_rows = complete.index[complete["Horizon"].eq(2)]
    nonchronological = complete.copy()
    first, second = group_rows[:2]
    nonchronological.loc[first, "Date"], nonchronological.loc[second, "Date"] = (
        nonchronological.loc[second, "Date"],
        nonchronological.loc[first, "Date"],
    )
    with pytest.raises(DataValidationError, match="increase within"):
        TargetSetValidator(config).validate(nonchronological)

    availability_gap = complete.copy()
    available_rows = group_rows[availability_gap.loc[group_rows, "LabelAvailable"]]
    availability_gap.loc[available_rows[0], "LabelAvailable"] = False
    with pytest.raises(DataValidationError, match="contiguous prefix"):
        TargetSetValidator(config).validate(availability_gap)


def test_rejects_entry_and_label_end_alignment_errors() -> None:
    _, _, complete, config = _stages()
    bad_entry = complete.copy()
    bad_entry.loc[0, "EntryDate"] = bad_entry.loc[0, "Date"]
    with pytest.raises(DataValidationError, match="after the decision"):
        TargetSetValidator(config).validate(bad_entry)

    bad_end = complete.copy()
    unavailable = bad_end.index[~bad_end["LabelAvailable"]][0]
    bad_end.loc[unavailable, "LabelEndDate"] = bad_end.loc[unavailable, "Date"]
    with pytest.raises(DataValidationError, match="Unavailable paths"):
        TargetSetValidator(config).validate(bad_end)


def test_rejects_continuous_dtype_range_and_time_errors() -> None:
    _, _, complete, config = _stages()
    wrong_dtype = complete.copy()
    wrong_dtype["Target_MaxReturn"] = wrong_dtype["Target_MaxReturn"].astype("float64")
    with pytest.raises(DataValidationError, match="must use float32"):
        TargetSetValidator(config).validate(wrong_dtype)

    bad_drawdown = complete.copy()
    bad_drawdown.loc[0, "Target_MaxDrawdown"] = -0.1
    with pytest.raises(DataValidationError, match="Maximum drawdown"):
        TargetSetValidator(config).validate(bad_drawdown)

    bad_time = complete.copy()
    bad_time.loc[0, "Target_TimeToPeak"] = 1.5
    with pytest.raises(DataValidationError, match="Time to peak"):
        TargetSetValidator(config).validate(bad_time)


def test_rejects_binary_dtype_values_and_inconsistency() -> None:
    _, _, complete, config = _stages()
    wrong_dtype = complete.copy()
    wrong_dtype["Target_ReturnAtLeast10Pct"] = wrong_dtype[
        "Target_ReturnAtLeast10Pct"
    ].astype("Float64")
    with pytest.raises(DataValidationError, match="nullable Int8"):
        TargetSetValidator(config).validate(wrong_dtype)

    inconsistent = complete.copy()
    inconsistent.loc[0, "Target_ReturnAtLeast10Pct"] = (
        1 - inconsistent.loc[0, "Target_ReturnAtLeast10Pct"]
    )
    with pytest.raises(DataValidationError, match="inconsistent"):
        TargetSetValidator(config).validate(inconsistent)


def test_rejects_relevance_dtype_values_and_inconsistency() -> None:
    _, _, complete, config = _stages()
    wrong_dtype = complete.copy()
    wrong_dtype["Target_Relevance"] = wrong_dtype["Target_Relevance"].astype(
        "float64"
    )
    with pytest.raises(DataValidationError, match="configured dtype"):
        TargetSetValidator(config).validate(wrong_dtype)

    inconsistent = complete.copy()
    inconsistent.loc[0, "Target_Relevance"] *= 2.0
    with pytest.raises(DataValidationError, match="Relevance scores are inconsistent"):
        TargetSetValidator(config).validate(inconsistent)


def test_invalid_stage_is_rejected() -> None:
    forward, _, _, config = _stages()

    with pytest.raises(ValueError, match="stage must be"):
        TargetSetValidator(config).validate(forward, stage="unknown")  # type: ignore[arg-type]


def test_validator_and_generators_reject_wrong_input_types() -> None:
    config = TargetConfig(horizons=(3,))

    with pytest.raises(TypeError, match="DataFrame"):
        TargetSetValidator(config).validate(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DataFrame"):
        BinaryOutcomeGenerator(config).generate(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DataFrame"):
        RelevanceScoreGenerator(config).generate(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TargetConfig"):
        TargetSetValidator(0)  # type: ignore[arg-type]


def test_v2_validator_exposes_both_downside_arrays_at_every_stage() -> None:
    forward, binary, complete, config = _v2_stages()
    validator = TargetSetValidator(config)

    forward_arrays = validator.validate_arrays(forward, stage="forward_path")
    binary_arrays = validator.validate_arrays(binary, stage="binary")
    complete_arrays = validator.validate_arrays(complete, stage="complete")
    target_set = TargetSet(complete, config)

    assert forward_arrays.maximum_adverse_excursion is not None
    assert np.array_equal(
        forward_arrays.pre_peak_drawdown,
        forward_arrays.maximum_drawdown,
        equal_nan=True,
    )
    assert np.array_equal(
        forward_arrays.maximum_adverse_excursion,
        binary_arrays.maximum_adverse_excursion,
        equal_nan=True,
    )
    assert np.array_equal(
        binary_arrays.maximum_adverse_excursion,
        complete_arrays.maximum_adverse_excursion,
        equal_nan=True,
    )
    assert target_set.validation.schema_version == "2"
    assert isinstance(forward_arrays, ValidatedTargetArraysV2)
    assert isinstance(binary_arrays, ValidatedTargetArraysV2)
    assert isinstance(complete_arrays, ValidatedTargetArraysV2)
    assert forward_arrays.schema_version == "2"


def test_v1_validator_returns_schema_specific_arrays() -> None:
    forward, binary, complete, config = _stages(
        TargetConfig(horizons=(3,))
    )
    validator = TargetSetValidator(config)

    for frame, stage in (
        (forward, "forward_path"),
        (binary, "binary"),
        (complete, "complete"),
    ):
        arrays = validator.validate_arrays(frame, stage=stage)
        assert isinstance(arrays, ValidatedTargetArraysV1)
        assert arrays.schema_version == "1"
        assert arrays.maximum_adverse_excursion is None
        assert np.array_equal(
            arrays.maximum_drawdown,
            arrays.pre_peak_drawdown,
            equal_nan=True,
        )


def test_v3_array_contract_contains_only_active_continuous_targets() -> None:
    values = np.asarray([0.1], dtype=np.float64)
    arrays = ValidatedTargetArraysV3(
        available=np.asarray([True]),
        horizons=np.asarray([5]),
        maximum_return=values,
        schema_version="3",
        maximum_adverse_excursion=np.asarray([0.03], dtype=np.float64),
    )

    assert arrays.schema_version == "3"
    assert arrays.maximum_return[0] == pytest.approx(0.1)
    assert arrays.maximum_adverse_excursion[0] == pytest.approx(0.03)
    assert not hasattr(arrays, "pre_peak_drawdown")
    assert not hasattr(arrays, "time_to_peak")


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("Target_PrePeakDrawdown", -0.01, "Pre-peak drawdown"),
        ("Target_PrePeakDrawdown", 1.01, "Pre-peak drawdown"),
        ("Target_MaxAdverseExcursion", -0.01, "Maximum adverse excursion"),
        ("Target_MaxAdverseExcursion", 1.01, "Maximum adverse excursion"),
    ],
)
def test_v2_validator_rejects_downside_values_outside_unit_interval(
    column: str,
    value: float,
    message: str,
) -> None:
    forward, _, _, config = _v2_stages()
    malformed = forward.copy(deep=True)
    malformed.loc[0, column] = value

    with pytest.raises(DataValidationError, match=message):
        TargetSetValidator(config).validate(malformed, stage="forward_path")


def test_v2_validator_rejects_mae_smaller_than_pre_peak_drawdown() -> None:
    forward, _, _, config = _v2_stages()
    malformed = forward.copy(deep=True)
    malformed.loc[0, "Target_PrePeakDrawdown"] = np.float32(0.20)
    malformed.loc[0, "Target_MaxAdverseExcursion"] = np.float32(0.10)

    with pytest.raises(DataValidationError, match="cannot be smaller"):
        TargetSetValidator(config).validate(malformed, stage="forward_path")


@pytest.mark.parametrize(
    "column",
    ["Target_PrePeakDrawdown", "Target_MaxAdverseExcursion"],
)
def test_v2_validator_requires_missing_downside_values_on_unavailable_rows(
    column: str,
) -> None:
    forward, _, _, config = _v2_stages()
    malformed = forward.copy(deep=True)
    unavailable = malformed.index[~malformed["LabelAvailable"]][0]
    malformed.loc[unavailable, column] = np.float32(0.0)

    with pytest.raises(DataValidationError, match="Unavailable forward paths"):
        TargetSetValidator(config).validate(malformed, stage="forward_path")


def test_v2_validator_requires_configured_dtype_for_mae() -> None:
    forward, _, _, config = _v2_stages()
    malformed = forward.copy(deep=True)
    malformed["Target_MaxAdverseExcursion"] = malformed[
        "Target_MaxAdverseExcursion"
    ].astype("float64")

    with pytest.raises(DataValidationError, match="must use float32"):
        TargetSetValidator(config).validate(malformed, stage="forward_path")


def test_v2_binary_consistency_uses_mae_instead_of_pre_peak_drawdown() -> None:
    prices = _prices()
    prices.loc[pd.Timestamp("2024-01-04"), LOW] = 70.0
    _, binary, _, config = _v2_stages(prices)

    assert binary.loc[0, "Target_PrePeakDrawdown"] == pytest.approx(0.05)
    assert binary.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.30)
    assert binary.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] == 0

    inconsistent = binary.copy(deep=True)
    inconsistent.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] = 1
    with pytest.raises(DataValidationError, match="inconsistent"):
        TargetSetValidator(config).validate(inconsistent, stage="binary")


def test_v2_relevance_uses_pre_peak_drawdown_not_mae() -> None:
    shallow_prices = _prices()
    deep_prices = _prices()
    deep_prices.loc[pd.Timestamp("2024-01-04"), LOW] = 70.0
    _, _, shallow, shallow_config = _v2_stages(shallow_prices)
    _, _, deep, deep_config = _v2_stages(deep_prices)

    TargetSetValidator(shallow_config).validate(shallow, stage="complete")
    TargetSetValidator(deep_config).validate(deep, stage="complete")
    assert shallow.loc[0, "Target_PrePeakDrawdown"] == deep.loc[
        0,
        "Target_PrePeakDrawdown",
    ]
    assert shallow.loc[0, "Target_MaxAdverseExcursion"] < deep.loc[
        0,
        "Target_MaxAdverseExcursion",
    ]
    assert shallow.loc[0, "Target_Relevance"] == deep.loc[0, "Target_Relevance"]
