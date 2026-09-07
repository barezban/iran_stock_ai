"""Focused tests for production classifier temporal calibration splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from src.core.exceptions import DataValidationError
from src.refit import (
    CalibrationPartitionRole,
    ProductionCalibrationSplitConfig,
    ProductionRefitConfig,
    TemporalClassifierCalibrationSplitter,
)
from src.models import ModelFamily
from src.targets import TargetConfig


def _config(
    *,
    calibration_dates: int = 3,
    minimum_training_dates: int = 5,
    minimum_calibration_dates: int = 2,
    minimum_samples: int = 6,
    minimum_positives: int = 2,
    minimum_negatives: int = 2,
) -> ProductionRefitConfig:
    return ProductionRefitConfig(
        target=TargetConfig(horizons=(5,)),
        calibration_split=ProductionCalibrationSplitConfig(
            calibration_dates=calibration_dates,
            minimum_training_dates=minimum_training_dates,
            minimum_calibration_dates=minimum_calibration_dates,
            minimum_samples=minimum_samples,
            minimum_positives=minimum_positives,
            minimum_negatives=minimum_negatives,
        ),
    )


def _frame(
    config: ProductionRefitConfig,
    *,
    dates: int = 10,
    unavailable_final_dates: int = 0,
    random_state: int = 19,
) -> pd.DataFrame:
    sessions = pd.date_range("2024-01-01", periods=dates, freq="D")
    symbols = ("A", "B", "C", "D")
    rows: list[dict[str, object]] = []
    for date_index, date in enumerate(sessions):
        available = date_index < dates - unavailable_final_dates
        for symbol_index, symbol in enumerate(symbols):
            label = int((date_index + symbol_index) % 2)
            row: dict[str, object] = {
                DATE_COLUMN: date,
                SYMBOL_COLUMN: symbol,
                "Horizon": 5,
                "LabelAvailable": available,
            }
            for target in config.classification_targets:
                row[target] = label if available else float("nan")
            rows.append(row)
    return pd.DataFrame(rows).sample(
        frac=1.0,
        random_state=random_state,
        ignore_index=True,
    )


def _classifier_key(config: ProductionRefitConfig, index: int = 0):
    return tuple(
        key
        for key in config.expected_model_keys()
        if key.family is ModelFamily.CLASSIFICATION
    )[index]


def test_split_filters_mature_rows_and_preserves_chronology_and_dates() -> None:
    config = _config()
    frame = _frame(config, unavailable_final_dates=1)
    key = _classifier_key(config)

    result = TemporalClassifierCalibrationSplitter(config).split(frame, key)

    assert result.input_rows == 40
    assert result.mature_rows == 36
    assert result.unavailable_rows == 4
    assert len(result.base_estimator.dates) == 6
    assert len(result.calibration.dates) == 3
    assert result.base_estimator.end_date < result.calibration.start_date
    assert not set(result.base_estimator.dates).intersection(result.calibration.dates)
    assert result.base_estimator.role is CalibrationPartitionRole.BASE_ESTIMATOR
    assert result.calibration.role is CalibrationPartitionRole.ISOTONIC_CALIBRATION
    assert result.calibration.start_date == pd.Timestamp("2024-01-07")
    assert result.calibration.end_date == pd.Timestamp("2024-01-09")
    assert result.base_estimator.observations["LabelAvailable"].all()
    assert result.calibration.observations["LabelAvailable"].all()
    assert result.base_estimator.observations.equals(
        result.base_estimator.observations.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True
        )
    )
    assert result.calibration.observations.groupby(DATE_COLUMN).size().eq(4).all()
    assert len(result.source_observation_fingerprint) == 64
    assert len(result.base_estimator.observation_fingerprint) == 64
    assert len(result.calibration.observation_fingerprint) == 64
    assert len(result.data_fingerprint) == 64


def test_exact_boundary_shrinks_interval_to_preserve_minimum_training_dates() -> None:
    config = _config(
        calibration_dates=4,
        minimum_training_dates=5,
        minimum_calibration_dates=2,
    )
    frame = _frame(config, dates=7)

    result = TemporalClassifierCalibrationSplitter(config).split(
        frame,
        _classifier_key(config),
    )

    assert len(result.base_estimator.dates) == 5
    assert len(result.calibration.dates) == 2
    boundary = pd.Timestamp("2024-01-06")
    assert result.base_estimator.end_date < boundary
    assert result.calibration.start_date == boundary
    assert set(
        frame.loc[frame[DATE_COLUMN] == boundary, SYMBOL_COLUMN]
    ) == set(result.calibration.observations.loc[
        result.calibration.observations[DATE_COLUMN] == boundary,
        SYMBOL_COLUMN,
    ])


def test_split_rejects_insufficient_calibration_classes() -> None:
    config = _config()
    frame = _frame(config)
    key = _classifier_key(config)
    final_dates = sorted(frame[DATE_COLUMN].unique())[-3:]
    frame.loc[frame[DATE_COLUMN].isin(final_dates), key.target_name] = 1

    with pytest.raises(DataValidationError, match="row and class limits"):
        TemporalClassifierCalibrationSplitter(config).split(frame, key)


def test_split_rejects_base_partition_with_one_class() -> None:
    config = _config()
    frame = _frame(config)
    key = _classifier_key(config)
    initial_dates = sorted(frame[DATE_COLUMN].unique())[:-3]
    frame.loc[frame[DATE_COLUMN].isin(initial_dates), key.target_name] = 0

    with pytest.raises(DataValidationError, match="both classifier classes"):
        TemporalClassifierCalibrationSplitter(config).split(frame, key)


def test_split_rejects_insufficient_non_overlapping_dates() -> None:
    config = _config(
        calibration_dates=3,
        minimum_training_dates=6,
        minimum_calibration_dates=3,
    )
    frame = _frame(config, dates=8)

    with pytest.raises(DataValidationError, match="sufficient non-overlapping"):
        TemporalClassifierCalibrationSplitter(config).split(
            frame,
            _classifier_key(config),
        )


def test_split_is_deterministic_for_arbitrary_input_row_order() -> None:
    config = _config()
    first = _frame(config, random_state=1)
    second = _frame(config, random_state=99)
    splitter = TemporalClassifierCalibrationSplitter(config)
    key = _classifier_key(config)

    left = splitter.split(first, key)
    right = splitter.split(second, key)

    assert left == right
    assert left.base_estimator.observations.equals(
        right.base_estimator.observations
    )
    assert left.calibration.observations.equals(right.calibration.observations)
    assert left.data_fingerprint == right.data_fingerprint


@pytest.mark.parametrize("invalid_date", ["string", "intraday"])
def test_split_requires_normalized_datetime_dates(invalid_date: str) -> None:
    config = _config()
    frame = _frame(config)
    if invalid_date == "string":
        frame[DATE_COLUMN] = frame[DATE_COLUMN].astype(str)
    else:
        frame.loc[0, DATE_COLUMN] = frame.loc[0, DATE_COLUMN] + pd.Timedelta(hours=1)

    with pytest.raises(DataValidationError, match="normalized timezone-naive"):
        TemporalClassifierCalibrationSplitter(config).split(
            frame,
            _classifier_key(config),
        )


def test_split_all_covers_every_classifier_target_and_horizon() -> None:
    config = _config()
    frame = _frame(config)

    results = TemporalClassifierCalibrationSplitter(config).split_all(frame)

    assert len(results) == 2
    assert {value.key.target_name for value in results} == set(
        config.classification_targets
    )
    assert {value.key.horizon for value in results} == {5}


def test_split_rejects_non_classifier_key() -> None:
    config = _config()
    quantile_key = next(
        key
        for key in config.expected_model_keys()
        if key.family is ModelFamily.QUANTILE
    )

    with pytest.raises(ValueError, match="classifier target/horizon"):
        TemporalClassifierCalibrationSplitter(config).split(
            _frame(config),
            quantile_key,
        )
