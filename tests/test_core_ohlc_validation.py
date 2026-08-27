"""Focused contracts for reusable OHLC validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, FINAL, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError, FeatureGenerationError
from src.core.ohlc_validation import (
    VALIDATED_OHLC_FRAME_CACHE_KEY,
    OHLCValidationConfig,
    ValidatedOHLCFrameEntry,
    inspect_ohlc_frame,
    validate_ohlc_frame,
)
from src.features.pipeline import FeaturePipeline


def _frame() -> pd.DataFrame:
    index = pd.date_range("2025-01-01", periods=3, name="Date")
    return pd.DataFrame(
        {
            OPEN: [100.0, 101.0, 102.0],
            HIGH: [103.0, 104.0, 105.0],
            LOW: [98.0, 99.0, 100.0],
            CLOSE: [102.0, 103.0, 104.0],
        },
        index=index,
    )


def test_valid_frame_is_not_mutated() -> None:
    frame = _frame()
    expected = frame.copy(deep=True)

    entry = validate_ohlc_frame(frame)

    assert isinstance(entry, ValidatedOHLCFrameEntry)
    assert entry.matches(frame)
    pd.testing.assert_frame_equal(frame, expected)


def test_validation_entry_rejects_changed_source_data() -> None:
    frame = _frame()
    entry = validate_ohlc_frame(frame)
    changed = frame.copy()
    changed.loc[changed.index[-1], CLOSE] += 1.0

    assert not entry.matches(changed)


def test_inspection_reports_all_applicable_rules_without_raising() -> None:
    frame = _frame()
    frame.loc[frame.index[0], HIGH] = frame.loc[frame.index[0], CLOSE] - 1.0
    frame.loc[frame.index[1], LOW] = 0.0

    violations = inspect_ohlc_frame(frame)

    assert {violation.rule for violation in violations} == {
        "non_positive_prices",
        "high_below_close",
    }
    by_rule = {violation.rule: violation for violation in violations}
    assert bool(by_rule["high_below_close"].mask.loc[frame.index[0]])
    assert bool(by_rule["non_positive_prices"].mask.loc[frame.index[1]])


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: frame.assign(**{OPEN: "invalid"}), "must be numeric"),
        (lambda frame: frame.assign(**{CLOSE: np.inf}), "must be finite"),
        (lambda frame: frame.assign(**{LOW: 0.0}), "must be positive"),
        (lambda frame: frame.assign(**{HIGH: frame[OPEN] - 1.0}), "High must"),
        (lambda frame: frame.assign(**{LOW: frame[CLOSE] + 1.0}), "Low must"),
        (lambda frame: frame.iloc[::-1], "chronologically sorted"),
    ],
)
def test_invalid_ohlc_contract_is_rejected(mutation: object, message: str) -> None:
    with pytest.raises(DataValidationError, match=message):
        validate_ohlc_frame(mutation(_frame()))  # type: ignore[operator]


def test_all_missing_aligned_prices_can_be_explicitly_allowed() -> None:
    frame = _frame()
    frame.loc[frame.index[1], :] = np.nan

    validate_ohlc_frame(
        frame,
        OHLCValidationConfig(allow_missing_prices=True),
    )


def test_partial_missing_price_row_is_rejected_when_missing_is_allowed() -> None:
    frame = _frame()
    frame.loc[frame.index[1], OPEN] = np.nan

    with pytest.raises(DataValidationError, match="entirely finite or entirely missing"):
        validate_ohlc_frame(
            frame,
            OHLCValidationConfig(allow_missing_prices=True),
        )


def test_additional_price_columns_do_not_participate_in_intraday_bounds() -> None:
    frame = _frame()
    frame[FINAL] = [110.0, 95.0, 104.0]

    validate_ohlc_frame(
        frame,
        OHLCValidationConfig(additional_price_columns=(FINAL,)),
    )


def test_additional_price_columns_rejects_a_bare_string() -> None:
    with pytest.raises(TypeError, match="must be a tuple"):
        OHLCValidationConfig(additional_price_columns=FINAL)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: frame.assign(**{OPEN: "invalid"}), "must be numeric"),
        (lambda frame: frame.assign(**{CLOSE: np.inf}), "must be finite"),
        (lambda frame: frame.assign(**{LOW: 0.0}), "must be positive"),
        (lambda frame: frame.assign(**{HIGH: frame[OPEN] - 1.0}), "High must"),
        (lambda frame: frame.iloc[::-1], "chronologically sorted"),
    ],
)
def test_feature_pipeline_enforces_ohlc_contract_once_at_its_boundary(
    mutation: object,
    message: str,
) -> None:
    with pytest.raises(FeatureGenerationError, match=message) as captured:
        FeaturePipeline().transform(mutation(_frame()))  # type: ignore[operator]

    assert isinstance(captured.value.__cause__, DataValidationError)


def test_feature_pipeline_records_validated_frame_entry_in_context() -> None:
    pipeline = FeaturePipeline()

    with pytest.raises(FeatureGenerationError, match="at least one enabled generator"):
        pipeline.transform(_frame())

    entry = pipeline.context.cache[VALIDATED_OHLC_FRAME_CACHE_KEY]
    assert isinstance(entry, ValidatedOHLCFrameEntry)
    assert entry.matches(_frame())


def test_failed_pipeline_validation_removes_an_older_validation_entry() -> None:
    pipeline = FeaturePipeline()
    with pytest.raises(FeatureGenerationError, match="at least one enabled generator"):
        pipeline.transform(_frame())

    invalid = _frame().assign(**{LOW: 0.0})
    with pytest.raises(FeatureGenerationError, match="must be positive"):
        pipeline.transform(invalid)

    assert VALIDATED_OHLC_FRAME_CACHE_KEY not in pipeline.context.cache
