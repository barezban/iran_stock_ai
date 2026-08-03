"""Tests for causal and explicit missing-value policies."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from src.core.stock_data import StockData
from src.loaders import CSVLoader
from src.preprocessing.exceptions import (
    MissingValueConfigurationError,
    MissingValueError,
)
from src.preprocessing.missing_values import MissingValueConfig, MissingValueHandler


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01", "2025-01-02", "2025-01-03"],
            JALALI_DATE_COLUMN: ["1403-10-12", "1403-10-13", "1403-10-14"],
            WEEKDAY_COLUMN: ["Wednesday", "Thursday", "Friday"],
            VALUE: [1_000_000.0, 1_200_000.0, 1_300_000.0],
            VOLUME: [10_000.0, 11_000.0, 12_000.0],
            OPEN: [100.0, 105.0, 110.0],
            HIGH: [110.0, 115.0, 120.0],
            LOW: [95.0, 100.0, 105.0],
            CLOSE: [105.0, 112.0, 118.0],
            FINAL: [104.0, 111.0, 117.0],
        }
    )


def _load(tmp_path: Path, frame: pd.DataFrame) -> StockData:
    source = tmp_path / "FOLD.csv"
    frame.to_csv(source, index=False, encoding="utf-8-sig")
    return CSVLoader().load(source)


def test_default_policy_rejects_missing_values_with_source_context(
    tmp_path: Path,
) -> None:
    frame = _frame()
    frame.loc[1, VOLUME] = float("nan")
    stock = _load(tmp_path, frame)

    with pytest.raises(MissingValueError, match=r"Volume\[error\]=1") as captured:
        MissingValueHandler().transform(stock)

    error = captured.value
    assert error.symbol == "FOLD"
    assert error.source == (tmp_path / "FOLD.csv").resolve()
    assert error.issues[0].column == VOLUME
    assert "2025-01-02" in error.issues[0].example_dates[0]


def test_forward_fill_is_causal_and_never_backfills_leading_gap(
    tmp_path: Path,
) -> None:
    frame = _frame()
    frame["Signal"] = [float("nan"), 2.0, float("nan")]
    stock = _load(tmp_path, frame)
    handler = MissingValueHandler(
        MissingValueConfig(
            column_strategies={"Signal": "forward_fill"},
            allow_remaining_missing=True,
        )
    )

    result = handler.transform(stock)

    assert pd.isna(result.data.loc[0, "Signal"])
    assert result.data.loc[1:, "Signal"].tolist() == [2.0, 2.0]
    assert result.provenance is stock.provenance


def test_forward_fill_rejects_unresolved_leading_gap_by_default(
    tmp_path: Path,
) -> None:
    frame = _frame()
    frame["Signal"] = [float("nan"), 2.0, float("nan")]
    stock = _load(tmp_path, frame)
    handler = MissingValueHandler(
        MissingValueConfig(column_strategies={"Signal": "forward_fill"})
    )

    with pytest.raises(MissingValueError) as captured:
        handler.transform(stock)

    assert captured.value.issues[0].strategy == "forward_fill"
    assert captured.value.issues[0].count == 1


def test_forward_fill_limit_is_respected() -> None:
    frame = _frame()
    frame["Signal"] = [1.0, float("nan"), float("nan")]
    handler = MissingValueHandler(
        MissingValueConfig(
            column_strategies={"Signal": "forward_fill"},
            forward_fill_limit=1,
        )
    )

    with pytest.raises(MissingValueError) as captured:
        handler.transform_frame(frame)

    assert captured.value.issues[0].count == 1
    assert "2025-01-03" in captured.value.issues[0].example_dates[0]


@pytest.mark.parametrize("date_problem", ["missing", "unsorted", "duplicate"])
def test_forward_fill_requires_a_strict_chronological_order(
    date_problem: str,
) -> None:
    frame = _frame()
    frame["Signal"] = [1.0, float("nan"), 3.0]
    if date_problem == "missing":
        frame = frame.drop(columns=[DATE_COLUMN])
    elif date_problem == "unsorted":
        frame = frame.iloc[[1, 0, 2]].reset_index(drop=True)
    else:
        frame.loc[1, DATE_COLUMN] = frame.loc[0, DATE_COLUMN]
    handler = MissingValueHandler(
        MissingValueConfig(column_strategies={"Signal": "forward_fill"})
    )

    with pytest.raises(MissingValueConfigurationError, match="Forward filling"):
        handler.transform_frame(frame)


def test_zero_strategy_is_explicit_and_numeric_only(tmp_path: Path) -> None:
    frame = _frame()
    frame.loc[1, [VOLUME, VALUE]] = float("nan")
    stock = _load(tmp_path, frame)
    handler = MissingValueHandler(
        MissingValueConfig(
            column_strategies={VOLUME: "zero", VALUE: "zero"},
        )
    )

    result = handler.transform(stock)

    assert result.data.loc[1, VOLUME] == 0
    assert result.data.loc[1, VALUE] == 0

    nonnumeric = _frame()
    nonnumeric.loc[0, WEEKDAY_COLUMN] = None
    with pytest.raises(MissingValueConfigurationError, match="numeric"):
        MissingValueHandler(
            MissingValueConfig(column_strategies={WEEKDAY_COLUMN: "zero"})
        ).transform_frame(nonnumeric)


def test_drop_rows_policy_removes_only_rows_missing_configured_columns(
    tmp_path: Path,
) -> None:
    frame = _frame()
    frame.loc[1, VOLUME] = float("nan")
    stock = _load(tmp_path, frame)
    handler = MissingValueHandler(
        MissingValueConfig(column_strategies={VOLUME: "drop_rows"})
    )

    result = handler.transform(stock)

    assert result.row_count == 2
    assert result.data[DATE_COLUMN].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-01-01",
        "2025-01-03",
    ]


def test_leave_strategy_preserves_explicitly_accepted_missing_values(
    tmp_path: Path,
) -> None:
    frame = _frame()
    frame["OptionalSignal"] = [1.0, float("nan"), 3.0]
    stock = _load(tmp_path, frame)

    result = MissingValueHandler(
        MissingValueConfig(column_strategies={"OptionalSignal": "leave"})
    ).transform(stock)

    assert pd.isna(result.data.loc[1, "OptionalSignal"])


def test_configured_columns_must_exist() -> None:
    handler = MissingValueHandler(
        MissingValueConfig(column_strategies={"Unknown": "forward_fill"})
    )

    with pytest.raises(MissingValueConfigurationError, match="Unknown"):
        handler.transform_frame(_frame())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"default_strategy": "backward_fill"},
        {"column_strategies": {"Signal": "interpolate"}},
        {"column_strategies": {"": "error"}},
        {"forward_fill_limit": 0},
        {"max_error_examples": 0},
    ],
)
def test_configuration_rejects_unsafe_or_invalid_policies(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        MissingValueConfig(**kwargs)  # type: ignore[arg-type]


def test_strategy_mapping_is_immutable() -> None:
    config = MissingValueConfig(column_strategies={VOLUME: "zero"})

    with pytest.raises(TypeError):
        config.column_strategies[VOLUME] = "leave"  # type: ignore[index]
