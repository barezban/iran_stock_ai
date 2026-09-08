"""Deterministic, task-aware row sampling for supervised feature selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError

from .feature_selector import PredictionTask


@dataclass(frozen=True, slots=True)
class SelectionSamplingConfig:
    """Bound supervised selector inputs without crossing temporal boundaries."""

    maximum_rows: int | None = 25_000
    random_state: int = 42
    time_bins: int = 20

    def __post_init__(self) -> None:
        if self.maximum_rows is not None and (
            not isinstance(self.maximum_rows, int)
            or isinstance(self.maximum_rows, bool)
            or self.maximum_rows < 3
        ):
            raise ValueError("maximum_rows must be at least three or None.")
        if not isinstance(self.random_state, int) or isinstance(
            self.random_state, bool
        ):
            raise TypeError("random_state must be an integer.")
        if (
            not isinstance(self.time_bins, int)
            or isinstance(self.time_bins, bool)
            or self.time_bins <= 0
        ):
            raise ValueError("time_bins must be a positive integer.")


@dataclass(frozen=True, slots=True)
class SelectionSamplingResult:
    """One immutable sampling decision and its audit identity."""

    frame: pd.DataFrame = field(repr=False)
    strategy: str
    input_rows: int
    sampled_rows: int
    sampled_dates: int
    sampled: bool
    sample_fingerprint: str
    class_counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.frame, pd.DataFrame) or self.frame.empty:
            raise ValueError("frame must be a non-empty pandas DataFrame.")
        if self.input_rows < self.sampled_rows or self.sampled_rows != len(self.frame):
            raise ValueError("Sampling row counts are inconsistent.")
        if self.sampled != (self.sampled_rows < self.input_rows):
            raise ValueError("sampled does not match the recorded row counts.")
        if not isinstance(self.strategy, str) or not self.strategy.strip():
            raise ValueError("strategy must be non-blank.")
        if self.sampled_dates <= 0:
            raise ValueError("sampled_dates must be positive.")
        if len(self.sample_fingerprint) != 64:
            raise ValueError("sample_fingerprint must be a SHA-256 digest.")
        object.__setattr__(
            self, "class_counts", MappingProxyType(dict(self.class_counts))
        )


class DeterministicTrainingSampler:
    """Sample only a prepared training fold using task-specific invariants."""

    def __init__(self, config: SelectionSamplingConfig | None = None) -> None:
        self.config = config or SelectionSamplingConfig()
        if not isinstance(self.config, SelectionSamplingConfig):
            raise TypeError("config must be SelectionSamplingConfig.")

    def sample(
        self,
        frame: pd.DataFrame,
        *,
        task: PredictionTask,
        date_column: str,
        symbol_column: str,
        target_column: str,
    ) -> SelectionSamplingResult:
        """Return a deterministic subset while preserving task semantics."""
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("frame must be a non-empty pandas DataFrame.")
        if not frame.index.equals(pd.RangeIndex(len(frame))):
            raise ValueError("frame must use a zero-based RangeIndex.")
        if task not in ("regression", "classification", "ranking"):
            raise ValueError("task is unsupported.")
        required = (date_column, symbol_column, target_column)
        missing = [name for name in required if name not in frame.columns]
        if missing:
            raise ValueError(f"Sampling input is missing columns: {missing}.")
        if frame[target_column].isna().any():
            raise DataValidationError("Sampling input contains missing targets.")
        if frame.duplicated([date_column, symbol_column]).any():
            raise DataValidationError("Sampling input contains duplicate Date/Symbol rows.")
        expected = frame.sort_values(
            [date_column, symbol_column], kind="stable", ignore_index=True
        )
        if not frame.loc[:, [date_column, symbol_column]].reset_index(drop=True).equals(
            expected.loc[:, [date_column, symbol_column]]
        ):
            raise DataValidationError("Sampling input must be deterministically sorted.")

        maximum = self.config.maximum_rows
        if maximum is None or len(frame) <= maximum:
            return self._result(
                frame.reset_index(drop=True),
                input_rows=len(frame),
                strategy="all_rows",
                task=task,
                date_column=date_column,
                symbol_column=symbol_column,
                target_column=target_column,
            )
        priorities = self._row_priorities(frame, date_column, symbol_column)
        if task == "ranking":
            sampled = self._sample_complete_date_groups(
                frame,
                priorities=priorities,
                date_column=date_column,
                maximum_rows=maximum,
            )
            strategy = "complete_date_groups"
        else:
            time_bins = self._time_bin_labels(frame[date_column])
            if task == "classification":
                sampled = self._sample_classification(
                    frame,
                    priorities=priorities,
                    time_bins=time_bins,
                    target_column=target_column,
                    maximum_rows=maximum,
                )
                strategy = "class_and_date_balanced"
            else:
                strata = pd.Series(
                    [f"time:{value}" for value in time_bins], index=frame.index
                )
                selected = self._proportional_indices(
                    frame.index,
                    strata=strata,
                    priorities=priorities,
                    sample_size=maximum,
                )
                sampled = frame.loc[selected]
                strategy = "date_balanced"
        sampled = sampled.sort_values(
            [date_column, symbol_column], kind="stable", ignore_index=True
        )
        return self._result(
            sampled,
            input_rows=len(frame),
            strategy=strategy,
            task=task,
            date_column=date_column,
            symbol_column=symbol_column,
            target_column=target_column,
        )

    def _row_priorities(
        self, frame: pd.DataFrame, date_column: str, symbol_column: str
    ) -> pd.Series:
        keys = pd.DataFrame(
            {
                "date": pd.to_datetime(frame[date_column]).astype("int64"),
                "symbol": frame[symbol_column].astype(str),
                "seed": str(self.config.random_state),
            },
            index=frame.index,
        )
        values = pd.util.hash_pandas_object(keys, index=False).to_numpy(
            dtype=np.uint64, copy=False
        )
        return pd.Series(values, index=frame.index, dtype="uint64")

    def _time_bin_labels(self, dates: pd.Series) -> np.ndarray:
        unique_dates = pd.Index(pd.unique(dates)).sort_values()
        positions = pd.Series(np.arange(len(unique_dates)), index=unique_dates)
        row_positions = dates.map(positions).to_numpy(dtype=np.int64)
        bin_count = min(self.config.time_bins, len(unique_dates))
        return np.minimum(
            row_positions * bin_count // len(unique_dates), bin_count - 1
        )

    def _sample_classification(
        self,
        frame: pd.DataFrame,
        *,
        priorities: pd.Series,
        time_bins: np.ndarray,
        target_column: str,
        maximum_rows: int,
    ) -> pd.DataFrame:
        classes = sorted(frame[target_column].unique().tolist(), key=repr)
        if len(classes) < 2:
            raise DataValidationError("Classification sampling requires two classes.")
        if len(classes) > maximum_rows:
            raise DataValidationError("Sampling capacity cannot preserve every class.")
        reserved: list[int] = []
        for value in classes:
            candidates = frame.index[frame[target_column].eq(value)]
            reserved.append(int(priorities.loc[candidates].idxmin()))
        remaining = frame.index.difference(pd.Index(reserved), sort=False)
        class_labels = frame[target_column].map(repr)
        strata = pd.Series(
            [
                f"class:{class_label}|time:{time_bin}"
                for class_label, time_bin in zip(
                    class_labels, time_bins, strict=True
                )
            ],
            index=frame.index,
        )
        extra = self._proportional_indices(
            remaining,
            strata=strata,
            priorities=priorities,
            sample_size=maximum_rows - len(reserved),
        )
        selected = sorted({*reserved, *extra})
        return frame.loc[selected]

    @staticmethod
    def _proportional_indices(
        indices: pd.Index,
        *,
        strata: pd.Series,
        priorities: pd.Series,
        sample_size: int,
    ) -> list[int]:
        if sample_size <= 0:
            return []
        if len(indices) <= sample_size:
            return [int(value) for value in indices]
        local_strata = strata.loc[indices]
        counts = local_strata.value_counts(sort=False)
        ideal = counts.astype(np.float64) * (sample_size / len(indices))
        quotas = np.floor(ideal).astype(int)
        remaining = sample_size - int(quotas.sum())
        order = sorted(
            counts.index,
            key=lambda key: (-(float(ideal.loc[key]) - int(quotas.loc[key])), str(key)),
        )
        for key in order[:remaining]:
            quotas.loc[key] += 1
        selected: list[int] = []
        for key in sorted(counts.index, key=str):
            candidates = local_strata.index[local_strata.eq(key)]
            quota = int(quotas.loc[key])
            if quota:
                chosen = priorities.loc[candidates].nsmallest(quota).index
                selected.extend(int(value) for value in chosen)
        if len(selected) != sample_size:
            raise RuntimeError("Deterministic sampling did not fill its row budget.")
        return selected

    def _sample_complete_date_groups(
        self,
        frame: pd.DataFrame,
        *,
        priorities: pd.Series,
        date_column: str,
        maximum_rows: int,
    ) -> pd.DataFrame:
        group_sizes = frame.groupby(date_column, sort=True).size()
        eligible = group_sizes.loc[group_sizes <= maximum_rows]
        if eligible.empty:
            raise DataValidationError(
                "No complete ranking group fits within maximum_rows."
            )
        dates = eligible.index.tolist()
        guaranteed_groups = max(1, maximum_rows // int(eligible.max()))
        initial_count = min(len(dates), guaranteed_groups)
        positions = np.linspace(0, len(dates) - 1, initial_count, dtype=int)
        selected_dates = {dates[int(position)] for position in positions}
        used = int(eligible.loc[list(selected_dates)].sum())
        date_priority = {
            date: int(priorities.loc[frame.index[frame[date_column].eq(date)]].min())
            for date in dates
        }
        remaining_dates = sorted(
            (date for date in dates if date not in selected_dates),
            key=lambda date: (int(eligible.loc[date]), date_priority[date]),
        )
        for date in remaining_dates:
            size = int(eligible.loc[date])
            if used + size <= maximum_rows:
                selected_dates.add(date)
                used += size
        return frame.loc[frame[date_column].isin(selected_dates)]

    @staticmethod
    def _result(
        frame: pd.DataFrame,
        *,
        input_rows: int,
        strategy: str,
        task: PredictionTask,
        date_column: str,
        symbol_column: str,
        target_column: str,
    ) -> SelectionSamplingResult:
        identity = frame.loc[:, [date_column, symbol_column, target_column]].copy()
        class_counts = (
            {
                repr(key): int(value)
                for key, value in frame[target_column].value_counts().items()
            }
            if task == "classification"
            else {}
        )
        return SelectionSamplingResult(
            frame=frame,
            strategy=strategy,
            input_rows=input_rows,
            sampled_rows=len(frame),
            sampled_dates=int(frame[date_column].nunique()),
            sampled=len(frame) < input_rows,
            sample_fingerprint=fingerprint(identity),
            class_counts=class_counts,
        )
