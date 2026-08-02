"""Validated, leakage-aware supervised dataset contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import pandas as pd

from .cache import fingerprint
from .types import Target


DatasetTask = Literal["forecasting", "ranking"]


def _target_columns(target: Target) -> tuple[str, ...]:
    if isinstance(target, pd.Series):
        return (str(target.name or "target"),)
    return tuple(str(column) for column in target.columns)


def _validate_aligned(name: str, value: pd.Series | pd.DataFrame, index: pd.Index) -> None:
    if len(value) != len(index):
        raise ValueError(f"{name} length must match X.")
    if not value.index.equals(index):
        raise ValueError(f"{name} index must exactly match X.index.")


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """One aligned train, validation, or test split."""

    X: pd.DataFrame
    y: Target
    dates: pd.Series
    symbols: pd.Series
    sample_weight: pd.Series | None = None
    ranking_group: pd.Series | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not isinstance(self.y, (pd.Series, pd.DataFrame)):
            raise TypeError("y must be a pandas Series or DataFrame.")
        if self.X.empty:
            raise ValueError("Dataset splits cannot be empty.")
        if not self.X.index.is_unique:
            raise ValueError("X.index must be unique within each split.")
        if not self.X.columns.is_unique:
            raise ValueError("Feature column names must be unique.")

        index = self.X.index
        _validate_aligned("y", self.y, index)
        _validate_aligned("dates", self.dates, index)
        _validate_aligned("symbols", self.symbols, index)
        if self.y.isna().to_numpy().any():
            raise ValueError("y cannot contain missing target values.")

        parsed_dates = pd.Series(
            pd.to_datetime(self.dates, errors="raise"),
            index=index,
            name=self.dates.name or "date",
        )
        if parsed_dates.isna().any():
            raise ValueError("dates cannot contain missing values.")
        if not parsed_dates.is_monotonic_increasing:
            raise ValueError("dates must be sorted in increasing order.")
        object.__setattr__(self, "dates", parsed_dates)

        if self.symbols.isna().any():
            raise ValueError("symbols cannot contain missing values.")
        normalized_symbols = self.symbols.astype("string")
        if normalized_symbols.str.strip().eq("").any():
            raise ValueError("symbols cannot contain blank values.")
        object.__setattr__(self, "symbols", normalized_symbols)

        if self.sample_weight is not None:
            _validate_aligned("sample_weight", self.sample_weight, index)
            weights = self.sample_weight.astype(float)
            if not np.isfinite(weights).all():
                raise ValueError("sample_weight must contain finite values.")
            if (weights < 0).any() or not (weights > 0).any():
                raise ValueError(
                    "sample_weight must be non-negative with at least one positive value."
                )
            object.__setattr__(self, "sample_weight", weights)

        if self.ranking_group is not None:
            _validate_aligned("ranking_group", self.ranking_group, index)
            if self.ranking_group.isna().any():
                raise ValueError("ranking_group cannot contain missing values.")

    @property
    def start_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.dates.iloc[0])

    @property
    def end_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.dates.iloc[-1])

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return tuple(str(column) for column in self.X.columns)

    @property
    def target_columns(self) -> tuple[str, ...]:
        return _target_columns(self.y)

    @property
    def data_fingerprint(self) -> str:
        """Fingerprint all values that affect training or evaluation."""
        components = {
            "X": fingerprint(self.X),
            "y": fingerprint(self.y),
            "dates": fingerprint(self.dates),
            "symbols": fingerprint(self.symbols),
            "sample_weight": (
                fingerprint(self.sample_weight)
                if self.sample_weight is not None
                else None
            ),
            "ranking_group": (
                fingerprint(self.ranking_group)
                if self.ranking_group is not None
                else None
            ),
        }
        return fingerprint(components)


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    """Walk-forward and leakage-control metadata for one dataset fold."""

    fold_id: int
    forecast_horizon: int
    training_cutoff: pd.Timestamp | str
    task: DatasetTask = "forecasting"
    embargo_candles: int = 0
    purge_candles: int = 0
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def __post_init__(self) -> None:
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if self.forecast_horizon <= 0:
            raise ValueError("forecast_horizon must be positive.")
        if self.task not in ("forecasting", "ranking"):
            raise ValueError("task must be 'forecasting' or 'ranking'.")
        if self.embargo_candles < 0 or self.purge_candles < 0:
            raise ValueError("embargo_candles and purge_candles cannot be negative.")
        cutoff = pd.Timestamp(self.training_cutoff)
        if pd.isna(cutoff):
            raise ValueError("training_cutoff must be a valid date.")
        object.__setattr__(self, "training_cutoff", cutoff)

    def fingerprint_payload(self) -> dict[str, object]:
        """Return semantic metadata, excluding the creation timestamp."""
        return {
            "fold_id": self.fold_id,
            "forecast_horizon": self.forecast_horizon,
            "training_cutoff": self.training_cutoff,
            "task": self.task,
            "embargo_candles": self.embargo_candles,
            "purge_candles": self.purge_candles,
        }


@dataclass(frozen=True, slots=True)
class FoldBoundaries:
    """Observed date boundaries for the three walk-forward partitions."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True, slots=True)
class DatasetSchema:
    """Feature and target schema shared by every split."""

    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Dataset:
    """Complete leakage-aware train, validation, and test dataset."""

    train: DatasetSplit
    validation: DatasetSplit
    test: DatasetSplit
    metadata: DatasetMetadata
    schema: DatasetSchema = field(init=False)
    boundaries: FoldBoundaries = field(init=False)
    dataset_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        feature_columns = self.train.feature_columns
        target_columns = self.train.target_columns
        for split_name, split in (
            ("validation", self.validation),
            ("test", self.test),
        ):
            if split.feature_columns != feature_columns:
                raise ValueError(
                    f"{split_name} feature schema must exactly match training."
                )
            if split.target_columns != target_columns:
                raise ValueError(
                    f"{split_name} target schema must exactly match training."
                )

        if not self.train.end_date < self.validation.start_date:
            raise ValueError("Training dates must precede validation dates.")
        if not self.validation.end_date < self.test.start_date:
            raise ValueError("Validation dates must precede test dates.")
        if pd.Timestamp(self.metadata.training_cutoff) != self.train.end_date:
            raise ValueError("training_cutoff must equal the final training date.")
        if self.metadata.task == "ranking":
            for split_name, split in (
                ("train", self.train),
                ("validation", self.validation),
                ("test", self.test),
            ):
                if split.ranking_group is None:
                    raise ValueError(
                        f"ranking_group is required for ranking {split_name} data."
                    )
                grouping = pd.DataFrame(
                    {
                        "date": split.dates,
                        "group": split.ranking_group,
                    }
                ).drop_duplicates()
                if (
                    grouping.groupby("group", dropna=False)["date"].nunique().max() != 1
                    or grouping.groupby("date", dropna=False)["group"].nunique().max() != 1
                ):
                    raise ValueError(
                        f"ranking_group must map one-to-one with dates in {split_name}."
                    )

        schema = DatasetSchema(feature_columns, target_columns)
        boundaries = FoldBoundaries(
            train_start=self.train.start_date,
            train_end=self.train.end_date,
            validation_start=self.validation.start_date,
            validation_end=self.validation.end_date,
            test_start=self.test.start_date,
            test_end=self.test.end_date,
        )
        identity = {
            "train": self.train.data_fingerprint,
            "validation": self.validation.data_fingerprint,
            "test": self.test.data_fingerprint,
            "metadata": self.metadata.fingerprint_payload(),
            "schema": asdict(schema),
            "boundaries": asdict(boundaries),
        }
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "boundaries", boundaries)
        object.__setattr__(self, "dataset_fingerprint", fingerprint(identity))

    # Compatibility accessors for existing model-training call sites.
    @property
    def X_train(self) -> pd.DataFrame:
        return self.train.X

    @property
    def y_train(self) -> Target:
        return self.train.y

    @property
    def X_valid(self) -> pd.DataFrame:
        return self.validation.X

    @property
    def y_valid(self) -> Target:
        return self.validation.y

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test.X

    @property
    def y_test(self) -> Target:
        return self.test.y
