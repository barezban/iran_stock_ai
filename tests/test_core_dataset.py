"""Tests for leakage-aware core dataset contracts."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit


def _split(
    dates: list[str],
    *,
    feature_name: str = "feature",
    target_frame: bool = False,
    ranking: bool = False,
    weighted: bool = False,
) -> DatasetSplit:
    index = pd.RangeIndex(len(dates))
    X = pd.DataFrame({feature_name: range(len(dates))}, index=index, dtype=float)
    target_values = pd.Series(range(len(dates)), index=index, name="target", dtype=float)
    y = target_values.to_frame() if target_frame else target_values
    date_series = pd.Series(dates, index=index, name="Date")
    symbols = pd.Series([f"SYM{i}" for i in index], index=index, name="Symbol")
    weights = (
        pd.Series([1.0 + i for i in index], index=index, name="weight")
        if weighted
        else None
    )
    groups = (
        pd.Series(dates, index=index, name="ranking_group")
        if ranking
        else None
    )
    return DatasetSplit(
        X=X,
        y=y,
        dates=date_series,
        symbols=symbols,
        sample_weight=weights,
        ranking_group=groups,
    )


def _dataset(*, ranking: bool = False, target_frame: bool = False) -> Dataset:
    return Dataset(
        train=_split(
            ["2024-01-01", "2024-01-02"],
            ranking=ranking,
            target_frame=target_frame,
            weighted=True,
        ),
        validation=_split(
            ["2024-02-01", "2024-02-02"],
            ranking=ranking,
            target_frame=target_frame,
        ),
        test=_split(
            ["2024-03-01", "2024-03-02"],
            ranking=ranking,
            target_frame=target_frame,
        ),
        metadata=DatasetMetadata(
            fold_id=0,
            forecast_horizon=5,
            training_cutoff="2024-01-02",
            task="ranking" if ranking else "forecasting",
            embargo_candles=5,
            purge_candles=10,
        ),
    )


def test_dataset_accepts_series_targets_and_records_complete_contract() -> None:
    dataset = _dataset()

    assert isinstance(dataset.y_train, pd.Series)
    assert dataset.schema.feature_columns == ("feature",)
    assert dataset.schema.target_columns == ("target",)
    assert dataset.boundaries.train_start == pd.Timestamp("2024-01-01")
    assert dataset.boundaries.test_end == pd.Timestamp("2024-03-02")
    assert dataset.metadata.embargo_candles == 5
    assert dataset.metadata.purge_candles == 10
    assert dataset.train.sample_weight is not None
    assert len(dataset.dataset_fingerprint) == 64
    assert dataset.X_train is dataset.train.X


def test_dataset_accepts_dataframe_targets() -> None:
    dataset = _dataset(target_frame=True)

    assert isinstance(dataset.y_train, pd.DataFrame)
    assert dataset.schema.target_columns == ("target",)


def test_ranking_dataset_requires_and_records_daily_groups() -> None:
    dataset = _dataset(ranking=True)

    assert dataset.train.ranking_group is not None
    assert dataset.metadata.task == "ranking"


def test_ranking_dataset_rejects_missing_groups() -> None:
    with pytest.raises(ValueError, match="ranking_group is required"):
        Dataset(
            train=_split(["2024-01-01"]),
            validation=_split(["2024-02-01"]),
            test=_split(["2024-03-01"]),
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff="2024-01-01",
                task="ranking",
            ),
        )


def test_ranking_group_must_map_one_to_one_with_date() -> None:
    train = _split(["2024-01-01", "2024-01-02"], ranking=True)
    bad_group = pd.Series(["same", "same"], index=train.X.index)
    train = DatasetSplit(
        X=train.X,
        y=train.y,
        dates=train.dates,
        symbols=train.symbols,
        ranking_group=bad_group,
    )

    with pytest.raises(ValueError, match="one-to-one"):
        Dataset(
            train=train,
            validation=_split(["2024-02-01"], ranking=True),
            test=_split(["2024-03-01"], ranking=True),
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff="2024-01-02",
                task="ranking",
            ),
        )


def test_split_rejects_misaligned_index() -> None:
    split = _split(["2024-01-01", "2024-01-02"])

    with pytest.raises(ValueError, match="y index"):
        DatasetSplit(
            X=split.X,
            y=split.y.set_axis([10, 11]),
            dates=split.dates,
            symbols=split.symbols,
        )


def test_split_rejects_invalid_sample_weights() -> None:
    split = _split(["2024-01-01", "2024-01-02"])

    with pytest.raises(ValueError, match="sample_weight"):
        DatasetSplit(
            X=split.X,
            y=split.y,
            dates=split.dates,
            symbols=split.symbols,
            sample_weight=pd.Series([-1.0, 1.0], index=split.X.index),
        )


def test_dataset_rejects_feature_schema_drift() -> None:
    with pytest.raises(ValueError, match="feature schema"):
        Dataset(
            train=_split(["2024-01-01"], feature_name="feature"),
            validation=_split(["2024-02-01"], feature_name="changed"),
            test=_split(["2024-03-01"], feature_name="feature"),
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff="2024-01-01",
            ),
        )


def test_dataset_rejects_temporal_overlap() -> None:
    with pytest.raises(ValueError, match="precede validation"):
        Dataset(
            train=_split(["2024-01-01", "2024-02-01"]),
            validation=_split(["2024-02-01", "2024-02-02"]),
            test=_split(["2024-03-01"]),
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff="2024-02-01",
            ),
        )


def test_training_cutoff_must_match_training_boundary() -> None:
    with pytest.raises(ValueError, match="training_cutoff"):
        Dataset(
            train=_split(["2024-01-01"]),
            validation=_split(["2024-02-01"]),
            test=_split(["2024-03-01"]),
            metadata=DatasetMetadata(
                fold_id=0,
                forecast_horizon=5,
                training_cutoff="2023-12-31",
            ),
        )


def test_fingerprint_is_reproducible_and_sensitive_to_data() -> None:
    first = _dataset()
    second = _dataset()
    changed_train = _split(["2024-01-01", "2024-01-02"], weighted=True)
    changed_train.X.loc[1, "feature"] = 99.0
    changed = Dataset(
        train=changed_train,
        validation=second.validation,
        test=second.test,
        metadata=DatasetMetadata(
            fold_id=0,
            forecast_horizon=5,
            training_cutoff="2024-01-02",
            embargo_candles=5,
            purge_candles=10,
            created_at_utc=datetime.now(UTC).isoformat(),
        ),
    )

    assert first.dataset_fingerprint == second.dataset_fingerprint
    assert first.dataset_fingerprint != changed.dataset_fingerprint
