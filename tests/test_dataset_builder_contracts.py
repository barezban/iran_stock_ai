"""Tests for walk-forward fold and ranking-group contracts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit
from src.dataset_builder import (
    FoldRankingGroups,
    HorizonFoldDataset,
    RankingGroup,
    RankingGroupSet,
    WalkForwardFold,
    WalkForwardPlan,
)


def _dates(*values: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(values, name="Date")


def _fold(fold_id: int = 0, *, horizon: int = 5) -> WalkForwardFold:
    if fold_id == 0:
        train = _dates("2020-01-01", "2020-01-02")
        validation = _dates("2020-02-01", "2020-02-02")
        test = _dates("2020-03-01", "2020-03-02")
    else:
        train = _dates("2020-01-01", "2020-01-02", "2020-02-02")
        validation = _dates("2020-03-01", "2020-03-02")
        test = _dates("2020-04-01", "2020-04-02")
    return WalkForwardFold(
        fold_id=fold_id,
        horizon=horizon,
        train_dates=train,
        validation_dates=validation,
        test_dates=test,
        embargo_sessions=1,
    )


def _ranking_groups(dates: pd.DatetimeIndex, horizon: int = 5) -> RankingGroupSet:
    groups = tuple(
        RankingGroup(
            qid=qid,
            date=date,
            horizon=horizon,
            start=qid * 2,
            size=2,
        )
        for qid, date in enumerate(dates)
    )
    return RankingGroupSet(
        row_qid=pd.Series(
            np.repeat(np.arange(len(dates)), 2),
            index=pd.RangeIndex(len(dates) * 2),
            name="qid",
        ),
        groups=groups,
        minimum_group_size=2,
    )


def _split(
    dates: pd.DatetimeIndex,
    target_name: str,
    *,
    ranking_groups: RankingGroupSet | None = None,
) -> DatasetSplit:
    expanded_dates = pd.DatetimeIndex(np.repeat(dates.to_numpy(), 2))
    index = pd.RangeIndex(len(expanded_dates))
    return DatasetSplit(
        X=pd.DataFrame({"Feature": np.arange(len(index), dtype=float)}, index=index),
        y=pd.Series(
            np.arange(len(index), dtype=float),
            index=index,
            name=target_name,
        ),
        dates=pd.Series(expanded_dates, index=index, name="Date"),
        symbols=pd.Series(
            np.tile(["A", "B"], len(dates)),
            index=index,
            name="Symbol",
        ),
        ranking_group=(
            ranking_groups.row_qid.copy(deep=True)
            if ranking_groups is not None
            else None
        ),
    )


def _dataset(
    fold: WalkForwardFold,
    target_name: str,
    *,
    ranking: bool,
) -> tuple[Dataset, FoldRankingGroups | None]:
    train_groups = _ranking_groups(fold.train_dates, fold.horizon)
    validation_groups = _ranking_groups(fold.validation_dates, fold.horizon)
    test_groups = _ranking_groups(fold.test_dates, fold.horizon)
    groups = FoldRankingGroups(train_groups, validation_groups, test_groups)
    dataset = Dataset(
        train=_split(
            fold.train_dates,
            target_name,
            ranking_groups=train_groups if ranking else None,
        ),
        validation=_split(
            fold.validation_dates,
            target_name,
            ranking_groups=validation_groups if ranking else None,
        ),
        test=_split(
            fold.test_dates,
            target_name,
            ranking_groups=test_groups if ranking else None,
        ),
        metadata=DatasetMetadata(
            fold_id=fold.fold_id,
            forecast_horizon=fold.horizon,
            training_cutoff=fold.train_dates[-1],
            task="ranking" if ranking else "forecasting",
            embargo_candles=fold.embargo_sessions,
            purge_candles=fold.horizon,
        ),
    )
    return dataset, groups if ranking else None


def test_walk_forward_fold_records_normalized_disjoint_boundaries() -> None:
    fold = _fold()

    assert fold.boundaries.train_start == pd.Timestamp("2020-01-01")
    assert fold.boundaries.validation_start == pd.Timestamp("2020-02-01")
    assert fold.boundaries.test_end == pd.Timestamp("2020-03-02")
    assert fold.embargo_sessions == 1
    assert len(fold.data_fingerprint) == 64


@pytest.mark.parametrize(
    "replacement",
    [
        {"fold_id": -1},
        {"horizon": 0},
        {"embargo_sessions": -1},
        {"train_dates": _dates("2020-02-01")},
        {"validation_dates": _dates("2020-03-02")},
    ],
)
def test_walk_forward_fold_rejects_invalid_identity_or_order(replacement) -> None:
    with pytest.raises((TypeError, ValueError)):
        replace(_fold(), **replacement)


def test_walk_forward_fold_rejects_invalid_date_index_contract() -> None:
    with pytest.raises(TypeError, match="DatetimeIndex"):
        replace(_fold(), train_dates=[pd.Timestamp("2020-01-01")])
    with pytest.raises(ValueError, match="unique"):
        replace(_fold(), train_dates=_dates("2020-01-01", "2020-01-01"))
    with pytest.raises(ValueError, match="normalized"):
        replace(_fold(), train_dates=_dates("2020-01-01 12:00"))


def test_walk_forward_plan_enforces_true_expanding_prefixes() -> None:
    plan = WalkForwardPlan(horizon=5, folds=(_fold(0), _fold(1)))

    assert len(plan.folds) == 2
    assert plan.folds[0].train_dates.equals(plan.folds[1].train_dates[:2])
    assert len(plan.data_fingerprint) == 64

    changed_prefix = replace(
        _fold(1),
        train_dates=_dates("2020-01-01", "2020-01-03", "2020-02-02"),
    )
    with pytest.raises(ValueError, match="exact prefix"):
        WalkForwardPlan(horizon=5, folds=(_fold(0), changed_prefix))


def test_walk_forward_plan_rejects_noncontiguous_or_wrong_horizon_folds() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        WalkForwardPlan(horizon=5, folds=(_fold(1),))
    with pytest.raises(ValueError, match="plan horizon"):
        WalkForwardPlan(horizon=10, folds=(_fold(0, horizon=5),))


def test_ranking_group_set_exposes_xgboost_sizes_and_keys() -> None:
    groups = _ranking_groups(_dates("2020-01-01", "2020-01-02"))

    assert groups.horizon == 5
    assert groups.group_sizes.tolist() == [2, 2]
    assert groups.group_sizes.flags.writeable is False
    assert groups.row_qid.tolist() == [0, 0, 1, 1]
    assert groups.group_keys.to_dict("records") == [
        {"qid": 0, "Date": pd.Timestamp("2020-01-01"), "Horizon": 5, "Size": 2},
        {"qid": 1, "Date": pd.Timestamp("2020-01-02"), "Horizon": 5, "Size": 2},
    ]
    assert len(groups.data_fingerprint) == 64


def test_ranking_group_set_rejects_noncontiguous_or_misaligned_groups() -> None:
    valid = _ranking_groups(_dates("2020-01-01", "2020-01-02"))
    bad_qid = valid.row_qid.copy()
    bad_qid.iloc[-1] = 0
    with pytest.raises(ValueError, match="do not match"):
        RankingGroupSet(bad_qid, valid.groups)

    bad_offset = replace(valid.groups[1], start=3)
    with pytest.raises(ValueError, match="offsets"):
        RankingGroupSet(valid.row_qid, (valid.groups[0], bad_offset))

    singleton = RankingGroup(0, "2020-01-01", 5, 0, 1)
    with pytest.raises(ValueError, match="minimum_group_size"):
        RankingGroupSet(pd.Series([0]), (singleton,))


def test_fold_ranking_groups_require_one_horizon() -> None:
    dates = _dates("2020-01-01")
    with pytest.raises(ValueError, match="one horizon"):
        FoldRankingGroups(
            _ranking_groups(dates, 5),
            _ranking_groups(dates, 10),
            _ranking_groups(dates, 5),
        )


def test_horizon_fold_dataset_validates_stage_contracts_and_alignment() -> None:
    fold = _fold()
    forecasting, _ = _dataset(fold, "Target_MaxReturn", ranking=False)
    ranking, ranking_groups = _dataset(
        fold,
        "Target_RelevanceGrade",
        ranking=True,
    )
    assert ranking_groups is not None

    result = HorizonFoldDataset(
        fold=fold,
        stage_a={"Target_MaxReturn": forecasting},
        stage_b=ranking,
        ranking_groups=ranking_groups,
    )

    assert tuple(result.stage_a) == ("Target_MaxReturn",)
    assert result.stage_b.metadata.task == "ranking"
    assert len(result.data_fingerprint) == 64
    with pytest.raises(TypeError):
        result.stage_a["new"] = forecasting  # type: ignore[index]


def test_horizon_fold_dataset_rejects_fold_or_target_mismatch() -> None:
    fold = _fold()
    forecasting, _ = _dataset(fold, "Target_MaxReturn", ranking=False)
    ranking, ranking_groups = _dataset(
        fold,
        "Target_RelevanceGrade",
        ranking=True,
    )
    assert ranking_groups is not None

    with pytest.raises(ValueError, match="mapping keys"):
        HorizonFoldDataset(
            fold,
            {"WrongTarget": forecasting},
            ranking,
            ranking_groups,
        )
    with pytest.raises(ValueError, match="horizon"):
        HorizonFoldDataset(
            replace(fold, horizon=10),
            {"Target_MaxReturn": forecasting},
            ranking,
            ranking_groups,
        )
    with pytest.raises(ValueError, match="belong to the walk-forward window"):
        HorizonFoldDataset(
            replace(fold, train_dates=_dates("2020-01-02")),
            {"Target_MaxReturn": forecasting},
            ranking,
            ranking_groups,
        )
