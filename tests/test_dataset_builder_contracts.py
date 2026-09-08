"""Tests for walk-forward fold and ranking-group contracts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.dataset_builder import (
    FoldRankingGroups,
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


def test_walk_forward_fold_records_normalized_disjoint_boundaries() -> None:
    fold = _fold()

    assert fold.boundaries.train_start == pd.Timestamp("2020-01-01")
    assert fold.boundaries.validation_start == pd.Timestamp("2020-02-01")
    assert fold.boundaries.test_end == pd.Timestamp("2020-03-02")
    assert fold.embargo_sessions == 1
    assert len(fold.data_fingerprint) == 64


def test_walk_forward_fold_fingerprint_survives_iso_serialization() -> None:
    fold = _fold()
    restored = WalkForwardFold(
        fold_id=fold.fold_id,
        horizon=fold.horizon,
        train_dates=pd.DatetimeIndex([value.isoformat() for value in fold.train_dates]),
        validation_dates=pd.DatetimeIndex(
            [value.isoformat() for value in fold.validation_dates]
        ),
        test_dates=pd.DatetimeIndex([value.isoformat() for value in fold.test_dates]),
        embargo_sessions=fold.embargo_sessions,
    )

    assert restored.data_fingerprint == fold.data_fingerprint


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
