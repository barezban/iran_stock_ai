"""Immutable fold and XGBoost ranking-group dataset contracts."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

from src.core.cache import fingerprint


@dataclass(frozen=True, slots=True)
class RankingGroup:
    """One contiguous Date/Horizon query group in a ranking matrix."""

    qid: int
    date: pd.Timestamp | str
    horizon: int
    start: int
    size: int

    def __post_init__(self) -> None:
        for name in ("qid", "horizon", "start", "size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
        if self.qid < 0 or self.start < 0:
            raise ValueError("qid and start cannot be negative.")
        if self.horizon <= 0 or self.size <= 0:
            raise ValueError("horizon and size must be positive.")
        date = pd.Timestamp(self.date)
        if pd.isna(date) or date.tz is not None or date != date.normalize():
            raise ValueError("date must be a normalized timezone-naive timestamp.")
        object.__setattr__(self, "date", date)

    @property
    def stop(self) -> int:
        return self.start + self.size


@dataclass(frozen=True, slots=True)
class RankingGroupSet:
    """Aligned qids and group sizes ready for XGBoost ranking APIs."""

    row_qid: pd.Series = field(repr=False)
    groups: tuple[RankingGroup, ...]
    minimum_group_size: int = 2
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.minimum_group_size, int) or isinstance(
            self.minimum_group_size, bool
        ):
            raise TypeError("minimum_group_size must be an integer.")
        if self.minimum_group_size < 2:
            raise ValueError("minimum_group_size must be at least 2.")
        if not isinstance(self.row_qid, pd.Series):
            raise TypeError("row_qid must be a pandas Series.")
        qid = self.row_qid.copy(deep=True)
        if qid.empty or not qid.index.is_unique or qid.isna().any():
            raise ValueError("row_qid must be non-empty, aligned to a unique index.")
        if not is_integer_dtype(qid.dtype):
            raise ValueError("row_qid must use an integer dtype.")
        qid = qid.astype("int64", copy=False).rename("qid")

        groups = tuple(self.groups)
        if not groups or any(not isinstance(group, RankingGroup) for group in groups):
            raise TypeError("groups must contain RankingGroup instances.")
        expected_qids = tuple(range(len(groups)))
        if tuple(group.qid for group in groups) != expected_qids:
            raise ValueError("Group qids must be contiguous and start at zero.")
        if any(group.size < self.minimum_group_size for group in groups):
            raise ValueError("Every ranking group must meet minimum_group_size.")
        if len({group.horizon for group in groups}) != 1:
            raise ValueError("A RankingGroupSet must contain exactly one horizon.")
        if len({group.date for group in groups}) != len(groups):
            raise ValueError("Ranking group dates must be unique within a split.")
        if any(
            pd.Timestamp(previous.date) >= pd.Timestamp(current.date)
            for previous, current in zip(groups, groups[1:], strict=False)
        ):
            raise ValueError("Ranking groups must follow increasing dates.")

        offset = 0
        expected_rows: list[int] = []
        for group in groups:
            if group.start != offset:
                raise ValueError("Ranking group offsets must be contiguous.")
            expected_rows.extend([group.qid] * group.size)
            offset = group.stop
        if offset != len(qid) or not np.array_equal(
            qid.to_numpy(dtype=np.int64, copy=False),
            np.asarray(expected_rows, dtype=np.int64),
        ):
            raise ValueError("row_qid values do not match group offsets and sizes.")

        identity = fingerprint(
            {
                "row_qid": qid,
                "groups": [
                    {
                        "qid": group.qid,
                        "date": group.date,
                        "horizon": group.horizon,
                        "start": group.start,
                        "size": group.size,
                    }
                    for group in groups
                ],
                "minimum_group_size": self.minimum_group_size,
            }
        )
        object.__setattr__(self, "row_qid", qid)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "data_fingerprint", identity)

    @property
    def horizon(self) -> int:
        return self.groups[0].horizon

    @property
    def group_sizes(self) -> np.ndarray:
        """Return a read-only group-size vector accepted by XGBoost."""
        sizes = np.asarray([group.size for group in self.groups], dtype=np.uint32)
        sizes.flags.writeable = False
        return sizes

    @property
    def group_keys(self) -> pd.DataFrame:
        """Return qid-to-Date/Horizon audit metadata."""
        return pd.DataFrame(
            {
                "qid": [group.qid for group in self.groups],
                "Date": [group.date for group in self.groups],
                "Horizon": [group.horizon for group in self.groups],
                "Size": [group.size for group in self.groups],
            }
        )


@dataclass(frozen=True, slots=True)
class FoldRankingGroups:
    """XGBoost group contracts for each split of one horizon fold."""

    train: RankingGroupSet
    validation: RankingGroupSet
    test: RankingGroupSet
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        values = (self.train, self.validation, self.test)
        if any(not isinstance(value, RankingGroupSet) for value in values):
            raise TypeError("All ranking split groups must be RankingGroupSet.")
        if len({value.horizon for value in values}) != 1:
            raise ValueError("Ranking split groups must share one horizon.")
        if not self.train.groups[-1].date < self.validation.groups[0].date:
            raise ValueError("Training ranking groups must precede validation groups.")
        if not self.validation.groups[-1].date < self.test.groups[0].date:
            raise ValueError("Validation ranking groups must precede test groups.")
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "train": self.train.data_fingerprint,
                    "validation": self.validation.data_fingerprint,
                    "test": self.test.data_fingerprint,
                }
            ),
        )

    @property
    def horizon(self) -> int:
        return self.train.horizon
