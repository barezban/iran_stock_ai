"""Daily XGBoost ranking-group construction for leakage-safe folds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from src.core.exceptions import DataValidationError
from src.validation import DatasetBuilderConfig

from .contracts import FoldRankingGroups, RankingGroup, RankingGroupSet
from .leakage import LeakageSafeFold


@dataclass(frozen=True, slots=True)
class SplitRankingGroupSummary:
    """Retention accounting for one split's daily ranking queries."""

    split_name: str
    input_rows: int
    input_groups: int
    retained_rows: int
    retained_groups: int
    dropped_rows: int
    dropped_groups: int
    minimum_group_size: int
    first_retained_date: pd.Timestamp
    last_retained_date: pd.Timestamp

    def __post_init__(self) -> None:
        if self.split_name not in ("train", "validation", "test"):
            raise ValueError("split_name must be train, validation, or test.")
        for name in (
            "input_rows",
            "input_groups",
            "retained_rows",
            "retained_groups",
            "dropped_rows",
            "dropped_groups",
            "minimum_group_size",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
        if self.minimum_group_size < 2:
            raise ValueError("minimum_group_size must be at least 2.")
        if self.retained_rows <= 0 or self.retained_groups <= 0:
            raise ValueError("Every split must retain at least one ranking group.")
        if self.input_rows != self.retained_rows + self.dropped_rows:
            raise ValueError("Ranking row accounting is inconsistent.")
        if self.input_groups != self.retained_groups + self.dropped_groups:
            raise ValueError("Ranking group accounting is inconsistent.")
        if self.retained_rows < self.retained_groups * self.minimum_group_size:
            raise ValueError("Retained rows cannot satisfy the minimum group size.")
        first = pd.Timestamp(self.first_retained_date)
        last = pd.Timestamp(self.last_retained_date)
        if (
            pd.isna(first)
            or pd.isna(last)
            or first.tz is not None
            or last.tz is not None
            or first != first.normalize()
            or last != last.normalize()
            or first > last
        ):
            raise ValueError("Retained dates must be normalized and ordered.")
        object.__setattr__(self, "first_retained_date", first)
        object.__setattr__(self, "last_retained_date", last)


@dataclass(frozen=True, slots=True)
class RankingGroupBuildReport:
    """Audit report for all ranking queries in one leakage-safe fold."""

    fold_id: int
    horizon: int
    minimum_group_size: int
    train: SplitRankingGroupSummary
    validation: SplitRankingGroupSummary
    test: SplitRankingGroupSummary
    source_fingerprint: str
    result_fingerprint: str

    def __post_init__(self) -> None:
        for name in ("fold_id", "horizon", "minimum_group_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if self.minimum_group_size < 2:
            raise ValueError("minimum_group_size must be at least 2.")
        summaries = (self.train, self.validation, self.test)
        if any(not isinstance(value, SplitRankingGroupSummary) for value in summaries):
            raise TypeError("Split reports must be SplitRankingGroupSummary.")
        if tuple(value.split_name for value in summaries) != (
            "train",
            "validation",
            "test",
        ):
            raise ValueError("Ranking split reports are assigned incorrectly.")
        if any(
            value.minimum_group_size != self.minimum_group_size
            for value in summaries
        ):
            raise ValueError("Split reports must use the configured minimum size.")
        if not self.train.last_retained_date < self.validation.first_retained_date:
            raise ValueError("Retained training groups must precede validation groups.")
        if not self.validation.last_retained_date < self.test.first_retained_date:
            raise ValueError("Retained validation groups must precede test groups.")
        for name in ("source_fingerprint", "result_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")

    @property
    def input_rows(self) -> int:
        return sum(value.input_rows for value in self.split_summaries)

    @property
    def retained_rows(self) -> int:
        return sum(value.retained_rows for value in self.split_summaries)

    @property
    def dropped_rows(self) -> int:
        return sum(value.dropped_rows for value in self.split_summaries)

    @property
    def input_groups(self) -> int:
        return sum(value.input_groups for value in self.split_summaries)

    @property
    def retained_groups(self) -> int:
        return sum(value.retained_groups for value in self.split_summaries)

    @property
    def dropped_groups(self) -> int:
        return sum(value.dropped_groups for value in self.split_summaries)

    @property
    def split_summaries(self) -> tuple[SplitRankingGroupSummary, ...]:
        return self.train, self.validation, self.test


@dataclass(frozen=True, slots=True)
class RankingGroupBuildResult:
    """Validated fold ranking groups and their retention report."""

    groups: FoldRankingGroups
    report: RankingGroupBuildReport

    def __post_init__(self) -> None:
        if not isinstance(self.groups, FoldRankingGroups):
            raise TypeError("groups must be FoldRankingGroups.")
        if not isinstance(self.report, RankingGroupBuildReport):
            raise TypeError("report must be RankingGroupBuildReport.")
        if self.groups.horizon != self.report.horizon:
            raise ValueError("Ranking-group horizon does not match its report.")
        if self.groups.data_fingerprint != self.report.result_fingerprint:
            raise ValueError("Ranking-group identity does not match its report.")


class RankingGroupBuilder:
    """Build contiguous daily query groups for XGBoost ranking.

    Each split is already ordered by ``Date``, ``Symbol``, and ``Horizon`` by
    :class:`LeakageSafeFold`. A query contains every retained symbol for one
    decision date and one horizon. Dates containing fewer than
    ``minimum_ranking_group_size`` symbols are omitted from Stage-B grouping;
    their source rows remain available to the later Stage-A dataset builder.
    """

    def __init__(self, config: DatasetBuilderConfig | None = None) -> None:
        self.config = config or DatasetBuilderConfig()
        if not isinstance(self.config, DatasetBuilderConfig):
            raise TypeError("config must be DatasetBuilderConfig.")
        self.last_report: RankingGroupBuildReport | None = None

    def build(self, safe_fold: LeakageSafeFold) -> FoldRankingGroups:
        """Return aligned daily ranking groups for one leakage-safe fold."""
        return self.build_with_report(safe_fold).groups

    def transform(self, safe_fold: LeakageSafeFold) -> FoldRankingGroups:
        """Pipeline-compatible alias for :meth:`build`."""
        return self.build(safe_fold)

    def build_with_report(
        self,
        safe_fold: LeakageSafeFold,
    ) -> RankingGroupBuildResult:
        """Build ranking groups and return complete retention diagnostics."""
        source = self._revalidated_safe_fold(safe_fold)
        if source.horizon not in self.config.horizons:
            raise DataValidationError(
                f"Fold horizon {source.horizon} is not configured."
            )

        group_sets: dict[str, RankingGroupSet] = {}
        summaries: dict[str, SplitRankingGroupSummary] = {}
        for split_name in ("train", "validation", "test"):
            group_set, summary = self._build_split(
                split_name,
                getattr(source, split_name),
                source.horizon,
            )
            group_sets[split_name] = group_set
            summaries[split_name] = summary

        groups = FoldRankingGroups(
            train=group_sets["train"],
            validation=group_sets["validation"],
            test=group_sets["test"],
        )
        report = RankingGroupBuildReport(
            fold_id=source.fold_id,
            horizon=source.horizon,
            minimum_group_size=self.config.minimum_ranking_group_size,
            train=summaries["train"],
            validation=summaries["validation"],
            test=summaries["test"],
            source_fingerprint=source.data_fingerprint,
            result_fingerprint=groups.data_fingerprint,
        )
        self.last_report = report
        return RankingGroupBuildResult(groups, report)

    def build_many(
        self,
        safe_folds: Iterable[LeakageSafeFold],
    ) -> tuple[FoldRankingGroups, ...]:
        """Build groups for a non-empty, uniquely identified fold sequence."""
        if isinstance(safe_folds, (str, bytes)):
            raise TypeError("safe_folds must be an iterable of LeakageSafeFold.")
        try:
            folds = tuple(safe_folds)
        except TypeError as cause:
            raise TypeError(
                "safe_folds must be an iterable of LeakageSafeFold."
            ) from cause
        if not folds:
            raise ValueError("safe_folds cannot be empty.")
        if any(not isinstance(value, LeakageSafeFold) for value in folds):
            raise TypeError("safe_folds must contain LeakageSafeFold instances.")
        identities = tuple((value.horizon, value.fold_id) for value in folds)
        if len(set(identities)) != len(identities):
            raise ValueError("safe_folds cannot contain duplicate horizon/fold IDs.")
        return tuple(self.build(value) for value in folds)

    def _build_split(
        self,
        split_name: str,
        frame: pd.DataFrame,
        horizon: int,
    ) -> tuple[RankingGroupSet, SplitRankingGroupSummary]:
        sizes = frame.groupby("Date", sort=False, observed=True).size()
        retained_sizes = sizes.loc[
            sizes >= self.config.minimum_ranking_group_size
        ]
        if retained_sizes.empty:
            raise DataValidationError(
                f"The {split_name} split contains no ranking group with at least "
                f"{self.config.minimum_ranking_group_size} symbols."
            )

        retained_dates = pd.DatetimeIndex(retained_sizes.index)
        retained_mask = frame["Date"].isin(retained_dates)
        retained_frame = frame.loc[retained_mask]
        qid_values = np.repeat(
            np.arange(len(retained_sizes), dtype=np.int64),
            retained_sizes.to_numpy(dtype=np.int64, copy=False),
        )
        row_qid = pd.Series(
            qid_values,
            index=retained_frame.index.copy(),
            name="qid",
            dtype="int64",
        )
        offsets = np.concatenate(
            (
                np.asarray([0], dtype=np.int64),
                np.cumsum(
                    retained_sizes.to_numpy(dtype=np.int64, copy=False),
                    dtype=np.int64,
                )[:-1],
            )
        )
        groups = tuple(
            RankingGroup(
                qid=qid,
                date=pd.Timestamp(date),
                horizon=horizon,
                start=int(offsets[qid]),
                size=int(size),
            )
            for qid, (date, size) in enumerate(retained_sizes.items())
        )
        group_set = RankingGroupSet(
            row_qid=row_qid,
            groups=groups,
            minimum_group_size=self.config.minimum_ranking_group_size,
        )
        dropped_sizes = sizes.loc[
            sizes < self.config.minimum_ranking_group_size
        ]
        summary = SplitRankingGroupSummary(
            split_name=split_name,
            input_rows=len(frame),
            input_groups=len(sizes),
            retained_rows=len(retained_frame),
            retained_groups=len(retained_sizes),
            dropped_rows=int(dropped_sizes.sum()),
            dropped_groups=len(dropped_sizes),
            minimum_group_size=self.config.minimum_ranking_group_size,
            first_retained_date=pd.Timestamp(retained_sizes.index[0]),
            last_retained_date=pd.Timestamp(retained_sizes.index[-1]),
        )
        return group_set, summary

    @staticmethod
    def _revalidated_safe_fold(safe_fold: LeakageSafeFold) -> LeakageSafeFold:
        if not isinstance(safe_fold, LeakageSafeFold):
            raise TypeError("safe_fold must be LeakageSafeFold.")
        validated = LeakageSafeFold(
            fold=safe_fold.fold,
            schema=safe_fold.schema,
            train=safe_fold.train,
            validation=safe_fold.validation,
            test=safe_fold.test,
            source_fingerprint=safe_fold.source_fingerprint,
        )
        if validated.data_fingerprint != safe_fold.data_fingerprint:
            raise DataValidationError(
                "Leakage-safe fold was mutated after validation."
            )
        return validated
