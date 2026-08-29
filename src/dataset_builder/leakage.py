"""Row-level label-overlap prevention for planned walk-forward folds."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.targets import TargetNameSchema
from src.validation import (
    DatasetBuilderConfig,
    JoinedObservationTable,
    ObservationTableSchema,
    WalkForwardFold,
    WalkForwardPlan,
)



@dataclass(frozen=True, slots=True)
class SplitLeakageSummary:
    """Row-removal accounting for one train, validation, or test split."""

    split_name: str
    input_rows: int
    unavailable_rows_removed: int
    overlapping_rows_purged: int
    output_rows: int
    start_date: pd.Timestamp
    end_date: pd.Timestamp

    def __post_init__(self) -> None:
        if self.split_name not in ("train", "validation", "test"):
            raise ValueError("split_name must be train, validation, or test.")
        for name in (
            "input_rows",
            "unavailable_rows_removed",
            "overlapping_rows_purged",
            "output_rows",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
        if self.output_rows <= 0:
            raise ValueError("output_rows must be positive.")
        if (
            self.unavailable_rows_removed
            + self.overlapping_rows_purged
            + self.output_rows
            != self.input_rows
        ):
            raise ValueError("Leakage-summary row accounting is inconsistent.")
        start = pd.Timestamp(self.start_date)
        end = pd.Timestamp(self.end_date)
        if (
            pd.isna(start)
            or pd.isna(end)
            or start.tz is not None
            or end.tz is not None
            or start != start.normalize()
            or end != end.normalize()
            or start > end
        ):
            raise ValueError("Summary dates must be normalized and ordered.")
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)


@dataclass(frozen=True, slots=True)
class LeakageAuditReport:
    """Complete leakage-removal audit for one horizon/fold."""

    fold_id: int
    horizon: int
    train: SplitLeakageSummary
    validation: SplitLeakageSummary
    test: SplitLeakageSummary
    source_fingerprint: str
    result_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.fold_id, int) or isinstance(self.fold_id, bool):
            raise TypeError("fold_id must be an integer.")
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("horizon must be an integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        summaries = (self.train, self.validation, self.test)
        if any(not isinstance(item, SplitLeakageSummary) for item in summaries):
            raise TypeError("Leakage split reports must be SplitLeakageSummary.")
        if tuple(item.split_name for item in summaries) != (
            "train",
            "validation",
            "test",
        ):
            raise ValueError("Leakage split reports are assigned incorrectly.")
        if not self.train.end_date < self.validation.start_date:
            raise ValueError("Audited training dates must precede validation dates.")
        if not self.validation.end_date < self.test.start_date:
            raise ValueError("Audited validation dates must precede test dates.")
        for name in ("source_fingerprint", "result_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")

    @property
    def input_rows(self) -> int:
        return self.train.input_rows + self.validation.input_rows + self.test.input_rows

    @property
    def output_rows(self) -> int:
        return self.train.output_rows + self.validation.output_rows + self.test.output_rows

    @property
    def unavailable_rows_removed(self) -> int:
        return sum(
            item.unavailable_rows_removed
            for item in (self.train, self.validation, self.test)
        )

    @property
    def overlapping_rows_purged(self) -> int:
        return self.train.overlapping_rows_purged + self.validation.overlapping_rows_purged


@dataclass(frozen=True, slots=True)
class LeakageSafeFold:
    """Known-label, non-overlapping observation rows for one planned fold."""

    fold: WalkForwardFold
    schema: ObservationTableSchema
    train: pd.DataFrame = field(repr=False)
    validation: pd.DataFrame = field(repr=False)
    test: pd.DataFrame = field(repr=False)
    source_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.fold, WalkForwardFold):
            raise TypeError("fold must be WalkForwardFold.")
        if not isinstance(self.schema, ObservationTableSchema):
            raise TypeError("schema must be ObservationTableSchema.")
        if not isinstance(self.source_fingerprint, str) or len(self.source_fingerprint) != 64:
            raise ValueError("source_fingerprint must be a SHA-256 fingerprint.")
        owned: dict[str, pd.DataFrame] = {}
        for split_name in ("train", "validation", "test"):
            frame = getattr(self, split_name)
            allowed_dates = getattr(self.fold, f"{split_name}_dates")
            owned[split_name] = self._validated_split(
                split_name,
                frame,
                allowed_dates,
            )
        if not owned["train"]["Date"].max() < owned["validation"]["Date"].min():
            raise DataValidationError("Training rows must precede validation rows.")
        if not owned["validation"]["Date"].max() < owned["test"]["Date"].min():
            raise DataValidationError("Validation rows must precede test rows.")

        target_schema = TargetNameSchema(self.schema.target_config)
        validation_start = pd.Timestamp(self.fold.validation_dates[0])
        test_start = pd.Timestamp(self.fold.test_dates[0])
        if (
            owned["train"][target_schema.label_end_date] >= validation_start
        ).any():
            raise DataValidationError(
                "Training labels must end before validation begins."
            )
        if (
            owned["validation"][target_schema.label_end_date] >= test_start
        ).any():
            raise DataValidationError(
                "Validation labels must end before testing begins."
            )
        identity = fingerprint(
            {
                "fold": self.fold.data_fingerprint,
                "source": self.source_fingerprint,
                "train": fingerprint(owned["train"]),
                "validation": fingerprint(owned["validation"]),
                "test": fingerprint(owned["test"]),
            }
        )
        for split_name, frame in owned.items():
            object.__setattr__(self, split_name, frame)
        object.__setattr__(self, "data_fingerprint", identity)

    def _validated_split(
        self,
        split_name: str,
        frame: pd.DataFrame,
        allowed_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{split_name} must be a pandas DataFrame.")
        owned = frame.copy(deep=True)
        if owned.empty:
            raise DataValidationError(f"Leakage-safe {split_name} data cannot be empty.")
        if tuple(owned.columns) != self.schema.columns:
            raise DataValidationError(
                f"Leakage-safe {split_name} columns must match observation schema."
            )
        if not owned.index.equals(pd.RangeIndex(len(owned))):
            raise DataValidationError(
                f"Leakage-safe {split_name} must use a zero-based RangeIndex."
            )
        if owned.duplicated(["Date", "Symbol", "Horizon"]).any():
            raise DataValidationError(
                f"Leakage-safe {split_name} observation keys must be unique."
            )
        if set(owned["Horizon"].unique()) != {self.fold.horizon}:
            raise DataValidationError(
                f"Leakage-safe {split_name} rows must match the fold horizon."
            )
        if not pd.DatetimeIndex(owned["Date"].unique()).isin(allowed_dates).all():
            raise DataValidationError(
                f"Leakage-safe {split_name} dates must belong to the planned fold."
            )
        expected = owned.sort_values(
            ["Date", "Symbol", "Horizon"],
            kind="stable",
            ignore_index=True,
        )
        if not owned.equals(expected):
            raise DataValidationError(
                f"Leakage-safe {split_name} rows must follow canonical order."
            )
        label_available = TargetNameSchema(
            self.schema.target_config
        ).label_available
        if not owned[label_available].all():
            raise DataValidationError(
                f"Leakage-safe {split_name} rows require available labels."
            )
        return owned

    @property
    def horizon(self) -> int:
        return self.fold.horizon

    @property
    def fold_id(self) -> int:
        return self.fold.fold_id


@dataclass(frozen=True, slots=True)
class LeakageGuardResult:
    """Leakage-safe fold rows and their removal audit."""

    safe_fold: LeakageSafeFold
    report: LeakageAuditReport

    def __post_init__(self) -> None:
        if not isinstance(self.safe_fold, LeakageSafeFold):
            raise TypeError("safe_fold must be LeakageSafeFold.")
        if not isinstance(self.report, LeakageAuditReport):
            raise TypeError("report must be LeakageAuditReport.")
        if (
            self.report.fold_id != self.safe_fold.fold_id
            or self.report.horizon != self.safe_fold.horizon
            or self.report.source_fingerprint != self.safe_fold.source_fingerprint
            or self.report.result_fingerprint != self.safe_fold.data_fingerprint
        ):
            raise ValueError("Leakage report identity does not match its safe fold.")


class LeakageGuard:
    """Apply label availability and forward-path overlap rules to folds."""

    def __init__(self, config: DatasetBuilderConfig | None = None) -> None:
        self.config = config or DatasetBuilderConfig()
        if not isinstance(self.config, DatasetBuilderConfig):
            raise TypeError("config must be DatasetBuilderConfig.")
        self.last_report: LeakageAuditReport | None = None

    def apply(
        self,
        observations: JoinedObservationTable,
        fold: WalkForwardFold,
    ) -> LeakageSafeFold:
        """Return one validated leakage-safe fold."""
        return self.apply_with_report(observations, fold).safe_fold

    def transform(
        self,
        observations: JoinedObservationTable,
        fold: WalkForwardFold,
    ) -> LeakageSafeFold:
        """Pipeline-compatible alias for :meth:`apply`."""
        return self.apply(observations, fold)

    def apply_with_report(
        self,
        observations: JoinedObservationTable,
        fold: WalkForwardFold,
    ) -> LeakageGuardResult:
        """Purge one fold and return rows plus full accounting."""
        source = self._revalidated_observations(observations)
        if not isinstance(fold, WalkForwardFold):
            raise TypeError("fold must be WalkForwardFold.")
        if fold.horizon not in self.config.horizons:
            raise DataValidationError(
                f"Fold horizon {fold.horizon} is not configured."
            )
        if fold.horizon not in source.horizons:
            raise DataValidationError(
                f"Fold horizon {fold.horizon} is absent from observations."
            )

        target_schema = TargetNameSchema(source.schema.target_config)
        split_frames: dict[str, pd.DataFrame] = {}
        summaries: dict[str, SplitLeakageSummary] = {}
        next_starts = {
            "train": pd.Timestamp(fold.validation_dates[0]),
            "validation": pd.Timestamp(fold.test_dates[0]),
            "test": None,
        }
        horizon_frame = source.dataframe.loc[
            source.dataframe["Horizon"] == fold.horizon
        ]
        for split_name in ("train", "validation", "test"):
            dates = getattr(fold, f"{split_name}_dates")
            selected = horizon_frame.loc[horizon_frame["Date"].isin(dates)].copy()
            if selected.empty:
                raise DataValidationError(
                    f"Planned {split_name} window contains no observation rows."
                )
            input_rows = len(selected)
            available = selected[target_schema.label_available]
            unavailable_removed = int((~available).sum())
            selected = selected.loc[available].copy()
            next_start = next_starts[split_name]
            overlapping_purged = 0
            if next_start is not None:
                overlap = selected[target_schema.label_end_date] >= next_start
                overlapping_purged = int(overlap.sum())
                selected = selected.loc[~overlap].copy()
            if selected.empty:
                raise DataValidationError(
                    f"Leakage controls removed every {split_name} observation."
                )
            selected = selected.sort_values(
                ["Date", "Symbol", "Horizon"],
                kind="stable",
                ignore_index=True,
            )
            split_frames[split_name] = selected
            summaries[split_name] = SplitLeakageSummary(
                split_name=split_name,
                input_rows=input_rows,
                unavailable_rows_removed=unavailable_removed,
                overlapping_rows_purged=overlapping_purged,
                output_rows=len(selected),
                start_date=pd.Timestamp(selected["Date"].iloc[0]),
                end_date=pd.Timestamp(selected["Date"].iloc[-1]),
            )

        safe_fold = LeakageSafeFold(
            fold=fold,
            schema=source.schema,
            train=split_frames["train"],
            validation=split_frames["validation"],
            test=split_frames["test"],
            source_fingerprint=source.data_fingerprint,
        )
        report = LeakageAuditReport(
            fold_id=fold.fold_id,
            horizon=fold.horizon,
            train=summaries["train"],
            validation=summaries["validation"],
            test=summaries["test"],
            source_fingerprint=source.data_fingerprint,
            result_fingerprint=safe_fold.data_fingerprint,
        )
        self.last_report = report
        return LeakageGuardResult(safe_fold, report)

    def apply_plan(
        self,
        observations: JoinedObservationTable,
        plan: WalkForwardPlan,
    ) -> tuple[LeakageSafeFold, ...]:
        """Apply every fold in a validated horizon plan in fold order."""
        if not isinstance(plan, WalkForwardPlan):
            raise TypeError("plan must be WalkForwardPlan.")
        if plan.horizon not in self.config.horizons:
            raise DataValidationError(
                f"Plan horizon {plan.horizon} is not configured."
            )
        return tuple(self.apply(observations, fold) for fold in plan.folds)

    @staticmethod
    def _revalidated_observations(
        observations: JoinedObservationTable,
    ) -> JoinedObservationTable:
        if not isinstance(observations, JoinedObservationTable):
            raise TypeError("observations must be JoinedObservationTable.")
        validated = JoinedObservationTable(
            dataframe=observations.dataframe,
            schema=observations.schema,
            feature_fingerprint=observations.feature_fingerprint,
            target_fingerprint=observations.target_fingerprint,
        )
        if validated.data_fingerprint != observations.data_fingerprint:
            raise DataValidationError(
                "Joined observations were mutated after validation."
            )
        return validated
