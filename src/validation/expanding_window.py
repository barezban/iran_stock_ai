"""Expanding-window planning on observed market trading sessions."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.targets import TargetNameSchema

from .supervised_observations import JoinedObservationTable
from .walk_forward_contracts import (
    DatasetBuilderConfig,
    WalkForwardFold,
    WalkForwardPlan,
)


@dataclass(frozen=True, slots=True)
class HorizonSplitSummary:
    """Observed calendar coverage and folds built for one horizon."""

    horizon: int
    observed_sessions: int
    eligible_sessions: int
    excluded_unavailable_sessions: int
    fold_count: int
    start_date: pd.Timestamp
    end_date: pd.Timestamp

    def __post_init__(self) -> None:
        for name in (
            "horizon",
            "observed_sessions",
            "eligible_sessions",
            "excluded_unavailable_sessions",
            "fold_count",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if min(self.observed_sessions, self.eligible_sessions, self.fold_count) <= 0:
            raise ValueError("Observed/eligible sessions and fold_count must be positive.")
        if self.excluded_unavailable_sessions < 0 or (
            self.eligible_sessions + self.excluded_unavailable_sessions
            != self.observed_sessions
        ):
            raise ValueError("Horizon session accounting is inconsistent.")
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
class ExpandingWindowSplitReport:
    """Audit report for all horizon-specific expanding-window plans."""

    horizons: tuple[int, ...]
    summaries: tuple[HorizonSplitSummary, ...]
    total_folds: int
    data_fingerprint: str
    plan_fingerprint: str

    def __post_init__(self) -> None:
        horizons = tuple(self.horizons)
        summaries = tuple(self.summaries)
        if not horizons or tuple(sorted(set(horizons))) != horizons:
            raise ValueError("Report horizons must be unique and increasing.")
        if any(not isinstance(item, HorizonSplitSummary) for item in summaries):
            raise TypeError("summaries must contain HorizonSplitSummary instances.")
        if tuple(item.horizon for item in summaries) != horizons:
            raise ValueError("Summary horizons must match report horizons.")
        if self.total_folds != sum(item.fold_count for item in summaries):
            raise ValueError("total_folds does not match horizon summaries.")
        for name in ("data_fingerprint", "plan_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 fingerprint.")
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "summaries", summaries)


@dataclass(frozen=True, slots=True)
class ExpandingWindowSplitResult:
    """Immutable horizon-to-plan mapping and its audit report."""

    plans: Mapping[int, WalkForwardPlan]
    report: ExpandingWindowSplitReport

    def __post_init__(self) -> None:
        plans = dict(self.plans)
        if not plans or any(
            not isinstance(horizon, int)
            or not isinstance(plan, WalkForwardPlan)
            or plan.horizon != horizon
            for horizon, plan in plans.items()
        ):
            raise TypeError(
                "plans must be a non-empty horizon-to-WalkForwardPlan mapping."
            )
        if tuple(sorted(plans)) != tuple(plans):
            raise ValueError("plans must follow increasing horizon order.")
        if not isinstance(self.report, ExpandingWindowSplitReport):
            raise TypeError("report must be ExpandingWindowSplitReport.")
        if tuple(plans) != self.report.horizons:
            raise ValueError("Plan horizons must match the split report.")
        object.__setattr__(self, "plans", MappingProxyType(plans))


class ExpandingWindowSplitter:
    """Build horizon-specific expanding folds from joined observations.

    Fully unavailable decision sessions at the end of a horizon are excluded.
    Window durations use calendar-year offsets, but every boundary is snapped
    to the supplied observed sessions. ``embargo_sessions`` sessions are then
    omitted between train/validation and validation/test windows.

    The splitter only plans decision-date membership. The subsequent leakage
    guard remains responsible for purging individual rows whose
    ``LabelEndDate`` reaches the next split.
    """

    def __init__(self, config: DatasetBuilderConfig | None = None) -> None:
        self.config = config or DatasetBuilderConfig()
        if not isinstance(self.config, DatasetBuilderConfig):
            raise TypeError("config must be DatasetBuilderConfig.")
        self.last_report: ExpandingWindowSplitReport | None = None

    def split(
        self,
        observations: JoinedObservationTable,
    ) -> Mapping[int, WalkForwardPlan]:
        """Return immutable expanding-window plans keyed by horizon."""
        return self.split_with_report(observations).plans

    def transform(
        self,
        observations: JoinedObservationTable,
    ) -> Mapping[int, WalkForwardPlan]:
        """Pipeline-compatible alias for :meth:`split`."""
        return self.split(observations)

    def split_with_report(
        self,
        observations: JoinedObservationTable,
    ) -> ExpandingWindowSplitResult:
        """Build plans and return complete calendar-coverage diagnostics."""
        if not isinstance(observations, JoinedObservationTable):
            raise TypeError("observations must be JoinedObservationTable.")
        missing = sorted(set(self.config.horizons).difference(observations.horizons))
        if missing:
            raise DataValidationError(
                f"Configured horizons are absent from observations: {missing}."
            )
        label_available = TargetNameSchema(
            observations.schema.target_config
        ).label_available
        return self._plan(observations.dataframe, label_available, observations.data_fingerprint)

    def split_projected(self, feature_keys: pd.DataFrame, target_keys: pd.DataFrame) -> ExpandingWindowSplitResult:
        """Plan from canonical key projections without expanding feature values across horizons."""
        keys = ["Date", "Symbol"]
        available = "LabelAvailable"
        for frame, identifiers in ((feature_keys, keys), (target_keys, keys + ["Horizon"])):
            required = identifiers if frame is feature_keys else identifiers + [available]
            if not frame.columns.is_unique or set(frame.columns) != set(required) or frame.empty:
                raise DataValidationError(f"Expected a nonempty projection of {required}.")
            dates = frame["Date"]
            if (not pd.api.types.is_datetime64_any_dtype(dates) or dates.dt.tz is not None
                    or not dates.eq(dates.dt.normalize()).all() or frame[identifiers].isna().any().any()
                    or frame.duplicated(identifiers).any()):
                raise DataValidationError("Invalid or duplicate fold-planning keys.")
        if (not pd.api.types.is_integer_dtype(target_keys["Horizon"])
                or not pd.api.types.is_bool_dtype(target_keys[available])
                or target_keys[available].isna().any()):
            raise DataValidationError("Invalid Horizon or LabelAvailable projection.")
        if self.config.require_all_feature_symbols and set(feature_keys.Symbol) != set(target_keys.Symbol):
            raise DataValidationError("Feature and target symbol universes differ.")
        targets = target_keys.loc[target_keys.Horizon.isin(self.config.horizons)]
        feature_index = pd.MultiIndex.from_frame(feature_keys[keys])
        target_index = pd.MultiIndex.from_frame(targets[keys])
        matched = target_index.isin(feature_index)
        if self.config.require_complete_feature_coverage and (
            not matched.all() or not feature_index.isin(target_index).all()
        ):
            raise DataValidationError("Feature and target Date/Symbol coverage differs.")
        calendar = targets.loc[matched, ["Horizon", "Date", available]].groupby(
            ["Horizon", "Date"], as_index=False, sort=True, observed=True
        )[available].any()
        if set(calendar.Horizon) != set(self.config.horizons):
            raise DataValidationError("Configured horizons are absent from matched observations.")
        return self._plan(calendar, available, fingerprint(calendar))

    def _plan(self, frame: pd.DataFrame, label_available: str, data_fingerprint: str) -> ExpandingWindowSplitResult:
        plans: dict[int, WalkForwardPlan] = {}
        summaries: list[HorizonSplitSummary] = []
        for horizon in self.config.horizons:
            horizon_frame = frame.loc[
                frame["Horizon"] == horizon,
                ["Date", label_available],
            ]
            availability = horizon_frame.groupby(
                "Date",
                sort=True,
                observed=True,
            )[label_available].any()
            availability_values = availability.to_numpy(dtype=bool)
            if (~availability_values).any():
                first_unavailable = int((~availability_values).nonzero()[0][0])
                if availability_values[first_unavailable:].any():
                    raise DataValidationError(
                        f"Horizon {horizon} label availability must form a "
                        "contiguous market-session prefix."
                    )
            observed_dates = pd.DatetimeIndex(availability.index, name="Date")
            eligible_dates = pd.DatetimeIndex(
                availability.index[availability_values],
                name="Date",
            )
            if eligible_dates.empty:
                raise DataValidationError(
                    f"Horizon {horizon} has no sessions with available labels."
                )
            folds = self._build_folds(eligible_dates, horizon)
            if not folds:
                required = (
                    self.config.initial_train_years
                    + self.config.validation_years
                    + self.config.test_years
                )
                raise DataValidationError(
                    f"Horizon {horizon} does not contain enough history for a "
                    f"complete {required}-year initial fold."
                )
            plan = WalkForwardPlan(horizon=horizon, folds=folds)
            plans[horizon] = plan
            summaries.append(
                HorizonSplitSummary(
                    horizon=horizon,
                    observed_sessions=len(observed_dates),
                    eligible_sessions=len(eligible_dates),
                    excluded_unavailable_sessions=(
                        len(observed_dates) - len(eligible_dates)
                    ),
                    fold_count=len(folds),
                    start_date=pd.Timestamp(eligible_dates[0]),
                    end_date=pd.Timestamp(eligible_dates[-1]),
                )
            )

        plan_fingerprint = fingerprint(
            {
                horizon: plan.data_fingerprint
                for horizon, plan in plans.items()
            }
        )
        report = ExpandingWindowSplitReport(
            horizons=tuple(plans),
            summaries=tuple(summaries),
            total_folds=sum(len(plan.folds) for plan in plans.values()),
            data_fingerprint=data_fingerprint,
            plan_fingerprint=plan_fingerprint,
        )
        self.last_report = report
        return ExpandingWindowSplitResult(plans, report)

    def _build_folds(
        self,
        sessions: pd.DatetimeIndex,
        horizon: int,
    ) -> tuple[WalkForwardFold, ...]:
        folds: list[WalkForwardFold] = []
        first_date = pd.Timestamp(sessions[0])
        fold_number = 0
        while self.config.max_folds is None or fold_number < self.config.max_folds:
            train_boundary = first_date + pd.DateOffset(
                years=(
                    self.config.initial_train_years
                    + fold_number * self.config.step_years
                )
            )
            train_stop = int(sessions.searchsorted(train_boundary, side="left"))
            if train_stop <= 0 or train_stop >= len(sessions):
                break
            train_dates = sessions[:train_stop]

            validation_start = train_stop + self.config.embargo_sessions
            if validation_start >= len(sessions):
                break
            validation_start_date = pd.Timestamp(sessions[validation_start])
            validation_boundary = validation_start_date + pd.DateOffset(
                years=self.config.validation_years
            )
            validation_stop = int(
                sessions.searchsorted(validation_boundary, side="left")
            )
            if validation_stop <= validation_start or validation_stop >= len(sessions):
                break
            validation_dates = sessions[validation_start:validation_stop]

            test_start = validation_stop + self.config.embargo_sessions
            if test_start >= len(sessions):
                break
            test_start_date = pd.Timestamp(sessions[test_start])
            test_boundary = test_start_date + pd.DateOffset(
                years=self.config.test_years
            )
            test_stop = int(sessions.searchsorted(test_boundary, side="left"))
            complete_test = test_stop < len(sessions)
            if not complete_test and not self.config.allow_partial_final_test:
                break
            if not complete_test:
                test_stop = len(sessions)
            if test_stop <= test_start:
                break
            test_dates = sessions[test_start:test_stop]

            folds.append(
                WalkForwardFold(
                    fold_id=fold_number,
                    horizon=horizon,
                    train_dates=train_dates,
                    validation_dates=validation_dates,
                    test_dates=test_dates,
                    embargo_sessions=self.config.embargo_sessions,
                )
            )
            fold_number += 1
            if not complete_test:
                break
        return tuple(folds)
