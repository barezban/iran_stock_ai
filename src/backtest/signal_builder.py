"""Causal Stage-B candidate and Stage-A risk-filter signal construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN, OPEN, SYMBOL_COLUMN
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.models.predictions import (
    FOLD_COLUMN,
    HORIZON_COLUMN,
    PARTITION_COLUMN,
)
from src.targets import TargetConfig
from src.targets import TargetNameSchema

from .configuration import BacktestConfig, SignalPolicyConfig
from .contracts import BacktestKey
from .market_data import BacktestMarketPanel, IS_LISTED, IS_OBSERVED
from .signal_reader import (
    SIGNAL_IDENTITY_COLUMNS,
    BacktestSignalPanel,
    signal_prediction_columns,
)


EXPECTED_RETURN = "ExpectedReturn"
UPSIDE_POTENTIAL = "UpsidePotential"
DOWNSIDE_RISK = "DownsideRisk"
FORECAST_UNCERTAINTY = "ForecastUncertainty"
SKEWNESS_PROXY = "SkewnessProxy"
FORECAST_SCORE = "ForecastScore"
FORECAST_COMPLETE = "ForecastComplete"
PASS_RETURN_PROBABILITY = "PassReturnProbability"
PASS_DRAWDOWN_SAFETY = "PassDrawdownSafety"
PASS_PESSIMISTIC_RETURN = "PassPessimisticReturn"
PASS_QUANTILE_WIDTH = "PassQuantileWidth"
PASS_TIME_TO_PEAK = "PassTimeToPeak"
PASS_RISK_FILTERS = "PassRiskFilters"
SELECTED = "Selected"
SELECTION_RANK = "SelectionRank"

SIGNAL_DERIVED_COLUMNS = (
    EXPECTED_RETURN,
    UPSIDE_POTENTIAL,
    DOWNSIDE_RISK,
    FORECAST_UNCERTAINTY,
    SKEWNESS_PROXY,
    FORECAST_SCORE,
    FORECAST_COMPLETE,
    PASS_RETURN_PROBABILITY,
    PASS_DRAWDOWN_SAFETY,
    PASS_PESSIMISTIC_RETURN,
    PASS_QUANTILE_WIDTH,
    PASS_TIME_TO_PEAK,
    PASS_RISK_FILTERS,
    SELECTED,
    SELECTION_RANK,
)

ORDER_ID = "OrderId"
SIGNAL_DATE = "SignalDate"
CREATED_AFTER_CLOSE = "CreatedAfterClose"
EARLIEST_EXECUTION_DATE = "EarliestExecutionDate"
COHORT_ID = "CohortId"
SIDE = "Side"
ENTRY_POLICY = "EntryPolicy"
ENTRY_PRICE_COLUMN = "EntryPriceColumn"
STAGE_B_RANK = "StageBRank"
ORDER_STATUS = "OrderStatus"

ORDER_INTENT_COLUMNS = (
    ORDER_ID,
    SIGNAL_DATE,
    CREATED_AFTER_CLOSE,
    EARLIEST_EXECUTION_DATE,
    SYMBOL_COLUMN,
    HORIZON_COLUMN,
    FOLD_COLUMN,
    PARTITION_COLUMN,
    COHORT_ID,
    SIDE,
    ENTRY_POLICY,
    ENTRY_PRICE_COLUMN,
    STAGE_B_RANK,
    SELECTION_RANK,
    "RankingScore",
    FORECAST_SCORE,
    ORDER_STATUS,
)


@dataclass(frozen=True, slots=True)
class DailySignalSummary:
    """Candidate, filter, and order counts for one after-close decision date."""

    signal_date: pd.Timestamp | str
    fold_id: int
    universe_rows: int
    candidate_rows: int
    passed_rows: int
    selected_rows: int
    order_rows: int
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        date = _normalized_date(self.signal_date, "signal_date")
        if (
            not isinstance(self.fold_id, int)
            or isinstance(self.fold_id, bool)
            or self.fold_id < 0
        ):
            raise ValueError("fold_id must be a non-negative integer.")
        counts = {
            name: getattr(self, name)
            for name in (
                "universe_rows",
                "candidate_rows",
                "passed_rows",
                "selected_rows",
                "order_rows",
            )
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        ):
            raise ValueError("Daily signal counts must be non-negative integers.")
        if not (
            self.universe_rows >= self.candidate_rows >= self.passed_rows
            and self.passed_rows >= self.selected_rows == self.order_rows
        ):
            raise ValueError("Daily signal counts do not reconcile.")
        object.__setattr__(self, "signal_date", date)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint({"date": date, "fold": self.fold_id, "counts": counts}),
        )


@dataclass(frozen=True, slots=True)
class SignalBuildReport:
    """DataFrame-free audit of candidate filtering and order-intent creation."""

    key: BacktestKey
    daily: tuple[DailySignalSummary, ...]
    input_signal_fingerprint: str
    input_market_fingerprint: str
    configuration_fingerprint: str
    candidates_fingerprint: str
    orders_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        daily = tuple(self.daily)
        if not daily or any(
            not isinstance(value, DailySignalSummary) for value in daily
        ):
            raise ValueError("daily cannot be empty.")
        daily = tuple(sorted(daily, key=lambda value: value.signal_date))
        identities = tuple((value.signal_date, value.fold_id) for value in daily)
        if len(identities) != len(set(identities)):
            raise ValueError("daily cannot repeat a date/fold identity.")
        digests = {
            name: _sha256(getattr(self, name), name)
            for name in (
                "input_signal_fingerprint",
                "input_market_fingerprint",
                "configuration_fingerprint",
                "candidates_fingerprint",
                "orders_fingerprint",
            )
        }
        object.__setattr__(self, "daily", daily)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "daily": tuple(value.data_fingerprint for value in daily),
                    **digests,
                }
            ),
        )

    @property
    def candidate_rows(self) -> int:
        return sum(value.candidate_rows for value in self.daily)

    @property
    def selected_rows(self) -> int:
        return sum(value.selected_rows for value in self.daily)

    @property
    def order_rows(self) -> int:
        return sum(value.order_rows for value in self.daily)


@dataclass(frozen=True, slots=True)
class SignalBuildResult:
    """Auditable Top-K candidates and causally scheduled buy order intents."""

    key: BacktestKey
    candidates: pd.DataFrame
    orders: pd.DataFrame
    target_config: TargetConfig
    config: BacktestConfig
    report: SignalBuildReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        if (
            not isinstance(self.report, SignalBuildReport)
            or self.report.key != self.key
        ):
            raise ValueError("report differs from the signal-build key.")
        if (
            configuration_fingerprint(self.config)
            != self.report.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Signal result configuration differs from its report."
            )
        candidates = _validated_candidates(
            self.candidates,
            self.target_config,
            self.key.horizon,
            self.config.signal,
        )
        orders = _validated_orders(self.orders, self.config)
        if (
            fingerprint(candidates) != self.report.candidates_fingerprint
            or fingerprint(orders) != self.report.orders_fingerprint
            or len(candidates) != self.report.candidate_rows
            or len(orders) != self.report.order_rows
        ):
            raise DataValidationError("Signal outputs differ from the build report.")
        selected = candidates.loc[candidates[SELECTED]]
        selected_orders = selected.loc[
            :,
            (
                DATE_COLUMN,
                SYMBOL_COLUMN,
                HORIZON_COLUMN,
                FOLD_COLUMN,
                PARTITION_COLUMN,
                "Rank",
                SELECTION_RANK,
                "RankingScore",
                FORECAST_SCORE,
            ),
        ].rename(columns={DATE_COLUMN: SIGNAL_DATE, "Rank": STAGE_B_RANK})
        selected_orders[SIGNAL_DATE] = pd.to_datetime(selected_orders[SIGNAL_DATE])
        selected_orders[SYMBOL_COLUMN] = selected_orders[SYMBOL_COLUMN].astype(str)
        selected_orders[PARTITION_COLUMN] = selected_orders[PARTITION_COLUMN].astype(
            str
        )
        for name in (
            HORIZON_COLUMN,
            FOLD_COLUMN,
            STAGE_B_RANK,
            SELECTION_RANK,
        ):
            selected_orders[name] = selected_orders[name].astype("int64")
        for name in ("RankingScore", FORECAST_SCORE):
            selected_orders[name] = selected_orders[name].astype("float64")
        order_values = orders.loc[:, tuple(selected_orders.columns)]
        if not selected_orders.reset_index(drop=True).equals(
            order_values.reset_index(drop=True)
        ):
            raise DataValidationError(
                "Every selected signal must emit one semantically matching order intent."
            )
        _validate_daily_report(candidates, orders, self.report.daily)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "orders", orders)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "target_config": configuration_fingerprint(self.target_config),
                    "config": configuration_fingerprint(self.config),
                    "report": self.report.data_fingerprint,
                    "candidates": self.report.candidates_fingerprint,
                    "orders": self.report.orders_fingerprint,
                }
            ),
        )


class SignalBuilder:
    """Build Top-10 candidates, risk-filtered Top-3, and next-open intents."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")

    def build(
        self,
        signals: BacktestSignalPanel,
        market: BacktestMarketPanel,
    ) -> SignalBuildResult:
        """Select signals using information available after each signal close."""
        self._validate_inputs(signals, market)
        source = signals.values.copy(deep=True)
        self._validate_market_coverage(source, market)
        self._validate_stage_b_order(source)
        candidates = source.loc[
            source["Rank"].le(self.config.signal.candidate_count)
        ].copy()
        candidates = candidates.sort_values(
            [DATE_COLUMN, "Rank", SYMBOL_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        self._add_forecast_values(candidates)
        self._add_filter_decisions(candidates, signals.target_config)
        candidates[SELECTED] = False
        candidates[SELECTION_RANK] = pd.Series(
            pd.NA,
            index=candidates.index,
            dtype="Int64",
        )
        daily: list[DailySignalSummary] = []
        order_rows: list[dict[str, object]] = []
        source_counts = source.groupby(
            [DATE_COLUMN, FOLD_COLUMN], sort=True, observed=True
        ).size()
        for (signal_date, fold_id), group in candidates.groupby(
            [DATE_COLUMN, FOLD_COLUMN], sort=True, observed=True
        ):
            eligible = group.loc[group[PASS_RISK_FILTERS]].sort_values(
                ["Rank", SYMBOL_COLUMN],
                kind="stable",
            )
            selected_indices = eligible.index[: self.config.signal.selection_count]
            candidates.loc[selected_indices, SELECTED] = True
            candidates.loc[selected_indices, SELECTION_RANK] = np.arange(
                1,
                len(selected_indices) + 1,
                dtype=np.int64,
            )
            execution_date = self._execution_date(market, pd.Timestamp(signal_date))
            selected = candidates.loc[selected_indices].sort_values(SELECTION_RANK)
            order_rows.extend(
                self._order_row(
                    row,
                    execution_date,
                    signals.data_fingerprint,
                )
                for _, row in selected.iterrows()
            )
            daily.append(
                DailySignalSummary(
                    signal_date=pd.Timestamp(signal_date),
                    fold_id=int(fold_id),
                    universe_rows=int(source_counts.loc[(signal_date, fold_id)]),
                    candidate_rows=len(group),
                    passed_rows=len(eligible),
                    selected_rows=len(selected_indices),
                    order_rows=len(selected_indices),
                )
            )
        candidates = candidates.loc[
            :,
            candidate_columns(signals.target_config, signals.key.horizon),
        ]
        orders = pd.DataFrame(order_rows, columns=ORDER_INTENT_COLUMNS)
        orders = _normalize_order_dtypes(orders)
        candidates = _validated_candidates(
            candidates,
            signals.target_config,
            signals.key.horizon,
            self.config.signal,
        )
        orders = _validated_orders(orders, self.config)
        report = SignalBuildReport(
            key=signals.key,
            daily=tuple(daily),
            input_signal_fingerprint=signals.data_fingerprint,
            input_market_fingerprint=market.data_fingerprint,
            configuration_fingerprint=configuration_fingerprint(self.config),
            candidates_fingerprint=fingerprint(candidates),
            orders_fingerprint=fingerprint(orders),
        )
        return SignalBuildResult(
            key=signals.key,
            candidates=candidates,
            orders=orders,
            target_config=signals.target_config,
            config=self.config,
            report=report,
        )

    def _validate_inputs(
        self,
        signals: BacktestSignalPanel,
        market: BacktestMarketPanel,
    ) -> None:
        if not isinstance(signals, BacktestSignalPanel):
            raise TypeError("signals must be BacktestSignalPanel.")
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        if signals.key != market.key:
            raise ArtifactContractError("Signal and market backtest keys differ.")
        key = signals.key
        if (
            key.horizon not in self.config.horizons
            or key.partition is not self.config.partition
            or key.strategy_name != self.config.strategy_name
        ):
            raise ArtifactContractError(
                "Signal key differs from the configured backtest slice."
            )
        target = signals.target_config
        if (
            target.entry_lag != self.config.execution.entry_lag
            or target.entry_price_column != self.config.execution.entry_price_column
        ):
            raise ArtifactContractError(
                "Target entry semantics differ from backtest execution policy."
            )

    @staticmethod
    def _validate_market_coverage(
        source: pd.DataFrame,
        market: BacktestMarketPanel,
    ) -> None:
        market_identity = market.values.loc[
            :,
            (DATE_COLUMN, SYMBOL_COLUMN, IS_OBSERVED, IS_LISTED),
        ]
        merged = source.loc[:, (DATE_COLUMN, SYMBOL_COLUMN)].merge(
            market_identity,
            on=(DATE_COLUMN, SYMBOL_COLUMN),
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if not merged["_merge"].eq("both").all():
            raise DataValidationError(
                "Signal observations are absent from the market calendar panel."
            )
        if not merged[IS_OBSERVED].all() or not merged[IS_LISTED].all():
            raise DataValidationError(
                "Signals require an observed, listed source candle at signal close."
            )

    @staticmethod
    def _validate_stage_b_order(source: pd.DataFrame) -> None:
        for date, group in source.groupby(DATE_COLUMN, sort=False):
            ranked = group.sort_values("Rank", kind="stable")
            scores = ranked["RankingScore"].to_numpy(dtype=np.float64)
            if (np.diff(scores) > 0.0).any():
                raise DataValidationError(
                    f"Stage-B Rank conflicts with RankingScore on {date}."
                )

    def _add_forecast_values(self, frame: pd.DataFrame) -> None:
        q10 = frame["MaximumReturn_Q10"].to_numpy(dtype=np.float64)
        q50 = frame["MaximumReturn_Q50"].to_numpy(dtype=np.float64)
        q90 = frame["MaximumReturn_Q90"].to_numpy(dtype=np.float64)
        frame[EXPECTED_RETURN] = q50
        frame[UPSIDE_POTENTIAL] = q90 - q50
        frame[DOWNSIDE_RISK] = q50 - q10
        frame[FORECAST_UNCERTAINTY] = q90 - q10
        frame[SKEWNESS_PROXY] = (q90 - q50) - (q50 - q10)
        frame[FORECAST_SCORE] = q50 / (
            frame[FORECAST_UNCERTAINTY].to_numpy(dtype=np.float64)
            + self.config.signal.forecast_score_epsilon
        )

    def _add_filter_decisions(
        self,
        frame: pd.DataFrame,
        target_config: TargetConfig,
    ) -> None:
        prediction_columns = signal_prediction_columns(
            target_config,
            int(frame[HORIZON_COLUMN].iloc[0]),
        )
        numeric = frame.loc[
            :,
            tuple(
                name
                for name in prediction_columns
                if not name.endswith("_QuantileProjected")
            ),
        ].to_numpy(dtype=np.float64)
        frame[FORECAST_COMPLETE] = np.isfinite(numeric).all(axis=1)
        policy = self.config.signal
        frame[PASS_RETURN_PROBABILITY] = frame[
            "ReturnThreshold_CalibratedProbability"
        ].ge(policy.minimum_return_probability)
        frame[PASS_DRAWDOWN_SAFETY] = frame["DrawdownSafety_CalibratedProbability"].ge(
            policy.minimum_drawdown_safety_probability
        )
        frame[PASS_PESSIMISTIC_RETURN] = (
            True
            if policy.minimum_pessimistic_return is None
            else frame["MaximumReturn_Q10"].ge(policy.minimum_pessimistic_return)
        )
        frame[PASS_QUANTILE_WIDTH] = (
            True
            if policy.maximum_quantile_width is None
            else frame[FORECAST_UNCERTAINTY].le(policy.maximum_quantile_width)
        )
        target_columns = TargetNameSchema(target_config).for_horizon(
            int(frame[HORIZON_COLUMN].iloc[0])
        )
        filter_columns = [
            PASS_RETURN_PROBABILITY,
            PASS_DRAWDOWN_SAFETY,
            PASS_PESSIMISTIC_RETURN,
            PASS_QUANTILE_WIDTH,
        ]
        if "Target_TimeToPeak" in target_columns.quantile_regression:
            frame[PASS_TIME_TO_PEAK] = (
                True
                if policy.maximum_median_time_to_peak is None
                else frame["TimeToPeak_Q50"].le(
                    policy.maximum_median_time_to_peak
                )
            )
            filter_columns.append(PASS_TIME_TO_PEAK)
        elif policy.maximum_median_time_to_peak is not None:
            raise ArtifactContractError(
                "maximum_median_time_to_peak is unavailable for target schema "
                f"{target_config.schema_version!r}."
            )
        decision = frame.loc[:, filter_columns].all(axis=1)
        if policy.require_complete_forecasts:
            decision &= frame[FORECAST_COMPLETE]
        frame[PASS_RISK_FILTERS] = decision

    def _execution_date(
        self,
        market: BacktestMarketPanel,
        signal_date: pd.Timestamp,
    ) -> pd.Timestamp:
        try:
            return market.calendar.offset(
                signal_date,
                self.config.execution.entry_lag,
            )
        except (KeyError, IndexError) as error:
            raise DataValidationError(
                f"Signal date {signal_date.date()} has no configured next-open session."
            ) from error

    def _order_row(
        self,
        row: pd.Series,
        execution_date: pd.Timestamp,
        signal_fingerprint: str,
    ) -> dict[str, object]:
        signal_date = pd.Timestamp(row[DATE_COLUMN])
        symbol = str(row[SYMBOL_COLUMN])
        fold_id = int(row[FOLD_COLUMN])
        cohort = (
            f"{self.config.strategy_name}:h{int(row[HORIZON_COLUMN])}:"
            f"{signal_date.date().isoformat()}:f{fold_id}"
        )
        identity = (
            f"{signal_fingerprint}|{self.config.strategy_name}|"
            f"{row[HORIZON_COLUMN]}|{fold_id}|"
            f"{signal_date.isoformat()}|{symbol}|{int(row[SELECTION_RANK])}"
        )
        return {
            ORDER_ID: sha256(identity.encode("utf-8")).hexdigest(),
            SIGNAL_DATE: signal_date,
            CREATED_AFTER_CLOSE: True,
            EARLIEST_EXECUTION_DATE: execution_date,
            SYMBOL_COLUMN: symbol,
            HORIZON_COLUMN: int(row[HORIZON_COLUMN]),
            FOLD_COLUMN: fold_id,
            PARTITION_COLUMN: str(row[PARTITION_COLUMN]),
            COHORT_ID: cohort,
            SIDE: "buy",
            ENTRY_POLICY: self.config.execution.entry_policy,
            ENTRY_PRICE_COLUMN: OPEN,
            STAGE_B_RANK: int(row["Rank"]),
            SELECTION_RANK: int(row[SELECTION_RANK]),
            "RankingScore": float(row["RankingScore"]),
            FORECAST_SCORE: float(row[FORECAST_SCORE]),
            ORDER_STATUS: "pending",
        }


def candidate_columns(
    target_config: TargetConfig,
    horizon: int,
) -> tuple[str, ...]:
    """Return the canonical auditable Top-K candidate schema."""
    return (
        *SIGNAL_IDENTITY_COLUMNS,
        *signal_prediction_columns(target_config, horizon),
        *signal_derived_columns(target_config, horizon),
    )


def signal_derived_columns(
    target_config: TargetConfig,
    horizon: int,
) -> tuple[str, ...]:
    """Return derived candidate columns valid for the target schema.

    Schema v3 removes the time-to-peak forecast and therefore also removes its
    candidate decision flag.  The legacy constant remains available for v1/v2
    consumers, while new schemas receive only fields that can be computed from
    their persisted signal panel.
    """
    columns = TargetNameSchema(target_config).for_horizon(horizon)
    values = list(SIGNAL_DERIVED_COLUMNS)
    if "Target_TimeToPeak" not in columns.quantile_regression:
        values.remove(PASS_TIME_TO_PEAK)
    return tuple(values)


def _validated_candidates(
    value: pd.DataFrame,
    target_config: TargetConfig,
    horizon: int,
    policy: SignalPolicyConfig,
) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame) or value.empty:
        raise ValueError("candidates must be a non-empty DataFrame.")
    frame = value.copy(deep=True)
    frame.attrs = {}
    expected = candidate_columns(target_config, horizon)
    if (
        not frame.columns.is_unique
        or tuple(frame.columns) != expected
        or not frame.index.equals(pd.RangeIndex(len(frame)))
    ):
        raise DataValidationError("Candidate table differs from its canonical schema.")
    ordered = frame.sort_values(
        [DATE_COLUMN, "Rank", SYMBOL_COLUMN],
        kind="stable",
        ignore_index=True,
    )
    if not frame.loc[:, (DATE_COLUMN, SYMBOL_COLUMN)].equals(
        ordered.loc[:, (DATE_COLUMN, SYMBOL_COLUMN)]
    ):
        raise DataValidationError("Candidates are not canonically ordered.")
    flag_columns = [
        FORECAST_COMPLETE,
        PASS_RETURN_PROBABILITY,
        PASS_DRAWDOWN_SAFETY,
        PASS_PESSIMISTIC_RETURN,
        PASS_QUANTILE_WIDTH,
        PASS_RISK_FILTERS,
        SELECTED,
    ]
    if PASS_TIME_TO_PEAK in frame:
        flag_columns.insert(5, PASS_TIME_TO_PEAK)
    if any(not pd.api.types.is_bool_dtype(frame[name].dtype) for name in flag_columns):
        raise DataValidationError("Candidate decision flags must be boolean.")
    if (frame[SELECTED] & ~frame[PASS_RISK_FILTERS]).any():
        raise DataValidationError("Selected candidates must pass all risk filters.")
    if not frame[SELECTED].eq(frame[SELECTION_RANK].notna()).all():
        raise DataValidationError("SelectionRank differs from Selected.")
    if not pd.api.types.is_integer_dtype(frame[SELECTION_RANK].dtype):
        raise DataValidationError("SelectionRank must use nullable integer dtype.")
    _validate_candidate_semantics(frame, target_config, horizon, policy)
    derived = frame.loc[:, _derived_numeric_columns()].to_numpy(dtype=np.float64)
    if not np.isfinite(derived).all():
        raise DataValidationError("Derived forecast values must be finite.")
    if (frame[FORECAST_UNCERTAINTY] < 0.0).any():
        raise DataValidationError("Forecast uncertainty cannot be negative.")
    return frame


def _validate_candidate_semantics(
    frame: pd.DataFrame,
    target_config: TargetConfig,
    horizon: int,
    policy: SignalPolicyConfig,
) -> None:
    q10 = frame["MaximumReturn_Q10"].to_numpy(dtype=np.float64)
    q50 = frame["MaximumReturn_Q50"].to_numpy(dtype=np.float64)
    q90 = frame["MaximumReturn_Q90"].to_numpy(dtype=np.float64)
    uncertainty = q90 - q10
    expected_values = {
        EXPECTED_RETURN: q50,
        UPSIDE_POTENTIAL: q90 - q50,
        DOWNSIDE_RISK: q50 - q10,
        FORECAST_UNCERTAINTY: uncertainty,
        SKEWNESS_PROXY: (q90 - q50) - (q50 - q10),
        FORECAST_SCORE: q50 / (uncertainty + policy.forecast_score_epsilon),
    }
    for name, expected in expected_values.items():
        observed = frame[name].to_numpy(dtype=np.float64)
        if not np.allclose(observed, expected, rtol=1e-12, atol=1e-12):
            raise DataValidationError(f"Derived candidate field {name!r} is invalid.")

    prediction_columns = signal_prediction_columns(target_config, horizon)
    prediction_numeric = frame.loc[
        :,
        tuple(
            name
            for name in prediction_columns
            if not name.endswith("_QuantileProjected")
        ),
    ].to_numpy(dtype=np.float64)
    complete = np.isfinite(prediction_numeric).all(axis=1)
    expected_flags: dict[str, np.ndarray] = {
        FORECAST_COMPLETE: complete,
        PASS_RETURN_PROBABILITY: frame[
            "ReturnThreshold_CalibratedProbability"
        ].to_numpy(dtype=np.float64)
        >= policy.minimum_return_probability,
        PASS_DRAWDOWN_SAFETY: frame["DrawdownSafety_CalibratedProbability"].to_numpy(
            dtype=np.float64
        )
        >= policy.minimum_drawdown_safety_probability,
        PASS_PESSIMISTIC_RETURN: (
            np.ones(len(frame), dtype=bool)
            if policy.minimum_pessimistic_return is None
            else q10 >= policy.minimum_pessimistic_return
        ),
        PASS_QUANTILE_WIDTH: (
            np.ones(len(frame), dtype=bool)
            if policy.maximum_quantile_width is None
            else uncertainty <= policy.maximum_quantile_width
        ),
    }
    if PASS_TIME_TO_PEAK in frame:
        expected_flags[PASS_TIME_TO_PEAK] = (
            np.ones(len(frame), dtype=bool)
            if policy.maximum_median_time_to_peak is None
            else frame["TimeToPeak_Q50"].to_numpy(dtype=np.float64)
            <= policy.maximum_median_time_to_peak
        )
    for name, expected in expected_flags.items():
        if not np.array_equal(frame[name].to_numpy(dtype=bool), expected):
            raise DataValidationError(f"Candidate filter field {name!r} is invalid.")

    filter_names = [
        PASS_RETURN_PROBABILITY,
        PASS_DRAWDOWN_SAFETY,
        PASS_PESSIMISTIC_RETURN,
        PASS_QUANTILE_WIDTH,
    ]
    if PASS_TIME_TO_PEAK in frame:
        filter_names.append(PASS_TIME_TO_PEAK)
    combined = np.logical_and.reduce(tuple(expected_flags[name] for name in filter_names))
    if policy.require_complete_forecasts:
        combined &= complete
    if not np.array_equal(frame[PASS_RISK_FILTERS].to_numpy(dtype=bool), combined):
        raise DataValidationError("PassRiskFilters is inconsistent with policy.")

    expected_selected = pd.Series(False, index=frame.index, dtype=bool)
    expected_rank = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    for _, group in frame.groupby(DATE_COLUMN, sort=False):
        ranks = group["Rank"].to_numpy(dtype=np.int64)
        if not np.array_equal(ranks, np.arange(1, len(group) + 1, dtype=np.int64)):
            raise DataValidationError("Candidate Stage-B ranks must start at one.")
        if len(group) > policy.candidate_count:
            raise DataValidationError("Candidate count exceeds configured Top-K.")
        eligible = group.loc[group[PASS_RISK_FILTERS]].sort_values(
            ["Rank", SYMBOL_COLUMN], kind="stable"
        )
        indices = eligible.index[: policy.selection_count]
        expected_selected.loc[indices] = True
        expected_rank.loc[indices] = np.arange(1, len(indices) + 1, dtype=np.int64)
    if not frame[SELECTED].equals(expected_selected) or not frame[
        SELECTION_RANK
    ].equals(expected_rank):
        raise DataValidationError(
            "Selected and SelectionRank differ from configured Top-N policy."
        )


def _derived_numeric_columns() -> tuple[str, ...]:
    return (
        EXPECTED_RETURN,
        UPSIDE_POTENTIAL,
        DOWNSIDE_RISK,
        FORECAST_UNCERTAINTY,
        SKEWNESS_PROXY,
        FORECAST_SCORE,
    )


def _validate_daily_report(
    candidates: pd.DataFrame,
    orders: pd.DataFrame,
    daily: tuple[DailySignalSummary, ...],
) -> None:
    summaries = {(value.signal_date, value.fold_id): value for value in daily}
    candidate_groups = candidates.groupby(
        [DATE_COLUMN, FOLD_COLUMN], sort=False, observed=True
    )
    if set(summaries) != set(candidate_groups.groups):
        raise DataValidationError("Daily report coverage differs from candidates.")
    order_counts = (
        orders.groupby([SIGNAL_DATE, FOLD_COLUMN], observed=True).size().to_dict()
        if not orders.empty
        else {}
    )
    for identity, group in candidate_groups:
        summary = summaries[(pd.Timestamp(identity[0]), int(identity[1]))]
        observed = (
            len(group),
            int(group[PASS_RISK_FILTERS].sum()),
            int(group[SELECTED].sum()),
            int(order_counts.get(identity, 0)),
        )
        expected = (
            summary.candidate_rows,
            summary.passed_rows,
            summary.selected_rows,
            summary.order_rows,
        )
        if observed != expected:
            raise DataValidationError("Daily signal counts differ from output tables.")


def _normalize_order_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy(deep=True)
    normalized[SIGNAL_DATE] = pd.to_datetime(normalized[SIGNAL_DATE])
    normalized[EARLIEST_EXECUTION_DATE] = pd.to_datetime(
        normalized[EARLIEST_EXECUTION_DATE]
    )
    normalized[CREATED_AFTER_CLOSE] = normalized[CREATED_AFTER_CLOSE].astype(bool)
    for name in (HORIZON_COLUMN, FOLD_COLUMN, STAGE_B_RANK, SELECTION_RANK):
        normalized[name] = normalized[name].astype("int64")
    for name in ("RankingScore", FORECAST_SCORE):
        normalized[name] = normalized[name].astype("float64")
    return normalized


def _validated_orders(
    value: pd.DataFrame,
    config: BacktestConfig,
) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError("orders must be a DataFrame.")
    frame = value.copy(deep=True)
    frame.attrs = {}
    if (
        not frame.columns.is_unique
        or tuple(frame.columns) != ORDER_INTENT_COLUMNS
        or not frame.index.equals(pd.RangeIndex(len(frame)))
    ):
        raise DataValidationError("Order intents differ from the canonical schema.")
    if frame.empty:
        return frame
    if frame[ORDER_ID].duplicated().any():
        raise DataValidationError("OrderId values must be unique SHA-256 identities.")
    for value in frame[ORDER_ID]:
        try:
            _sha256(value, ORDER_ID)
        except ValueError as error:
            raise DataValidationError(
                "OrderId values must be unique SHA-256 identities."
            ) from error
    for name in (SIGNAL_DATE, EARLIEST_EXECUTION_DATE):
        dates = frame[name]
        if (
            not pd.api.types.is_datetime64_any_dtype(dates.dtype)
            or dates.isna().any()
            or getattr(dates.dt, "tz", None) is not None
            or not dates.eq(dates.dt.normalize()).all()
        ):
            raise DataValidationError(f"{name} values are invalid.")
    if not frame[EARLIEST_EXECUTION_DATE].gt(frame[SIGNAL_DATE]).all():
        raise DataValidationError("Orders must be scheduled after signal close.")
    if not frame[CREATED_AFTER_CLOSE].eq(True).all():
        raise DataValidationError("Orders must be created after signal close.")
    if (
        not frame[SIDE].eq("buy").all()
        or not frame[ENTRY_POLICY].eq(config.execution.entry_policy).all()
        or not frame[ENTRY_PRICE_COLUMN].eq(config.execution.entry_price_column).all()
        or not frame[ORDER_STATUS].eq("pending").all()
    ):
        raise DataValidationError("Order intent semantics are unsupported.")
    ordered = frame.sort_values(
        [SIGNAL_DATE, SELECTION_RANK, SYMBOL_COLUMN],
        kind="stable",
        ignore_index=True,
    )
    if not frame.loc[:, (ORDER_ID,)].equals(ordered.loc[:, (ORDER_ID,)]):
        raise DataValidationError("Order intents are not canonically ordered.")
    numeric = frame.loc[:, ("RankingScore", FORECAST_SCORE)].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise DataValidationError("Order scores must be finite.")
    return frame


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        normalized = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if (
        pd.isna(normalized)
        or normalized.tz is not None
        or normalized != normalized.normalize()
    ):
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return normalized


def _sha256(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


__all__ = [
    "CREATED_AFTER_CLOSE",
    "DOWNSIDE_RISK",
    "EARLIEST_EXECUTION_DATE",
    "EXPECTED_RETURN",
    "FORECAST_COMPLETE",
    "FORECAST_SCORE",
    "FORECAST_UNCERTAINTY",
    "ORDER_INTENT_COLUMNS",
    "PASS_DRAWDOWN_SAFETY",
    "PASS_PESSIMISTIC_RETURN",
    "PASS_QUANTILE_WIDTH",
    "PASS_RETURN_PROBABILITY",
    "PASS_RISK_FILTERS",
    "PASS_TIME_TO_PEAK",
    "SELECTED",
    "SELECTION_RANK",
    "SIGNAL_DERIVED_COLUMNS",
    "signal_derived_columns",
    "SKEWNESS_PROXY",
    "UPSIDE_POTENTIAL",
    "DailySignalSummary",
    "SignalBuildReport",
    "SignalBuildResult",
    "SignalBuilder",
    "candidate_columns",
]
