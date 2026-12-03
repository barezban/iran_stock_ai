"""Compact equal-weight Top-K signal simulation and evaluation."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.models import ModelFamily
from src.models.predictions import (
    DATE_COLUMN,
    FOLD_COLUMN,
    HORIZON_COLUMN,
    PARTITION_COLUMN,
    SYMBOL_COLUMN,
)

from .alignment import AlignedPredictionLabels
from .configuration import EvaluationConfig, TopKSignalEvaluationConfig
from .contracts import (
    EvaluationKey,
    EvaluationMetricKey,
    EvaluationMetricSet,
    MetricDirection,
    MetricValue,
    PooledEvaluationKey,
)
from .metrics.common import (
    MetricComputation,
    daily_metric_groups,
    metric_value,
    select_top_k,
)
from .oof import OutOfFoldPredictionLabels


SignalOutcomeSemantics = Literal["holding_return", "maximum_return_proxy"]
SignalScoreObservations: TypeAlias = AlignedPredictionLabels | OutOfFoldPredictionLabels

REALIZED_RETURN_COLUMN = "RealizedReturn"
SIGNAL_IDENTITY_COLUMNS = (
    DATE_COLUMN,
    SYMBOL_COLUMN,
    HORIZON_COLUMN,
    FOLD_COLUMN,
    PARTITION_COLUMN,
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAXIMUM_RETURN_PROXY_PORTFOLIO_REASON = (
    "Undefined for maximum-return proxy outcomes because overlapping forward-label "
    "excursions are not realized holding-period returns."
)


@dataclass(frozen=True, slots=True)
class SignalOutcomeFrame:
    """Exact held-out outcomes aligned under explicit return semantics."""

    key: EvaluationMetricKey
    values: pd.DataFrame
    semantics: SignalOutcomeSemantics
    source_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, (EvaluationKey, PooledEvaluationKey)):
            raise TypeError("key must be an evaluation identity.")
        if self.semantics not in ("holding_return", "maximum_return_proxy"):
            raise ValueError("Outcome semantics are unsupported.")
        if not isinstance(self.source_fingerprint, str) or not _SHA256.fullmatch(
            self.source_fingerprint
        ):
            raise ValueError("source_fingerprint must be a lowercase SHA-256 value.")
        if not isinstance(self.values, pd.DataFrame) or self.values.empty:
            raise ValueError("values must be a non-empty DataFrame.")
        expected_columns = (*SIGNAL_IDENTITY_COLUMNS, REALIZED_RETURN_COLUMN)
        owned = self.values.copy(deep=True)
        owned.attrs = {}
        if (
            not owned.columns.is_unique
            or tuple(owned.columns) != expected_columns
            or not owned.index.equals(pd.RangeIndex(len(owned)))
        ):
            raise DataValidationError(
                "Signal outcome columns or index differ from the canonical schema."
            )
        _validate_signal_identity(owned, self.key)
        returns = _finite_return_vector(owned[REALIZED_RETURN_COLUMN])
        owned[REALIZED_RETURN_COLUMN] = returns
        object.__setattr__(self, "values", owned)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "semantics": self.semantics,
                    "source": self.source_fingerprint,
                    "values": fingerprint(owned),
                }
            ),
        )

    @classmethod
    def from_maximum_return_observations(
        cls,
        observations: SignalScoreObservations,
    ) -> SignalOutcomeFrame:
        """Build an explicitly non-tradable maximum-return proxy outcome."""
        from config.constants import TARGET_MAX_RETURN

        if not isinstance(
            observations,
            (AlignedPredictionLabels, OutOfFoldPredictionLabels),
        ):
            raise TypeError("observations must be aligned fold or pooled OOF values.")
        if observations.label_column != TARGET_MAX_RETURN:
            raise ArtifactContractError(
                "Maximum-return proxy outcomes require Target_MaxReturn labels."
            )
        values = observations.values.loc[:, SIGNAL_IDENTITY_COLUMNS].copy(deep=True)
        values[REALIZED_RETURN_COLUMN] = observations.values[
            observations.label_column
        ].to_numpy(dtype=np.float64)
        return cls(
            key=observations.key,
            values=values,
            semantics="maximum_return_proxy",
            source_fingerprint=observations.data_fingerprint,
        )


@dataclass(frozen=True, slots=True)
class TopKDailySignalOutcome:
    """One date's selected holdings and gross/net signal outcomes."""

    date: pd.Timestamp | str
    selected_symbols: tuple[str, ...]
    requested_k: int
    gross_return: float
    turnover: float
    transaction_cost: float
    net_return: float
    benchmark_return: float

    def __post_init__(self) -> None:
        date = _normalized_date(self.date)
        symbols = tuple(self.selected_symbols)
        if (
            not symbols
            or any(not isinstance(value, str) or not value for value in symbols)
            or len(set(symbols)) != len(symbols)
        ):
            raise ValueError("selected_symbols must be unique and non-blank.")
        requested = _positive_integer(self.requested_k, name="requested_k")
        if len(symbols) > requested:
            raise ValueError("Selected symbols cannot exceed requested_k.")
        gross = _return_value(self.gross_return, name="gross_return")
        benchmark = _return_value(
            self.benchmark_return,
            name="benchmark_return",
        )
        turnover = _unit_interval(self.turnover, name="turnover")
        cost = _unit_interval(self.transaction_cost, name="transaction_cost")
        net = _return_value(self.net_return, name="net_return")
        if not math.isclose(net, gross - cost, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("net_return differs from gross return minus cost.")
        object.__setattr__(self, "date", date)
        object.__setattr__(self, "selected_symbols", symbols)
        object.__setattr__(self, "requested_k", requested)
        object.__setattr__(self, "gross_return", gross)
        object.__setattr__(self, "turnover", turnover)
        object.__setattr__(self, "transaction_cost", cost)
        object.__setattr__(self, "net_return", net)
        object.__setattr__(self, "benchmark_return", benchmark)

    @property
    def effective_k(self) -> int:
        return len(self.selected_symbols)

    @property
    def active_return(self) -> float:
        return self.net_return - self.benchmark_return


@dataclass(frozen=True, slots=True)
class TopKSignalSimulation:
    """Chronological daily outcomes for one K and one forecast horizon."""

    requested_k: int
    horizon: int
    semantics: SignalOutcomeSemantics
    source_rows: int
    daily: tuple[TopKDailySignalOutcome, ...]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        requested = _positive_integer(self.requested_k, name="requested_k")
        horizon = _positive_integer(self.horizon, name="horizon")
        rows = _positive_integer(self.source_rows, name="source_rows")
        if self.semantics not in ("holding_return", "maximum_return_proxy"):
            raise ValueError("Simulation outcome semantics are unsupported.")
        daily = tuple(self.daily)
        if not daily or any(
            not isinstance(value, TopKDailySignalOutcome) for value in daily
        ):
            raise ValueError("daily must contain TopKDailySignalOutcome values.")
        dates = tuple(value.date for value in daily)
        if dates != tuple(sorted(set(dates))):
            raise ValueError("Daily signal outcomes must use unique increasing dates.")
        if any(value.requested_k != requested for value in daily):
            raise ValueError("Daily signal outcomes disagree on requested_k.")
        if sum(value.effective_k for value in daily) > rows:
            raise ValueError("Selected rows cannot exceed source-row coverage.")
        object.__setattr__(self, "requested_k", requested)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "source_rows", rows)
        object.__setattr__(self, "daily", daily)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "k": requested,
                    "horizon": horizon,
                    "semantics": self.semantics,
                    "source_rows": rows,
                    "daily": tuple(
                        (
                            value.date,
                            value.selected_symbols,
                            value.gross_return,
                            value.turnover,
                            value.transaction_cost,
                            value.net_return,
                            value.benchmark_return,
                        )
                        for value in daily
                    ),
                }
            ),
        )

    @property
    def dates(self) -> int:
        return len(self.daily)


@dataclass(frozen=True, slots=True)
class TopKSignalEvaluationResult:
    """Canonical metrics and immutable simulations for every configured K."""

    metrics: EvaluationMetricSet
    simulations: Mapping[int, TopKSignalSimulation]
    semantics: SignalOutcomeSemantics
    outcome_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, EvaluationMetricSet):
            raise TypeError("metrics must be EvaluationMetricSet.")
        values = dict(self.simulations)
        if not values or any(
            not isinstance(key, int)
            or isinstance(key, bool)
            or not isinstance(value, TopKSignalSimulation)
            or key != value.requested_k
            for key, value in values.items()
        ):
            raise ValueError("simulations must map each K to its simulation.")
        if self.semantics not in ("holding_return", "maximum_return_proxy"):
            raise ValueError("Evaluation outcome semantics are unsupported.")
        if any(value.semantics != self.semantics for value in values.values()):
            raise ValueError("Simulations disagree on outcome semantics.")
        if any(value.source_rows != self.metrics.rows for value in values.values()):
            raise ValueError("Simulation and metric row coverage differ.")
        if not isinstance(self.outcome_fingerprint, str) or not _SHA256.fullmatch(
            self.outcome_fingerprint
        ):
            raise ValueError("outcome_fingerprint must be a SHA-256 value.")
        ordered = dict(sorted(values.items()))
        object.__setattr__(self, "simulations", MappingProxyType(ordered))
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "metrics": self.metrics.data_fingerprint,
                    "simulations": tuple(
                        (key, value.data_fingerprint) for key, value in ordered.items()
                    ),
                    "semantics": self.semantics,
                    "outcomes": self.outcome_fingerprint,
                }
            ),
        )


def simulate_top_k_signal(
    frame: pd.DataFrame,
    *,
    score_column: str,
    return_column: str,
    k: int,
    horizon: int,
    semantics: SignalOutcomeSemantics,
    transaction_cost_bps: float = 0.0,
    charge_initial_turnover: bool = True,
) -> TopKSignalSimulation:
    """Simulate daily equal-weight Top-K selection with one-way turnover costs."""
    if not isinstance(score_column, str) or not score_column.strip():
        raise TypeError("score_column must be a non-blank string.")
    if not isinstance(return_column, str) or not return_column.strip():
        raise TypeError("return_column must be a non-blank string.")
    requested = _positive_integer(k, name="k")
    forecast_horizon = _positive_integer(horizon, name="horizon")
    if semantics not in ("holding_return", "maximum_return_proxy"):
        raise ValueError("semantics are unsupported.")
    if not isinstance(charge_initial_turnover, bool):
        raise TypeError("charge_initial_turnover must be boolean.")
    cost_rate = _transaction_cost_rate(transaction_cost_bps)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError("Signal simulation requires a non-empty DataFrame.")
    if not frame.columns.is_unique or any(
        name not in frame
        for name in (DATE_COLUMN, SYMBOL_COLUMN, score_column, return_column)
    ):
        raise DataValidationError("Signal simulation columns are incomplete.")
    scores = _finite_vector(frame[score_column], name="scores")
    returns = _finite_return_vector(frame[return_column])
    groups = daily_metric_groups(frame, minimum_group_size=1)
    previous_weights: dict[str, float] | None = None
    daily: list[TopKDailySignalOutcome] = []
    for group in groups.groups:
        positions = group.positions
        selection = select_top_k(scores[positions], requested, group.symbols)
        selected_symbols = tuple(
            group.symbols[position] for position in selection.positions
        )
        weight = 1.0 / selection.effective_k
        current_weights = {symbol: weight for symbol in selected_symbols}
        if previous_weights is None:
            turnover = 1.0 if charge_initial_turnover else 0.0
        else:
            union = set(previous_weights).union(current_weights)
            turnover = 0.5 * sum(
                abs(
                    current_weights.get(symbol, 0.0) - previous_weights.get(symbol, 0.0)
                )
                for symbol in union
            )
        gross = float(returns[positions][selection.positions].mean())
        benchmark = float(returns[positions].mean())
        transaction_cost = turnover * cost_rate
        net = gross - transaction_cost
        if net <= -1.0:
            raise DataValidationError(
                "Transaction costs make a simulated net return less than or equal "
                "to -100%."
            )
        daily.append(
            TopKDailySignalOutcome(
                date=group.date,
                selected_symbols=selected_symbols,
                requested_k=requested,
                gross_return=gross,
                turnover=turnover,
                transaction_cost=transaction_cost,
                net_return=net,
                benchmark_return=benchmark,
            )
        )
        previous_weights = current_weights
    return TopKSignalSimulation(
        requested_k=requested,
        horizon=forecast_horizon,
        semantics=semantics,
        source_rows=len(frame),
        daily=tuple(daily),
    )


class TopKSignalEvaluator:
    """Evaluate Top-K score selections under explicit outcome semantics."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")

    def evaluate(
        self,
        score_observations: SignalScoreObservations,
        outcomes: SignalOutcomeFrame | SignalScoreObservations | None = None,
        *,
        score_column: str | None = None,
    ) -> TopKSignalEvaluationResult:
        """Run every configured K without mixing observation identities."""
        self._validate_score_observations(score_observations)
        outcome_frame = self._resolve_outcomes(score_observations, outcomes)
        frame = score_observations.values
        identity = frame.loc[:, SIGNAL_IDENTITY_COLUMNS]
        if not identity.equals(outcome_frame.values.loc[:, SIGNAL_IDENTITY_COLUMNS]):
            raise DataValidationError(
                "Score and realized-return observations do not align exactly."
            )
        if score_column is not None and (
            not isinstance(score_column, str) or not score_column.strip()
        ):
            raise TypeError("score_column must be a non-blank string when supplied.")
        selected_score = score_column or _default_score_column(score_observations)
        if selected_score not in score_observations.prediction_columns:
            raise ArtifactContractError(
                "score_column is absent from the model prediction schema."
            )
        config = self.config.top_k_signal
        dates = int(frame[DATE_COLUMN].nunique())
        if dates < max(self.config.minimum_dates, config.minimum_dates):
            raise DataValidationError(
                "Top-K signal evaluation has insufficient trading dates."
            )
        horizon = _observation_horizon(score_observations)
        simulation_frame = identity.copy(deep=True)
        simulation_frame["_Score"] = frame[selected_score].to_numpy(dtype=np.float64)
        simulation_frame[REALIZED_RETURN_COLUMN] = outcome_frame.values[
            REALIZED_RETURN_COLUMN
        ].to_numpy(dtype=np.float64)
        simulations = {
            k: simulate_top_k_signal(
                simulation_frame,
                score_column="_Score",
                return_column=REALIZED_RETURN_COLUMN,
                k=k,
                horizon=horizon,
                semantics=outcome_frame.semantics,
                transaction_cost_bps=config.transaction_cost_bps,
                charge_initial_turnover=config.charge_initial_turnover,
            )
            for k in config.k_values
        }
        metrics: dict[str, MetricValue] = {}
        for k, simulation in simulations.items():
            self._simulation_metrics(metrics, simulation, config)
        metric_set = EvaluationMetricSet(
            key=score_observations.key,
            metrics=metrics,
            rows=len(frame),
            dates=dates,
            start_date=frame[DATE_COLUMN].min(),
            end_date=frame[DATE_COLUMN].max(),
            observation_fingerprint=fingerprint(
                {
                    "scores": score_observations.data_fingerprint,
                    "outcomes": outcome_frame.data_fingerprint,
                    "score_column": selected_score,
                }
            ),
        )
        return TopKSignalEvaluationResult(
            metrics=metric_set,
            simulations=simulations,
            semantics=outcome_frame.semantics,
            outcome_fingerprint=outcome_frame.data_fingerprint,
        )

    @staticmethod
    def _simulation_metrics(
        metrics: dict[str, MetricValue],
        simulation: TopKSignalSimulation,
        config: TopKSignalEvaluationConfig,
    ) -> None:
        daily = simulation.daily
        gross = np.array([value.gross_return for value in daily], dtype=np.float64)
        net = np.array([value.net_return for value in daily], dtype=np.float64)
        benchmark = np.array(
            [value.benchmark_return for value in daily],
            dtype=np.float64,
        )
        active = net - benchmark
        turnover = np.array([value.turnover for value in daily], dtype=np.float64)
        costs = np.array(
            [value.transaction_cost for value in daily],
            dtype=np.float64,
        )
        prefix = f"top_{simulation.requested_k}_{simulation.semantics}"
        observations = simulation.dates
        defined = (
            ("mean_gross", float(gross.mean()), MetricDirection.MAXIMIZE),
            ("mean_net", float(net.mean()), MetricDirection.MAXIMIZE),
            ("mean_turnover", float(turnover.mean()), MetricDirection.MINIMIZE),
            ("mean_transaction_cost", float(costs.mean()), MetricDirection.MINIMIZE),
            (
                "positive_outcome_rate",
                float(np.mean(net > 0.0)),
                MetricDirection.MAXIMIZE,
            ),
            ("benchmark_mean", float(benchmark.mean()), MetricDirection.DIAGNOSTIC),
        )
        for suffix, value, direction in defined:
            name = f"{prefix}_{suffix}"
            metrics[name] = _defined_metric(
                name,
                value,
                direction,
                observations,
            )

        portfolio_metrics = (
            ("cumulative_net", MetricDirection.MAXIMIZE),
            ("maximum_drawdown", MetricDirection.MINIMIZE),
            ("annualized_sharpe", MetricDirection.MAXIMIZE),
            ("annualized_information_ratio", MetricDirection.MAXIMIZE),
        )
        if simulation.semantics == "maximum_return_proxy":
            unavailable = MetricComputation(
                None,
                _MAXIMUM_RETURN_PROXY_PORTFOLIO_REASON,
            )
            for suffix, direction in portfolio_metrics:
                name = f"{prefix}_{suffix}"
                metrics[name] = metric_value(
                    name,
                    direction,
                    unavailable,
                    observations=observations,
                )
            return

        annualization = math.sqrt(config.annual_trading_periods / simulation.horizon)
        cumulative = _cumulative_return(net)
        drawdown = MetricComputation(_maximum_drawdown(net))
        sharpe = _annualized_ratio(
            net,
            annualization,
            undefined_reason=(
                "Annualized Sharpe is undefined for fewer than two dates or "
                "zero net-return variability."
            ),
        )
        information_ratio = _annualized_ratio(
            active,
            annualization,
            undefined_reason=(
                "Information Ratio is undefined for fewer than two dates or "
                "zero active-return variability."
            ),
        )
        for suffix, computation, direction in (
            ("cumulative_net", cumulative, MetricDirection.MAXIMIZE),
            ("maximum_drawdown", drawdown, MetricDirection.MINIMIZE),
            ("annualized_sharpe", sharpe, MetricDirection.MAXIMIZE),
            (
                "annualized_information_ratio",
                information_ratio,
                MetricDirection.MAXIMIZE,
            ),
        ):
            name = f"{prefix}_{suffix}"
            metrics[name] = metric_value(
                name,
                direction,
                computation,
                observations=observations,
            )

    @staticmethod
    def _resolve_outcomes(
        scores: SignalScoreObservations,
        outcomes: SignalOutcomeFrame | SignalScoreObservations | None,
    ) -> SignalOutcomeFrame:
        if outcomes is None:
            return SignalOutcomeFrame.from_maximum_return_observations(scores)
        if isinstance(outcomes, SignalOutcomeFrame):
            resolved = outcomes
        elif isinstance(
            outcomes,
            (AlignedPredictionLabels, OutOfFoldPredictionLabels),
        ):
            if outcomes.target_reference != scores.target_reference:
                raise ArtifactContractError(
                    "Score and outcome observations use different target artifacts."
                )
            if outcomes.target_config != scores.target_config:
                raise ArtifactContractError(
                    "Score and outcome observations use different target policies."
                )
            resolved = SignalOutcomeFrame.from_maximum_return_observations(outcomes)
        else:
            raise TypeError(
                "outcomes must be SignalOutcomeFrame or maximum-return observations."
            )
        if not _compatible_evaluation_identity(scores.key, resolved.key):
            raise ArtifactContractError(
                "Score and outcome evaluation identities are incompatible."
            )
        return resolved

    @staticmethod
    def _validate_score_observations(
        observations: SignalScoreObservations,
    ) -> None:
        if not isinstance(
            observations,
            (AlignedPredictionLabels, OutOfFoldPredictionLabels),
        ):
            raise TypeError(
                "score_observations must be aligned fold or pooled OOF values."
            )


def _default_score_column(observations: SignalScoreObservations) -> str:
    family = (
        observations.key.model_key.family
        if isinstance(observations.key, EvaluationKey)
        else observations.key.family
    )
    if family is ModelFamily.QUANTILE:
        return "Q50"
    if family is ModelFamily.CLASSIFICATION:
        return "CalibratedProbability"
    return "RankingScore"


def _compatible_evaluation_identity(
    score_key: EvaluationMetricKey,
    outcome_key: EvaluationMetricKey,
) -> bool:
    if isinstance(score_key, EvaluationKey) != isinstance(outcome_key, EvaluationKey):
        return False
    if isinstance(score_key, EvaluationKey) and isinstance(outcome_key, EvaluationKey):
        return (
            score_key.model_key.horizon == outcome_key.model_key.horizon
            and score_key.model_key.fold_id == outcome_key.model_key.fold_id
            and score_key.partition is outcome_key.partition
        )
    if isinstance(score_key, PooledEvaluationKey) and isinstance(
        outcome_key,
        PooledEvaluationKey,
    ):
        return (
            score_key.horizon == outcome_key.horizon
            and score_key.fold_ids == outcome_key.fold_ids
            and score_key.partition is outcome_key.partition
        )
    return False


def _observation_horizon(observations: SignalScoreObservations) -> int:
    return (
        observations.key.model_key.horizon
        if isinstance(observations.key, EvaluationKey)
        else observations.key.horizon
    )


def _validate_signal_identity(
    frame: pd.DataFrame,
    key: EvaluationMetricKey,
) -> None:
    dates = frame[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise DataValidationError("Signal outcome dates are invalid.")
    raw_symbols = frame[SYMBOL_COLUMN]
    if raw_symbols.isna().any() or any(
        not isinstance(value, str) for value in raw_symbols.tolist()
    ):
        raise DataValidationError("Signal outcome symbols must be strings.")
    symbols = raw_symbols.astype("string")
    if symbols.str.strip().eq("").any() or not symbols.eq(symbols.str.strip()).all():
        raise DataValidationError("Signal outcome symbols are invalid.")
    for column, minimum in ((HORIZON_COLUMN, 1), (FOLD_COLUMN, 0)):
        values = frame[column]
        if (
            not pd.api.types.is_integer_dtype(values.dtype)
            or values.isna().any()
            or (values < minimum).any()
        ):
            raise DataValidationError(
                f"Signal outcome {column} values must be integers of at least {minimum}."
            )
    partitions = frame[PARTITION_COLUMN]
    if partitions.isna().any() or any(
        not isinstance(value, str) or not value.strip() for value in partitions.tolist()
    ):
        raise DataValidationError("Signal outcome partitions are invalid.")
    identity = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
    if frame.duplicated(identity).any():
        raise DataValidationError("Signal outcome identities must be unique.")
    ordered = frame.sort_values(
        [*identity, FOLD_COLUMN],
        kind="stable",
        ignore_index=True,
    )
    if not frame.loc[:, (*identity, FOLD_COLUMN)].equals(
        ordered.loc[:, (*identity, FOLD_COLUMN)]
    ):
        raise DataValidationError("Signal outcomes require canonical ordering.")
    if isinstance(key, EvaluationKey):
        expected = (
            (HORIZON_COLUMN, key.model_key.horizon),
            (FOLD_COLUMN, key.model_key.fold_id),
            (PARTITION_COLUMN, key.partition.value),
        )
    else:
        expected = (
            (HORIZON_COLUMN, key.horizon),
            (PARTITION_COLUMN, key.partition.value),
        )
        if set(int(value) for value in frame[FOLD_COLUMN].unique()) != set(
            key.fold_ids
        ):
            raise DataValidationError("Signal outcome folds differ from their key.")
    if any(not frame[column].eq(value).all() for column, value in expected):
        raise DataValidationError("Signal outcome rows differ from their identity.")


def _annualized_ratio(
    values: np.ndarray,
    annualization: float,
    *,
    undefined_reason: str,
) -> MetricComputation:
    if len(values) < 2:
        return MetricComputation(None, undefined_reason)
    standard_deviation = float(np.std(values, ddof=1))
    if standard_deviation == 0.0:
        return MetricComputation(None, undefined_reason)
    return MetricComputation(
        float(np.mean(values) / standard_deviation * annualization)
    )


def _cumulative_return(returns: np.ndarray) -> MetricComputation:
    log_growth = float(np.log1p(returns).sum(dtype=np.float64))
    if log_growth > math.log(np.finfo(np.float64).max):
        return MetricComputation(
            None,
            "Cumulative return exceeds the finite float64 reporting range.",
        )
    return MetricComputation(float(np.expm1(log_growth)))


def _maximum_drawdown(returns: np.ndarray) -> float:
    log_equity = np.concatenate(
        ([0.0], np.cumsum(np.log1p(returns), dtype=np.float64))
    )
    log_peaks = np.maximum.accumulate(log_equity)
    return float(np.max(-np.expm1(log_equity - log_peaks)))


def _finite_vector(values: object, *, name: str) -> np.ndarray:
    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must be numeric.") from error
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise DataValidationError(f"{name} must be a non-empty finite vector.")
    return np.array(vector, dtype=np.float64, copy=True)


def _finite_return_vector(values: object) -> np.ndarray:
    returns = _finite_vector(values, name="realized returns")
    if (returns <= -1.0).any():
        raise DataValidationError("Realized returns must be greater than -100%.")
    return returns


def _transaction_cost_rate(value: float) -> float:
    try:
        bps = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError("transaction_cost_bps must be numeric.") from error
    if not math.isfinite(bps) or not 0.0 <= bps <= 10_000.0:
        raise ValueError("transaction_cost_bps must lie in [0, 10000].")
    return bps / 10_000.0


def _return_value(value: float, *, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric.") from error
    if not math.isfinite(normalized) or normalized <= -1.0:
        raise ValueError(f"{name} must be finite and greater than -1.")
    return normalized


def _unit_interval(value: float, *, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric.") from error
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1].")
    return normalized


def _positive_integer(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _normalized_date(value: pd.Timestamp | str) -> pd.Timestamp:
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError("date must be valid.") from error
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError("date must be normalized and timezone-naive.")
    return date


def _defined_metric(
    name: str,
    value: float,
    direction: MetricDirection,
    observations: int,
) -> MetricValue:
    return MetricValue(
        name=name,
        value=float(value),
        direction=direction,
        observations=observations,
    )


__all__ = [
    "REALIZED_RETURN_COLUMN",
    "SIGNAL_IDENTITY_COLUMNS",
    "SignalOutcomeFrame",
    "SignalOutcomeSemantics",
    "TopKDailySignalOutcome",
    "TopKSignalEvaluationResult",
    "TopKSignalEvaluator",
    "TopKSignalSimulation",
    "simulate_top_k_signal",
]
