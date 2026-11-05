"""Held-out temporal, regime, sector, and daily cross-sectional diagnostics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol, TypeAlias

import numpy as np
import pandas as pd

from config.constants import TARGET_MAX_RETURN
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.features.cross_sectional_artifact import CrossSectionalArtifactReader
from src.models import ModelFamily
from src.models.predictions import DATE_COLUMN, SYMBOL_COLUMN
from src.models.quantile import quantile_label

from .alignment import AlignedPredictionLabels
from .configuration import EvaluationConfig
from .contracts import (
    EvaluationKey,
    EvaluationMetricKey,
    MetricDirection,
    MetricValue,
    PooledEvaluationKey,
)
from .metrics.classification import binary_log_loss, brier_score
from .metrics.common import (
    MetricComputation,
    daily_metric_groups,
    macro_average,
    metric_value,
    ndcg_at_k,
    select_top_k,
    spearman_correlation,
)
from .metrics.quantile import pinball_loss
from .oof import OutOfFoldPredictionLabels


DiagnosticObservations: TypeAlias = AlignedPredictionLabels | OutOfFoldPredictionLabels


class _ContextPartition(Protocol):
    dataframe: pd.DataFrame


class _ContextReader(Protocol):
    def iter_partitions(
        self,
        reference: ArtifactReference,
        *,
        columns: tuple[str, ...] | None = None,
    ) -> Iterable[_ContextPartition]: ...


class DiagnosticDimension(StrEnum):
    """Supported diagnostic aggregation axes."""

    TEMPORAL = "temporal"
    REGIME = "regime"
    SECTOR = "sector"
    CROSS_SECTIONAL = "cross_sectional"


@dataclass(frozen=True, slots=True)
class DiagnosticContextFrame:
    """Point-in-time regime and optional sector labels for Date/Symbol rows."""

    values: pd.DataFrame
    regime_column: str | None
    source_reference: ArtifactReference
    sector_column: str | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        regime = self.regime_column
        if regime is not None:
            regime = _nonblank(regime, "regime_column")
        sector = self.sector_column
        if sector is not None:
            if not isinstance(sector, str) or not sector.strip():
                raise ValueError("sector_column must be a non-blank string or None.")
            sector = sector.strip()
            if sector == regime:
                raise ValueError("sector_column must differ from regime_column.")
        if (
            not isinstance(self.source_reference, ArtifactReference)
            or self.source_reference.stage is not ArtifactStage.FEATURES
        ):
            raise ArtifactContractError(
                "source_reference must identify a point-in-time feature artifact."
            )
        expected = (DATE_COLUMN, SYMBOL_COLUMN)
        if regime is not None:
            expected = (*expected, regime)
        if sector is not None:
            expected = (*expected, sector)
        if not isinstance(self.values, pd.DataFrame) or self.values.empty:
            raise ValueError("values must be a non-empty DataFrame.")
        frame = self.values.copy(deep=True)
        frame.attrs = {}
        if (
            tuple(frame.columns) != expected
            or not frame.columns.is_unique
            or not frame.index.equals(pd.RangeIndex(len(frame)))
        ):
            raise DataValidationError(
                "Diagnostic context schema or index is not canonical."
            )
        _validate_dates_and_symbols(frame)
        if frame.duplicated([DATE_COLUMN, SYMBOL_COLUMN]).any():
            raise DataValidationError("Diagnostic context identities must be unique.")
        ordered = frame.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True
        )
        if not frame.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]].equals(
            ordered.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]]
        ):
            raise DataValidationError("Diagnostic context must use canonical ordering.")
        if regime is not None:
            frame[regime] = _validated_categories(frame[regime], "regime")
        if sector is not None:
            frame[sector] = _validated_categories(frame[sector], "sector")
        object.__setattr__(self, "values", frame)
        object.__setattr__(self, "regime_column", regime)
        object.__setattr__(self, "sector_column", sector)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "source": self.source_reference.artifact_id,
                    "regime_column": regime,
                    "sector_column": sector,
                    "values": fingerprint(frame),
                }
            ),
        )


class DiagnosticContextLoader:
    """Project diagnostic context from the canonical feature artifact."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        reader: _ContextReader | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.reader = reader or CrossSectionalArtifactReader(paths)
        if not callable(getattr(self.reader, "iter_partitions", None)):
            raise TypeError("reader must provide iter_partitions().")

    def load(
        self,
        reference: ArtifactReference,
        *,
        regime_column: str | None,
        sector_column: str | None = None,
    ) -> DiagnosticContextFrame:
        """Read only point-in-time diagnostic columns from an explicit generation."""
        if not isinstance(reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        if reference.stage is not ArtifactStage.FEATURES:
            raise ArtifactContractError(
                "Diagnostic context must come from a feature artifact."
            )
        if regime_column is not None:
            regime_column = _nonblank(regime_column, "regime_column")
        if sector_column is not None:
            sector_column = _nonblank(sector_column, "sector_column")
            if sector_column == regime_column:
                raise ValueError("sector_column must differ from regime_column.")
        columns = (DATE_COLUMN, SYMBOL_COLUMN)
        if regime_column is not None:
            columns = (*columns, regime_column)
        if sector_column is not None:
            columns = (*columns, sector_column)
        try:
            parts = tuple(self.reader.iter_partitions(reference, columns=columns))
        except TypeError as error:
            raise ArtifactContractError(
                "Diagnostic context reader returned non-iterable partitions."
            ) from error
        if not parts or any(
            not isinstance(getattr(value, "dataframe", None), pd.DataFrame)
            for value in parts
        ):
            raise ArtifactContractError(
                "Diagnostic context artifact contains no valid partitions."
            )
        frame = pd.concat(
            [value.dataframe for value in parts],
            ignore_index=True,
            copy=False,
        ).sort_values([DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True)
        return DiagnosticContextFrame(
            values=frame,
            regime_column=regime_column,
            sector_column=sector_column,
            source_reference=reference,
        )


@dataclass(frozen=True, slots=True)
class ExcludedDiagnosticSlice:
    """A small slice omitted under the declared diagnostics policy."""

    dimension: DiagnosticDimension
    label: str
    rows: int
    dates: int
    reason: str

    def __post_init__(self) -> None:
        try:
            dimension = DiagnosticDimension(self.dimension)
        except (TypeError, ValueError) as error:
            raise ValueError("dimension is unsupported.") from error
        label = _nonblank(self.label, "label")
        reason = _nonblank(self.reason, "reason")
        for name in ("rows", "dates"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.dates > self.rows:
            raise ValueError("dates cannot exceed rows.")
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "reason", reason)


@dataclass(frozen=True, slots=True)
class DiagnosticSlice:
    """Metrics for one eligible temporal, regime, sector, or market slice."""

    dimension: DiagnosticDimension
    label: str
    metrics: Mapping[str, MetricValue]
    rows: int
    dates: int
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    observation_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        try:
            dimension = DiagnosticDimension(self.dimension)
        except (TypeError, ValueError) as error:
            raise ValueError("dimension is unsupported.") from error
        label = _nonblank(self.label, "label")
        values = dict(self.metrics)
        if not values or any(
            not isinstance(name, str)
            or not isinstance(value, MetricValue)
            or name != value.name
            for name, value in values.items()
        ):
            raise ValueError("metrics must map canonical names to MetricValue values.")
        rows = _positive_integer(self.rows, "rows")
        dates = _positive_integer(self.dates, "dates")
        if dates > rows or any(value.observations > rows for value in values.values()):
            raise ValueError("Diagnostic metric coverage exceeds its slice.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot follow end_date.")
        if not _is_sha256(self.observation_fingerprint):
            raise ValueError("observation_fingerprint must be SHA-256.")
        ordered = dict(sorted(values.items()))
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "metrics", MappingProxyType(ordered))
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "dimension": dimension.value,
                    "label": label,
                    "rows": rows,
                    "dates": dates,
                    "start": start,
                    "end": end,
                    "observations": self.observation_fingerprint,
                    "metrics": tuple(
                        (
                            name,
                            value.value,
                            value.direction.value,
                            value.observations,
                            value.groups,
                            value.undefined_reason,
                        )
                        for name, value in ordered.items()
                    ),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationDiagnosticsResult:
    """Complete diagnostics for one fold or collision-free OOF observation table."""

    key: EvaluationMetricKey
    temporal: tuple[DiagnosticSlice, ...]
    regimes: tuple[DiagnosticSlice, ...]
    cross_sectional: DiagnosticSlice
    sectors: tuple[DiagnosticSlice, ...] = ()
    excluded: tuple[ExcludedDiagnosticSlice, ...] = ()
    context_fingerprint: str = ""
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, (EvaluationKey, PooledEvaluationKey)):
            raise TypeError("key must be an evaluation identity.")
        temporal = tuple(self.temporal)
        regimes = tuple(self.regimes)
        sectors = tuple(self.sectors)
        excluded = tuple(self.excluded)
        groups = (
            (temporal, DiagnosticDimension.TEMPORAL),
            (regimes, DiagnosticDimension.REGIME),
            (sectors, DiagnosticDimension.SECTOR),
        )
        if not temporal:
            raise ValueError("Temporal diagnostics cannot be empty.")
        if not regimes and not any(
            value.dimension is DiagnosticDimension.REGIME
            and value.label == "disabled_by_configuration" for value in excluded
        ):
            raise ValueError("Empty regime diagnostics require an explicit omission record.")
        for values, dimension in groups:
            if any(
                not isinstance(value, DiagnosticSlice)
                or value.dimension is not dimension
                for value in values
            ) or len({value.label for value in values}) != len(values):
                raise ValueError(f"{dimension.value} diagnostic slices are invalid.")
        if (
            not isinstance(self.cross_sectional, DiagnosticSlice)
            or self.cross_sectional.dimension is not DiagnosticDimension.CROSS_SECTIONAL
        ):
            raise ValueError("cross_sectional diagnostic is invalid.")
        if any(not isinstance(value, ExcludedDiagnosticSlice) for value in excluded):
            raise TypeError("excluded contains invalid diagnostics.")
        if not _is_sha256(self.context_fingerprint):
            raise ValueError("context_fingerprint must be SHA-256.")
        object.__setattr__(self, "temporal", temporal)
        object.__setattr__(self, "regimes", regimes)
        object.__setattr__(self, "sectors", sectors)
        object.__setattr__(self, "excluded", excluded)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "context": self.context_fingerprint,
                    "temporal": tuple(value.data_fingerprint for value in temporal),
                    "regimes": tuple(value.data_fingerprint for value in regimes),
                    "sectors": tuple(value.data_fingerprint for value in sectors),
                    "cross_sectional": self.cross_sectional.data_fingerprint,
                    "excluded": tuple(
                        (
                            value.dimension.value,
                            value.label,
                            value.rows,
                            value.dates,
                            value.reason,
                        )
                        for value in excluded
                    ),
                }
            ),
        )


class EvaluationDiagnosticsEvaluator:
    """Calculate leakage-neutral diagnostics from held-out predictions and context."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be EvaluationConfig.")

    def evaluate(
        self,
        observations: DiagnosticObservations,
        context: DiagnosticContextFrame,
    ) -> EvaluationDiagnosticsResult:
        """Align point-in-time context and aggregate held-out diagnostic slices."""
        self._validate_observations(observations)
        if not isinstance(context, DiagnosticContextFrame):
            raise TypeError("context must be DiagnosticContextFrame.")
        policy = self.config.diagnostics
        expected_regime = policy.regime_column if policy.include_regime_slices else None
        if context.regime_column != expected_regime:
            raise ArtifactContractError(
                "Context regime column differs from diagnostics configuration."
            )
        if (
            context.sector_column is not None
            and context.sector_column != policy.sector_column
        ):
            raise ArtifactContractError(
                "Context sector column differs from diagnostics configuration."
            )
        frame = self._aligned_frame(observations, context)
        excluded: list[ExcludedDiagnosticSlice] = []
        temporal = self._grouped_slices(
            observations,
            frame,
            DiagnosticDimension.TEMPORAL,
            _temporal_labels(frame[DATE_COLUMN], policy.temporal_frequency),
            excluded,
        )
        regimes: tuple[DiagnosticSlice, ...] = ()
        if policy.include_regime_slices:
            regimes = self._grouped_slices(
                observations, frame, DiagnosticDimension.REGIME,
                frame[context.regime_column], excluded,
            )
        for dimension, enabled in (
            (DiagnosticDimension.REGIME, policy.include_regime_slices),
            (DiagnosticDimension.SECTOR, policy.include_sector_slices),
        ):
            if not enabled:
                excluded.append(ExcludedDiagnosticSlice(
                    dimension, "disabled_by_configuration", len(frame),
                    int(frame[DATE_COLUMN].nunique()),
                    f"{dimension.value.title()} breakdown omitted by explicit evaluation configuration; "
                    "no robustness evidence for this dimension was computed.",
                ))
        sectors: tuple[DiagnosticSlice, ...] = ()
        if policy.include_sector_slices and context.sector_column is not None:
            sectors = self._grouped_slices(
                observations,
                frame,
                DiagnosticDimension.SECTOR,
                frame[context.sector_column],
                excluded,
            )
        cross_sectional = self._slice(
            observations,
            frame,
            DiagnosticDimension.CROSS_SECTIONAL,
            "all_dates",
        )
        return EvaluationDiagnosticsResult(
            key=observations.key,
            temporal=temporal,
            regimes=regimes,
            sectors=sectors,
            cross_sectional=cross_sectional,
            excluded=tuple(excluded),
            context_fingerprint=context.data_fingerprint,
        )

    def _grouped_slices(
        self,
        observations: DiagnosticObservations,
        frame: pd.DataFrame,
        dimension: DiagnosticDimension,
        labels: pd.Series,
        excluded: list[ExcludedDiagnosticSlice],
    ) -> tuple[DiagnosticSlice, ...]:
        values: list[DiagnosticSlice] = []
        policy = self.config.diagnostics
        for label in sorted(labels.unique().tolist()):
            subset = frame.loc[labels.eq(label)].reset_index(drop=True)
            dates = int(subset[DATE_COLUMN].nunique())
            if (
                len(subset) < policy.minimum_slice_rows
                or dates < policy.minimum_slice_dates
            ):
                excluded.append(
                    ExcludedDiagnosticSlice(
                        dimension,
                        str(label),
                        len(subset),
                        dates,
                        "Slice is below configured row/date coverage.",
                    )
                )
                continue
            values.append(self._slice(observations, subset, dimension, str(label)))
        if not values:
            raise DataValidationError(
                f"No eligible {dimension.value} diagnostic slice remains."
            )
        return tuple(values)

    def _slice(
        self,
        observations: DiagnosticObservations,
        frame: pd.DataFrame,
        dimension: DiagnosticDimension,
        label: str,
    ) -> DiagnosticSlice:
        metrics = self._family_metrics(observations, frame)
        metrics.update(self._cross_sectional_metrics(observations, frame))
        return DiagnosticSlice(
            dimension=dimension,
            label=label,
            metrics=metrics,
            rows=len(frame),
            dates=int(frame[DATE_COLUMN].nunique()),
            start_date=frame[DATE_COLUMN].min(),
            end_date=frame[DATE_COLUMN].max(),
            observation_fingerprint=fingerprint(frame),
        )

    def _family_metrics(
        self,
        observations: DiagnosticObservations,
        frame: pd.DataFrame,
    ) -> dict[str, MetricValue]:
        family = _observation_family(observations)
        observed = frame[observations.label_column].to_numpy(dtype=np.float64)
        rows = len(frame)
        if family is ModelFamily.QUANTILE:
            levels = _observation_quantiles(observations)
            labels = tuple(quantile_label(value) for value in levels)
            predicted = frame.loc[:, labels].to_numpy(dtype=np.float64)
            median = predicted[:, levels.index(0.5)]
            error = median - observed
            lower_index = levels.index(self.config.quantile.coverage_interval[0])
            upper_index = levels.index(self.config.quantile.coverage_interval[1])
            metrics = {
                "median_mae": _defined_metric(
                    "median_mae", np.mean(np.abs(error)), MetricDirection.MINIMIZE, rows
                ),
                "median_rmse": _defined_metric(
                    "median_rmse",
                    math.sqrt(float(np.mean(np.square(error)))),
                    MetricDirection.MINIMIZE,
                    rows,
                ),
                "median_bias": _defined_metric(
                    "median_bias", np.mean(error), MetricDirection.DIAGNOSTIC, rows
                ),
                "central_interval_coverage": _defined_metric(
                    "central_interval_coverage",
                    np.mean(
                        (observed >= predicted[:, lower_index])
                        & (observed <= predicted[:, upper_index])
                    ),
                    MetricDirection.DIAGNOSTIC,
                    rows,
                ),
                "mean_quantile_uncertainty": _defined_metric(
                    "mean_quantile_uncertainty",
                    np.mean(predicted[:, upper_index] - predicted[:, lower_index]),
                    MetricDirection.DIAGNOSTIC,
                    rows,
                ),
                "projection_rate": _defined_metric(
                    "projection_rate",
                    frame["QuantileProjected"].mean(),
                    MetricDirection.MINIMIZE,
                    rows,
                ),
            }
            losses = [
                pinball_loss(observed, predicted[:, index], level)
                for index, level in enumerate(levels)
            ]
            metrics["mean_pinball_loss"] = _defined_metric(
                "mean_pinball_loss",
                np.mean(losses),
                MetricDirection.MINIMIZE,
                rows,
            )
            return metrics
        if family is ModelFamily.CLASSIFICATION:
            probability = frame["CalibratedProbability"].to_numpy(dtype=np.float64)
            raw = frame["RawProbability"].to_numpy(dtype=np.float64)
            return {
                "calibrated_brier_score": _defined_metric(
                    "calibrated_brier_score",
                    brier_score(observed, probability),
                    MetricDirection.MINIMIZE,
                    rows,
                ),
                "calibrated_log_loss": _defined_metric(
                    "calibrated_log_loss",
                    binary_log_loss(
                        observed,
                        probability,
                        epsilon=self.config.classification.probability_epsilon,
                    ),
                    MetricDirection.MINIMIZE,
                    rows,
                ),
                "raw_brier_score": _defined_metric(
                    "raw_brier_score",
                    brier_score(observed, raw),
                    MetricDirection.MINIMIZE,
                    rows,
                ),
                "observed_positive_rate": _defined_metric(
                    "observed_positive_rate",
                    np.mean(observed),
                    MetricDirection.DIAGNOSTIC,
                    rows,
                ),
                "mean_calibrated_probability": _defined_metric(
                    "mean_calibrated_probability",
                    np.mean(probability),
                    MetricDirection.DIAGNOSTIC,
                    rows,
                ),
                "absolute_probability_bias": _defined_metric(
                    "absolute_probability_bias",
                    abs(float(np.mean(probability) - np.mean(observed))),
                    MetricDirection.MINIMIZE,
                    rows,
                ),
            }
        return {
            "mean_relevance_grade": _defined_metric(
                "mean_relevance_grade",
                np.mean(observed),
                MetricDirection.DIAGNOSTIC,
                rows,
            ),
            "mean_ranking_score": _defined_metric(
                "mean_ranking_score",
                frame["RankingScore"].mean(),
                MetricDirection.DIAGNOSTIC,
                rows,
            ),
        }

    def _cross_sectional_metrics(
        self,
        observations: DiagnosticObservations,
        frame: pd.DataFrame,
    ) -> dict[str, MetricValue]:
        groups = daily_metric_groups(
            frame,
            minimum_group_size=self.config.diagnostics.minimum_cross_section_size,
        )
        score = _score_vector(observations, frame)
        observed = frame[observations.label_column].to_numpy(dtype=np.float64)
        sizes: list[float] = []
        score_dispersion: list[float] = []
        target_dispersion: list[float] = []
        correlations: list[MetricComputation] = []
        ndcg_values: dict[int, list[MetricComputation]] = {
            k: [] for k in self.config.ranking.top_k_values
        }
        top_outcomes: dict[int, list[MetricComputation]] = {
            k: [] for k in self.config.ranking.top_k_values
        }
        family = _observation_family(observations)
        for group in groups.groups:
            positions = group.positions
            group_score = score[positions]
            group_observed = observed[positions]
            sizes.append(float(group.size))
            score_dispersion.append(float(np.std(group_score, ddof=0)))
            target_dispersion.append(float(np.std(group_observed, ddof=0)))
            correlations.append(spearman_correlation(group_observed, group_score))
            relevance, desirability = _ranking_values(
                observations,
                group_observed,
                group_score,
            )
            for k in self.config.ranking.top_k_values:
                ndcg_values[k].append(
                    ndcg_at_k(
                        relevance,
                        desirability,
                        k,
                        group.symbols,
                        exponential_gain=(
                            self.config.ranking.exponential_gain
                            if family is ModelFamily.RANKING
                            else False
                        ),
                    )
                )
                selection = select_top_k(desirability, k, group.symbols)
                top_outcomes[k].append(
                    MetricComputation(
                        float(np.mean(group_observed[selection.positions]))
                    )
                )
        eligible_rows = groups.eligible_rows
        metrics: dict[str, MetricValue] = {
            "eligible_cross_sectional_dates": _defined_metric(
                "eligible_cross_sectional_dates",
                groups.eligible_dates,
                MetricDirection.DIAGNOSTIC,
                len(frame),
            ),
            "excluded_cross_sectional_dates": _defined_metric(
                "excluded_cross_sectional_dates",
                groups.excluded_dates,
                MetricDirection.DIAGNOSTIC,
                len(frame),
            ),
        }
        aggregates = (
            (
                "mean_daily_universe_size",
                [MetricComputation(value) for value in sizes],
                MetricDirection.DIAGNOSTIC,
                "No eligible daily cross-section is available.",
            ),
            (
                "mean_daily_score_dispersion",
                [MetricComputation(value) for value in score_dispersion],
                MetricDirection.DIAGNOSTIC,
                "No eligible daily score dispersion is available.",
            ),
            (
                "mean_daily_target_dispersion",
                [MetricComputation(value) for value in target_dispersion],
                MetricDirection.DIAGNOSTIC,
                "No eligible daily target dispersion is available.",
            ),
            (
                "mean_daily_spearman",
                correlations,
                MetricDirection.MAXIMIZE,
                "No eligible daily cross-section has defined Spearman correlation.",
            ),
        )
        for name, values, direction, reason in aggregates:
            metrics[name] = metric_value(
                name,
                direction,
                macro_average(values, undefined_reason=reason),
                observations=eligible_rows,
            )
        outcome_direction = (
            MetricDirection.MAXIMIZE
            if family in (ModelFamily.CLASSIFICATION, ModelFamily.RANKING)
            or observations.label_column == TARGET_MAX_RETURN
            else MetricDirection.MINIMIZE
        )
        for k in self.config.ranking.top_k_values:
            name = f"mean_daily_ndcg_at_{k}"
            metrics[name] = metric_value(
                name,
                MetricDirection.MAXIMIZE,
                macro_average(
                    ndcg_values[k],
                    undefined_reason="No eligible daily group has positive ideal gain.",
                ),
                observations=eligible_rows,
            )
            name = f"top_{k}_mean_realized_outcome"
            metrics[name] = metric_value(
                name,
                outcome_direction,
                macro_average(
                    top_outcomes[k],
                    undefined_reason="No eligible daily Top-K outcome is available.",
                ),
                observations=eligible_rows,
            )
        return metrics

    @staticmethod
    def _aligned_frame(
        observations: DiagnosticObservations,
        context: DiagnosticContextFrame,
    ) -> pd.DataFrame:
        frame = observations.values.copy(deep=True)
        joined = frame.merge(
            context.values,
            on=[DATE_COLUMN, SYMBOL_COLUMN],
            how="left",
            validate="many_to_one",
            sort=False,
            indicator=True,
        )
        if joined["_merge"].ne("both").any():
            raise DataValidationError(
                "Every diagnostic observation requires exact point-in-time context."
            )
        joined = joined.drop(columns="_merge")
        if len(joined) != len(frame):
            raise DataValidationError(
                "Diagnostic context changed observation coverage."
            )
        return joined

    @staticmethod
    def _validate_observations(observations: DiagnosticObservations) -> None:
        if not isinstance(
            observations,
            (AlignedPredictionLabels, OutOfFoldPredictionLabels),
        ):
            raise TypeError("observations must be aligned fold or pooled OOF values.")


def _score_vector(
    observations: DiagnosticObservations,
    frame: pd.DataFrame,
) -> np.ndarray:
    family = _observation_family(observations)
    if family is ModelFamily.QUANTILE:
        column = quantile_label(0.5)
    elif family is ModelFamily.CLASSIFICATION:
        column = "CalibratedProbability"
    else:
        column = "RankingScore"
    return frame[column].to_numpy(dtype=np.float64)


def _ranking_values(
    observations: DiagnosticObservations,
    observed: np.ndarray,
    score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    family = _observation_family(observations)
    if family is ModelFamily.RANKING:
        return observed, score
    if (
        family is ModelFamily.CLASSIFICATION
        or observations.label_column == TARGET_MAX_RETURN
    ):
        return observed - min(0.0, float(observed.min())), score
    maximum = float(observed.max())
    return maximum - observed, -score


def _observation_family(observations: DiagnosticObservations) -> ModelFamily:
    key = observations.key
    return key.model_key.family if hasattr(key, "model_key") else key.family


def _observation_quantiles(
    observations: DiagnosticObservations,
) -> tuple[float, ...]:
    key = observations.key
    return key.model_key.quantiles if hasattr(key, "model_key") else key.quantiles


def _temporal_labels(
    dates: pd.Series,
    frequency: str,
) -> pd.Series:
    if frequency == "year":
        return dates.dt.year.astype(str)
    code = "Q" if frequency == "quarter" else "M"
    return dates.dt.to_period(code).astype(str)


def _validate_dates_and_symbols(frame: pd.DataFrame) -> None:
    dates = frame[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise DataValidationError("Diagnostic context dates are invalid.")
    symbols = frame[SYMBOL_COLUMN]
    if symbols.isna().any() or any(not isinstance(value, str) for value in symbols):
        raise DataValidationError("Diagnostic context symbols must be strings.")
    if symbols.str.strip().eq("").any() or not symbols.eq(symbols.str.strip()).all():
        raise DataValidationError("Diagnostic context symbols are invalid.")


def _validated_categories(values: pd.Series, name: str) -> pd.Series:
    if values.isna().any() or any(not isinstance(value, str) for value in values):
        raise DataValidationError(f"Diagnostic {name} values must be strings.")
    normalized = values.astype("string")
    if (
        normalized.str.strip().eq("").any()
        or not normalized.eq(normalized.str.strip()).all()
    ):
        raise DataValidationError(f"Diagnostic {name} values are invalid.")
    return normalized


def _defined_metric(
    name: str,
    value: float | int,
    direction: MetricDirection,
    observations: int,
) -> MetricValue:
    return MetricValue(name, float(value), direction, observations)


def _positive_integer(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _nonblank(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    return value.strip()


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError(f"{name} must be normalized and timezone-naive.")
    return date


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


__all__ = [
    "DiagnosticContextFrame",
    "DiagnosticContextLoader",
    "DiagnosticDimension",
    "DiagnosticSlice",
    "EvaluationDiagnosticsEvaluator",
    "EvaluationDiagnosticsResult",
    "ExcludedDiagnosticSlice",
]
