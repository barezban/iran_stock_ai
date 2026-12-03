"""Prediction-only OOF assembly for accepted portfolio-backtest signals."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

import numpy as np
import pandas as pd

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.evaluation import (
    AcceptanceStatus,
    EvaluationArtifactReader,
    EvaluationInputBundle,
    EvaluationRunReference,
    OOFCollision,
    OOFCollisionError,
    OOFCollisionSummary,
)
from src.models import (
    ModelFamily,
    ModelKey,
    TrainedModelReference,
    UnifiedModelTrainingRun,
)
from src.models.predictions import (
    DATE_COLUMN,
    FOLD_COLUMN,
    HORIZON_COLUMN,
    PARTITION_COLUMN,
    SYMBOL_COLUMN,
    ModelPredictionSet,
    PredictionArtifactReader,
    expected_prediction_columns,
)
from src.targets import (
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
)
from src.targets.schema import TargetColumnSet

from .configuration import BacktestConfig
from .contracts import BacktestInputBundle, BacktestKey


SIGNAL_IDENTITY_COLUMNS = (
    DATE_COLUMN,
    SYMBOL_COLUMN,
    HORIZON_COLUMN,
    FOLD_COLUMN,
    PARTITION_COLUMN,
)
REQUIRED_SIGNAL_QUANTILES = (0.10, 0.50, 0.90)

_QUANTILE_PREFIXES = {
    TARGET_MAX_RETURN: "MaximumReturn",
    TARGET_MAX_DRAWDOWN: "MaximumDrawdown",
    TARGET_MAX_ADVERSE_EXCURSION: "MaximumAdverseExcursion",
    TARGET_TIME_TO_PEAK: "TimeToPeak",
}


class _EvaluationReader(Protocol):
    def read(self, reference: object) -> object: ...


class _PredictionReader(Protocol):
    def read(self, reference: ArtifactReference) -> object: ...


@dataclass(frozen=True, slots=True)
class SignalModelCoverage:
    """Prediction contribution from one exact model and fold."""

    key: ModelKey
    prediction_reference: ArtifactReference
    rows: int
    dates: int
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    prediction_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        reference = self.prediction_reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.PREDICTIONS
            or reference.name != f"model_predictions:{self.key.name}"
        ):
            raise ArtifactContractError(
                "prediction_reference differs from the model key."
            )
        if (
            not isinstance(self.rows, int)
            or isinstance(self.rows, bool)
            or self.rows <= 0
        ):
            raise ValueError("rows must be a positive integer.")
        if (
            not isinstance(self.dates, int)
            or isinstance(self.dates, bool)
            or self.dates <= 0
            or self.dates > self.rows
        ):
            raise ValueError("dates must be positive and no greater than rows.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot follow end_date.")
        _sha256(self.prediction_fingerprint, "prediction_fingerprint")
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)


@dataclass(frozen=True, slots=True)
class SignalInputReport:
    """DataFrame-free audit for one assembled horizon signal panel."""

    key: BacktestKey
    model_coverage: tuple[SignalModelCoverage, ...]
    rows: int
    dates: int
    symbols: tuple[str, ...]
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    target_configuration_fingerprint: str
    output_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        coverage = tuple(self.model_coverage)
        if not coverage or any(
            not isinstance(value, SignalModelCoverage) for value in coverage
        ):
            raise ValueError("model_coverage cannot be empty.")
        coverage = tuple(sorted(coverage, key=lambda value: value.key))
        keys = tuple(value.key for value in coverage)
        if len(keys) != len(set(keys)):
            raise ValueError("model_coverage cannot repeat a model key.")
        if any(
            value.key.horizon != self.key.horizon
            or value.key.fold_id not in self.key.fold_ids
            for value in coverage
        ):
            raise ValueError("model_coverage differs from the backtest key.")
        if (
            not isinstance(self.rows, int)
            or isinstance(self.rows, bool)
            or self.rows <= 0
        ):
            raise ValueError("rows must be a positive integer.")
        if (
            not isinstance(self.dates, int)
            or isinstance(self.dates, bool)
            or self.dates <= 0
            or self.dates > self.rows
        ):
            raise ValueError("dates must be positive and no greater than rows.")
        symbols = tuple(self.symbols)
        if (
            not symbols
            or tuple(sorted(set(symbols))) != symbols
            or any(not isinstance(value, str) or not value.strip() for value in symbols)
        ):
            raise ValueError("symbols must be unique increasing non-blank names.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot follow end_date.")
        target_configuration = _sha256(
            self.target_configuration_fingerprint,
            "target_configuration_fingerprint",
        )
        output = _sha256(self.output_fingerprint, "output_fingerprint")
        object.__setattr__(self, "model_coverage", coverage)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "models": tuple(
                        (
                            value.key.data_fingerprint,
                            value.prediction_reference.artifact_id,
                            value.prediction_fingerprint,
                        )
                        for value in coverage
                    ),
                    "rows": self.rows,
                    "dates": self.dates,
                    "symbols": symbols,
                    "start": start,
                    "end": end,
                    "target_config": target_configuration,
                    "output": output,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BacktestSignalPanel:
    """Canonical collision-free Stage-A/Stage-B test OOF signal table."""

    key: BacktestKey
    values: pd.DataFrame
    target_config: TargetConfig
    evaluation_reference: EvaluationRunReference
    prediction_references: Mapping[ModelKey, ArtifactReference]
    report: SignalInputReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        if not isinstance(self.evaluation_reference, EvaluationRunReference):
            raise TypeError("evaluation_reference must be EvaluationRunReference.")
        references = dict(self.prediction_references)
        if not references or any(
            not isinstance(key, ModelKey)
            or not isinstance(reference, ArtifactReference)
            or reference.name != f"model_predictions:{key.name}"
            for key, reference in references.items()
        ):
            raise ValueError("prediction_references contain invalid model lineage.")
        references = dict(sorted(references.items()))
        if (
            not isinstance(self.report, SignalInputReport)
            or self.report.key != self.key
            or tuple(references)
            != tuple(value.key for value in self.report.model_coverage)
        ):
            raise ValueError("report differs from the signal-panel lineage.")
        frame = _validated_signal_frame(
            self.values,
            self.key,
            self.target_config,
        )
        if (
            len(frame) != self.report.rows
            or fingerprint(frame) != self.report.output_fingerprint
        ):
            raise DataValidationError("Signal values differ from the input report.")
        object.__setattr__(self, "values", frame)
        object.__setattr__(
            self,
            "prediction_references",
            MappingProxyType(references),
        )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "evaluation": self.evaluation_reference.evaluation_fingerprint,
                    "predictions": tuple(
                        reference.artifact_id for reference in references.values()
                    ),
                    "target_config": configuration_fingerprint(self.target_config),
                    "report": self.report.data_fingerprint,
                    "values": self.report.output_fingerprint,
                }
            ),
        )


class BacktestSignalReader:
    """Read accepted lineage and assemble prediction-only test OOF signals."""

    def __init__(
        self,
        config: BacktestConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        evaluation_reader: _EvaluationReader | None = None,
        prediction_reader: _PredictionReader | None = None,
        target_config_loader: Callable[[TargetDatasetReference], TargetConfig]
        | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.evaluation_reader = evaluation_reader or EvaluationArtifactReader(paths)
        self.prediction_reader = prediction_reader or PredictionArtifactReader(paths)
        self.target_config_loader = target_config_loader or self._load_target_config
        for name, method in (
            ("evaluation_reader", "read"),
            ("prediction_reader", "read"),
        ):
            if not callable(getattr(getattr(self, name), method, None)):
                raise TypeError(f"{name} must provide {method}().")
        if not callable(self.target_config_loader):
            raise TypeError("target_config_loader must be callable.")

    def read(self, inputs: BacktestInputBundle) -> BacktestSignalPanel:
        """Load, validate, and pool every required held-out prediction route."""
        self._validate_inputs(inputs)
        bundle = self.evaluation_reader.read(inputs.evaluation_reference)
        if getattr(bundle, "reference", None) != inputs.evaluation_reference:
            raise ArtifactContractError(
                "Evaluation reader returned a different artifact generation."
            )
        run = getattr(bundle, "run", None)
        evaluation_inputs = getattr(run, "inputs", None)
        if not isinstance(evaluation_inputs, EvaluationInputBundle):
            raise ArtifactContractError(
                "Evaluation artifact contains invalid input lineage."
            )
        if (
            getattr(getattr(run, "acceptance", None), "status", None)
            is not AcceptanceStatus.PASS
        ):
            raise ArtifactContractError(
                "Loaded evaluation run did not pass model acceptance."
            )
        if inputs.key.partition not in evaluation_inputs.partitions:
            raise ArtifactContractError(
                "Requested prediction partition was not evaluated."
            )
        relevant_failures = tuple(
            value
            for value in getattr(run, "failures", ())
            if value.key.model_key.horizon == inputs.key.horizon
            and value.key.model_key.fold_id in inputs.key.fold_ids
            and value.key.partition is inputs.key.partition
        )
        if relevant_failures:
            raise ArtifactContractError(
                "Accepted evaluation contains failures for the backtest slice."
            )
        training = evaluation_inputs.training_run
        target_config = self.target_config_loader(evaluation_inputs.target_reference)
        self._validate_target_lineage(training, target_config, inputs.key)
        references = self._required_references(training, target_config, inputs.key)
        route_frames: dict[str, list[pd.DataFrame]] = {}
        coverage: list[SignalModelCoverage] = []
        prediction_references: dict[ModelKey, ArtifactReference] = {}
        for trained in references:
            frame, report = self._read_prediction(trained, inputs.key)
            route_frames.setdefault(trained.key.target_name, []).append(frame)
            coverage.append(report)
            prediction_references[trained.key] = trained.prediction_reference

        pooled = {
            target: self._assemble_route(frames, inputs.key)
            for target, frames in route_frames.items()
        }
        values = self._assemble_panel(pooled, target_config, inputs.key)
        missing_market_symbols = sorted(
            set(values[SYMBOL_COLUMN]).difference(inputs.processed_market_references)
        )
        if missing_market_symbols:
            raise ArtifactContractError(
                "Signal symbols lack processed market lineage: "
                f"{missing_market_symbols}."
            )
        output_fingerprint = fingerprint(values)
        report = SignalInputReport(
            key=inputs.key,
            model_coverage=tuple(coverage),
            rows=len(values),
            dates=int(values[DATE_COLUMN].nunique()),
            symbols=tuple(sorted(values[SYMBOL_COLUMN].unique().tolist())),
            start_date=values[DATE_COLUMN].min(),
            end_date=values[DATE_COLUMN].max(),
            target_configuration_fingerprint=configuration_fingerprint(target_config),
            output_fingerprint=output_fingerprint,
        )
        return BacktestSignalPanel(
            key=inputs.key,
            values=values,
            target_config=target_config,
            evaluation_reference=inputs.evaluation_reference,
            prediction_references=prediction_references,
            report=report,
        )

    def _validate_inputs(self, inputs: BacktestInputBundle) -> None:
        if not isinstance(inputs, BacktestInputBundle):
            raise TypeError("inputs must be BacktestInputBundle.")
        if inputs.configuration_fingerprint != configuration_fingerprint(self.config):
            raise ArtifactContractError(
                "Backtest input configuration differs from the signal reader."
            )
        key = inputs.key
        if (
            key.horizon not in self.config.horizons
            or key.partition is not self.config.partition
            or key.strategy_name != self.config.strategy_name
        ):
            raise ArtifactContractError(
                "Backtest key differs from the configured signal slice."
            )

    @staticmethod
    def _validate_target_lineage(
        training: UnifiedModelTrainingRun,
        target_config: TargetConfig,
        key: BacktestKey,
    ) -> None:
        if not isinstance(training, UnifiedModelTrainingRun):
            raise ArtifactContractError(
                "Evaluation artifact contains no valid training run."
            )
        if not isinstance(target_config, TargetConfig):
            raise ArtifactContractError(
                "Target configuration loader returned invalid data."
            )
        if key.horizon not in target_config.horizons:
            raise ArtifactContractError(
                "Backtest horizon is absent from target configuration."
            )
        if (
            configuration_fingerprint(target_config)
            != training.target_configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Training and target artifact configurations differ."
            )

    @staticmethod
    def _required_references(
        training: UnifiedModelTrainingRun,
        target_config: TargetConfig,
        key: BacktestKey,
    ) -> tuple[TrainedModelReference, ...]:
        target_columns = TargetNameSchema(target_config).for_horizon(key.horizon)
        expected_targets = set(target_columns.all)
        selected = tuple(
            value
            for value in training.references
            if value.key.horizon == key.horizon and value.key.fold_id in key.fold_ids
        )
        grouped: dict[int, dict[str, TrainedModelReference]] = {
            fold_id: {} for fold_id in key.fold_ids
        }
        for value in selected:
            fold = grouped[value.key.fold_id]
            if value.key.target_name in fold:
                raise ArtifactContractError(
                    "Training run repeats a target within one backtest fold."
                )
            fold[value.key.target_name] = value
        for fold_id, observed in grouped.items():
            if set(observed) != expected_targets:
                missing = sorted(expected_targets.difference(observed))
                extra = sorted(set(observed).difference(expected_targets))
                raise ArtifactContractError(
                    "Incomplete Stage-A/Stage-B coverage for "
                    f"horizon={key.horizon}, fold={fold_id}; "
                    f"missing={missing}, extra={extra}."
                )
            for target_name, value in observed.items():
                expected_family = (
                    ModelFamily.QUANTILE
                    if target_name in target_columns.quantile_regression
                    else ModelFamily.CLASSIFICATION
                    if target_name in target_columns.classification
                    else ModelFamily.RANKING
                )
                if value.key.family is not expected_family:
                    raise ArtifactContractError(
                        f"Target {target_name!r} uses the wrong model family."
                    )
                if (
                    expected_family is ModelFamily.QUANTILE
                    and value.key.quantiles != REQUIRED_SIGNAL_QUANTILES
                ):
                    raise ArtifactContractError(
                        "Backtest signals require Q10/Q50/Q90 quantile coverage."
                    )
        order = {name: index for index, name in enumerate(target_columns.all)}
        return tuple(
            sorted(
                selected,
                key=lambda value: (
                    value.key.fold_id,
                    order[value.key.target_name],
                ),
            )
        )

    def _read_prediction(
        self,
        trained: TrainedModelReference,
        key: BacktestKey,
    ) -> tuple[pd.DataFrame, SignalModelCoverage]:
        bundle = self.prediction_reader.read(trained.prediction_reference)
        if getattr(bundle, "reference", None) != trained.prediction_reference:
            raise ArtifactContractError(
                "Prediction reader returned a different artifact generation."
            )
        prediction_set = getattr(bundle, "prediction_set", None)
        if not isinstance(prediction_set, ModelPredictionSet):
            raise ArtifactContractError(
                "Prediction reader returned an invalid prediction set."
            )
        if (
            prediction_set.key != trained.key
            or prediction_set.model_reference != trained.model_reference
            or prediction_set.dataset_reference != trained.dataset_reference
        ):
            raise ArtifactContractError(
                "Prediction payload is disconnected from training lineage."
            )
        selected = prediction_set.values.loc[
            prediction_set.values[PARTITION_COLUMN].eq(key.partition.value),
            (*SIGNAL_IDENTITY_COLUMNS, *expected_prediction_columns(trained.key)),
        ].copy(deep=True)
        if selected.empty:
            raise DataValidationError(
                f"Prediction artifact has no {key.partition.value} rows."
            )
        selected = selected.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN, FOLD_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        report = SignalModelCoverage(
            key=trained.key,
            prediction_reference=trained.prediction_reference,
            rows=len(selected),
            dates=int(selected[DATE_COLUMN].nunique()),
            start_date=selected[DATE_COLUMN].min(),
            end_date=selected[DATE_COLUMN].max(),
            prediction_fingerprint=fingerprint(selected),
        )
        return selected, report

    def _assemble_route(
        self,
        frames: Sequence[pd.DataFrame],
        key: BacktestKey,
    ) -> pd.DataFrame:
        if len(frames) != len(key.fold_ids):
            raise ArtifactContractError(
                "Prediction route does not cover every requested fold."
            )
        combined = pd.concat(frames, ignore_index=True, copy=False)
        if self.config.signal.oof_overlap_policy == "earliest_fold_per_date":
            combined = self._earliest_fold_per_date(combined)
        collision_keys = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
        mask = combined.duplicated(collision_keys, keep=False)
        if mask.any():
            self._raise_collisions(combined.loc[mask], key)
        return combined.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN, FOLD_COLUMN],
            kind="stable",
            ignore_index=True,
        )

    @staticmethod
    def _earliest_fold_per_date(frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the earliest fold's complete cross-section for each date.

        The decision uses only the chronological fold ID, date, and horizon;
        prediction values and realized outcomes cannot influence selection.
        """
        within_fold_keys = [
            DATE_COLUMN,
            SYMBOL_COLUMN,
            HORIZON_COLUMN,
            FOLD_COLUMN,
        ]
        if frame.duplicated(within_fold_keys).any():
            raise DataValidationError(
                "Duplicate observations within a fold cannot be resolved."
            )
        earliest = frame.groupby(
            [DATE_COLUMN, HORIZON_COLUMN],
            sort=False,
        )[FOLD_COLUMN].transform("min")
        selected = frame.loc[frame[FOLD_COLUMN].eq(earliest)].copy()
        if set(selected[FOLD_COLUMN]) != set(frame[FOLD_COLUMN]):
            raise DataValidationError(
                "OOF overlap policy would remove an entire fold; review the fold plan."
            )
        return selected

    def _raise_collisions(
        self,
        collisions: pd.DataFrame,
        key: BacktestKey,
    ) -> None:
        identity = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
        grouped = collisions.groupby(
            identity,
            sort=True,
            observed=True,
            dropna=False,
        )
        examples: list[OOFCollision] = []
        collision_keys = 0
        for (date, symbol, horizon), group in grouped:
            collision_keys += 1
            if collision_keys <= self.config.signal.maximum_collision_examples:
                examples.append(
                    OOFCollision(
                        date=pd.Timestamp(date),
                        symbol=str(symbol),
                        horizon=int(horizon),
                        partition=key.partition.value,
                        fold_ids=tuple(
                            sorted(int(value) for value in group[FOLD_COLUMN].unique())
                        ),
                    )
                )
        raise OOFCollisionError(
            OOFCollisionSummary(
                collision_keys=collision_keys,
                collision_rows=len(collisions),
                examples=tuple(examples),
                examples_truncated=len(examples) < collision_keys,
            )
        )

    @staticmethod
    def _assemble_panel(
        routes: Mapping[str, pd.DataFrame],
        target_config: TargetConfig,
        key: BacktestKey,
    ) -> pd.DataFrame:
        target_columns = TargetNameSchema(target_config).for_horizon(key.horizon)
        route_order = target_columns.all
        if set(routes) != set(route_order):
            raise ArtifactContractError(
                "Prediction routes differ from complete target coverage."
            )
        baseline = routes[route_order[0]].loc[:, SIGNAL_IDENTITY_COLUMNS]
        values = baseline.copy(deep=True)
        for target_name in route_order:
            frame = routes[target_name]
            if not frame.loc[:, SIGNAL_IDENTITY_COLUMNS].equals(baseline):
                raise DataValidationError(
                    "Stage-A/Stage-B prediction identities do not align exactly."
                )
            prediction_columns = tuple(
                value for value in frame.columns if value not in SIGNAL_IDENTITY_COLUMNS
            )
            renamed = _renamed_prediction_columns(
                target_name,
                prediction_columns,
                target_columns,
            )
            values = pd.concat(
                [
                    values,
                    frame.loc[:, prediction_columns].rename(columns=renamed),
                ],
                axis=1,
                copy=False,
            )
        return values.loc[
            :,
            (
                *SIGNAL_IDENTITY_COLUMNS,
                *signal_prediction_columns(target_config, key.horizon),
            ),
        ]

    def _load_target_config(
        self,
        reference: TargetDatasetReference,
    ) -> TargetConfig:
        if not isinstance(reference, TargetDatasetReference):
            raise TypeError("reference must be TargetDatasetReference.")
        manifest = reference.load(Path(self.paths.data_dir))
        try:
            return TargetConfig(**dict(manifest.target_config))
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Target artifact contains an invalid TargetConfig."
            ) from error


def signal_prediction_columns(
    target_config: TargetConfig,
    horizon: int,
) -> tuple[str, ...]:
    """Return the canonical Stage-A/Stage-B signal column order."""
    if not isinstance(target_config, TargetConfig):
        raise TypeError("target_config must be TargetConfig.")
    columns = TargetNameSchema(target_config).for_horizon(horizon)
    values: list[str] = []
    for target in columns.quantile_regression:
        prefix = _QUANTILE_PREFIXES[target]
        values.extend(
            (
                f"{prefix}_Raw_Q10",
                f"{prefix}_Raw_Q50",
                f"{prefix}_Raw_Q90",
                f"{prefix}_Q10",
                f"{prefix}_Q50",
                f"{prefix}_Q90",
                f"{prefix}_QuantileProjected",
            )
        )
    values.extend(
        (
            "ReturnThreshold_RawProbability",
            "ReturnThreshold_CalibratedProbability",
            "DrawdownSafety_RawProbability",
            "DrawdownSafety_CalibratedProbability",
            "RankingScore",
            "Rank",
        )
    )
    return tuple(values)


def _renamed_prediction_columns(
    target_name: str,
    prediction_columns: tuple[str, ...],
    target_columns: TargetColumnSet,
) -> dict[str, str]:
    if target_name in _QUANTILE_PREFIXES:
        prefix = _QUANTILE_PREFIXES[target_name]
        return {name: f"{prefix}_{name}" for name in prediction_columns}
    if target_name == target_columns.return_at_least_threshold:
        prefix = "ReturnThreshold"
    elif target_name == target_columns.classification[1]:
        prefix = "DrawdownSafety"
    elif target_name == TARGET_RELEVANCE:
        return {name: name for name in prediction_columns}
    else:
        raise ArtifactContractError(f"Unsupported signal target {target_name!r}.")
    return {name: f"{prefix}_{name}" for name in prediction_columns}


def _validated_signal_frame(
    value: pd.DataFrame,
    key: BacktestKey,
    target_config: TargetConfig,
) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame) or value.empty:
        raise ValueError("Signal values must be a non-empty DataFrame.")
    expected = (
        *SIGNAL_IDENTITY_COLUMNS,
        *signal_prediction_columns(target_config, key.horizon),
    )
    owned = value.copy(deep=True)
    owned.attrs = {}
    if (
        not owned.columns.is_unique
        or tuple(owned.columns) != expected
        or not owned.index.equals(pd.RangeIndex(len(owned)))
    ):
        raise DataValidationError(
            "Signal columns or index differ from the canonical schema."
        )
    dates = owned[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise DataValidationError("Signal Date values are invalid.")
    identity = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
    if owned.duplicated(identity).any():
        raise DataValidationError("Signal observations contain OOF collisions.")
    ordered = owned.sort_values(
        [*identity, FOLD_COLUMN],
        kind="stable",
        ignore_index=True,
    )
    if not owned.loc[:, (*identity, FOLD_COLUMN)].equals(
        ordered.loc[:, (*identity, FOLD_COLUMN)]
    ):
        raise DataValidationError("Signal observations are not canonically ordered.")
    if (
        not owned[HORIZON_COLUMN].eq(key.horizon).all()
        or not owned[PARTITION_COLUMN].eq(key.partition.value).all()
        or set(int(value) for value in owned[FOLD_COLUMN].unique()) != set(key.fold_ids)
        or owned[SYMBOL_COLUMN].isna().any()
        or owned[SYMBOL_COLUMN].astype("string").str.strip().eq("").any()
    ):
        raise DataValidationError("Signal row identity differs from BacktestKey.")
    projected = [name for name in owned if name.endswith("_QuantileProjected")]
    if any(not pd.api.types.is_bool_dtype(owned[name].dtype) for name in projected):
        raise DataValidationError("Quantile projection flags must be boolean.")
    numeric_columns = [
        name
        for name in signal_prediction_columns(target_config, key.horizon)
        if name not in projected
    ]
    numeric = owned.loc[:, numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise DataValidationError("Signal prediction values must be finite.")
    probability_columns = [
        name for name in numeric_columns if name.endswith("Probability")
    ]
    probabilities = owned.loc[:, probability_columns].to_numpy(dtype=np.float64)
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise DataValidationError("Signal probabilities must lie in [0, 1].")
    ranks = owned["Rank"].to_numpy(dtype=np.float64)
    if (ranks < 1.0).any() or not np.equal(ranks, np.floor(ranks)).all():
        raise DataValidationError("Signal Rank values must be positive integers.")
    for _, group in owned.groupby(DATE_COLUMN, sort=False):
        observed = np.sort(group["Rank"].to_numpy(dtype=np.int64))
        expected_ranks = np.arange(1, len(group) + 1, dtype=np.int64)
        if not np.array_equal(observed, expected_ranks):
            raise DataValidationError(
                "Signal Rank must be complete and unique within every date."
            )
    target_columns = TargetNameSchema(target_config).for_horizon(key.horizon)
    prefixes = tuple(_QUANTILE_PREFIXES[target] for target in target_columns.quantile_regression)
    for prefix in prefixes:
        raw = owned.loc[
            :,
            (f"{prefix}_Raw_Q10", f"{prefix}_Raw_Q50", f"{prefix}_Raw_Q90"),
        ].to_numpy(dtype=np.float64)
        effective = owned.loc[
            :,
            (f"{prefix}_Q10", f"{prefix}_Q50", f"{prefix}_Q90"),
        ].to_numpy(dtype=np.float64)
        changed = np.not_equal(raw, effective).any(axis=1)
        flags = owned[f"{prefix}_QuantileProjected"].to_numpy(dtype=bool)
        if not np.array_equal(flags, changed):
            raise DataValidationError(
                f"{prefix} projection flags differ from raw/effective quantiles."
            )
        if (np.diff(effective, axis=1) < 0.0).any():
            raise DataValidationError(
                f"{prefix} effective quantiles must be non-decreasing."
            )
    return owned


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
    "REQUIRED_SIGNAL_QUANTILES",
    "SIGNAL_IDENTITY_COLUMNS",
    "BacktestSignalPanel",
    "BacktestSignalReader",
    "SignalInputReport",
    "SignalModelCoverage",
    "signal_prediction_columns",
]
