"""Out-of-fold assembly with strict cross-fold collision detection."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype

from config.constants import TARGET_MAX_RETURN, TARGET_TIME_TO_PEAK
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.models import ModelFamily
from src.models.predictions import (
    DATE_COLUMN,
    FAMILY_COLUMN,
    FOLD_COLUMN,
    HORIZON_COLUMN,
    IDENTITY_COLUMNS,
    PARTITION_COLUMN,
    SYMBOL_COLUMN,
    TARGET_COLUMN,
)
from src.models.quantile import quantile_label
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
)

from .alignment import (
    AlignedPredictionLabels,
    PredictionLabelAlignmentResult,
)
from .configuration import OOFAssemblyConfig
from .contracts import PooledEvaluationKey


@dataclass(frozen=True, slots=True)
class OOFCollision:
    """One Date/Symbol/Horizon predicted by more than one fold."""

    date: pd.Timestamp | str
    symbol: str
    horizon: int
    partition: str
    fold_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        date = _normalized_date(self.date, "collision date")
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("collision symbol cannot be blank.")
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("collision horizon must be an integer.")
        if self.horizon <= 0:
            raise ValueError("collision horizon must be positive.")
        if not isinstance(self.partition, str) or not self.partition.strip():
            raise ValueError("collision partition cannot be blank.")
        folds = tuple(self.fold_ids)
        if (
            len(folds) < 2
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in folds
            )
            or tuple(sorted(set(folds))) != folds
        ):
            raise ValueError(
                "collision fold_ids must contain at least two unique increasing folds."
            )
        object.__setattr__(self, "date", date)
        object.__setattr__(self, "symbol", self.symbol.strip())
        object.__setattr__(self, "partition", self.partition.strip())
        object.__setattr__(self, "fold_ids", folds)


@dataclass(frozen=True, slots=True)
class OOFCollisionSummary:
    """Complete counts and a bounded deterministic collision preview."""

    collision_keys: int
    collision_rows: int
    examples: tuple[OOFCollision, ...]
    examples_truncated: bool

    def __post_init__(self) -> None:
        for name in ("collision_keys", "collision_rows"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        examples = tuple(self.examples)
        if not examples or any(
            not isinstance(value, OOFCollision) for value in examples
        ):
            raise ValueError("examples must contain at least one OOFCollision.")
        if len(examples) > self.collision_keys:
            raise ValueError("Collision examples cannot exceed collision_keys.")
        if not isinstance(self.examples_truncated, bool):
            raise TypeError("examples_truncated must be boolean.")
        if self.examples_truncated != (len(examples) < self.collision_keys):
            raise ValueError("examples_truncated differs from collision coverage.")
        if self.collision_rows < self.collision_keys * 2:
            raise ValueError("Every collision key must represent at least two rows.")
        object.__setattr__(self, "examples", examples)


class OOFCollisionError(DataValidationError):
    """Raised when pooled OOF observations overlap across folds."""

    def __init__(self, summary: OOFCollisionSummary) -> None:
        if not isinstance(summary, OOFCollisionSummary):
            raise TypeError("summary must be OOFCollisionSummary.")
        self.summary = summary
        super().__init__(
            "OOF assembly found "
            f"{summary.collision_keys} colliding observation keys across "
            f"{summary.collision_rows} rows."
        )


@dataclass(frozen=True, slots=True)
class OOFFoldCoverage:
    """Lightweight contribution record for one aligned fold."""

    fold_id: int
    rows: int
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    prediction_artifact_id: str
    alignment_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.fold_id, int) or isinstance(self.fold_id, bool):
            raise TypeError("fold_id must be an integer.")
        if self.fold_id < 0:
            raise ValueError("fold_id cannot be negative.")
        if (
            not isinstance(self.rows, int)
            or isinstance(self.rows, bool)
            or self.rows <= 0
        ):
            raise ValueError("rows must be a positive integer.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot follow end_date.")
        _sha256(self.prediction_artifact_id, "prediction_artifact_id")
        _sha256(self.alignment_fingerprint, "alignment_fingerprint")
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)


@dataclass(frozen=True, slots=True)
class OOFAssemblyReport:
    """Auditable fold and observation coverage for one pooled table."""

    key: PooledEvaluationKey
    folds: tuple[OOFFoldCoverage, ...]
    rows: int
    dates: int
    symbols: tuple[str, ...]
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    output_fingerprint: str
    dropped_overlap_rows: int = 0
    overlap_policy: str = "raise"
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, PooledEvaluationKey):
            raise TypeError("key must be PooledEvaluationKey.")
        folds = tuple(self.folds)
        if (
            not folds
            or any(not isinstance(value, OOFFoldCoverage) for value in folds)
            or tuple(value.fold_id for value in folds) != self.key.fold_ids
        ):
            raise ValueError("fold coverage differs from the pooled identity.")
        if (
            not isinstance(self.rows, int)
            or isinstance(self.rows, bool)
            or self.rows <= 0
        ):
            raise ValueError("rows must be a positive integer.")
        if type(self.dropped_overlap_rows) is not int or self.dropped_overlap_rows < 0:
            raise ValueError("dropped_overlap_rows must be nonnegative.")
        if self.overlap_policy not in {"raise", "earliest_fold_per_date"}:
            raise ValueError("Unsupported OOF overlap_policy.")
        if self.overlap_policy == "raise" and self.dropped_overlap_rows:
            raise ValueError("Strict OOF cannot discard overlap rows.")
        if self.rows + self.dropped_overlap_rows != sum(value.rows for value in folds):
            raise ValueError("retained plus dropped rows must equal source fold rows.")
        if not isinstance(self.dates, int) or isinstance(self.dates, bool):
            raise TypeError("dates must be an integer.")
        if self.dates <= 0 or self.dates > self.rows:
            raise ValueError("dates must lie between one and rows.")
        symbols = tuple(self.symbols)
        if (
            not symbols
            or any(not isinstance(value, str) or not value for value in symbols)
            or tuple(sorted(set(symbols))) != symbols
        ):
            raise ValueError("symbols must be unique, sorted, and non-blank.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot follow end_date.")
        output = _sha256(self.output_fingerprint, "output_fingerprint")
        object.__setattr__(self, "folds", folds)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "folds": tuple(asdict(value) for value in folds),
                    "rows": self.rows,
                    "dates": self.dates,
                    "symbols": symbols,
                    "start_date": start,
                    "end_date": end,
                    "output": output,
                    "overlap_policy": self.overlap_policy,
                    "dropped_overlap_rows": self.dropped_overlap_rows,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class OutOfFoldPredictionLabels:
    """Unique pooled prediction/label observations for metric evaluation."""

    key: PooledEvaluationKey
    values: pd.DataFrame
    label_column: str
    prediction_columns: tuple[str, ...]
    target_reference: TargetDatasetReference
    target_config: TargetConfig
    report: OOFAssemblyReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, PooledEvaluationKey):
            raise TypeError("key must be PooledEvaluationKey.")
        if not isinstance(self.values, pd.DataFrame) or self.values.empty:
            raise ValueError("values must be a non-empty DataFrame.")
        if not isinstance(self.target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        if (
            not isinstance(self.report, OOFAssemblyReport)
            or self.report.key != self.key
        ):
            raise ValueError("report must use the pooled evaluation key.")
        prediction_columns = tuple(self.prediction_columns)
        expected_predictions = _expected_pooled_prediction_columns(self.key)
        if prediction_columns != expected_predictions:
            raise ValueError("prediction_columns differ from the pooled model family.")
        expected_label = _pooled_label_column(self.key)
        if self.label_column != expected_label:
            raise ValueError("label_column differs from the pooled identity.")
        schema = TargetNameSchema(self.target_config)
        if self.key.horizon not in self.target_config.horizons:
            raise ArtifactContractError(
                "OOF horizon is absent from the target configuration."
            )
        try:
            route = schema.route_for_target(self.key.horizon, self.key.target_name)
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "OOF target is absent from the target configuration."
            ) from error
        expected_route = {
            ModelFamily.QUANTILE: "quantile",
            ModelFamily.CLASSIFICATION: "classification",
            ModelFamily.RANKING: "ranking",
        }[self.key.family]
        expected_routed_label = (
            TARGET_RELEVANCE_GRADE
            if self.key.family is ModelFamily.RANKING
            else self.key.target_name
        )
        if route != expected_route or expected_label != expected_routed_label:
            raise ArtifactContractError(
                "OOF model family and target configuration route disagree."
            )
        audit_columns = (
            schema.entry_date,
            schema.entry_price,
            schema.label_end_date,
            schema.label_available,
        )
        expected_columns = (
            *IDENTITY_COLUMNS,
            *prediction_columns,
            *audit_columns,
            expected_label,
        )
        owned = self.values.copy(deep=True)
        owned.attrs = {}
        if not owned.columns.is_unique or tuple(owned.columns) != expected_columns:
            raise DataValidationError("OOF columns differ from the pooled schema.")
        if not owned.index.equals(pd.RangeIndex(len(owned))):
            raise DataValidationError("OOF observations require a RangeIndex.")
        identity = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
        if owned.duplicated(identity).any():
            raise DataValidationError("OOF observations contain cross-fold collisions.")
        ordered = owned.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN, FOLD_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        if not owned.loc[:, (*identity, FOLD_COLUMN)].equals(
            ordered.loc[:, (*identity, FOLD_COLUMN)]
        ):
            raise DataValidationError("OOF observations must use canonical ordering.")
        _validate_pooled_identity(owned, self.key, schema)
        if fingerprint(owned) != self.report.output_fingerprint:
            raise DataValidationError("OOF values differ from the assembly report.")
        if len(owned) != self.report.rows:
            raise DataValidationError("OOF row count differs from the assembly report.")
        object.__setattr__(self, "values", owned)
        object.__setattr__(self, "prediction_columns", prediction_columns)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "targets": self.target_reference.dataset_id,
                    "target_config": asdict(self.target_config),
                    "report": self.report.data_fingerprint,
                    "values": self.report.output_fingerprint,
                }
            ),
        )

    @property
    def labels(self) -> pd.Series:
        """Return a defensive copy of pooled realized labels."""
        return self.values[self.label_column].copy(deep=True)

    @property
    def predictions(self) -> pd.DataFrame:
        """Return a defensive copy of pooled model predictions."""
        return self.values.loc[:, self.prediction_columns].copy(deep=True)


@dataclass(frozen=True, slots=True)
class OOFAssemblyResult:
    """One pooled OOF table and its lightweight source fingerprints."""

    oof: OutOfFoldPredictionLabels
    source_alignment_fingerprints: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.oof, OutOfFoldPredictionLabels):
            raise TypeError("oof must be OutOfFoldPredictionLabels.")
        values = tuple(self.source_alignment_fingerprints)
        expected = tuple(value.alignment_fingerprint for value in self.oof.report.folds)
        if values != expected:
            raise ArtifactContractError(
                "Source alignment fingerprints differ from OOF fold coverage."
            )
        object.__setattr__(self, "source_alignment_fingerprints", values)


class OOFAssembler:
    """Pool homogeneous aligned folds without resolving collisions implicitly."""

    def __init__(self, config: OOFAssemblyConfig | None = None) -> None:
        self.config = config or OOFAssemblyConfig()
        if not isinstance(self.config, OOFAssemblyConfig):
            raise TypeError("config must be OOFAssemblyConfig.")

    def assemble(
        self,
        alignments: Sequence[AlignedPredictionLabels | PredictionLabelAlignmentResult],
    ) -> OOFAssemblyResult:
        """Assemble one family/target/horizon/partition across folds."""
        sources = self._normalize(alignments)
        first = sources[0]
        identity = _alignment_pool_identity(first)
        if any(_alignment_pool_identity(value) != identity for value in sources[1:]):
            raise ValueError(
                "OOF sources must share family, target, horizon, and partition."
            )
        sources = tuple(sorted(sources, key=lambda value: value.key.model_key.fold_id))
        fold_ids = tuple(value.key.model_key.fold_id for value in sources)
        if len(set(fold_ids)) != len(fold_ids):
            raise ValueError("OOF sources cannot repeat a fold identity.")
        if any(value.target_reference != first.target_reference for value in sources):
            raise ArtifactContractError("OOF sources mix target artifact generations.")
        if any(value.target_config != first.target_config for value in sources):
            raise ArtifactContractError("OOF sources mix target configurations.")
        if any(value.label_column != first.label_column for value in sources):
            raise ValueError("OOF sources use different realized labels.")
        if any(
            value.prediction_columns != first.prediction_columns for value in sources
        ):
            raise ValueError("OOF sources use different prediction schemas.")
        reference_ids = tuple(
            value.prediction_reference.artifact_id for value in sources
        )
        if len(set(reference_ids)) != len(reference_ids):
            raise ArtifactContractError("OOF sources repeat a prediction artifact.")
        combined = pd.concat(
            [value.values for value in sources],
            ignore_index=True,
            copy=False,
        )
        input_rows = len(combined)
        if self.config.overlap_policy == "earliest_fold_per_date":
            combined = self._earliest_fold_per_date(combined)
        self._raise_collisions(combined)
        combined = combined.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN, FOLD_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        family, target, horizon, partition = identity
        pooled_key = PooledEvaluationKey(
            family=family,
            target_name=target,
            horizon=horizon,
            partition=partition,
            fold_ids=fold_ids,
            quantiles=first.key.model_key.quantiles,
        )
        output_fingerprint = fingerprint(combined)
        coverage = tuple(
            OOFFoldCoverage(
                fold_id=value.key.model_key.fold_id,
                rows=len(value.values),
                start_date=value.values[DATE_COLUMN].min(),
                end_date=value.values[DATE_COLUMN].max(),
                prediction_artifact_id=value.prediction_reference.artifact_id,
                alignment_fingerprint=value.data_fingerprint,
            )
            for value in sources
        )
        report = OOFAssemblyReport(
            key=pooled_key,
            folds=coverage,
            rows=len(combined),
            dates=int(combined[DATE_COLUMN].nunique()),
            symbols=tuple(sorted(combined[SYMBOL_COLUMN].unique().tolist())),
            start_date=combined[DATE_COLUMN].min(),
            end_date=combined[DATE_COLUMN].max(),
            output_fingerprint=output_fingerprint,
            dropped_overlap_rows=input_rows - len(combined),
            overlap_policy=self.config.overlap_policy,
        )
        oof = OutOfFoldPredictionLabels(
            key=pooled_key,
            values=combined,
            label_column=first.label_column,
            prediction_columns=first.prediction_columns,
            target_reference=first.target_reference,
            target_config=first.target_config,
            report=report,
        )
        return OOFAssemblyResult(
            oof=oof,
            source_alignment_fingerprints=tuple(
                value.data_fingerprint for value in sources
            ),
        )

    def assemble_all(
        self,
        alignments: Iterable[AlignedPredictionLabels | PredictionLabelAlignmentResult],
    ) -> Mapping[PooledEvaluationKey, OOFAssemblyResult]:
        """Group and assemble every homogeneous OOF identity."""
        normalized = self._normalize(tuple(alignments))
        grouped: dict[tuple[object, ...], list[AlignedPredictionLabels]] = {}
        for value in normalized:
            grouped.setdefault(_alignment_pool_identity(value), []).append(value)
        results = [
            self.assemble(values)
            for _, values in sorted(grouped.items(), key=lambda item: str(item[0]))
        ]
        ordered = dict(
            sorted(
                ((value.oof.key, value) for value in results),
                key=lambda item: item[0].name,
            )
        )
        return MappingProxyType(ordered)

    @staticmethod
    def _normalize(
        values: Sequence[AlignedPredictionLabels | PredictionLabelAlignmentResult],
    ) -> tuple[AlignedPredictionLabels, ...]:
        items = tuple(values)
        if not items:
            raise ValueError("alignments cannot be empty.")
        normalized: list[AlignedPredictionLabels] = []
        for value in items:
            if isinstance(value, PredictionLabelAlignmentResult):
                normalized.append(value.aligned)
            elif isinstance(value, AlignedPredictionLabels):
                normalized.append(value)
            else:
                raise TypeError("alignments contain an unsupported value.")
        return tuple(normalized)

    @staticmethod
    def _earliest_fold_per_date(frame: pd.DataFrame) -> pd.DataFrame:
        """Keep one complete daily cross-section, using only date and fold IDs.

        Selection never uses labels or prediction performance. Fold IDs are the
        chronological IDs from the walk-forward plan. Do not combine rankings
        from different models on the same date, even for distinct symbols.
        """
        keys = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN, FOLD_COLUMN]
        if frame.duplicated(keys).any():
            raise DataValidationError("Duplicate observations within a fold cannot be resolved.")
        first = frame.groupby([DATE_COLUMN, HORIZON_COLUMN])[FOLD_COLUMN].transform("min")
        selected = frame.loc[frame[FOLD_COLUMN].eq(first)].copy()
        if set(selected[FOLD_COLUMN]) != set(frame[FOLD_COLUMN]):
            raise DataValidationError("Overlap policy would remove an entire fold; review the fold plan.")
        return selected

    def _raise_collisions(self, frame: pd.DataFrame) -> None:
        keys = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
        mask = frame.duplicated(keys, keep=False)
        if not mask.any():
            return
        collisions = frame.loc[
            mask, [*keys, PARTITION_COLUMN, FOLD_COLUMN]
        ].sort_values(
            [*keys, FOLD_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        grouped = collisions.groupby(keys, sort=True, observed=True, dropna=False)
        examples: list[OOFCollision] = []
        collision_keys = 0
        for (date, symbol, horizon), group in grouped:
            collision_keys += 1
            if len(examples) < self.config.maximum_collision_examples:
                examples.append(
                    OOFCollision(
                        date=pd.Timestamp(date),
                        symbol=str(symbol),
                        horizon=int(horizon),
                        partition=str(group[PARTITION_COLUMN].iloc[0]),
                        fold_ids=tuple(
                            sorted(int(value) for value in group[FOLD_COLUMN].unique())
                        ),
                    )
                )
        summary = OOFCollisionSummary(
            collision_keys=collision_keys,
            collision_rows=len(collisions),
            examples=tuple(examples),
            examples_truncated=len(examples) < collision_keys,
        )
        raise OOFCollisionError(summary)


def _alignment_pool_identity(
    value: AlignedPredictionLabels,
) -> tuple[object, ...]:
    key = value.key
    return (
        key.model_key.family,
        key.model_key.target_name,
        key.model_key.horizon,
        key.partition,
    )


def _expected_pooled_prediction_columns(
    key: PooledEvaluationKey,
) -> tuple[str, ...]:
    if key.family is ModelFamily.QUANTILE:
        labels = tuple(quantile_label(value) for value in key.quantiles)
        return (
            *(f"Raw_{label}" for label in labels),
            *labels,
            "QuantileProjected",
        )
    if key.family is ModelFamily.CLASSIFICATION:
        return ("RawProbability", "CalibratedProbability")
    if key.family is ModelFamily.RANKING:
        return ("RankingScore", "Rank")
    raise ValueError("Unsupported pooled model family.")


def _pooled_label_column(key: PooledEvaluationKey) -> str:
    if key.family is ModelFamily.RANKING:
        return TARGET_RELEVANCE_GRADE
    return key.target_name


def _validate_pooled_identity(
    frame: pd.DataFrame,
    key: PooledEvaluationKey,
    schema: TargetNameSchema,
) -> None:
    dates = frame[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise DataValidationError("OOF Date values are invalid.")
    if set(int(value) for value in frame[FOLD_COLUMN].unique()) != set(key.fold_ids):
        raise DataValidationError("OOF Fold values differ from the pooled identity.")
    expected = (
        (HORIZON_COLUMN, key.horizon),
        (PARTITION_COLUMN, key.partition.value),
        (TARGET_COLUMN, key.target_name),
        (FAMILY_COLUMN, key.family.value),
    )
    if any(not frame[column].eq(value).all() for column, value in expected):
        raise DataValidationError("OOF row identity differs from the pooled key.")
    if (
        frame[SYMBOL_COLUMN].isna().any()
        or frame[SYMBOL_COLUMN].str.strip().eq("").any()
    ):
        raise DataValidationError("OOF Symbol values cannot be missing or blank.")
    if (
        not is_bool_dtype(frame[schema.label_available].dtype)
        or not frame[schema.label_available].all()
    ):
        raise DataValidationError("OOF rows require available labels.")
    entry = frame[schema.entry_date]
    label_end = frame[schema.label_end_date]
    if (
        not pd.api.types.is_datetime64_any_dtype(entry.dtype)
        or not pd.api.types.is_datetime64_any_dtype(label_end.dtype)
        or entry.isna().any()
        or label_end.isna().any()
        or getattr(entry.dt, "tz", None) is not None
        or getattr(label_end.dt, "tz", None) is not None
        or not entry.eq(entry.dt.normalize()).all()
        or not label_end.eq(label_end.dt.normalize()).all()
        or (entry <= dates).any()
        or (label_end < entry).any()
    ):
        raise DataValidationError("OOF target audit dates are invalid.")
    entry_prices = frame[schema.entry_price].to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    if not np.isfinite(entry_prices).all() or (entry_prices <= 0.0).any():
        raise DataValidationError("OOF EntryPrice values must be finite and positive.")
    label = _pooled_label_column(key)
    labels = frame[label].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(labels).all():
        raise DataValidationError("OOF labels must be finite.")
    if (
        key.family is ModelFamily.CLASSIFICATION
        and not np.isin(labels, (0.0, 1.0)).all()
    ):
        raise DataValidationError("OOF classification labels must be binary.")
    if key.family is ModelFamily.RANKING and (
        not is_integer_dtype(frame[label].dtype)
        or (labels < 0.0).any()
        or (labels >= schema.config.relevance_grade_count).any()
    ):
        raise DataValidationError("OOF ranking labels are invalid relevance grades.")
    if key.family is ModelFamily.QUANTILE:
        target_columns = schema.for_horizon(key.horizon)
        if key.target_name == TARGET_MAX_RETURN and (labels <= -1.0).any():
            raise DataValidationError("OOF maximum-return labels must exceed -1.")
        if key.target_name in target_columns.loss_magnitude_targets and (
            (labels < 0.0).any() or (labels > 1.0).any()
        ):
            raise DataValidationError(
                "OOF loss-magnitude labels must lie in [0, 1]."
            )
        if key.target_name == TARGET_TIME_TO_PEAK and (
            (labels < 1.0).any()
            or (labels > key.horizon).any()
            or not np.equal(labels, np.floor(labels)).all()
        ):
            raise DataValidationError(
                "OOF time-to-peak labels must be integer candle offsets."
            )
    prediction_columns = _expected_pooled_prediction_columns(key)
    numeric_columns = prediction_columns
    if key.family is ModelFamily.QUANTILE:
        if not is_bool_dtype(frame[prediction_columns[-1]].dtype):
            raise DataValidationError("OOF QuantileProjected must use boolean dtype.")
        numeric_columns = prediction_columns[:-1]
    predictions = frame.loc[:, numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise DataValidationError("OOF predictions must be finite.")
    if key.family is ModelFamily.CLASSIFICATION and (
        ((predictions < 0.0) | (predictions > 1.0)).any()
    ):
        raise DataValidationError("OOF classifier probabilities must lie in [0, 1].")
    if key.family is ModelFamily.QUANTILE:
        count = len(key.quantiles)
        raw = predictions[:, :count]
        effective = predictions[:, count:]
        projected = frame[prediction_columns[-1]].to_numpy(dtype=bool)
        changed = np.not_equal(raw, effective).any(axis=1)
        if not np.array_equal(projected, changed):
            raise DataValidationError(
                "OOF QuantileProjected differs from raw/effective predictions."
            )
        if (np.diff(effective, axis=1) < 0.0).any():
            raise DataValidationError("OOF effective quantiles must be non-decreasing.")


def _sha256(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError(f"{name} must be normalized and timezone-naive.")
    return date


__all__ = [
    "OOFAssembler",
    "OOFAssemblyConfig",
    "OOFAssemblyReport",
    "OOFAssemblyResult",
    "OOFCollision",
    "OOFCollisionError",
    "OOFCollisionSummary",
    "OOFFoldCoverage",
    "OutOfFoldPredictionLabels",
]
