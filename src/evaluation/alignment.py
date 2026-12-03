"""Strict prediction-to-realized-label alignment for model evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

from config.constants import TARGET_MAX_RETURN, TARGET_TIME_TO_PEAK
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.models import ModelFamily, ModelPredictionSet
from src.models.predictions import (
    PredictionArtifactBundle,
    PredictionArtifactReader,
    expected_prediction_columns,
)
from src.models.predictions.contracts import (
    DATE_COLUMN,
    FAMILY_COLUMN,
    FOLD_COLUMN,
    HORIZON_COLUMN,
    IDENTITY_COLUMNS,
    PARTITION_COLUMN,
    SYMBOL_COLUMN,
    TARGET_COLUMN,
)
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    PartitionedTargetDatasetReader,
    TargetConfig,
    TargetDatasetReference,
    TargetDatasetFilter,
    TargetNameSchema,
)

from .contracts import EvaluationKey


class _PredictionReader(Protocol):
    def read(self, reference: ArtifactReference) -> PredictionArtifactBundle: ...


class _TargetReader(Protocol):
    def read_filtered_reference(
        self,
        reference: TargetDatasetReference,
        *,
        filter: TargetDatasetFilter | None = None,
    ) -> pd.DataFrame: ...


def evaluation_label_column(key: EvaluationKey) -> str:
    """Return the realized label evaluated for ``key``."""
    if not isinstance(key, EvaluationKey):
        raise TypeError("key must be EvaluationKey.")
    if key.model_key.family is ModelFamily.RANKING:
        return TARGET_RELEVANCE_GRADE
    return key.model_key.target_name


@dataclass(frozen=True, slots=True)
class PredictionLabelAlignmentReport:
    """Coverage and lineage audit for one successful alignment."""

    key: EvaluationKey
    prediction_rows: int
    target_rows_examined: int
    aligned_rows: int
    unused_target_rows: int
    symbols: tuple[str, ...]
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    prediction_fingerprint: str
    target_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, EvaluationKey):
            raise TypeError("key must be EvaluationKey.")
        for name in (
            "prediction_rows",
            "target_rows_examined",
            "aligned_rows",
            "unused_target_rows",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.prediction_rows <= 0 or self.aligned_rows != self.prediction_rows:
            raise ValueError("Every non-empty prediction row must be aligned.")
        if self.target_rows_examined < self.aligned_rows:
            raise ValueError("target_rows_examined cannot be below aligned_rows.")
        if self.unused_target_rows != self.target_rows_examined - self.aligned_rows:
            raise ValueError("unused_target_rows differs from target coverage.")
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
        for name in ("prediction_fingerprint", "target_fingerprint"):
            _sha256(getattr(self, name), name)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "prediction_rows": self.prediction_rows,
                    "target_rows_examined": self.target_rows_examined,
                    "aligned_rows": self.aligned_rows,
                    "unused_target_rows": self.unused_target_rows,
                    "symbols": symbols,
                    "start_date": start,
                    "end_date": end,
                    "predictions": self.prediction_fingerprint,
                    "targets": self.target_fingerprint,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class AlignedPredictionLabels:
    """Owned, validated observations for one model partition."""

    key: EvaluationKey
    values: pd.DataFrame
    label_column: str
    prediction_columns: tuple[str, ...]
    prediction_reference: ArtifactReference
    target_reference: TargetDatasetReference
    target_config: TargetConfig
    report: PredictionLabelAlignmentReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, EvaluationKey):
            raise TypeError("key must be EvaluationKey.")
        if not isinstance(self.values, pd.DataFrame) or self.values.empty:
            raise ValueError("values must be a non-empty DataFrame.")
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        if not isinstance(self.report, PredictionLabelAlignmentReport):
            raise TypeError("report must be PredictionLabelAlignmentReport.")
        if self.report.key != self.key:
            raise ValueError("report and aligned values must use the same key.")
        if not isinstance(self.prediction_reference, ArtifactReference):
            raise TypeError("prediction_reference must be ArtifactReference.")
        if (
            self.prediction_reference.stage is not ArtifactStage.PREDICTIONS
            or self.prediction_reference.name
            != f"model_predictions:{self.key.model_key.name}"
        ):
            raise ArtifactContractError(
                "prediction_reference differs from the evaluation identity."
            )
        if not isinstance(self.target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        label = evaluation_label_column(self.key)
        if self.label_column != label:
            raise ValueError("label_column differs from the model evaluation identity.")
        prediction_columns = tuple(self.prediction_columns)
        if prediction_columns != expected_prediction_columns(self.key.model_key):
            raise ValueError("prediction_columns differ from the model family schema.")
        schema = TargetNameSchema(self.target_config)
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
            label,
        )
        owned = self.values.copy(deep=True)
        owned.attrs = {}
        if not owned.columns.is_unique or tuple(owned.columns) != expected_columns:
            raise DataValidationError(
                "Aligned columns differ from the evaluation schema."
            )
        if not owned.index.equals(pd.RangeIndex(len(owned))):
            raise DataValidationError("Aligned observations require a RangeIndex.")
        keys = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
        if owned.duplicated(keys).any():
            raise DataValidationError("Aligned observation identities must be unique.")
        ordered = owned.sort_values(keys, kind="stable", ignore_index=True)
        if not owned.loc[:, keys].equals(ordered.loc[:, keys]):
            raise DataValidationError(
                "Aligned observations must use canonical ordering."
            )
        _validate_aligned_identity(owned, self.key, schema)
        _validate_prediction_values(owned, self.key, prediction_columns)
        _validate_label_values(owned[label], self.key, self.target_config)
        if len(owned) != self.report.aligned_rows:
            raise DataValidationError("Aligned values disagree with their report.")
        value_fingerprint = fingerprint(owned)
        object.__setattr__(self, "values", owned)
        object.__setattr__(self, "prediction_columns", prediction_columns)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "predictions": self.prediction_reference.artifact_id,
                    "targets": self.target_reference.dataset_id,
                    "target_config": asdict(self.target_config),
                    "report": self.report.data_fingerprint,
                    "values": value_fingerprint,
                }
            ),
        )

    @property
    def labels(self) -> pd.Series:
        """Return a defensive copy of the realized label vector."""
        return self.values[self.label_column].copy(deep=True)

    @property
    def predictions(self) -> pd.DataFrame:
        """Return a defensive copy of family-specific predictions."""
        return self.values.loc[:, self.prediction_columns].copy(deep=True)


@dataclass(frozen=True, slots=True)
class PredictionLabelAlignmentResult:
    """Memory-conscious result for one completed artifact alignment."""

    aligned: AlignedPredictionLabels

    def __post_init__(self) -> None:
        if not isinstance(self.aligned, AlignedPredictionLabels):
            raise TypeError("aligned must be AlignedPredictionLabels.")

    @property
    def report(self) -> PredictionLabelAlignmentReport:
        """Expose the audit without retaining either loaded source payload."""
        return self.aligned.report


class PredictionLabelAligner:
    """Read artifacts and construct exact held-out prediction/label observations."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        prediction_reader: _PredictionReader | None = None,
        target_reader: _TargetReader | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.prediction_reader = prediction_reader or PredictionArtifactReader(paths)
        self.target_reader = target_reader or PartitionedTargetDatasetReader(paths)
        if not callable(getattr(self.prediction_reader, "read", None)):
            raise TypeError("prediction_reader must provide read().")
        if not callable(getattr(self.target_reader, "read_filtered_reference", None)):
            raise TypeError("target_reader must provide read_filtered_reference().")

    def align(
        self,
        key: EvaluationKey,
        prediction_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
    ) -> PredictionLabelAlignmentResult:
        """Read, verify, and align one persisted prediction partition."""
        if not isinstance(key, EvaluationKey):
            raise TypeError("key must be EvaluationKey.")
        if not isinstance(prediction_reference, ArtifactReference):
            raise TypeError("prediction_reference must be ArtifactReference.")
        if not isinstance(target_reference, TargetDatasetReference):
            raise TypeError("target_reference must be TargetDatasetReference.")
        bundle = self.prediction_reader.read(prediction_reference)
        if not isinstance(bundle, PredictionArtifactBundle):
            raise ArtifactContractError("Prediction reader returned an invalid bundle.")
        if bundle.reference != prediction_reference:
            raise ArtifactContractError("Prediction reader returned different lineage.")
        prediction_set = bundle.prediction_set
        if prediction_set.key != key.model_key:
            raise ArtifactContractError(
                "Prediction artifact differs from EvaluationKey."
            )
        target_config = self._load_target_config(target_reference)
        prediction_frame = self._partition_frame(prediction_set, key)
        schema = TargetNameSchema(target_config)
        label = evaluation_label_column(key)
        self._validate_route(key, target_config, label)
        target_columns = (
            schema.date,
            schema.symbol,
            schema.horizon,
            schema.entry_date,
            schema.entry_price,
            schema.label_end_date,
            schema.label_available,
            label,
        )
        target_frame = self.target_reader.read_filtered_reference(
            target_reference,
            filter=TargetDatasetFilter(
                symbols=tuple(
                    sorted(prediction_frame[SYMBOL_COLUMN].unique().tolist())
                ),
                horizons=(key.model_key.horizon,),
                date_start=prediction_frame[DATE_COLUMN].min(),
                date_end=prediction_frame[DATE_COLUMN].max(),
                available=None,
                columns=target_columns,
            ),
        )
        aligned = self.align_loaded(
            key,
            prediction_set,
            target_frame,
            prediction_reference=prediction_reference,
            target_reference=target_reference,
            target_config=target_config,
        )
        return PredictionLabelAlignmentResult(aligned)

    def align_loaded(
        self,
        key: EvaluationKey,
        prediction_set: ModelPredictionSet,
        target_frame: pd.DataFrame,
        *,
        prediction_reference: ArtifactReference,
        target_reference: TargetDatasetReference,
        target_config: TargetConfig,
    ) -> AlignedPredictionLabels:
        """Align already-loaded validated inputs; useful for testing and reuse."""
        if not isinstance(key, EvaluationKey):
            raise TypeError("key must be EvaluationKey.")
        if not isinstance(prediction_set, ModelPredictionSet):
            raise TypeError("prediction_set must be ModelPredictionSet.")
        if prediction_set.key != key.model_key:
            raise ArtifactContractError("Prediction set differs from EvaluationKey.")
        if (
            not isinstance(prediction_reference, ArtifactReference)
            or prediction_reference.stage is not ArtifactStage.PREDICTIONS
            or prediction_reference.name != f"model_predictions:{key.model_key.name}"
        ):
            raise ArtifactContractError(
                "Prediction artifact reference differs from EvaluationKey."
            )
        if not isinstance(target_frame, pd.DataFrame) or target_frame.empty:
            raise DataValidationError("No target rows were available for alignment.")
        if not isinstance(target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        label = evaluation_label_column(key)
        self._validate_route(key, target_config, label)
        prediction_frame = self._partition_frame(prediction_set, key)
        schema = TargetNameSchema(target_config)
        target_columns = (
            schema.date,
            schema.symbol,
            schema.horizon,
            schema.entry_date,
            schema.entry_price,
            schema.label_end_date,
            schema.label_available,
            label,
        )
        if not target_frame.columns.is_unique or any(
            name not in target_frame for name in target_columns
        ):
            raise DataValidationError(
                "Target projection differs from alignment schema."
            )
        targets = target_frame.loc[:, target_columns].copy(deep=True)
        target_keys = [schema.date, schema.symbol, schema.horizon]
        if targets.duplicated(target_keys).any():
            raise DataValidationError(
                "Targets contain duplicate observation identities."
            )
        prediction_keys = [DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN]
        joined = prediction_frame.merge(
            targets,
            left_on=prediction_keys,
            right_on=target_keys,
            how="left",
            validate="one_to_one",
            indicator=True,
            sort=False,
        )
        unmatched = joined["_merge"].ne("both")
        if unmatched.any():
            raise DataValidationError(
                f"{int(unmatched.sum())} prediction rows have no exact target label."
            )
        if not is_bool_dtype(joined[schema.label_available].dtype):
            raise DataValidationError("LabelAvailable must use boolean dtype.")
        unavailable = ~joined[schema.label_available]
        if unavailable.any():
            raise DataValidationError(
                f"{int(unavailable.sum())} prediction rows have unavailable labels."
            )
        joined = joined.drop(columns="_merge")
        joined = joined.sort_values(
            prediction_keys,
            kind="stable",
            ignore_index=True,
        )
        prediction_columns = expected_prediction_columns(key.model_key)
        output_columns = (
            *IDENTITY_COLUMNS,
            *prediction_columns,
            schema.entry_date,
            schema.entry_price,
            schema.label_end_date,
            schema.label_available,
            label,
        )
        joined = joined.loc[:, output_columns]
        prediction_fingerprint = fingerprint(prediction_frame)
        target_fingerprint = fingerprint(targets)
        report = PredictionLabelAlignmentReport(
            key=key,
            prediction_rows=len(prediction_frame),
            target_rows_examined=len(targets),
            aligned_rows=len(joined),
            unused_target_rows=len(targets) - len(joined),
            symbols=tuple(sorted(joined[SYMBOL_COLUMN].unique().tolist())),
            start_date=joined[DATE_COLUMN].min(),
            end_date=joined[DATE_COLUMN].max(),
            prediction_fingerprint=prediction_fingerprint,
            target_fingerprint=target_fingerprint,
        )
        return AlignedPredictionLabels(
            key=key,
            values=joined,
            label_column=label,
            prediction_columns=prediction_columns,
            prediction_reference=prediction_reference,
            target_reference=target_reference,
            target_config=target_config,
            report=report,
        )

    def _load_target_config(
        self,
        reference: TargetDatasetReference,
    ) -> TargetConfig:
        manifest = reference.load(Path(self.paths.data_dir))
        try:
            values: Mapping[str, object] = manifest.target_config
            return TargetConfig(**dict(values))
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Target artifact contains an invalid TargetConfig."
            ) from error

    @staticmethod
    def _partition_frame(
        prediction_set: ModelPredictionSet,
        key: EvaluationKey,
    ) -> pd.DataFrame:
        values = prediction_set.values
        selected = values.loc[values[PARTITION_COLUMN].eq(key.partition.value)].copy(
            deep=True
        )
        if selected.empty:
            raise DataValidationError(
                f"Prediction artifact has no {key.partition.value} rows."
            )
        return selected.reset_index(drop=True)

    @staticmethod
    def _validate_route(
        key: EvaluationKey,
        config: TargetConfig,
        label: str,
    ) -> None:
        if key.model_key.horizon not in config.horizons:
            raise ArtifactContractError("Model horizon is absent from target lineage.")
        schema = TargetNameSchema(config)
        family = key.model_key.family
        try:
            route = schema.route_for_target(
                key.model_key.horizon, key.model_key.target_name
            )
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Model target is absent from target lineage."
            ) from error
        expected_route = {
            ModelFamily.QUANTILE: "quantile",
            ModelFamily.CLASSIFICATION: "classification",
            ModelFamily.RANKING: "ranking",
        }[family]
        expected_label = (
            TARGET_RELEVANCE_GRADE
            if family is ModelFamily.RANKING
            else key.model_key.target_name
        )
        if route != expected_route or label != expected_label:
            raise ArtifactContractError("Model family and target label route disagree.")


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


def _validate_aligned_identity(
    frame: pd.DataFrame,
    key: EvaluationKey,
    schema: TargetNameSchema,
) -> None:
    dates = frame[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or not dates.eq(dates.dt.normalize()).all()
        or getattr(dates.dt, "tz", None) is not None
    ):
        raise DataValidationError("Aligned Date values are invalid.")
    if not frame[HORIZON_COLUMN].eq(key.model_key.horizon).all():
        raise DataValidationError("Aligned Horizon differs from EvaluationKey.")
    if not frame[FOLD_COLUMN].eq(key.model_key.fold_id).all():
        raise DataValidationError("Aligned Fold differs from EvaluationKey.")
    if not frame[PARTITION_COLUMN].eq(key.partition.value).all():
        raise DataValidationError("Aligned Partition differs from EvaluationKey.")
    if not frame[TARGET_COLUMN].eq(key.model_key.target_name).all():
        raise DataValidationError("Aligned Target differs from EvaluationKey.")
    if not frame[FAMILY_COLUMN].eq(key.model_key.family.value).all():
        raise DataValidationError("Aligned ModelFamily differs from EvaluationKey.")
    if (
        frame[SYMBOL_COLUMN].isna().any()
        or frame[SYMBOL_COLUMN].str.strip().eq("").any()
    ):
        raise DataValidationError("Aligned Symbol values cannot be missing or blank.")
    if (
        not is_bool_dtype(frame[schema.label_available].dtype)
        or not frame[schema.label_available].all()
    ):
        raise DataValidationError("Aligned observations require available labels.")
    entry = frame[schema.entry_date]
    end = frame[schema.label_end_date]
    if (
        not pd.api.types.is_datetime64_any_dtype(entry.dtype)
        or not pd.api.types.is_datetime64_any_dtype(end.dtype)
        or entry.isna().any()
        or end.isna().any()
        or getattr(entry.dt, "tz", None) is not None
        or getattr(end.dt, "tz", None) is not None
        or not entry.eq(entry.dt.normalize()).all()
        or not end.eq(end.dt.normalize()).all()
        or (entry <= dates).any()
        or (end < entry).any()
    ):
        raise DataValidationError("Aligned target audit dates are invalid.")
    prices = frame[schema.entry_price].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(prices).all() or (prices <= 0.0).any():
        raise DataValidationError(
            "Aligned EntryPrice values must be finite and positive."
        )


def _validate_prediction_values(
    frame: pd.DataFrame,
    key: EvaluationKey,
    columns: tuple[str, ...],
) -> None:
    if key.model_key.family is ModelFamily.QUANTILE:
        if not is_bool_dtype(frame[columns[-1]].dtype):
            raise DataValidationError("QuantileProjected must use boolean dtype.")
        numeric_columns = columns[:-1]
    else:
        numeric_columns = columns
    values = frame.loc[:, numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise DataValidationError("Aligned predictions must be finite.")
    if key.model_key.family is ModelFamily.CLASSIFICATION and (
        ((values < 0.0) | (values > 1.0)).any()
    ):
        raise DataValidationError("Aligned probabilities must lie in [0, 1].")


def _validate_label_values(
    labels: pd.Series,
    key: EvaluationKey,
    config: TargetConfig,
) -> None:
    if not is_numeric_dtype(labels.dtype) or is_bool_dtype(labels.dtype):
        raise DataValidationError("Aligned labels must use a numeric dtype.")
    values = labels.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all():
        raise DataValidationError("Aligned labels must be finite.")
    family = key.model_key.family
    if family is ModelFamily.CLASSIFICATION:
        if not np.isin(values, (0.0, 1.0)).all():
            raise DataValidationError("Classification labels must be binary.")
        return
    if family is ModelFamily.RANKING:
        if (
            not is_integer_dtype(labels.dtype)
            or (values < 0.0).any()
            or (values >= config.relevance_grade_count).any()
        ):
            raise DataValidationError("Ranking labels are invalid relevance grades.")
        return
    target = key.model_key.target_name
    columns = TargetNameSchema(config).for_horizon(key.model_key.horizon)
    if target == TARGET_MAX_RETURN and (values <= -1.0).any():
        raise DataValidationError("Maximum-return labels must exceed -1.")
    if target in columns.loss_magnitude_targets and (
        (values < 0.0).any() or (values > 1.0).any()
    ):
        raise DataValidationError("Loss-magnitude labels must lie in [0, 1].")
    if target == TARGET_TIME_TO_PEAK and (
        (values < 1.0).any()
        or (values > key.model_key.horizon).any()
        or not np.equal(values, np.floor(values)).all()
    ):
        raise DataValidationError("Time-to-peak labels must be integer candle offsets.")


__all__ = [
    "AlignedPredictionLabels",
    "PredictionLabelAligner",
    "PredictionLabelAlignmentReport",
    "PredictionLabelAlignmentResult",
    "evaluation_label_column",
]
