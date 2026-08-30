"""Immutable contracts for model prediction tables and artifacts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.artifacts import ArtifactManifest, ArtifactReference, ArtifactStage
from src.core.cache import fingerprint

from ..contracts import ModelFamily, ModelKey
from ..quantile import quantile_label


PREDICTION_ARTIFACT_SCHEMA_VERSION = "1"
PREDICTION_ARTIFACT_FORMAT_VERSION = "1"
PREDICTION_PAYLOAD = "predictions.joblib"

DATE_COLUMN = "Date"
SYMBOL_COLUMN = "Symbol"
HORIZON_COLUMN = "Horizon"
FOLD_COLUMN = "Fold"
PARTITION_COLUMN = "Partition"
TARGET_COLUMN = "Target"
FAMILY_COLUMN = "ModelFamily"
IDENTITY_COLUMNS = (
    DATE_COLUMN,
    SYMBOL_COLUMN,
    HORIZON_COLUMN,
    FOLD_COLUMN,
    PARTITION_COLUMN,
    TARGET_COLUMN,
    FAMILY_COLUMN,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class PredictionPartition(StrEnum):
    """Leakage role of rows emitted from one walk-forward fold."""

    VALIDATION = "validation"
    TEST = "test"


def quantile_prediction_columns(key: ModelKey) -> tuple[str, ...]:
    """Return raw and effective columns for one joint-quantile model key."""
    if not isinstance(key, ModelKey) or key.family is not ModelFamily.QUANTILE:
        raise ValueError("A quantile model key is required.")
    labels = tuple(quantile_label(value) for value in key.quantiles)
    return (
        *(f"Raw_{label}" for label in labels),
        *labels,
        "QuantileProjected",
    )


def expected_prediction_columns(key: ModelKey) -> tuple[str, ...]:
    """Return the exact family-specific persisted prediction schema."""
    if not isinstance(key, ModelKey):
        raise TypeError("key must be ModelKey.")
    if key.family is ModelFamily.QUANTILE:
        return quantile_prediction_columns(key)
    if key.family is ModelFamily.CLASSIFICATION:
        return ("RawProbability", "CalibratedProbability")
    if key.family is ModelFamily.RANKING:
        return ("RankingScore", "Rank")
    raise ValueError(f"Unsupported model family: {key.family!r}.")


@dataclass(frozen=True, slots=True)
class ModelPredictionSet:
    """Validation/test predictions from one model and its exact fold dataset."""

    key: ModelKey
    values: pd.DataFrame
    model_reference: ArtifactReference
    dataset_reference: ArtifactReference
    dataset_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        if (
            not isinstance(self.model_reference, ArtifactReference)
            or self.model_reference.stage is not ArtifactStage.MODELS
        ):
            raise ValueError("model_reference must identify a model artifact.")
        if (
            not isinstance(self.dataset_reference, ArtifactReference)
            or self.dataset_reference.stage is not ArtifactStage.DATASETS
        ):
            raise ValueError("dataset_reference must identify a dataset artifact.")
        if not isinstance(self.dataset_fingerprint, str) or not _SHA256.fullmatch(
            self.dataset_fingerprint
        ):
            raise ValueError("dataset_fingerprint must be a SHA-256 fingerprint.")
        expected_model_name = f"trained_model:{self.key.name}"
        expected_dataset_name = (
            f"model_dataset:{self.key.target_name}:"
            f"h{self.key.horizon}:f{self.key.fold_id}"
        )
        if self.model_reference.name != expected_model_name:
            raise ValueError("model_reference differs from the model key.")
        if self.dataset_reference.name != expected_dataset_name:
            raise ValueError("dataset_reference differs from the model key.")
        frame = self._validated_frame(self.values)
        object.__setattr__(self, "values", frame)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "model_artifact": self.model_reference.artifact_id,
                    "dataset_artifact": self.dataset_reference.artifact_id,
                    "dataset_fingerprint": self.dataset_fingerprint,
                    "values": fingerprint(frame),
                }
            ),
        )

    def _validated_frame(self, value: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(value, pd.DataFrame) or value.empty:
            raise ValueError("Prediction values must be a non-empty DataFrame.")
        expected = (*IDENTITY_COLUMNS, *expected_prediction_columns(self.key))
        if tuple(value.columns) != expected or not value.columns.is_unique:
            raise ValueError("Prediction columns differ from the family schema.")
        frame = value.copy(deep=True)
        frame.attrs = {}
        dates = frame[DATE_COLUMN]
        if (
            not pd.api.types.is_datetime64_any_dtype(dates.dtype)
            or dates.isna().any()
            or not dates.eq(dates.dt.normalize()).all()
            or getattr(dates.dt, "tz", None) is not None
        ):
            raise ValueError(
                "Prediction Date values must be normalized and timezone-naive."
            )
        symbols = frame[SYMBOL_COLUMN].astype("string")
        if symbols.isna().any() or symbols.str.strip().eq("").any():
            raise ValueError("Prediction Symbol values cannot be missing or blank.")
        frame[SYMBOL_COLUMN] = symbols
        if not frame[HORIZON_COLUMN].eq(self.key.horizon).all():
            raise ValueError("Prediction Horizon differs from the model key.")
        if not frame[FOLD_COLUMN].eq(self.key.fold_id).all():
            raise ValueError("Prediction Fold differs from the model key.")
        if not frame[TARGET_COLUMN].eq(self.key.target_name).all():
            raise ValueError("Prediction Target differs from the model key.")
        if not frame[FAMILY_COLUMN].eq(self.key.family.value).all():
            raise ValueError("Prediction ModelFamily differs from the model key.")
        allowed = {value.value for value in PredictionPartition}
        if set(frame[PARTITION_COLUMN].unique()) != allowed:
            raise ValueError(
                "Prediction rows must contain both validation and test partitions."
            )
        if frame.duplicated(
            [PARTITION_COLUMN, DATE_COLUMN, SYMBOL_COLUMN, HORIZON_COLUMN, FOLD_COLUMN]
        ).any():
            raise ValueError(
                "Prediction rows contain duplicate observation identities."
            )
        self._validate_family_values(frame)
        partition_order = pd.Categorical(
            frame[PARTITION_COLUMN],
            categories=[value.value for value in PredictionPartition],
            ordered=True,
        )
        frame = (
            frame.assign(_partition_order=partition_order)
            .sort_values(
                ["_partition_order", DATE_COLUMN, SYMBOL_COLUMN],
                kind="stable",
                ignore_index=True,
            )
            .drop(columns="_partition_order")
        )
        return frame

    def _validate_family_values(self, frame: pd.DataFrame) -> None:
        prediction_columns = expected_prediction_columns(self.key)
        if self.key.family is ModelFamily.QUANTILE:
            projected_column = prediction_columns[-1]
            projected = frame[projected_column]
            if not pd.api.types.is_bool_dtype(projected.dtype):
                raise ValueError("QuantileProjected must use boolean dtype.")
            numeric_columns = prediction_columns[:-1]
            numeric = frame.loc[:, numeric_columns].to_numpy(dtype=np.float64)
            if not np.isfinite(numeric).all():
                raise ValueError("Quantile predictions must be finite.")
            count = len(self.key.quantiles)
            raw = numeric[:, :count]
            effective = numeric[:, count:]
            changed = np.not_equal(raw, effective).any(axis=1)
            if not np.array_equal(projected.to_numpy(dtype=bool), changed):
                raise ValueError("QuantileProjected differs from raw/effective values.")
            if (np.diff(effective[changed], axis=1) < 0.0).any():
                raise ValueError("Projected quantile rows must be non-decreasing.")
            return
        numeric = frame.loc[:, prediction_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise ValueError("Prediction values must be finite.")
        if self.key.family is ModelFamily.CLASSIFICATION:
            if ((numeric < 0.0) | (numeric > 1.0)).any():
                raise ValueError("Classifier probabilities must lie in [0, 1].")
            return
        ranks = numeric[:, 1]
        if (ranks < 1.0).any() or not np.equal(ranks, np.floor(ranks)).all():
            raise ValueError("Ranking Rank values must be positive integers.")
        for _, group in frame.groupby(
            [PARTITION_COLUMN, DATE_COLUMN],
            sort=False,
        ):
            observed = np.sort(group["Rank"].to_numpy(dtype=np.int64))
            expected = np.arange(1, len(group) + 1, dtype=np.int64)
            if not np.array_equal(observed, expected):
                raise ValueError(
                    "Ranking Rank must be complete and unique within every date."
                )

    @property
    def partitions(self) -> tuple[PredictionPartition, ...]:
        return tuple(
            PredictionPartition(value)
            for value in self.values[PARTITION_COLUMN].drop_duplicates()
        )


@dataclass(frozen=True, slots=True)
class PredictionArtifactWriteResult:
    """Result of atomically publishing one prediction generation."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    prediction_set: ModelPredictionSet
    reused: bool


@dataclass(frozen=True, slots=True)
class PredictionArtifactBundle:
    """Checksum-verified prediction payload and manifest."""

    prediction_set: ModelPredictionSet
    manifest: ArtifactManifest
    reference: ArtifactReference

    def __post_init__(self) -> None:
        if not isinstance(self.prediction_set, ModelPredictionSet):
            raise TypeError("prediction_set must be ModelPredictionSet.")
        if not isinstance(self.manifest, ArtifactManifest):
            raise TypeError("manifest must be ArtifactManifest.")
        if not isinstance(self.reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        if self.manifest.artifact_id != self.reference.artifact_id:
            raise ValueError("Prediction manifest and reference differ.")


def prediction_columns_json(key: ModelKey) -> str:
    """Serialize the family-specific schema for manifest identity checks."""
    return json.dumps(expected_prediction_columns(key), separators=(",", ":"))
