"""Leakage-safe temporal calibration partitions for production classifiers."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError
from src.core.provenance import configuration_fingerprint
from src.targets import TargetNameSchema
from src.validation import JoinedObservationTable

from src.models.contracts import ModelFamily
from .configuration import ProductionRefitConfig
from .contracts import ProductionModelKey


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_HORIZON_COLUMN = "Horizon"


class CalibrationPartitionRole(StrEnum):
    """Mutually exclusive roles in final classifier training."""

    BASE_ESTIMATOR = "base_estimator"
    ISOTONIC_CALIBRATION = "isotonic_calibration"


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _binary_target(frame: pd.DataFrame, target_name: str) -> np.ndarray:
    try:
        values = frame[target_name].to_numpy(dtype=np.float64, na_value=np.nan)
    except (KeyError, TypeError, ValueError) as error:
        raise DataValidationError(
            f"Classifier target {target_name!r} must be numeric."
        ) from error
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or not np.isin(values, (0.0, 1.0)).all()
    ):
        raise DataValidationError(
            f"Classifier target {target_name!r} must contain finite zero/one labels."
        )
    return values.astype(np.int8, copy=False)


def _dates(frame: pd.DataFrame) -> tuple[pd.Timestamp, ...]:
    return tuple(pd.Timestamp(value) for value in frame[DATE_COLUMN].drop_duplicates())


def _validate_normalized_dates(frame: pd.DataFrame) -> None:
    dates = frame[DATE_COLUMN]
    if (
        not is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.equals(dates.dt.normalize())
    ):
        raise DataValidationError(
            "Date must contain normalized timezone-naive datetime values."
        )


def _validate_normalized_symbols(frame: pd.DataFrame) -> None:
    symbols = frame[SYMBOL_COLUMN]
    if symbols.isna().any():
        raise DataValidationError("Symbol cannot contain missing values.")
    normalized = symbols.map(
        lambda value: unicodedata.normalize("NFC", str(value)).strip()
    )
    if normalized.eq("").any() or not normalized.equals(symbols.astype(str)):
        raise DataValidationError(
            "Symbol values must be stripped, normalized, non-blank strings."
        )


@dataclass(frozen=True, slots=True)
class CalibrationObservationPartition:
    """One complete-date observation partition with class and value identity."""

    role: CalibrationPartitionRole
    key: ProductionModelKey
    observations: pd.DataFrame = field(repr=False, compare=False)
    observation_fingerprint: str = field(init=False)
    dates: tuple[pd.Timestamp, ...] = field(init=False)
    positives: int = field(init=False)
    negatives: int = field(init=False)

    def __post_init__(self) -> None:
        try:
            role = CalibrationPartitionRole(self.role)
        except (TypeError, ValueError) as error:
            raise ValueError("Calibration partition role is unsupported.") from error
        if (
            not isinstance(self.key, ProductionModelKey)
            or self.key.family is not ModelFamily.CLASSIFICATION
        ):
            raise ValueError("Calibration partitions require a classifier key.")
        if not isinstance(self.observations, pd.DataFrame):
            raise TypeError("observations must be a pandas DataFrame.")
        frame = self.observations.copy(deep=True)
        if frame.empty or not frame.index.equals(pd.RangeIndex(len(frame))):
            raise ValueError(
                "Calibration observations must be non-empty with a RangeIndex."
            )
        required = (
            DATE_COLUMN,
            SYMBOL_COLUMN,
            _HORIZON_COLUMN,
            "LabelAvailable",
            self.key.target_name,
        )
        if (
            not frame.columns.is_unique
            or any(name not in frame for name in required)
            or frame.duplicated(
                [DATE_COLUMN, SYMBOL_COLUMN, _HORIZON_COLUMN]
            ).any()
            or not frame["LabelAvailable"].eq(True).all()  # noqa: E712
            or set(frame[_HORIZON_COLUMN].unique()) != {self.key.horizon}
        ):
            raise ValueError(
                "Calibration observations violate identity or maturity contracts."
            )
        _validate_normalized_dates(frame)
        _validate_normalized_symbols(frame)
        if (
            not is_bool_dtype(frame["LabelAvailable"].dtype)
            or not pd.api.types.is_integer_dtype(frame[_HORIZON_COLUMN].dtype)
        ):
            raise ValueError(
                "Calibration maturity must be boolean and horizon must be integer."
            )
        expected = frame.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        if not frame.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]].equals(
            expected.loc[:, [DATE_COLUMN, SYMBOL_COLUMN]]
        ):
            raise ValueError("Calibration observations must be sorted by Date/Symbol.")
        labels = _binary_target(frame, self.key.target_name)
        dates = _dates(frame)
        if not dates:
            raise ValueError("Calibration partitions require at least one date.")
        positives = int(labels.sum())
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "observations", frame)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "positives", positives)
        object.__setattr__(self, "negatives", len(labels) - positives)
        object.__setattr__(self, "observation_fingerprint", fingerprint(frame))

    @property
    def rows(self) -> int:
        return len(self.observations)

    @property
    def start_date(self) -> pd.Timestamp:
        return self.dates[0]

    @property
    def end_date(self) -> pd.Timestamp:
        return self.dates[-1]


@dataclass(frozen=True, slots=True)
class TemporalCalibrationSplit:
    """Non-overlapping base-estimator and isotonic-calibration observations."""

    key: ProductionModelKey
    base_estimator: CalibrationObservationPartition
    calibration: CalibrationObservationPartition
    source_observation_fingerprint: str
    configuration_fingerprint: str
    input_rows: int
    mature_rows: int
    unavailable_rows: int
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.key, ProductionModelKey)
            or self.key.family is not ModelFamily.CLASSIFICATION
        ):
            raise ValueError("Temporal calibration splits require a classifier key.")
        if (
            not isinstance(self.base_estimator, CalibrationObservationPartition)
            or self.base_estimator.key != self.key
            or self.base_estimator.role
            is not CalibrationPartitionRole.BASE_ESTIMATOR
            or not isinstance(self.calibration, CalibrationObservationPartition)
            or self.calibration.key != self.key
            or self.calibration.role
            is not CalibrationPartitionRole.ISOTONIC_CALIBRATION
        ):
            raise ValueError("Calibration split partitions do not match the key/roles.")
        if (
            not self.base_estimator.end_date < self.calibration.start_date
            or set(self.base_estimator.dates).intersection(self.calibration.dates)
            or tuple(self.base_estimator.observations.columns)
            != tuple(self.calibration.observations.columns)
        ):
            raise ValueError(
                "Base-estimator and calibration dates must be strictly disjoint."
            )
        source = _sha256(
            self.source_observation_fingerprint,
            "source_observation_fingerprint",
        )
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        counts: list[int] = []
        for name in ("input_rows", "mature_rows", "unavailable_rows"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
            counts.append(value)
        if (
            self.input_rows != self.mature_rows + self.unavailable_rows
            or self.mature_rows
            != self.base_estimator.rows + self.calibration.rows
        ):
            raise ValueError("Calibration split row accounting is inconsistent.")
        object.__setattr__(self, "source_observation_fingerprint", source)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "source": source,
                    "base": self.base_estimator.observation_fingerprint,
                    "calibration": self.calibration.observation_fingerprint,
                    "base_dates": self.base_estimator.dates,
                    "calibration_dates": self.calibration.dates,
                    "configuration": configuration,
                    "input_rows": self.input_rows,
                    "mature_rows": self.mature_rows,
                    "unavailable_rows": self.unavailable_rows,
                }
            ),
        )


class TemporalClassifierCalibrationSplitter:
    """Reserve the latest complete dates for production isotonic calibration."""

    def __init__(self, config: ProductionRefitConfig | None = None) -> None:
        self.config = config or ProductionRefitConfig()
        if not isinstance(self.config, ProductionRefitConfig):
            raise TypeError("config must be ProductionRefitConfig.")

    def split(
        self,
        observations: JoinedObservationTable | pd.DataFrame,
        key: ProductionModelKey,
    ) -> TemporalCalibrationSplit:
        """Create one deterministic classifier fit/calibration partition."""
        self._validate_key(key)
        frame = self._input_frame(observations, target_name=key.target_name)
        input_rows = int((frame[_HORIZON_COLUMN] == key.horizon).sum())
        horizon = frame.loc[frame[_HORIZON_COLUMN] == key.horizon].copy(deep=True)
        if horizon.empty:
            raise DataValidationError(f"Horizon {key.horizon} has no observations.")
        available = horizon.loc[horizon["LabelAvailable"]].copy(deep=True)
        unavailable_rows = len(horizon) - len(available)
        if available.empty:
            raise DataValidationError(
                f"No mature labels exist for {key.target_name} at horizon {key.horizon}."
            )
        available = available.sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN],
            kind="stable",
            ignore_index=True,
        )
        _binary_target(available, key.target_name)
        unique_dates = _dates(available)
        policy = self.config.calibration_split
        calibration_date_count = min(
            policy.calibration_dates,
            len(unique_dates) - policy.minimum_training_dates,
        )
        if calibration_date_count < policy.minimum_calibration_dates:
            raise DataValidationError(
                "Mature observations do not provide sufficient non-overlapping "
                "training and calibration dates."
            )
        boundary = unique_dates[-calibration_date_count]
        base_frame = available.loc[available[DATE_COLUMN] < boundary].reset_index(
            drop=True
        )
        calibration_frame = available.loc[
            available[DATE_COLUMN] >= boundary
        ].reset_index(drop=True)
        base = CalibrationObservationPartition(
            CalibrationPartitionRole.BASE_ESTIMATOR,
            key,
            base_frame,
        )
        calibration = CalibrationObservationPartition(
            CalibrationPartitionRole.ISOTONIC_CALIBRATION,
            key,
            calibration_frame,
        )
        self._validate_sufficiency(base, calibration)
        source_fingerprint = fingerprint(available)
        return TemporalCalibrationSplit(
            key=key,
            base_estimator=base,
            calibration=calibration,
            source_observation_fingerprint=source_fingerprint,
            configuration_fingerprint=configuration_fingerprint(policy),
            input_rows=input_rows,
            mature_rows=len(available),
            unavailable_rows=unavailable_rows,
        )

    def split_all(
        self,
        observations: JoinedObservationTable | pd.DataFrame,
    ) -> tuple[TemporalCalibrationSplit, ...]:
        """Split every configured classifier target and horizon deterministically."""
        return tuple(
            self.split(observations, key)
            for key in self.config.expected_model_keys()
            if key.family is ModelFamily.CLASSIFICATION
        )

    def _input_frame(
        self,
        observations: JoinedObservationTable | pd.DataFrame,
        *,
        target_name: str,
    ) -> pd.DataFrame:
        if isinstance(observations, JoinedObservationTable):
            if observations.schema.target_config != self.config.target:
                raise DataValidationError(
                    "Observation target configuration differs from refit config."
                )
            frame = observations.dataframe.copy(deep=True)
        elif isinstance(observations, pd.DataFrame):
            frame = observations.copy(deep=True)
        else:
            raise TypeError(
                "observations must be JoinedObservationTable or pandas DataFrame."
            )
        required = {
            DATE_COLUMN,
            SYMBOL_COLUMN,
            _HORIZON_COLUMN,
            "LabelAvailable",
            target_name,
        }
        if frame.empty or not frame.columns.is_unique or not required.issubset(frame):
            raise DataValidationError(
                "Calibration input is empty or lacks required identity/label columns."
            )
        _validate_normalized_dates(frame)
        _validate_normalized_symbols(frame)
        if not is_bool_dtype(frame["LabelAvailable"].dtype) or frame[
            "LabelAvailable"
        ].isna().any():
            raise DataValidationError(
                "LabelAvailable must contain non-missing booleans."
            )
        horizons = frame[_HORIZON_COLUMN]
        if (
            horizons.isna().any()
            or not pd.api.types.is_integer_dtype(horizons.dtype)
            or frame.duplicated(
                [DATE_COLUMN, SYMBOL_COLUMN, _HORIZON_COLUMN]
            ).any()
        ):
            raise DataValidationError(
                "Calibration observations require unique integer Date/Symbol/Horizon keys."
            )
        return frame

    def _validate_key(self, key: ProductionModelKey) -> None:
        if not isinstance(key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        target_columns = TargetNameSchema(self.config.target).for_horizon(
            key.horizon
        ).classification
        if (
            key.family is not ModelFamily.CLASSIFICATION
            or key.horizon not in self.config.horizons
            or key.target_name not in target_columns
        ):
            raise ValueError(
                "Calibration splitting requires a configured classifier target/horizon."
            )

    def _validate_sufficiency(
        self,
        base: CalibrationObservationPartition,
        calibration: CalibrationObservationPartition,
    ) -> None:
        policy = self.config.calibration_split
        if len(base.dates) < policy.minimum_training_dates:
            raise DataValidationError(
                "Base-estimator partition has insufficient training dates."
            )
        if len(calibration.dates) < policy.minimum_calibration_dates:
            raise DataValidationError(
                "Isotonic partition has insufficient calibration dates."
            )
        if base.positives == 0 or base.negatives == 0:
            raise DataValidationError(
                "Base-estimator partition must contain both classifier classes."
            )
        if (
            calibration.rows < policy.minimum_samples
            or calibration.positives < policy.minimum_positives
            or calibration.negatives < policy.minimum_negatives
        ):
            raise DataValidationError(
                "Isotonic partition does not satisfy configured row and class limits."
            )


__all__ = [
    "CalibrationObservationPartition",
    "CalibrationPartitionRole",
    "TemporalCalibrationSplit",
    "TemporalClassifierCalibrationSplitter",
]
