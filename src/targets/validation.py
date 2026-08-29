"""Authoritative validation contracts for target-table lifecycle stages."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
)

from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError

from .configuration import TargetConfig
from .schema import TargetNameSchema


TargetValidationStage: TypeAlias = Literal["forward_path", "binary", "complete"]


@dataclass(frozen=True, slots=True)
class TargetValidationReport:
    """Auditable summary returned after successful target validation."""

    stage: TargetValidationStage
    rows: int
    available_rows: int
    unavailable_rows: int
    symbols: tuple[str, ...]
    horizons: tuple[int, ...]
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    schema_version: str
    data_fingerprint: str

    @property
    def availability_rate(self) -> float:
        """Return the fraction of rows with complete forward labels."""
        return self.available_rows / self.rows


@dataclass(frozen=True, slots=True)
class ValidatedTargetArrays:
    """Validated numeric views reused by downstream target generators."""

    available: np.ndarray = field(repr=False)
    horizons: np.ndarray = field(repr=False)
    maximum_return: np.ndarray = field(repr=False)
    maximum_drawdown: np.ndarray = field(repr=False)
    time_to_peak: np.ndarray = field(repr=False)


class TargetSetValidator:
    """Validate forward, binary, or complete long-format target tables."""

    def __init__(self, config: TargetConfig | None = None) -> None:
        self.config = config if config is not None else TargetConfig()
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")
        self.schema = TargetNameSchema(self.config)

    def validate(
        self,
        frame: pd.DataFrame,
        *,
        stage: TargetValidationStage = "complete",
    ) -> TargetValidationReport:
        """Validate ``frame`` and return its deterministic audit summary."""
        arrays = self.validate_arrays(frame, stage=stage)
        dates = frame[self.schema.date]
        symbols = tuple(sorted(frame[self.schema.symbol].unique().tolist()))
        horizons = tuple(
            sorted(int(value) for value in np.unique(arrays.horizons))
        )
        available_rows = int(arrays.available.sum())
        return TargetValidationReport(
            stage=stage,
            rows=len(frame),
            available_rows=available_rows,
            unavailable_rows=len(frame) - available_rows,
            symbols=symbols,
            horizons=horizons,
            start_date=pd.Timestamp(dates.min()),
            end_date=pd.Timestamp(dates.max()),
            schema_version=self.schema.version,
            data_fingerprint=fingerprint(frame),
        )

    def validate_arrays(
        self,
        frame: pd.DataFrame,
        *,
        stage: TargetValidationStage,
    ) -> ValidatedTargetArrays:
        """Validate a lifecycle stage and return reusable aligned arrays."""
        self._validate_stage(stage)
        self._validate_frame_and_schema(frame, stage)
        available, horizons = self._validate_identity(frame)
        maximum_return, maximum_drawdown, time_to_peak = self._validate_continuous(
            frame,
            available,
            horizons,
        )
        if stage in ("binary", "complete"):
            self._validate_binary(
                frame,
                available,
                maximum_return,
                maximum_drawdown,
            )
        if stage == "complete":
            self._validate_relevance(
                frame,
                available,
                maximum_return,
                maximum_drawdown,
                time_to_peak,
            )
        return ValidatedTargetArrays(
            available=available,
            horizons=horizons,
            maximum_return=maximum_return,
            maximum_drawdown=maximum_drawdown,
            time_to_peak=time_to_peak,
        )

    @staticmethod
    def _validate_stage(stage: str) -> None:
        if stage not in ("forward_path", "binary", "complete"):
            raise ValueError(
                "stage must be 'forward_path', 'binary', or 'complete'."
            )

    def _expected_columns(self, stage: TargetValidationStage) -> tuple[str, ...]:
        if stage == "forward_path":
            return self.schema.forward_path_columns
        if stage == "binary":
            return self.schema.binary_outcome_columns
        return self.schema.dataset_columns

    def _validate_frame_and_schema(
        self,
        frame: pd.DataFrame,
        stage: TargetValidationStage,
    ) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame.")
        if frame.empty:
            raise DataValidationError("Target data cannot be empty.")
        if not frame.columns.is_unique:
            raise DataValidationError("Target columns must be unique.")
        if not frame.index.is_unique:
            raise DataValidationError("Target table index must be unique.")

        expected = self._expected_columns(stage)
        actual = tuple(str(column) for column in frame.columns)
        missing = [column for column in expected if column not in actual]
        unexpected = [column for column in actual if column not in expected]
        if missing:
            raise DataValidationError(f"Missing required target columns: {missing}.")
        if unexpected:
            raise DataValidationError(f"Unexpected target columns: {unexpected}.")
        if actual != expected:
            raise DataValidationError(
                "Target columns must follow the canonical schema order."
            )

    def _validate_identity(
        self,
        frame: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        schema = self.schema
        dates = self._datetime_series(frame[schema.date], schema.date, allow_missing=False)
        symbols = frame[schema.symbol]
        if symbols.isna().any():
            raise DataValidationError("Target Symbol values cannot be missing.")
        unique_symbols = symbols.unique().tolist()
        if any(not isinstance(symbol, str) for symbol in unique_symbols):
            raise DataValidationError("Target Symbol values must be strings.")
        invalid_symbols = [
            symbol
            for symbol in unique_symbols
            if not symbol.strip()
            or symbol != unicodedata.normalize("NFC", symbol).strip()
        ]
        if invalid_symbols:
            raise DataValidationError(
                "Target Symbol values must be non-blank, stripped NFC strings."
            )

        horizon_series = frame[schema.horizon]
        if not is_integer_dtype(horizon_series.dtype) or horizon_series.isna().any():
            raise DataValidationError("Target Horizon must contain non-missing integers.")
        horizons = horizon_series.to_numpy(dtype=np.int64, copy=False)
        if not np.isin(horizons, np.asarray(self.config.horizons)).all():
            raise DataValidationError(
                f"Target Horizon values must belong to {self.config.horizons}."
            )

        keys = frame.loc[:, [schema.date, schema.symbol, schema.horizon]]
        if keys.duplicated().any():
            raise DataValidationError(
                "Target rows must be unique by Date, Symbol, and Horizon."
            )
        for _, group in frame.groupby(
            [schema.symbol, schema.horizon],
            sort=False,
            observed=True,
        ):
            if not group[schema.date].is_monotonic_increasing:
                raise DataValidationError(
                    "Target dates must increase within every Symbol/Horizon group."
                )

        available_series = frame[schema.label_available]
        if not is_bool_dtype(available_series.dtype) or available_series.isna().any():
            raise DataValidationError("LabelAvailable must contain non-missing booleans.")
        available = available_series.to_numpy(dtype=bool, copy=False)
        for _, group in frame.groupby(
            [schema.symbol, schema.horizon],
            sort=False,
            observed=True,
        ):
            values = group[schema.label_available].to_numpy(dtype=bool, copy=False)
            if values.size and (~values).any():
                first_unavailable = int(np.flatnonzero(~values)[0])
                if values[first_unavailable:].any():
                    raise DataValidationError(
                        "LabelAvailable must form a contiguous prefix per "
                        "Symbol/Horizon group."
                    )

        entry_dates = self._datetime_series(
            frame[schema.entry_date],
            schema.entry_date,
            allow_missing=True,
        )
        label_end_dates = self._datetime_series(
            frame[schema.label_end_date],
            schema.label_end_date,
            allow_missing=True,
        )
        entry_prices = frame[schema.entry_price]
        if not is_float_dtype(entry_prices.dtype):
            raise DataValidationError("EntryPrice must use a floating dtype.")
        if np.dtype(entry_prices.dtype).name != self.config.float_dtype:
            raise DataValidationError(
                f"EntryPrice must use configured dtype {self.config.float_dtype}."
            )
        price_values = entry_prices.to_numpy(dtype=np.float64, copy=False)
        known_entry = entry_dates.notna().to_numpy()
        finite_price = np.isfinite(price_values)
        if not np.array_equal(known_entry, finite_price):
            raise DataValidationError(
                "EntryDate and finite EntryPrice availability must agree."
            )
        if (price_values[finite_price] <= 0.0).any():
            raise DataValidationError("Known EntryPrice values must be positive.")
        if (entry_dates[known_entry].array <= dates[known_entry].array).any():
            raise DataValidationError("EntryDate must be after the decision Date.")
        if entry_dates[available].isna().any() or label_end_dates[available].isna().any():
            raise DataValidationError(
                "Available paths require EntryDate and LabelEndDate."
            )
        if label_end_dates[~available].notna().any():
            raise DataValidationError(
                "Unavailable paths must have missing LabelEndDate."
            )
        if (
            label_end_dates[available].array < entry_dates[available].array
        ).any():
            raise DataValidationError(
                "LabelEndDate cannot precede EntryDate for available paths."
            )
        return available, horizons

    def _validate_continuous(
        self,
        frame: pd.DataFrame,
        available: np.ndarray,
        horizons: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        columns = self.schema.for_horizon(self.config.horizons[0])
        for name in columns.quantile_regression:
            series = frame[name]
            if not is_float_dtype(series.dtype):
                raise DataValidationError(f"Target column {name!r} must be floating.")
            if np.dtype(series.dtype).name != self.config.float_dtype:
                raise DataValidationError(
                    f"Target column {name!r} must use {self.config.float_dtype}."
                )
        continuous = frame.loc[:, columns.quantile_regression].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        if not np.isfinite(continuous[available]).all():
            raise DataValidationError(
                "Available paths must contain finite MR, DD, and TP values."
            )
        if not np.isnan(continuous[~available]).all():
            raise DataValidationError(
                "Unavailable forward paths must have missing MR, DD, and TP values."
            )
        maximum_return = continuous[:, 0]
        maximum_drawdown = continuous[:, 1]
        time_to_peak = continuous[:, 2]
        if (maximum_return[available] <= -1.0).any():
            raise DataValidationError("Maximum return must be greater than -1.")
        if (
            (maximum_drawdown[available] < 0.0).any()
            or (maximum_drawdown[available] > 1.0).any()
        ):
            raise DataValidationError("Maximum drawdown must be in [0, 1].")
        if (
            (time_to_peak[available] < 1.0).any()
            or (time_to_peak[available] > horizons[available]).any()
            or not np.equal(
                time_to_peak[available],
                np.floor(time_to_peak[available]),
            ).all()
        ):
            raise DataValidationError(
                "Time to peak must be an integer between 1 and Horizon."
            )
        return maximum_return, maximum_drawdown, time_to_peak

    def _validate_binary(
        self,
        frame: pd.DataFrame,
        available: np.ndarray,
        maximum_return: np.ndarray,
        maximum_drawdown: np.ndarray,
    ) -> None:
        columns = self.schema.for_horizon(self.config.horizons[0])
        for name in columns.classification:
            if str(frame[name].dtype) != "Int8":
                raise DataValidationError(
                    f"Binary target {name!r} must be numeric and use nullable "
                    "Int8 dtype."
                )
        binary = frame.loc[:, columns.classification].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        if not np.isin(binary[available], (0.0, 1.0)).all():
            raise DataValidationError(
                "Available binary outcomes must contain only zero or one."
            )
        if not np.isnan(binary[~available]).all():
            raise DataValidationError(
                "Unavailable paths must have missing binary outcomes."
            )
        return_threshold = self._stored_threshold(self.config.return_threshold)
        drawdown_threshold = self._stored_threshold(
            self.config.maximum_drawdown_threshold
        )
        expected = np.column_stack(
            (
                maximum_return[available] >= return_threshold,
                maximum_drawdown[available] <= drawdown_threshold,
            )
        ).astype(np.float64, copy=False)
        if not np.array_equal(binary[available], expected):
            raise DataValidationError(
                "Binary outcomes are inconsistent with MR, DD, and configured thresholds."
            )

    def _validate_relevance(
        self,
        frame: pd.DataFrame,
        available: np.ndarray,
        maximum_return: np.ndarray,
        maximum_drawdown: np.ndarray,
        time_to_peak: np.ndarray,
    ) -> None:
        name = self.schema.for_horizon(
            self.config.horizons[0]
        ).relevance_score
        relevance_series = frame[name]
        if not is_float_dtype(relevance_series.dtype) or (
            np.dtype(relevance_series.dtype).name != self.config.float_dtype
        ):
            raise DataValidationError(
                f"Relevance target must use configured dtype {self.config.float_dtype}."
            )
        relevance = relevance_series.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(relevance[available]).all() or (
            relevance[available] < 0.0
        ).any():
            raise DataValidationError(
                "Available relevance scores must be finite and non-negative."
            )
        if not np.isnan(relevance[~available]).all():
            raise DataValidationError(
                "Unavailable paths must have missing relevance scores."
            )
        expected = self.calculate_relevance(
            maximum_return[available],
            maximum_drawdown[available],
            time_to_peak[available],
        )
        if not np.array_equal(relevance[available], expected.astype(np.float64)):
            raise DataValidationError(
                "Relevance scores are inconsistent with MR, DD, TP, and configuration."
            )

    def calculate_relevance(
        self,
        maximum_return: np.ndarray,
        maximum_drawdown: np.ndarray,
        time_to_peak: np.ndarray,
    ) -> np.ndarray:
        """Return validated relevance values in the configured storage dtype."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = (
                np.power(
                    np.maximum(maximum_return, 0.0),
                    self.config.relevance_return_power,
                )
                * np.exp(-self.config.relevance_time_decay * time_to_peak)
                / (
                    1.0
                    + self.config.relevance_drawdown_weight * maximum_drawdown
                )
            )
        if not np.isfinite(values).all() or (values < 0.0).any():
            raise DataValidationError(
                "Configured relevance formula produced invalid scores."
            )
        with np.errstate(over="ignore", invalid="ignore"):
            stored = values.astype(self.config.float_dtype, copy=False)
        if not np.isfinite(stored).all():
            raise DataValidationError(
                f"Relevance scores are not representable as {self.config.float_dtype}."
            )
        return stored

    def _stored_threshold(self, value: float) -> float:
        return float(np.asarray(value, dtype=self.config.float_dtype))

    @staticmethod
    def _datetime_series(
        series: pd.Series,
        name: str,
        *,
        allow_missing: bool,
    ) -> pd.Series:
        if not is_datetime64_any_dtype(series.dtype):
            raise DataValidationError(f"Target column {name!r} must be datetime.")
        dates = pd.DatetimeIndex(series.dropna())
        if dates.tz is not None:
            raise DataValidationError(
                f"Target column {name!r} must be timezone-naive."
            )
        if not allow_missing and series.isna().any():
            raise DataValidationError(
                f"Target column {name!r} cannot contain missing values."
            )
        if not dates.equals(dates.normalize()):
            raise DataValidationError(
                f"Target column {name!r} must contain normalized daily dates."
            )
        return series


@dataclass(frozen=True, slots=True)
class TargetSet:
    """Validated complete target table ready for persistence or datasets."""

    dataframe: pd.DataFrame
    config: TargetConfig = TargetConfig()
    validation: TargetValidationReport = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")
        owned = self.dataframe.copy(deep=True)
        report = TargetSetValidator(self.config).validate(owned, stage="complete")
        object.__setattr__(self, "dataframe", owned)
        object.__setattr__(self, "validation", report)

    @property
    def available_rows(self) -> int:
        """Return the number of rows containing complete realized labels."""
        return self.validation.available_rows

    @property
    def unavailable_rows(self) -> int:
        """Return the number of incomplete tail rows."""
        return self.validation.unavailable_rows

    @property
    def data_fingerprint(self) -> str:
        """Return the deterministic identity of the validated target table."""
        return self.validation.data_fingerprint

    @property
    def schema(self) -> TargetNameSchema:
        """Return the canonical target-name schema."""
        return TargetNameSchema(self.config)

    @property
    def symbols(self) -> tuple[str, ...]:
        """Return validated symbols represented by this target set."""
        return self.validation.symbols

    @property
    def horizons(self) -> tuple[int, ...]:
        """Return validated forecast horizons represented by this target set."""
        return self.validation.horizons

    def available_frame(self) -> pd.DataFrame:
        """Return a copy containing only rows safe for model datasets."""
        name = TargetNameSchema(self.config).label_available
        return self.dataframe.loc[self.dataframe[name]].copy(deep=True)

    def __len__(self) -> int:
        """Return the total number of target rows, including incomplete tails."""
        return self.validation.rows
