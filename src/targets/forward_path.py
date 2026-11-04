"""Bounded forward-path calculation for realized forecasting targets."""

from __future__ import annotations
from .progress import phase

import unicodedata
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from src.core.exceptions import DataValidationError
from src.core.ohlc_validation import (
    OHLC_COLUMNS,
    OHLCValidationConfig,
    validate_ohlc_frame,
)
from src.core.stock_data import StockData

from .configuration import TargetConfig
from .schema import TargetNameSchema
from .validation import TargetSetValidator


ForwardPathInput: TypeAlias = pd.DataFrame | StockData


@dataclass(frozen=True, slots=True)
class ForwardPathCalculator:
    """Calculate MR, pre-peak DD, and TP without ambiguous row alignment.

    For decision row ``t``, entry occurs at ``t + entry_lag``. The forward
    path contains exactly ``horizon`` rows beginning with that entry candle.
    Consequently, its final required row is
    ``t + entry_lag + horizon - 1``.

    Peak ties use the earliest occurrence. Maximum drawdown is a non-negative
    magnitude relative to the entry price. Incomplete tail paths retain their
    decision rows but have ``LabelAvailable=False`` and missing target values.
    """

    config: TargetConfig = TargetConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")

    @property
    def schema(self) -> TargetNameSchema:
        """Return the canonical schema associated with this calculator."""
        return TargetNameSchema(self.config)

    def calculate(
        self,
        data: ForwardPathInput,
        *,
        symbol: str | None = None,
    ) -> pd.DataFrame:
        """Return long-format forward-path labels for every decision row.

        Parameters
        ----------
        data:
            A preprocessed :class:`~src.core.stock_data.StockData` or a daily
            OHLC DataFrame. DataFrames require the ``symbol`` argument.
        symbol:
            Symbol identity for DataFrame input. When ``data`` is ``StockData``,
            an optional value must agree with ``data.symbol``.
        """
        frame, normalized_symbol = self.resolve_input(data, symbol)
        dates = self.validate_input(frame)

        parts = []
        for index, horizon in enumerate(self.config.horizons):
            phase("forward path: maximum return, pre-peak drawdown, time to peak",
                  symbol=normalized_symbol, horizon=horizon, completed=index,
                  total=len(self.config.horizons), unit="forward-path horizons")
            parts.append(self._calculate_horizon(frame, dates, normalized_symbol, horizon))
        phase("forward paths computed", symbol=normalized_symbol,
              completed=len(parts), total=len(self.config.horizons), unit="forward-path horizons")
        result = pd.concat(parts, ignore_index=True)
        result.sort_values(
            [self.schema.date, self.schema.horizon],
            kind="stable",
            inplace=True,
            ignore_index=True,
        )
        result = result.loc[:, self.schema.forward_path_columns]
        TargetSetValidator(self.config).validate_arrays(
            result,
            stage="forward_path",
        )
        return result

    def resolve_input(
        self,
        data: ForwardPathInput,
        symbol: str | None,
    ) -> tuple[pd.DataFrame, str]:
        """Return the source frame and canonical symbol without mutation."""
        if isinstance(data, StockData):
            stock_symbol = self._normalize_symbol(data.symbol)
            if symbol is not None and self._normalize_symbol(symbol) != stock_symbol:
                raise ValueError("symbol must match StockData.symbol when provided.")
            return data.data, stock_symbol
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame or StockData.")
        if symbol is None:
            raise ValueError("symbol is required for DataFrame input.")
        return data, self._normalize_symbol(symbol)

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        if not isinstance(symbol, str):
            raise TypeError("symbol must be a string.")
        normalized = unicodedata.normalize("NFC", symbol).strip()
        if not normalized:
            raise ValueError("symbol cannot be blank.")
        return normalized

    def validate_input(self, frame: pd.DataFrame) -> pd.DatetimeIndex:
        """Validate source OHLC/date contracts and return normalized dates."""
        schema = self.schema
        date_column = schema.date if schema.date in frame.columns else None
        dates = self._resolve_dates(frame, date_column)
        additional_columns = tuple(
            column
            for column in self.config.required_price_columns
            if column not in OHLC_COLUMNS
        )
        validate_ohlc_frame(
            frame,
            OHLCValidationConfig(
                date_column=date_column,
                additional_price_columns=additional_columns,
            ),
        )
        return dates

    def _resolve_dates(
        self,
        frame: pd.DataFrame,
        date_column: str | None,
    ) -> pd.DatetimeIndex:
        if date_column is not None:
            source = frame[date_column]
            if not is_datetime64_any_dtype(source.dtype):
                raise DataValidationError(
                    f"Column {date_column!r} must contain datetime values."
                )
            dates = pd.DatetimeIndex(source)
        elif isinstance(frame.index, pd.DatetimeIndex):
            dates = frame.index
        else:
            raise DataValidationError(
                f"Input must contain datetime column {self.schema.date!r} "
                "or use a DatetimeIndex."
            )

        if dates.tz is not None:
            raise DataValidationError("Daily target dates must be timezone-naive.")
        if dates.hasnans:
            raise DataValidationError("Target dates cannot contain missing values.")
        if not dates.is_unique:
            raise DataValidationError("Target dates must be unique per symbol.")
        if not dates.is_monotonic_increasing:
            raise DataValidationError("Target dates must be chronologically sorted.")
        if not dates.equals(dates.normalize()):
            raise DataValidationError(
                "Daily target dates must be normalized without intraday timestamps."
            )
        return dates

    def _calculate_horizon(
        self,
        frame: pd.DataFrame,
        dates: pd.DatetimeIndex,
        symbol: str,
        horizon: int,
    ) -> pd.DataFrame:
        schema = self.schema
        columns = schema.for_horizon(horizon)
        row_count = len(frame)
        entry_lag = self.config.entry_lag
        available_count = max(row_count - entry_lag - horizon + 1, 0)
        entry_count = max(row_count - entry_lag, 0)

        entry_prices = np.full(row_count, np.nan, dtype=np.float64)
        entry_dates = np.full(row_count, np.datetime64("NaT"), dtype="datetime64[ns]")
        label_end_dates = np.full(
            row_count,
            np.datetime64("NaT"),
            dtype="datetime64[ns]",
        )
        label_available = np.zeros(row_count, dtype=bool)
        maximum_return = np.full(row_count, np.nan, dtype=np.float64)
        maximum_drawdown = np.full(row_count, np.nan, dtype=np.float64)
        time_to_peak = np.full(row_count, np.nan, dtype=np.float64)

        if entry_count:
            entry_values = frame[self.config.entry_price_column].to_numpy(
                dtype=np.float64,
                copy=False,
            )
            entry_prices[:entry_count] = entry_values[
                entry_lag : entry_lag + entry_count
            ]
            entry_dates[:entry_count] = dates[
                entry_lag : entry_lag + entry_count
            ].to_numpy(dtype="datetime64[ns]", copy=False)

        if available_count:
            path_slice = slice(entry_lag, None)
            peak_values = frame[self.config.peak_price_column].to_numpy(
                dtype=np.float64,
                copy=False,
            )[path_slice]
            drawdown_values = frame[self.config.drawdown_price_column].to_numpy(
                dtype=np.float64,
                copy=False,
            )[path_slice]
            peak_windows = np.lib.stride_tricks.sliding_window_view(
                peak_values,
                horizon,
            )[:available_count]
            drawdown_windows = np.lib.stride_tricks.sliding_window_view(
                drawdown_values,
                horizon,
            )[:available_count]

            peak_offsets = np.argmax(peak_windows, axis=1)
            row_positions = np.arange(available_count)
            peak_prices = peak_windows[row_positions, peak_offsets]
            valid_entry_prices = entry_prices[:available_count]

            maximum_return[:available_count] = (
                peak_prices / valid_entry_prices - 1.0
            )
            time_to_peak[:available_count] = peak_offsets + 1
            maximum_drawdown[:available_count] = self._drawdown_before_peak(
                drawdown_windows,
                peak_offsets,
                valid_entry_prices,
            )
            end_start = entry_lag + horizon - 1
            label_end_dates[:available_count] = dates[
                end_start : end_start + available_count
            ].to_numpy(dtype="datetime64[ns]", copy=False)
            label_available[:available_count] = True

        float_dtype = self.config.float_dtype
        return pd.DataFrame(
            {
                schema.date: dates.to_numpy(dtype="datetime64[ns]", copy=False),
                schema.symbol: pd.Series(symbol, index=range(row_count), dtype="string"),
                schema.horizon: np.full(row_count, horizon, dtype=np.int32),
                schema.entry_date: entry_dates,
                schema.entry_price: entry_prices.astype(float_dtype, copy=False),
                schema.label_end_date: label_end_dates,
                schema.label_available: label_available,
                columns.maximum_return: maximum_return.astype(float_dtype, copy=False),
                columns.maximum_drawdown: maximum_drawdown.astype(
                    float_dtype,
                    copy=False,
                ),
                columns.time_to_peak: time_to_peak.astype(float_dtype, copy=False),
            }
        )

    def _drawdown_before_peak(
        self,
        low_windows: np.ndarray,
        peak_offsets: np.ndarray,
        entry_prices: np.ndarray,
    ) -> np.ndarray:
        path_offsets = np.arange(low_windows.shape[1])[None, :]
        if self.config.include_peak_candle_in_drawdown:
            eligible = path_offsets <= peak_offsets[:, None]
        else:
            eligible = path_offsets < peak_offsets[:, None]
        eligible_lows = np.where(eligible, low_windows, np.inf)
        minimum_lows = eligible_lows.min(axis=1)
        no_pre_peak_candle = ~eligible.any(axis=1)
        drawdown = np.maximum(1.0 - minimum_lows / entry_prices, 0.0)
        drawdown[no_pre_peak_candle] = 0.0
        return drawdown
