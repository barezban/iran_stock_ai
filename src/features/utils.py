from dataclasses import dataclass

import numpy as np
import pandas as pd

from numpy.lib.stride_tricks import sliding_window_view


EPS = 1e-12

###########################################################################
# General Rolling Utilities
###########################################################################

def rolling_zscore(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Causal rolling z-score using only current and historical observations.
    """

    mean = series.rolling(
        window,
        min_periods=window,
    ).mean()

    std = series.rolling(
        window,
        min_periods=window,
    ).std()

    return (series - mean) / (std + EPS)


def rolling_position(
    series: pd.Series,
    window: int,
    *,
    min_periods: int | None = None,
) -> pd.Series:
    """
    Position of current value within its trailing rolling range.

    Returns approximately [0, 1].
    """

    minimum_periods = window if min_periods is None else min_periods

    rolling = series.rolling(
        window=window,
        min_periods=minimum_periods,
    )

    low = rolling.min()
    high = rolling.max()

    return (series - low) / (high - low + EPS)


def rolling_percentile(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Percentile rank of the current observation in its trailing window.

    Result
    ------
    Values are approximately in [0, 1].
    """

    return series.rolling(
        window=window,
        min_periods=window,
    ).rank(
        method="average",
        pct=True,
    )


def rolling_slope(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Rolling least-squares slope.

    The method is scale preserving; later volume-trend features
    should normalize the resulting slope before exposing it as a
    cross-stock ML feature.
    """

    if window < 2:
        raise ValueError("Rolling slope window must be >= 2.")

    x = np.arange(
        window,
        dtype=np.float64,
    )

    x_centered = x - x.mean()

    denominator = np.dot(
        x_centered,
        x_centered,
    )

    def calculate(
        values: np.ndarray,
    ) -> float:
        if np.isnan(values).any():
            return np.nan

        y = np.asarray(
            values,
            dtype=np.float64,
        )

        y_centered = y - y.mean()

        return float(
            np.dot(
                x_centered,
                y_centered,
            )
            / denominator
        )

    return series.rolling(
        window=window,
        min_periods=window,
    ).apply(
        calculate,
        raw=True,
    )


def rolling_r2(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Rolling linear regression coefficient of determination.
    """

    x = np.arange(window, dtype=np.float64)

    def calc(y):
        y = np.asarray(y, dtype=np.float64)

        if np.any(np.isnan(y)):
            return np.nan

        coef = np.polyfit(x, y, 1)

        pred = coef[0] * x + coef[1]

        ss_res = np.sum((y - pred) ** 2)

        ss_tot = np.sum((y - y.mean()) ** 2)

        if ss_tot < EPS:
            return np.nan

        return 1.0 - ss_res / ss_tot

    return (
        series.rolling(window, min_periods=window)
        .apply(calc, raw=True)
        .astype(np.float32)
    )

def binary_state(
        condition: pd.Series,
        *required: pd.Series,
    ) -> pd.Series:
        """Return numeric 0/1 while retaining unavailable observations."""

        valid = pd.Series(True, index=condition.index)
        for series in required:
            valid &= series.notna()
        return condition.astype(np.float64).where(valid)

def consecutive_true_count(
    condition: pd.Series,
) -> pd.Series:
    """
    Count consecutive True observations.

    Example
    -------
    False, True, True, False, True
    ->
    0, 1, 2, 0, 1
    """

    condition = condition.fillna(False).astype(bool)

    groups = (~condition).cumsum()

    return condition.astype("int32").groupby(groups).cumsum()

def fresh_event(
    condition: pd.Series,
) -> pd.Series:
    """
    Convert a persistent boolean state into a one-bar event.

    Example
    -------
    False, True, True, True, False, True

        ->

    False, True, False, False, False, True
    """

    condition = (
        condition
        .fillna(False)
        .astype(bool)
    )

    return (
        condition
        &
        ~condition.shift(
            1,
            fill_value=False,
        )
    )

def unchanged_run_length(
    series: pd.Series,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> pd.Series:
    """
    Count consecutive candles for which a structural level has remained
    effectively unchanged.

    Examples
    --------
    Level:
        100, 100, 100, 102, 102, 102

    Output:
          1,   2,   3,   1,   2,   3

    Notes
    -----
    np.isclose() is used rather than exact equality to make the calculation
    robust to floating-point representation.

    Missing values produce NaN and restart the run.
    """

    values = series.to_numpy(dtype=np.float64)

    result = np.full(
        len(values),
        np.nan,
        dtype=np.float64,
    )

    run = 0

    for i in range(len(values)):
        current = values[i]

        if not np.isfinite(current):
            run = 0
            continue

        if i == 0 or not np.isfinite(values[i - 1]):
            run = 1

        elif np.isclose(
            current,
            values[i - 1],
            rtol=rtol,
            atol=atol,
        ):
            run += 1

        else:
            run = 1

        result[i] = run

    return pd.Series(
        result,
        index=series.index,
        dtype="float64",
    )


###########################################################################
# Scaling Utilities
###########################################################################

def safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """
    Numerically stable ratio.
    """

    return numerator / (
        denominator
        + EPS
    )

def min_max_normalize(
    value: pd.Series,
    minimum: float,
    maximum: float,
) -> pd.Series:
    """
    Normalize values into [0, 1].
    """

    x = (value - minimum) / (maximum - minimum + EPS)

    return x.clip(0.0, 1.0)

def signed_tanh(
    series: pd.Series,
    scale: float = 1.0,
) -> pd.Series:
    """
    Robustly compress an unbounded signed feature into [-1, 1].

        Example
    -------
    value --->   tanh(value / scale)
    """

    if scale <= 0:
        raise ValueError(
            "scale must be > 0."
        )

    return pd.Series(
        np.tanh(
            series / scale
        ),
        index=series.index,
    )

def squash_signed(
    series: pd.Series | np.ndarray,
    scale: float,
) -> pd.Series | np.ndarray:
    """
    Smoothly compress a signed continuous quantity into [-1, 1].

    Example
    -------
    value --->   tanh(scale * value)
    """

    return np.tanh(
            series * scale
        )

def clip01(
    series: pd.Series,
) -> pd.Series:
    """
    Clip continuous score to [0, 1].
    """

    return series.clip(
        lower=0.0,
        upper=1.0,
    )

def inverse_score(
    value: pd.Series,
    threshold: float,
) -> pd.Series:
    """
    High score when value approaches zero.

    Example
    -------
    body_ratio

    smaller body -> larger score

    Formulation
    -------

    1 - value / threshold
    """

    score = 1.0 - value / (threshold + EPS)

    return score.clip(0.0, 1.0)

def direct_score(
    value: pd.Series,
    threshold: float,
) -> pd.Series:
    """
    High score when value exceeds threshold.

        Example
    -------
    body_ratio

    larger body -> larger score

    Formulation
    -------

    value / threshold
    """

    score = value / (threshold + EPS)

    return score.clip(0.0, 1.0)

def center_oscillator(
    series: pd.Series,
    midpoint: float = 50.0,
    half_range: float = 50.0,
) -> pd.Series:
    """
    Convert bounded oscillator to approximately [-1, 1].

    Example
    -------
    RSI:
        0   -> -1
        50  ->  0
        100 -> +1
    """

    if half_range <= 0:
        raise ValueError(
            "half_range must be > 0."
        )

    return ((series - midpoint) / half_range).clip(
        -1.0,
        1.0,
    )

def relative_difference(
    left: pd.Series,
    right: pd.Series,
    reference: pd.Series,
) -> pd.Series:
    """
    Scale-independent signed difference.

    Returns
    -------
    (left - right) / |reference|
    """

    return (
        (left - right)
        /
        (reference.abs() + EPS)
    )

def bars_since_event(
    event: pd.Series,
) -> pd.Series:
    """
    Number of bars since the most recent True event.

    Current event -> 0.

    Before the first event -> NaN.
    
    Example
    -------
    event:
        False False True False False True False

    result:
        NaN NaN 0 1 2 0 1

    This implementation is fully causal.
    """

    event = event.fillna(False).astype(bool)

    positions = np.arange(
        len(event),
        dtype=np.float64,
    )

    event_positions = np.where(
        event.to_numpy(),
        positions,
        np.nan,
    )

    last_event = pd.Series(
        event_positions,
        index=event.index,
    ).ffill()

    result = (
        pd.Series(
            positions,
            index=event.index,
        )
        - last_event
    )

    return result

def cross_above(
    left: pd.Series,
    right: pd.Series,
) -> pd.Series:
    """
    True only on the bar where left crosses above right.
    """

    return (
        (left > right)
        &
        (left.shift(1) <= right.shift(1))
    )

def cross_below(
    left: pd.Series,
    right: pd.Series,
) -> pd.Series:
    """
    True only on the bar where left crosses below right.
    """

    return (
        (left < right)
        &
        (left.shift(1) >= right.shift(1))
    )
######################################################################

def normalize_trend_series(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Robustly normalize a rolling trend series.

    Normalization is based on the trailing mean absolute magnitude rather than
    global statistics, so only information available at the current candle is
    used.

    Parameters
    ----------
    series:
        Trend or slope series.

    window:
        Trailing normalization window.

    Returns
    -------
    pandas.Series
        Approximately scale-independent trend series.
    """

    scale = (
        series
        .abs()
        .rolling(
            window=window,
            min_periods=window,
        )
        .mean()
    )

    return (
        series
        /
        (
            scale
            + EPS
        )
    )

#######################################################################

###############################################################################
# Rolling Regression Result
###############################################################################

@dataclass(slots=True)
class RollingRegressionResult:
    """
    Results from one rolling least-squares regression calculation.

    These values are primarily internal diagnostics.

    Attributes
    ----------
    slope
        Raw regression slope.

    normalized_slope
        Slope divided by the rolling mean level of the regressed series.

    intercept
        Rolling regression intercept.

    r2
        Coefficient of determination in [0, 1].

    The normalized slope will eventually be exposed as an ML feature,
    while R² will be retained internally and used by Trend Intelligence
    to distinguish smooth trends from noisy ones.
    """

    slope: pd.Series
    normalized_slope: pd.Series
    intercept: pd.Series
    r2: pd.Series
    rmse: pd.Series
    prediction: pd.Series
    max_residual: pd.Series
    residual_std: pd.Series

def linear_regression(
    series: pd.Series,
    window: int,
) -> RollingRegressionResult:
    """
    Compute rolling ordinary least-squares regression statistics.

    For every complete rolling window, calculate:

        slope
        normalized slope
        intercept
        R²
        RMSE
        Prediction
        Max_Residual
        Residual_std

    Parameters
    ----------
    series
        Input series, typically one generated EMA.

    window
        Rolling regression window.

    Returns
    -------
    RollingRegressionResult

    Notes
    -----
    normalized_slope is defined as:

        slope / abs(mean(series_window))

    This makes the slope approximately scale-independent across stocks
    with very different nominal prices.

    R² measures how consistently the EMA follows a linear trend:

        R² near 1
            smooth, persistent trend

        R² near 0
            noisy / poorly defined trend
    """

    ###########################################################################
    # Validation
    ###########################################################################

    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")

    if not isinstance(window, int) or isinstance(window, bool) or window < 2:
        raise ValueError("window must be an integer >= 2.")

    ###########################################################################
    # Fixed X coordinates
    ###########################################################################

    x = np.arange(window, dtype=np.float64)
    x_mean: int = x.mean()
    x_centered = x - x_mean
    ss_x = np.sum(x_centered**2)

    ###########################################################################
    # Input
    ###########################################################################

    values = series.to_numpy(dtype=np.float64, copy=False)
    n = len(values)

    ###########################################################################
    # Output arrays
    ###########################################################################

    slopes = np.full(n, np.nan, dtype=np.float64)
    normalized_slopes = np.full(n, np.nan, dtype=np.float64)
    intercepts = np.full(n, np.nan, dtype=np.float64)
    r2s = np.full(n, np.nan, dtype=np.float64)
    rmses = np.full(n, np.nan, dtype=np.float64)
    predictions = np.full(n, np.nan, dtype=np.float64)
    max_residuals = np.full(n, np.nan, dtype=np.float64)
    residual_stds = np.full(n, np.nan, dtype=np.float64)

    ###########################################################################
    # Rolling regression
    ###########################################################################

    if n < window:
        return RollingRegressionResult(
            slope=pd.Series(slopes, index=series.index),
            normalized_slope=pd.Series(normalized_slopes, index=series.index),
            intercept=pd.Series(intercepts, index=series.index),
            r2=pd.Series(r2s, index=series.index),
            rmse=pd.Series(rmses, index=series.index),
            prediction=pd.Series(predictions, index=series.index),
            max_residual=pd.Series(max_residuals, index=series.index),
            residual_std=pd.Series(residual_stds, index=series.index),
        )

    # Create sliding windows (view, no copy)
    windows = sliding_window_view(values, window_shape=window)  # shape (n - window + 1, window)

    # Identify windows with any NaN
    valid = ~np.isnan(windows).any(axis=1)  # shape (N,)

    # Compute only for valid windows
    if np.any(valid):
        valid_windows = windows[valid]  # shape (M, window)
        y_mean_valid = np.mean(valid_windows, axis=1)  # (M,)
        y_centered_valid = valid_windows - y_mean_valid[:, None]  # (M, window)

        # Slopes
        slope_valid = np.sum(x_centered * y_centered_valid, axis=1) / ss_x  # (M,)

        # Intercepts
        intercept_valid = y_mean_valid - slope_valid * x_mean  # (M,)

        # Fitted values
        fitted_valid = slope_valid[:, None] * x + intercept_valid[:, None]  # (M, window)

        # Residuals
        residual_valid = valid_windows - fitted_valid  # (M, window)

        # R²
        ss_res_valid = np.sum(residual_valid ** 2, axis=1)  # (M,)
        ss_tot_valid = np.sum(y_centered_valid ** 2, axis=1)  # (M,)
        varying = ss_tot_valid > 0
        r2_valid = np.zeros_like(ss_tot_valid)
        r2_valid[varying] = 1.0 - ss_res_valid[varying] / ss_tot_valid[varying]
        r2_valid = np.clip(r2_valid, 0.0, 1.0)

        # RMSE
        rmse_valid = np.sqrt(ss_res_valid / window)

        # Prediction (last fitted value)
        prediction_valid = fitted_valid[:, -1]  # (M,)

        # Max residual (using max, not absolute – matches original)
        max_residual_valid = np.max(residual_valid, axis=1)  # (M,)

        # Residual standard deviation (population std)
        residual_std_valid = np.std(residual_valid, axis=1, ddof=0)  # (M,)

        # Normalized slope
        normalized_slope_valid = slope_valid / (np.abs(y_mean_valid) + EPS)

        # Store results into full arrays at positions window-1 .. n-1
        indices = np.arange(window - 1, n)
        slopes[indices[valid]] = slope_valid
        normalized_slopes[indices[valid]] = normalized_slope_valid
        intercepts[indices[valid]] = intercept_valid
        r2s[indices[valid]] = r2_valid
        rmses[indices[valid]] = rmse_valid
        predictions[indices[valid]] = prediction_valid
        max_residuals[indices[valid]] = max_residual_valid
        residual_stds[indices[valid]] = residual_std_valid
    ###########################################################################
    # Return indexed Series
    ###########################################################################

    return RollingRegressionResult(
        slope=pd.Series(slopes, index=series.index),
        normalized_slope=pd.Series(normalized_slopes, index=series.index),
        intercept=pd.Series(intercepts, index=series.index),
        r2=pd.Series(r2s, index=series.index),
        rmse=pd.Series(rmses, index=series.index),
        prediction=pd.Series(predictions, index=series.index),
        max_residual=pd.Series(max_residuals, index=series.index),
        residual_std=pd.Series(residual_stds, index=series.index),
    )
