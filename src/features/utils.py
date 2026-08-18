from dataclasses import dataclass

import numpy as np
import pandas as pd


EPS = 1e-12

###########################################################################
# General Rolling Utilities
###########################################################################

def rolling_zscore(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Causal rolling z-score.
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

def consecutive_true_count(
    condition: pd.Series,
) -> pd.Series:
    """
    Current run length of consecutive True values.

    Example
    -------
    False, True, True, False, True
    ->
    0, 1, 2, 0, 1
    """

    boolean = (
        condition
        .fillna(False)
        .astype(bool)
    )

    groups = (
        ~boolean
    ).cumsum()

    return boolean.groupby(groups).cumsum()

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

def signed_tanh(
    series: pd.Series,
    scale: float = 1.0,
) -> pd.Series:
    """
    Robustly compress an unbounded signed feature into [-1, 1].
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

def bars_since(
    event: pd.Series,
) -> pd.Series:
    """
    Number of bars since the most recent True event.

    Current event -> 0.

    Before the first event -> NaN.
    """

    boolean = (
        event
        .fillna(False)
        .astype(bool)
    )

    positions = np.arange(
        len(boolean),
        dtype=np.float64,
    )

    last_event = pd.Series(
        np.where(
            boolean.to_numpy(),
            positions,
            np.nan,
        ),
        index=boolean.index,
    ).ffill()

    return (
        pd.Series(
            positions,
            index=boolean.index,
        )
        - last_event
    )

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
