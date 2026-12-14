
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
    Calculate the causal rolling z-score of a time series.

    Formulation
    -------
    Z_t = (X_t - Mean_t) / (Std_t + EPS)

    where Mean_t and Std_t are calculated using the current observation
    and the preceding window - 1 observations.

    Example
    -------
    Input:
        series = [10, 12, 14, 16, 18]
        window = 3

    Output:
        [NaN, NaN, 1.0, 1.0, 1.0]

    Parameters
    ----------
    series : pd.Series
        Input numerical time series.

    window : int
        Number of observations used to calculate the rolling mean and
        standard deviation. A complete window is required.

    Returns
    -------
    pd.Series
        Rolling z-score series with the same index as the input.
        The first window - 1 observations are NaN.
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
    Calculate the relative position of the current observation within
    its trailing rolling minimum and maximum.

    Formulation
    -------
    Position_t = (X_t - Low_t) / (High_t - Low_t + EPS)

    where Low_t and High_t represent the rolling minimum and maximum,
    respectively.

    Example
    -------
    Input:
        series = [10, 12, 14, 16, 18]
        window = 3

    Output:
        [NaN, NaN, 1.0, 1.0, 1.0]

    Parameters
    ----------
    series : pd.Series
        Input numerical time series.

    window : int
        Number of trailing observations used to calculate the rolling
        minimum and maximum.

    min_periods : int or None, optional
        Minimum number of valid observations required to calculate
        the rolling range. Defaults to window.

    Returns
    -------
    pd.Series
        Rolling position values, generally within [0, 1], with the
        same index as the input. Values are NaN when the minimum
        number of observations is unavailable.
    """

    minimum_periods = 3 if min_periods is None else min_periods

    rolling = series.rolling(
        window=window,
        min_periods=minimum_periods,
    )

    low = rolling.min()
    high = rolling.max()

    return (series - low) / (high - low ).replace(0.0, np.nan)


def rolling_percentile(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Calculate the percentile rank of the current observation within
    its trailing rolling window.

    Formulation
    -------
    Percentile_t = Rank(X_t) / window

    The average ranking method is used for tied observations.

    Example
    -------
    Input:
        series = [10, 20, 30, 40]
        window = 3

    Output:
        [NaN, NaN, 1.0, 1.0]

    Parameters
    ----------
    series : pd.Series
        Input numerical time series.

    window : int
        Number of observations used for percentile ranking.
        A complete window is required.

    Returns
    -------
    pd.Series
        Rolling percentile ranks approximately within [0, 1],
        with the same index as the input.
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
    Calculate the rolling least-squares linear regression slope.

    Formulation
    -------
    For each rolling window, fit:

        Y_i = Intercept + Slope * X_i

    The slope is calculated as:

        Slope = Sum((X_i - Mean_X) * (Y_i - Mean_Y))
                / Sum((X_i - Mean_X)^2)

    where X represents equally spaced observation positions.

    Example
    -------
    Input:
        series = [10, 12, 14, 16, 18]
        window = 3

    Output:
        [NaN, NaN, 2.0, 2.0, 2.0]

    Parameters
    ----------
    series : pd.Series
        Input numerical time series.

    window : int
        Number of observations used for each regression window.
        Must be greater than or equal to 2.

    Returns
    -------
    pd.Series
        Rolling regression slopes with the same index as the input.
        Results are NaN for incomplete windows or windows containing
        missing observations.
    """

    if (
        not isinstance(window, (int, np.integer))
        or isinstance(window, (bool, np.bool_))
        or window < 2
    ):
        raise ValueError("window must be an integer >= 2.")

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
    Calculate the coefficient of determination (R-squared) of a rolling
    linear regression.

    Formulation
    -------
    For each rolling window, fit:

        Y_i = Intercept + Slope * X_i

    Then calculate:

        R2 = 1 - SS_res / SS_tot

    where:

        SS_res = Sum((Y_i - Y_pred_i)^2)
        SS_tot = Sum((Y_i - Mean_Y)^2)

    Parameters
    ----------
    series : pd.Series
        Input numerical time series.

    window : int
        Number of observations used for each regression window.

    Returns
    -------
    pd.Series
        Rolling R-squared values within [0, 1], with float32 dtype.
        Returns NaN for incomplete windows, windows containing NaN,
        or windows with zero variance.
    """

    if (
        not isinstance(window, (int, np.integer))
        or isinstance(window, (bool, np.bool_))
        or window < 2
    ):
        raise ValueError("window must be an integer >= 2.")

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
    """
    Convert a Boolean condition into a numerical binary state while
    preserving unavailable observations.

    Formulation
    -------
    State_t = 1, if Condition_t is True
              0, if Condition_t is False
              NaN, if any required input is unavailable

    Example
    -------
    Condition:
        [True, False, True, True]

    Required input:
        [1.0, 2.0, NaN, 4.0]

    Output:
        [1.0, 0.0, NaN, 1.0]

    Parameters
    ----------
    condition : pd.Series
        Boolean condition representing the state to be converted.

    *required : pd.Series
        Additional input series whose availability is required
        for producing a valid binary state.

    Returns
    -------
    pd.Series
        Float64 binary state series containing 0.0, 1.0, or NaN,
        with the same index as condition.
    """

    valid = pd.Series(True, index=condition.index)

    for series in required:
        valid &= series.notna()

    return condition.astype(np.float64).where(valid)


def all_states(*states: pd.Series) -> pd.Series:
    """
    Combine multiple binary states into a single state, preserving missing values.

    Formulation
    -------
    The output is 1.0 only when all input states are equal to 1.0, and 0.0
    otherwise. If any input state is missing, the output is NaN.

    Example
    ----------
    >>> a = pd.Series([1.0, 1.0, 0.0, np.nan])
    >>> b = pd.Series([1.0, 0.0, 1.0, 1.0])
    >>> all_states(a, b)
    0    1.0
    1    0.0
    2    0.0
    3    NaN
    dtype: float64

    Parameters
    ----------
    *states : pd.Series
        Two or more binary state series to combine. Values equal to 1.0
        represent True, while other non-missing values represent False.

    Returns
    -------
    pd.Series
        A float64 series containing 1.0 when all input states are True,
        0.0 when at least one input state is False, and NaN when any
        input state is missing.
    """

    matrix = pd.concat(states, axis=1)

    return matrix.eq(1.0).all(axis=1).astype(np.float64).where(
        matrix.notna().all(axis=1)
    )

def any_states(*states: pd.Series) -> pd.Series:
    """
    Combine multiple binary states into a single state, preserving missing values.

    Formulation
    -------
    The output is 1.0 only when at least one input state is equal to 1.0, and 0.0
    otherwise. If any input state is missing, the output is NaN.

    Example
    ----------
    >>> a = pd.Series([1.0, 0.0, 0.0, np.nan])
    >>> b = pd.Series([1.0, 0.0, 1.0, 1.0])
    >>> all_states(a, b)
    0    1.0
    1    0.0
    2    1.0
    3    NaN
    dtype: float64

    Parameters
    ----------
    *states : pd.Series
        Two or more binary state series to combine. Values equal to 1.0
        represent True, while other non-missing values represent False.

    Returns
    -------
    pd.Series
        A float64 series containing 1.0 when at least one input state is True,
        0.0 when all input states are False, and NaN when any
        input state is missing.
    """

    matrix = pd.concat(states, axis=1)
    return matrix.eq(1.0).any(axis=1).astype(np.float64).where(
        matrix.notna().all(axis=1)
    )

def consecutive_true_count(
    condition: pd.Series,
) -> pd.Series:
    """
    Count consecutive True observations in a Boolean time series.

    Formulation
    -------
    Count_t = Count_(t-1) + 1, if Condition_t is True
              0, otherwise

    Example
    -------
    Input:
        [False, True, True, False, True]

    Output:
        [0, 1, 2, 0, 1]

    Parameters
    ----------
    condition : pd.Series
        Boolean condition series. Missing values are treated as False.

    Returns
    -------
    pd.Series
        Consecutive True counts as int32, with the same index as input.
    """

    condition = condition.fillna(False).astype(bool)

    groups = (~condition).cumsum()

    return condition.astype("int32").groupby(groups).cumsum()


def fresh_event(
    condition: pd.Series,
) -> pd.Series:
    """
    Convert a persistent Boolean state into a one-observation event.

    An event is generated only when the condition changes from False
    to True. Consecutive True observations do not generate additional
    events.

    Formulation
    -------
    Event_t = Condition_t AND NOT Condition_(t-1)

    Example
    -------
    Input:
        [False, True, True, True, False, True]

    Output:
        [False, True, False, False, False, True]

    Parameters
    ----------
    condition : pd.Series
        Boolean condition representing a persistent state.
        Missing values are treated as False.

    Returns
    -------
    pd.Series
        Boolean event series identifying the first observation of
        each True sequence, with the same index as input.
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
    Count consecutive observations for which a numerical value remains
    effectively unchanged.

    Two consecutive observations are considered equal when they satisfy
    NumPy's numerical closeness criteria.

    Formulation
    -------
    Run_t = Run_(t-1) + 1, if isclose(X_t, X_(t-1))
            1, otherwise

    Missing or non-finite observations produce NaN and reset the run.

    Example
    -------
    Input:
        [100, 100, 100, 102, 102, 102]

    Output:
        [1, 2, 3, 1, 2, 3]

    Parameters
    ----------
    series : pd.Series
        Numerical time series representing a structural level or value.

    rtol : float, optional
        Relative tolerance used by np.isclose(). Defaults to 1e-10.

    atol : float, optional
        Absolute tolerance used by np.isclose(). Defaults to 1e-12.

    Returns
    -------
    pd.Series
        Consecutive unchanged run lengths as float64. Missing and
        non-finite observations produce NaN. The original index
        is preserved.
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
    Calculate a numerically stabilized ratio between two series.

    The division-by-zero is replaced with NaN to guarantee numerical instability.

    Formulation
    -------
    Ratio = Numerator / Denominator

    Example
    -------
    Input:
        numerator   = [10, 20, 30]
        denominator = [2, 4, 0]

    Output:
        [5.0, 5.0, NaN]

    Parameters
    ----------
    numerator : pd.Series
        Numerator series.

    denominator : pd.Series
        Denominator series.

    Returns
    -------
    pd.Series
        Element-wise stabilized ratio, preserving pandas index alignment.
    """

    return numerator / denominator.replace(0.0, np.nan)


def min_max_normalize(
    value: pd.Series,
    minimum: float= 0.0,
    maximum: float= 1.0,
) -> pd.Series:
    """
    Apply fixed-bound min-max normalization to a numerical series.

    Values below the specified minimum are mapped to zero, while values
    above the specified maximum are mapped to one.

    Formulation
    -------
    Normalized = (Value - Minimum) / (Maximum - Minimum + EPS)

    Final values are clipped to [0, 1].

    Example
    -------
    Input:
        value   = [0, 25, 50, 75, 100]
        minimum = 0
        maximum = 100

    Output:
        [0.0, 0.25, 0.5, 0.75, 1.0]

    Parameters
    ----------
    value : pd.Series
        Input numerical series.

    minimum : float
        Lower normalization boundary.

    maximum : float
        Upper normalization boundary.

    Returns
    -------
    pd.Series
        Normalized series with values clipped to [0, 1], preserving
        the original index.
    """

    if maximum <= minimum:
        raise ValueError("maximum must be greater than minimum.")

    x = (value - minimum) / (maximum - minimum)

    return x.clip(0.0, 1.0)


def signed_tanh(
    series: pd.Series,
    scale: float = 1.0,
) -> pd.Series:
    """
    Compress an unbounded signed numerical series into the interval
    [-1, 1] using the hyperbolic tangent function.

    The scale parameter controls the sensitivity and saturation rate.

    Formulation
    -------
    Output = tanh(Value / Scale)

    Example
    -------
    Input:
        series = [-2, -1, 0, 1, 2]
        scale = 1

    Output:
        Approximately [-0.964, -0.762, 0, 0.762, 0.964]

    Parameters
    ----------
    series : pd.Series
        Input signed numerical series.

    scale : float, optional
        Positive scaling factor. Larger values reduce compression.
        Must be greater than zero.

    Returns
    -------
    pd.Series
        Bounded signed series within [-1, 1], preserving the input index.

    Raises
    ------
    ValueError
        If scale is not positive.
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
    Smoothly compress an unbounded signed numerical quantity into
    the interval [-1, 1] using the hyperbolic tangent function.

    The scale parameter directly controls the compression strength.

    Formulation
    -------
    Output = tanh(Scale * Value)

    Example
    -------
    Input:
        series = [-2, -1, 0, 1, 2]
        scale = 0.5

    Output:
        Approximately [-0.762, -0.462, 0, 0.462, 0.762]

    Parameters
    ----------
    series : pd.Series or np.ndarray
        Input signed numerical series or array.

    scale : float
        Positive scaling coefficient controlling compression strength.

    Returns
    -------
    pd.Series or np.ndarray
        Bounded signed values within [-1, 1]. The output type follows
        the input type through NumPy's ufunc behavior.
    """

    if scale <= 0:
        raise ValueError(
            "scale must be > 0."
        )

    return np.tanh(
        series * scale
    )


def clip01(
    series: pd.Series,
) -> pd.Series:
    """
    Restrict numerical series values to the interval [0, 1].

    Formulation
    -------
    Output = min(max(Value, 0), 1)

    Example
    -------
    Input:
        [-0.5, 0.2, 0.8, 1.5]

    Output:
        [0.0, 0.2, 0.8, 1.0]

    Parameters
    ----------
    series : pd.Series
        Input numerical series.

    Returns
    -------
    pd.Series
        Series with all finite values clipped to [0, 1],
        preserving the original index.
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
    Calculate an inverse score that decreases as the input value
    increases.

    The score is highest when the input approaches zero and reaches
    zero when the input equals or exceeds the specified threshold.

    Formulation
    -------
    Score = clip(1 - Value / Threshold, 0, 1)

    Example
    -------
    Input:
        value = [0, 0.25, 0.5, 0.75, 1.0]
        threshold = 1.0

    Output:
        [1.0, 0.75, 0.5, 0.25, 0.0]

    Parameters
    ----------
    value : pd.Series
        Input numerical series.

    threshold : float
        Reference threshold defining where the score reaches zero.

    Returns
    -------
    pd.Series
        Inverse score clipped to [0, 1], preserving the original index.
    """

    if threshold <= 0:
        raise ValueError("threshold must be > 0.")

    score = 1.0 - value / threshold

    return score.clip(0.0, 1.0)


def direct_score(
    value: pd.Series,
    threshold: float,
) -> pd.Series:
    """
    Calculate a direct score that increases as the input value
    increases.

    The score increases linearly from zero and reaches one when
    the input equals or exceeds the specified threshold.

    Formulation
    -------
    Score = clip(Value / Threshold, 0, 1)

    Example
    -------
    Input:
        value = [0, 0.25, 0.5, 0.75, 1.0]
        threshold = 1.0

    Output:
        [0.0, 0.25, 0.5, 0.75, 1.0]

    Parameters
    ----------
    value : pd.Series
        Input numerical series.

    threshold : float
        Reference threshold defining where the score reaches one.

    Returns
    -------
    pd.Series
        Direct score clipped to [0, 1], preserving the original index.
    """

    if threshold <= 0:
        raise ValueError("threshold must be > 0.")

    score = value / threshold

    return score.clip(0.0, 1.0)


def center_oscillator(
    series: pd.Series,
    midpoint: float = 50.0,
    half_range: float = 50.0,
) -> pd.Series:
    """
    Convert a bounded oscillator into an approximately centered
    signed indicator within [-1, 1].

    The specified midpoint maps to zero, while values at the lower
    and upper boundaries map to -1 and +1, respectively.

    Formulation
    -------
    Output = clip((Value - Midpoint) / Half_Range, -1, 1)

    Example
    -------
    RSI:
        0   -> -1
        25  -> -0.5
        50  ->  0
        75  ->  0.5
        100 ->  1

    Parameters
    ----------
    series : pd.Series
        Input bounded oscillator series.

    midpoint : float, optional
        Value mapped to zero. Defaults to 50.

    half_range : float, optional
        Distance from midpoint to either normalized boundary.
        Must be greater than zero. Defaults to 50.

    Returns
    -------
    pd.Series
        Centered oscillator clipped to [-1, 1], preserving the
        original index.

    Raises
    ------
    ValueError
        If half_range is not positive.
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
    Calculate a signed difference between two series normalized
    by the absolute magnitude of a reference series.

    This formulation produces a scale-independent relative difference.

    Formulation
    -------
    Difference = (Left - Right) / (abs(Reference) + EPS)

    Example
    -------
    Input:
        left = [110, 90]
        right = [100, 100]
        reference = [100, 100]

    Output:
        [0.1, -0.1]

    Parameters
    ----------
    left : pd.Series
        First numerical series.

    right : pd.Series
        Second numerical series.

    reference : pd.Series
        Reference series used for normalization.

    Returns
    -------
    pd.Series
        Signed relative difference, preserving pandas index alignment.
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
    Calculate the number of observations elapsed since the most recent
    True event.

    The event observation itself receives a value of zero. Observations
    preceding the first event remain NaN.

    Formulation
    -------
    Bars_t = Current_Position - Last_Event_Position

    Example
    -------
    Event:
        [False, False, True, False, False, True, False]

    Output:
        [NaN, NaN, 0, 1, 2, 0, 1]

    Parameters
    ----------
    event : pd.Series
        Boolean event series. Missing values are treated as False.

    Returns
    -------
    pd.Series
        Number of observations since the most recent event, represented
        as float64. Values before the first event are NaN.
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
    Identify the observations where the left series crosses above
    the right series.

    A crossover occurs when the current left value is strictly greater
    than the current right value, while the previous left value was
    less than or equal to the previous right value.

    Formulation
    -------
    CrossAbove_t =
        (Left_t > Right_t) AND (Left_(t-1) <= Right_(t-1))

    Example
    -------
    Left:
        [9, 10, 12, 13, 11]

    Right:
        [10, 10, 10, 14, 10]

    Output:
        [False, False, True, False, False]

    Parameters
    ----------
    left : pd.Series
        First numerical series, typically a faster-moving indicator.

    right : pd.Series
        Second numerical series, typically a slower-moving indicator.

    Returns
    -------
    pd.Series
        Boolean series identifying upward crossovers, preserving
        the original index.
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
    Identify the observations where the left series crosses below
    the right series.

    A crossunder occurs when the current left value is strictly less
    than the current right value, while the previous left value was
    greater than or equal to the previous right value.

    Formulation
    -------
    CrossBelow_t =
        (Left_t < Right_t) AND (Left_(t-1) >= Right_(t-1))

    Example
    -------
    Left:
        [11, 10, 8, 9, 11]

    Right:
        [10, 10, 10, 10, 10]

    Output:
        [False, False, True, False, False]

    Parameters
    ----------
    left : pd.Series
        First numerical series, typically a faster-moving indicator.

    right : pd.Series
        Second numerical series, typically a slower-moving indicator.

    Returns
    -------
    pd.Series
        Boolean series identifying downward crossovers, preserving
        the original index.
    """


    return (
        (left < right)
        &
        (left.shift(1) >= right.shift(1))
    )


###########################################################################
# Trend Normalization Utilities
###########################################################################


def normalize_trend_series(
    series: pd.Series,
    window: int,
) -> pd.Series:
    """
    Normalize a rolling trend series using its trailing mean absolute
    magnitude.

    This approach reduces the dependency of trend magnitude on the
    nominal scale of the underlying series and avoids using global
    statistics, preserving causal feature generation.

    Formulation
    -------
    Scale_t = Mean(abs(Series)) over the trailing window

    Normalized_Trend_t = Series_t / (Scale_t + EPS)

    Example
    -------
    Input:
        series = [1, 2, 3, 4, 5]
        window = 3

    Output:
        [NaN, NaN, 1.5, 1.333, 1.25]

    Parameters
    ----------
    series : pd.Series
        Input trend or regression slope series.

    window : int
        Number of trailing observations used to calculate the
        normalization scale. A complete window is required.

    Returns
    -------
    pd.Series
        Approximately scale-independent normalized trend series,
        preserving the original index. The first window - 1
        observations are NaN.
    """

    if (
        not isinstance(window, (int, np.integer))
        or isinstance(window, (bool, np.bool_))
        or window < 2
    ):
        raise ValueError("window must be an integer >= 2.")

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


###########################################################################
# Rolling Regression Result
###########################################################################


@dataclass(slots=True)
class RollingRegressionResult:
    """
    Store the output series generated by rolling linear regression.

    This dataclass provides a structured container for regression
    coefficients, fitted values, and residual diagnostics.

    Formulation
    -------
    The regression model is:

        Y_t = Intercept_t + Slope_t * X_t + Residual_t

    The normalized slope is calculated as:

        Normalized_Slope = Slope / abs(Mean(Y))

    Additional regression diagnostics include R-squared, RMSE,
    prediction, maximum residual, and residual standard deviation.

    Example
    -------
    result = linear_regression(
        series=ema,
        window=20,
    )

    result.slope
    result.normalized_slope
    result.r2
    result.rmse

    Parameters
    ----------
    slope : pd.Series
        Raw rolling regression slope.

    normalized_slope : pd.Series
        Rolling slope normalized by the absolute rolling mean
        of the input series.

    intercept : pd.Series
        Rolling regression intercept.

    r2 : pd.Series
        Rolling coefficient of determination.

    rmse : pd.Series
        Root mean squared regression residual.

    prediction : pd.Series
        Last fitted value of each rolling regression window.

    max_residual : pd.Series
        Maximum signed residual within each rolling window.

    max_abs_residual : pd.Series
        Maximum absolute residual within each rolling window.

    residual_std : pd.Series
        Population standard deviation of residuals within
        each rolling window.

    Returns
    -------
    None
        This dataclass is a data container and does not return
        a value independently.
    """

    slope: pd.Series
    normalized_slope: pd.Series
    intercept: pd.Series
    r2: pd.Series
    rmse: pd.Series
    prediction: pd.Series
    max_residual: pd.Series
    max_abs_residual: pd.Series
    residual_std: pd.Series


def linear_regression(
    series: pd.Series,
    window: int,
) -> RollingRegressionResult:
    """
    Calculate rolling ordinary least-squares regression statistics
    and residual diagnostics for a numerical time series.

    For each complete rolling window, the function fits a linear
    regression model and calculates its coefficients, fitted values,
    goodness of fit, and residual characteristics.

    Formulation
    -------
    The regression model is:

        Y_i = Intercept + Slope * X_i + Residual_i

    where X_i represents equally spaced observation positions:

        X = [0, 1, 2, ..., window - 1]

    Regression slope:

        Slope = Sum((X_i - Mean_X) * (Y_i - Mean_Y))
                / Sum((X_i - Mean_X)^2)

    Intercept:

        Intercept = Mean_Y - Slope * Mean_X

    Normalized slope:

        Normalized_Slope = Slope / (abs(Mean_Y) + EPS)

    Coefficient of determination:

        R2 = 1 - SS_res / SS_tot

    Root mean squared error:

        RMSE = sqrt(SS_res / window)

    Residual:

        Residual_i = Y_i - Y_pred_i

    Maximum residual:

        Max_Residual = max(Residual_i)

    Residual standard deviation:

        Residual_Std = std(Residual_i, ddof=0)

    Example
    -------
    result = linear_regression(
        series=ema,
        window=20,
    )

    Access the calculated statistics:

        result.slope
        result.normalized_slope
        result.intercept
        result.r2
        result.rmse
        result.prediction
        result.max_residual
        result.residual_std

    Parameters
    ----------
    series : pd.Series
        Input numerical time series, typically a generated EMA.
        Must be a pandas Series.

    window : int
        Number of consecutive observations used for each regression.
        Must be an integer greater than or equal to 2.

    Returns
    -------
    RollingRegressionResult
        Dataclass containing the following pandas Series:

        slope:
            Raw regression slope.

        normalized_slope:
            Slope normalized by the absolute rolling mean level.

        intercept:
            Regression intercept.

        r2:
            Coefficient of determination, clipped to [0, 1].

        rmse:
            Root mean squared regression residual.

        prediction:
            Fitted value at the last observation of each window.

        max_residual:
            Maximum signed residual within each window.

        residual_std:
            Population standard deviation of residuals.

        All returned series preserve the input index. The first
        window - 1 observations and windows containing NaN or
        non-finite values are represented by NaN.

    Raises
    ------
    TypeError
        If series is not a pandas Series.

    ValueError
        If window is not an integer greater than or equal to 2.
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
    max_abs_residuals = np.full(n, np.nan, dtype=np.float64)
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
            max_abs_residual=pd.Series(max_abs_residuals, index=series.index),
            residual_std=pd.Series(residual_stds, index=series.index),
        )

    # Create sliding windows (view, no copy)
    windows = sliding_window_view(values, window_shape=window)

    # Identify windows with any infinite and NaN
    valid = np.isfinite(windows).all(axis=1)

    # Compute only for valid windows
    if np.any(valid):
        valid_windows = windows[valid]
        y_mean_valid = np.mean(valid_windows, axis=1)
        y_centered_valid = valid_windows - y_mean_valid[:, None]

        # Slopes
        slope_valid = np.sum(x_centered * y_centered_valid, axis=1) / ss_x

        # Intercepts
        intercept_valid = y_mean_valid - slope_valid * x_mean

        # Fitted values
        fitted_valid = slope_valid[:, None] * x + intercept_valid[:, None]

        # Residuals
        residual_valid = valid_windows - fitted_valid

        # R²
        ss_res_valid = np.sum(residual_valid ** 2, axis=1)
        ss_tot_valid = np.sum(y_centered_valid ** 2, axis=1)

        varying = ss_tot_valid > EPS

        r2_valid = np.full_like(
            ss_tot_valid,
            np.nan,
        )

        r2_valid[varying] = 1.0 - ss_res_valid[varying] / ss_tot_valid[varying]

        r2_valid[varying] = np.clip(
            r2_valid[varying],
            0.0,
            1.0,
        )

        # RMSE
        rmse_valid = np.sqrt(ss_res_valid / window)

        # Prediction (last fitted value)
        prediction_valid = fitted_valid[:, -1]

        # Max residual (using max, not absolute – matches original)
        max_residual_valid = np.max(residual_valid, axis=1)

        # Max absolute residual
        max_abs_residual_valid = np.max(
            np.abs(residual_valid),
            axis=1,
        )

        # Residual standard deviation (population std)
        residual_std_valid = np.std(residual_valid, axis=1, ddof=0)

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
        max_abs_residuals[indices[valid]] = max_abs_residual_valid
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
        max_abs_residual = pd.Series(max_abs_residuals, index=series.index),
        residual_std=pd.Series(residual_stds, index=series.index),
    )
