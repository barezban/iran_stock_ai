from dataclasses import dataclass

import numpy as np
import pandas as pd


EPS = 1e-12


@dataclass(slots=True)
class RollingRegressionResult:
    """
    Result of a rolling linear regression.

    Attributes
    ----------
    slope
        Raw regression slope.

    normalized_slope
        Slope divided by the rolling mean level.

    r2
        Coefficient of determination.

    intercept
        Regression intercept.
    """

    slope: pd.Series

    normalized_slope: pd.Series

    r2: pd.Series

    intercept: pd.Series

@staticmethod
def rolling_regression(
    series: pd.Series,
    window: int,
) -> RollingRegressionResult:
    """
    Compute rolling linear regression statistics.

    Parameters
    ----------
    series : pd.Series

    window : int

    Returns
    -------
    RollingRegressionResult

    Notes
    -----
    Computes

    • slope

    • normalized slope

    • intercept

    • R²

    using a single rolling pass.
    """

    x = np.arange(window, dtype=np.float64)

    x_mean = x.mean()

    x_center = x - x_mean

    denominator = np.sum(x_center ** 2)

    n = len(series)

    slope = np.full(n, np.nan, dtype=np.float32)

    normalized = np.full(n, np.nan, dtype=np.float32)

    intercept = np.full(n, np.nan, dtype=np.float32)

    r2 = np.full(n, np.nan, dtype=np.float32)

    values = series.to_numpy(dtype=np.float64)

    for i in range(window - 1, n):

        y = values[i - window + 1:i + 1]

        if np.isnan(y).any():
            continue

        y_mean = y.mean()

        y_center = y - y_mean

        m = np.sum(x_center * y_center) / denominator

        b = y_mean - m * x_mean

        prediction = m * x + b

        ss_res = np.sum((y - prediction) ** 2)

        ss_tot = np.sum((y - y_mean) ** 2)

        if ss_tot < EPS:
            score = np.nan
        else:
            score = 1.0 - ss_res / ss_tot

        slope[i] = m

        intercept[i] = b

        normalized[i] = m / (y_mean + EPS)

        r2[i] = score

    return RollingRegressionResult(
        slope=pd.Series(
            slope,
            index=series.index,
        ),
        normalized_slope=pd.Series(
            normalized,
            index=series.index,
        ),
        r2=pd.Series(
            r2,
            index=series.index,
        ),
        intercept=pd.Series(
            intercept,
            index=series.index,
        ),
    )