from __future__ import annotations

from dataclasses import dataclass, field

from typing import Literal, Optional

import numpy as np
import pandas as pd

from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
)
from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_windows,
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class TrendConfig:
    """Configuration for the Trend feature engine."""

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    regression_windows: tuple[int, ...] = (5, 10, 20)

    ###########################################################################
    # Thresholds
    ###########################################################################

    def __post_init__(self) -> None:
        validate_common_config(self)

        object.__setattr__(
            self,
            "regression_windows",
            validate_windows("regression_windows", self.regression_windows),
        )

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class TrendCache:
    """
    Frequently reused series in TrendFeatures.
    """

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class TrendFeatures(BaseFeatureGenerator):
    """
    Production-quality trend feature generator.

    This class computes multiple groups of trend
    features, including:

            | Category          | Features                      |
        | ----------------- | ----------------------------- |
        | Linear Regression | Slope, Intercept, R², RMSE    |
        | Trend Geometry    | Angle, Velocity, Acceleration |
        | Polynomial        | Quadratic coefficient         |
        | Residual Analysis | ResidualStd, MaxResidual      |
        | Trend Quality     | Efficiency                    |
        | Position          | Distance from regression line |
        | Channel           | UpperChannel, LowerChannel    |

    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
            self,
            config: TrendConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, TrendConfig)
        
        feature_metadata = FeatureMetadata(
            name="TrendFeatures",
            category="trend",
            version="1.0.0",
            description="Trend feature generator.",
            feature_prefix="Trend",
            tags=("trend")
        )
        
        super().__init__(
            metadata=feature_metadata, 
            configuration=self._config
        )

    ####################################################################
    # public API
    ####################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:
        """Generate all trend features."""

        if not self.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        self._validate(df)
        
        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._trend_regression_features(data)

        if self._config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(
        df: pd.DataFrame,
    ) -> None:
        required = (
            OPEN,
            HIGH,
            LOW,
            CLOSE,
        )

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
            df: pd.DataFrame,
    ) -> TrendCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return TrendCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    @staticmethod
    def _linear_regression(y: np.ndarray):
        x = np.arange(len(y))

        slope, intercept = np.polyfit(x, y, 1)

        prediction = slope * x + intercept

        residual = y - prediction

        ss_res = np.sum(residual**2)

        ss_tot = np.sum((y - y.mean()) ** 2)

        r2 = 1.0 - ss_res / (ss_tot + EPS)

        rmse = np.sqrt(np.mean(residual**2))

        return (
            slope,
            intercept,
            r2,
            rmse,
            prediction,
            residual,
        )

    @staticmethod
    def _quadratic_regression(y: np.ndarray):
        x = np.arange(len(y))

        a, b, c = np.polyfit(x, y, 2)

        return a, b, c

    ####################################################################
    # Trend Regression Features: 14 * regression_windows
    ####################################################################

    def _trend_regression_features(
            self,
            df: pd.DataFrame,
    ) -> pd.DataFrame:
        feature_prefix = self._config.feature_prefix
        prefix = feature_prefix + "_"

        close = df[CLOSE]

        for window in self._config.regression_windows:
            slope = np.full(len(df), np.nan)
            intercept = np.full(len(df), np.nan)
            r2 = np.full(len(df), np.nan)
            rmse = np.full(len(df), np.nan)

            angle = np.full(len(df), np.nan)
            velocity = np.full(len(df), np.nan)
            acceleration = np.full(len(df), np.nan)

            quad = np.full(len(df), np.nan)

            residual_std = np.full(len(df), np.nan)
            max_residual = np.full(len(df), np.nan)

            efficiency = np.full(len(df), np.nan)

            distance = np.full(len(df), np.nan)

            upper = np.full(len(df), np.nan)
            lower = np.full(len(df), np.nan)

            previous_slope = np.nan

            for i in range(window - 1, len(df)):
                prices = close.iloc[i - window + 1 : i + 1].values

                (
                    s,
                    b,
                    r,
                    e,
                    pred,
                    res,
                ) = self._linear_regression(prices)

                slope[i] = s
                intercept[i] = b
                r2[i] = r
                rmse[i] = e
                angle[i] = np.degrees(np.arctan(s))
                velocity[i] = s / prices.mean()

                if not np.isnan(previous_slope):
                    acceleration[i] = s - previous_slope

                previous_slope = s

                residual_std[i] = res.std()

                max_residual[i] = np.abs(res).max()

                distance[i] = prices[-1] - pred[-1]

                upper[i] = pred[-1] + residual_std[i]

                lower[i] = pred[-1] - residual_std[i]

                a, _, _ = self._quadratic_regression(prices)

                quad[i] = a

                efficiency[i] = abs(prices[-1] - prices[0]) / (
                    np.abs(np.diff(prices)).sum() + EPS
                )

            self.add_feature(
                df=df,
                name= prefix + f"Slope_{window}",
                values=pd.Series(slope, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"Intercept_{window}",
                values=pd.Series(intercept, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"R2_{window}",
                values=pd.Series(r2, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"RMSE_{window}",
                values=pd.Series(rmse, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"Angle_{window}",
                values=pd.Series(angle, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"Velocity_{window}",
                values=pd.Series(velocity, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"Acceleration_{window}",
                values=pd.Series(acceleration, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"Quadratic_{window}",
                values=pd.Series(quad, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"ResidualStd_{window}",
                values=pd.Series(residual_std, index=df.index),
            )
            self.add_feature(
                df=df,
                name= prefix + f"MaxResidual_{window}",
                values=pd.Series(max_residual, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"Efficiency_{window}",
                values=pd.Series(efficiency, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"Distance_{window}",
                values=pd.Series(distance, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"UpperChannel_{window}",
                values=pd.Series(upper, index=df.index),
            )

            self.add_feature(
                df=df,
                name= prefix + f"LowerChannel_{window}",
                values=pd.Series(lower, index=df.index),
            )

        return df
