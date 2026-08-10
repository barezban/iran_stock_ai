from __future__ import annotations

from dataclasses import dataclass

from typing import Optional, Union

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
    validate_windows,
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

NumericLike = Union[
    pd.Series,
    np.ndarray,
]

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class TrendConfig:
    """
    Configuration for the Trend feature engine.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = False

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
    Frequently reused series in trend features generator engine.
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

    Generate rolling linear- and quadratic-regression features.

    The regression is performed primarily on log(Close), which makes
    slope and curvature comparable across stocks with different
    absolute price levels.

    Features include
    ----------------
    - linear slope
    - annualized / per-window trend return proxy
    - linear R²
    - residual standard deviation
    - regression RMSE
    - endpoint regression error
    - quadratic curvature
    - quadratic R²
    - quadratic residual standard deviation
    - instantaneous quadratic slope
    - slope acceleration across horizons
    - multi-window trend agreement
    - R²-weighted trend strength

    Notes
    -----
    Every rolling window ends at the current row. Therefore only
    current and historical observations are used.

    No future leakage is introduced.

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
            tags="trend",
            feature_names=[]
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
        """
        Generate all trend features.
        """
        
        if not self._config.enabled:
            return df

        data = df.copy() if self._config.copy else df

        # Reset metadata for this transformation.
        self._reset_feature_tracking()

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._linear_regression_features(data)

        data = self._quadratic_regression_features(data)

        self._finalize_feature_tracking()

        return data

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
        """
        Compute rolling ordinary least-squares regression metrics.

        Fits:

            y = intercept + slope * x

        where:

            x = 0, 1, ..., len(y) - 1

        Parameters
        ----------
        y:
            Input array.

            Returns
        -------
        dict[str, Series]
            slope
            intercept
            r2
            residual_std
            rmse
            endpoint_residual

        Notes
        -----
        Implemented analytically rather than repeatedly calling
        sklearn.LinearRegression, which is substantially faster for
        hundreds of symbols.
        """

        x = np.arange(len(y))

        slope, intercept = np.polyfit(x, y, 1)

        prediction = slope * x + intercept

        residual = y - prediction

        ss_res = np.sum(residual**2)

        ss_tot = np.sum((y - y.mean()) ** 2)

        r2 = 1.0 - ss_res / (ss_tot + EPS)

        rmse = np.sqrt(np.mean(residual**2))

        return {
            "slope": slope,
            "intercept": intercept,
            "r2": r2,
            "rmse": rmse,
            "prediction": prediction,
            "residual": residual,
        }

    @staticmethod
    def _quadratic_regression(y: np.ndarray):

        x = np.arange(len(y))

        quadratic, linear, intercept = np.polyfit(x, y, 2)

        prediction = quadratic * x**2 * linear * x + intercept

        residual = y - prediction

        ss_res = np.sum(residual**2)

        ss_tot = np.sum((y - y.mean()) ** 2)

        r2 = 1.0 - ss_res / (ss_tot + EPS)

        rmse = np.sqrt(np.mean(residual**2))

        return {
            "quadratic": quadratic,
            "linear": linear,
            "intercept": intercept,
            "r2": r2,
            "rmse": rmse,
            "prediction": prediction,
            "residual": residual,
        }

    ####################################################################
    # Trend Regression Features: 14 * regression_windows
    ####################################################################

    def _linear_regression_features(
            self,
            df: pd.DataFrame,
    ) -> pd.DataFrame:

        close = df[CLOSE].astype("float64")

        # ----------------------------------------------------------
        # Prices must be positive for logarithms.
        # ----------------------------------------------------------

        safe_close = close.replace(0, np.nan)

        log_close = pd.Series(np.log(safe_close))

        # Multiple horizons are useful because:
        #
        # 5  -> very short-term trend, close to target horizon
        # 10 -> intermediate context
        # 20 -> broader local trend

        windows = self._config.regression_windows

        slopes: dict = {}
        r2s: dict = {}

        for window in windows:
            
            slope = np.full(len(df), np.nan, dtype=np.float64)
            intercept = np.full(len(df), np.nan, dtype=np.float64)
            r2 = np.full(len(df), np.nan, dtype=np.float64)
            rmse = np.full(len(df), np.nan, dtype=np.float64)

            angle = np.full(len(df), np.nan, dtype=np.float64)
            velocity = np.full(len(df), np.nan, dtype=np.float64)
            acceleration = np.full(len(df), np.nan, dtype=np.float64)

            residual_std = np.full(len(df), np.nan, dtype=np.float64)
            max_residual = np.full(len(df), np.nan, dtype=np.float64)

            efficiency = np.full(len(df), np.nan, dtype=np.float64)

            distance = np.full(len(df), np.nan, dtype=np.float64)

            upper = np.full(len(df), np.nan, dtype=np.float64)
            lower = np.full(len(df), np.nan, dtype=np.float64)

            previous_slope = np.nan

            for i in range(window - 1, len(df)):
                
                prices = log_close.iloc[i - window + 1 : i + 1].to_numpy()

                linear_results = self._linear_regression(prices)

                slope[i] = linear_results["slope"]
                intercept[i] = linear_results["intercept"]
                r2[i] = linear_results["r2"]
                rmse[i] = linear_results["rmse"]
                
                angle[i] = np.degrees(np.arctan(linear_results["slope"]))
                velocity[i] = linear_results["slope"] / prices.mean()

                if not np.isnan(previous_slope):
                    acceleration[i] = linear_results["slope"] - previous_slope

                previous_slope = linear_results["slope"]

                residual_std[i] = linear_results["residual"].std()

                max_residual[i] = np.abs(linear_results["residual"]).max()

                distance[i] = prices[-1] - linear_results["prediction"][-1]

                upper[i] = linear_results["prediction"][-1] + residual_std[i]

                lower[i] = linear_results["prediction"][-1] - residual_std[i]

                efficiency[i] = abs(prices[-1] - prices[0]) / (
                    np.abs(np.diff(prices)).sum() + EPS
                )

            slopes[window] = slope
            r2s[window] = r2

            # ==========================================================
            # Add Linear regression features
            # ==========================================================

            self._add_feature(
                df=df,
                name= "Slope",
                values=slope,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "Intercept",
                values=intercept,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "R2",
                values=r2,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "RMSE",
                values=rmse,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "Angle",
                values=angle,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "Velocity",
                values=velocity,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "Acceleration",
                values=acceleration,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "ResidualStd",
                values=residual_std,
                postfix=str(window),
            )
            self._add_feature(
                df=df,
                name= "MaxResidual",
                values=max_residual,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "Efficiency",
                values=efficiency,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "Distance",
                values=distance,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "UpperChannel",
                values=upper,
                postfix=str(window),
            )

            self._add_feature(
                df=df,
                name= "LowerChannel",
                values=lower,
                postfix=str(window),
            )

            # Approximate percentage return per candle.
            self._add_feature(
                df,
                "TrendReturnPerBar",
                np.expm1(slope),
                postfix=str(window),
            )

            # Implied movement across the whole fitted window.
            window_return = np.expm1(slope * (window - 1))

            self._add_feature(
                df,
                "TrendReturn",
                window_return,
                postfix=str(window),
            )

            # ------------------------------------------------------
            # R²-weighted slope
            #
            # A steep but noisy trend should be treated differently
            # from an equally steep smooth trend.
            # ------------------------------------------------------

            trend_strength = slope * r2

            self._add_feature(
                df,
                "TrendStrength",
                trend_strength,
                postfix=str(window),
            )

            # ------------------------------------------------------
            # Direction-only trend quality
            # ------------------------------------------------------

            positive_strength = slope.clip(lower=0) * r2

            negative_strength = (-slope).clip(lower=0) * r2

            self._add_feature(
                df,
                "UpTrendStrength",
                positive_strength,
                postfix=str(window),
                valid_range=(0.0, None),

            )

            self._add_feature(
                df,
                "DownTrendStrength",
                negative_strength,
                postfix=str(window),
                valid_range=(0.0, None),
            )

        # ==========================================================
        # Cross-horizon trend relationships
        # ==========================================================

        slope5 = slopes[5]
        slope10 = slopes[10]
        slope20 = slopes[20]

        r2_5 = r2s[5]
        r2_10 = r2s[10]
        r2_20 = r2s[20]

        # ----------------------------------------------------------
        # Short-term acceleration relative to slower trend
        # ----------------------------------------------------------

        self._add_feature(
            df,
            "SlopeAcceleration_5_10",
            slope5 - slope10,
        )

        self._add_feature(
            df,
            "SlopeAcceleration_5_20",
            slope5 - slope20,
        )

        self._add_feature(
            df,
            "SlopeAcceleration_10_20",
            slope10 - slope20,
        )

        # ==========================================================
        # Relative slope ratios
        # ==========================================================

        self._add_feature(
            df,
            "SlopeRatio_5_20",
            slope5 / slope20.abs().replace(0, np.nan),
        )

        self._add_feature(
            df,
            "SlopeRatio_10_20",
            slope10 / slope20.abs().replace(0, np.nan),
        )

        # ==========================================================
        # Multi-window trend agreement
        #
        # +1 : all windows bullish
        # -1 : all windows bearish
        #  0 : mixed
        # ==========================================================

        sign5 = np.sign(slope5)
        sign10 = np.sign(slope10)
        sign20 = np.sign(slope20)

        all_up = (sign5 > 0) & (sign10 > 0) & (sign20 > 0)

        all_down = (sign5 < 0) & (sign10 < 0) & (sign20 < 0)

        trend_agreement = pd.Series(
            0,
            index=df.index,
            dtype="int8",
        )

        trend_agreement.loc[all_up] = 1
        trend_agreement.loc[all_down] = -1

        self._add_feature(
            df,
            "TrendAgreement",
            trend_agreement,
            dtype="int8",
            valid_range=(-1, 1),
        )

        # ==========================================================
        # Fraction of horizons pointing upward
        # ==========================================================

        bullish_horizon_fraction = (
            (sign5 > 0).astype(float)
            + (sign10 > 0).astype(float)
            + (sign20 > 0).astype(float)
        ) / 3.0

        self._add_feature(
            df,
            "BullishTrendHorizonFraction",
            bullish_horizon_fraction,
            normalized=True,
        )

        # ==========================================================
        # Average trend quality
        # ==========================================================

        mean_r2 = (r2_5 + r2_10 + r2_20) / 3.0

        self._add_feature(
            df,
            "MeanTrendR2",
            mean_r2,
            normalized=True,
        )

        # ==========================================================
        # Trend dispersion
        #
        # Large value means the slopes from different horizons
        # disagree substantially.
        # ==========================================================

        slopes = pd.concat(
            [
                slope5,
                slope10,
                slope20,
            ],
            axis=1,
        )

        slope_dispersion = slopes.std(
            axis=1,
            ddof=0,
        )

        self._add_feature(
            df,
            "TrendSlopeDispersion",
            slope_dispersion,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # Short-vs-long trend quality
        # ==========================================================

        self._add_feature(
            df,
            "TrendQualityChange_5_20",
            r2_5 - r2_20,
        )

        # ==========================================================
        # Trend reversal / transition indicators
        #
        # Useful for detecting situations such as:
        #
        # long-term negative trend
        # short-term positive trend
        #
        # which may represent early reversal behavior.
        # ==========================================================

        bullish_reversal_structure = (slope20 < 0) & (slope10 <= 0) & (slope5 > 0)

        bearish_reversal_structure = (slope20 > 0) & (slope10 >= 0) & (slope5 < 0)

        self._add_feature(
            df,
            "PotentialBullishTrendReversal",
            bullish_reversal_structure.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "PotentialBearishTrendReversal",
            bearish_reversal_structure.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # Strength of potential reversal
        # ==========================================================

        bullish_reversal_strength = (slope5 - slope20).where(
            bullish_reversal_structure,
            0.0,
        )

        bearish_reversal_strength = (slope20 - slope5).where(
            bearish_reversal_structure,
            0.0,
        )

        self._add_feature(
            df,
            "BullishTrendReversalStrength",
            bullish_reversal_strength,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "BearishTrendReversalStrength",
            bearish_reversal_strength,
            valid_range=(0.0, None),
        )
        
        return df


    def _quadratic_regression_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        close = df[CLOSE].astype("float64")

        # ----------------------------------------------------------
        # Prices must be positive for logarithms.
        # ----------------------------------------------------------

        safe_close = close.replace(0, np.nan)

        log_close = pd.Series(np.log(safe_close))

        # Multiple horizons are useful because:
        #
        # 5  -> very short-term trend, close to target horizon
        # 10 -> intermediate context
        # 20 -> broader local trend

        windows = self._config.regression_windows

        for window in windows:
            quad = np.full(len(df), np.nan, dtype=np.float64)
            linear = np.full(len(df), np.nan, dtype=np.float64)
            intercept = np.full(len(df), np.nan, dtype=np.float64)
            r2 = np.full(len(df), np.nan, dtype=np.float64)
            rmse = np.full(len(df), np.nan, dtype=np.float64)

            residual_std = np.full(len(df), np.nan, dtype=np.float64)
            max_residual = np.full(len(df), np.nan, dtype=np.float64)

            distance = np.full(len(df), np.nan, dtype=np.float64)

            for i in range(window - 1, len(df)):

                prices = log_close.iloc[i - window + 1 : i + 1].to_numpy()

                quadratic_results = self._quadratic_regression(prices)

                quad[i] = quadratic_results["residual"]
                linear[i] = quadratic_results["linear"]
                intercept[i] = quadratic_results["intercept"]
                r2[i] = quadratic_results["r2"]
                rmse[i] = quadratic_results["rmse"]

                residual_std[i] = quadratic_results["residual"].std()

                max_residual[i] = np.abs(quadratic_results["residual"]).max()

                distance[i] = prices[-1] - quadratic_results["prediction"][-1]

            # ==========================================================
            # Add quadratic regression features
            # ==========================================================

            # ------------------------------------------------------
            # y = a*x² + b*x + c
            #
            # a > 0 -> convex/upward curvature
            # a < 0 -> concave/downward curvature
            # ------------------------------------------------------

            self._add_feature(
                df,
                "QuadraticCurvature",
                quad,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "QuadraticLinearCoef",
                linear,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "QuadraticR2_",
                r2,
                postfix=str(window),
                normalized=True,
            )

            self._add_feature(
                df,
                "QuadraticResidualStd",
                residual_std,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            # ------------------------------------------------------
            # Instantaneous slope at the current/end point
            #
            # For y = ax² + bx + c:
            #
            # dy/dx = 2ax + b
            #
            # evaluated at x = window - 1.
            # ------------------------------------------------------

            endpoint_slope = (
                2.0 * quad * (window - 1) + linear
            )

            self._add_feature(
                df,
                "QuadraticEndpointSlope",
                endpoint_slope,
                postfix=str(window),
            )

            # Current percentage momentum implied by quadratic trend.
            self._add_feature(
                df,
                "QuadraticEndpointReturn",
                np.expm1(endpoint_slope),
                postfix=str(window),
            )

            # ------------------------------------------------------
            # Acceleration
            #
            # Second derivative:
            #
            # d²y/dx² = 2a
            # ------------------------------------------------------

            acceleration = 2.0 * quad

            self._add_feature(
                df,
                "TrendAcceleration",
                acceleration,
                postfix=str(window),
            )

        return df
            