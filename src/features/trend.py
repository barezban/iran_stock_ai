from __future__ import annotations

from dataclasses import dataclass

from typing import Optional

import numpy as np
import pandas as pd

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

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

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
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "TRN"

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
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        regression_windows = validate_windows(
            "regression_windows",
            self.regression_windows,
        )
        if any(window < 3 for window in regression_windows):
            raise ValueError(
                "regression_windows values must be at least 3 because trend "
                "generation includes quadratic regression."
            )
        object.__setattr__(self, "regression_windows", regression_windows)

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class TrendCache:
    """
    Frequently reused series in trend features generator engine.
    """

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
    Every rolling window ends at the current row. Therefor only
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
            description="Trend feature generator.",
            feature_prefix=self._config.feature_prefix,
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

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        external_cache = get_shared_feature_cache(data, context)

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._linear_regression_features(data, external_cache)

        data = self._quadratic_regression_features(data, external_cache)

        return self.finalize_frame(data, source_columns)

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
            df: pd.DataFrame,
    ) -> TrendCache:

        return TrendCache()

    ####################################################################
    # Utility Functions
    ####################################################################

    @staticmethod
    def _quadratic_regression(y: np.ndarray):

        x = np.arange(len(y))

        quadratic, linear, intercept = np.polyfit(x, y, 2)

        prediction = quadratic * x**2 + linear * x + intercept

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

    # Multiple horizons are useful because:
    #
    # 5  -> very short-term trend, close to target horizon
    # 10 -> intermediate context
    # 20 -> broader local trend
    ####################################################################

    def _linear_regression_features(
            self,
            df: pd.DataFrame,
            cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        # ----------------------------------------------------------
        # Prices must be positive for logarithms.
        # ----------------------------------------------------------

        safe_close = cache.safe_close

        log_close = pd.Series(np.log(safe_close))

        windows = self._config.regression_windows

        slopes: dict[int, pd.Series] = {}
        r2s: dict[int, pd.Series] = {}

        for window in windows:
            
            linear_results = utils.linear_regression(log_close, window)

            slope = linear_results.slope
            intercept = linear_results.intercept
            r2 = linear_results.r2
            rmse = linear_results.rmse

            angle = np.degrees(np.arctan(slope))
            acceleration = slope.diff()

            residual_std = linear_results.residual_std
            max_residual = linear_results.max_residual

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
                normalized=True,
            )

            self._add_feature(
                df=df,
                name= "RMSE",
                values=rmse,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            self._add_feature(
                df=df,
                name= "Angle",
                values=angle,
                postfix=str(window),
                valid_range=(-90.0, 90.0),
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
                valid_range=(0.0, None),
            )
            self._add_feature(
                df=df,
                name= "MaxResidual",
                values=max_residual,
                postfix=str(window),
                valid_range=(0.0, None),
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

        ordered_windows = tuple(windows)

        # ----------------------------------------------------------
        # Short-term acceleration relative to slower trend
        # ----------------------------------------------------------

        for left_index, fast_window in enumerate(ordered_windows[:-1]):
            for slow_window in ordered_windows[left_index + 1:]:
                self._add_feature(
                    df,
                    f"SlopeAcceleration_{fast_window}_{slow_window}",
                    slopes[fast_window] - slopes[slow_window],
                )

        # ==========================================================
        # Relative slope ratios
        # ==========================================================

        if len(ordered_windows) >= 2:
            longest_window = ordered_windows[-1]
            longest_slope = slopes[longest_window]
            for fast_window in ordered_windows[:-1]:
                raw_ratio = (
                    slopes[fast_window]
                    / longest_slope.abs().replace(0, np.nan)
                )
                normalized_ratio = raw_ratio / (1.0 + raw_ratio.abs())
                self._add_feature(
                    df,
                    f"SlopeRatio_{fast_window}_{longest_window}",
                    normalized_ratio,
                    valid_range=(-1.0, 1.0),
                )

        # ==========================================================
        # Multi-window trend agreement
        #
        # +1 : all windows bullish
        # -1 : all windows bearish
        #  0 : mixed
        # ==========================================================

        sign_frame = pd.concat(
            {window: np.sign(series) for window, series in slopes.items()},
            axis=1,
        )

        complete_slope_history = sign_frame.notna().all(axis=1)

        all_up = complete_slope_history & (sign_frame > 0).all(axis=1)

        all_down = complete_slope_history & (sign_frame < 0).all(axis=1)

        trend_agreement = pd.Series(
            np.nan,
            index=df.index,
            dtype=np.float64,
        )

        trend_agreement.loc[complete_slope_history] = 0.0
        trend_agreement.loc[all_up] = 1
        trend_agreement.loc[all_down] = -1

        self._add_feature(
            df,
            "TrendAgreement",
            trend_agreement,
            valid_range=(-1, 1),
        )

        # ==========================================================
        # Fraction of horizons pointing upward
        # ==========================================================

        bullish_horizon_fraction = (
            (sign_frame > 0)
            .mean(axis=1)
            .where(complete_slope_history)
        )

        self._add_feature(
            df,
            "BullishTrendHorizonFraction",
            bullish_horizon_fraction,
            normalized=True,
        )

        # ==========================================================
        # Average trend quality
        # ==========================================================

        r2_frame = pd.concat(r2s, axis=1)
        complete_r2_history = r2_frame.notna().all(axis=1)
        mean_r2 = r2_frame.mean(axis=1).where(complete_r2_history)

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

        concat_slopes = pd.concat(slopes, axis=1)

        slope_dispersion = (
            concat_slopes.std(axis=1, ddof=0).where(complete_slope_history)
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

        if len(ordered_windows) >= 2:
            shortest_window = ordered_windows[0]
            longest_window = ordered_windows[-1]
            self._add_feature(
                df,
                f"TrendQualityChange_{shortest_window}_{longest_window}",
                r2s[shortest_window] - r2s[longest_window],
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

        if len(ordered_windows) >= 3:
            short_window = ordered_windows[0]
            middle_window = ordered_windows[len(ordered_windows) // 2]
            long_window = ordered_windows[-1]
            short_slope = slopes[short_window]
            middle_slope = slopes[middle_window]
            long_slope = slopes[long_window]

            bullish_reversal_structure = (
                complete_slope_history
                & (long_slope < 0)
                & (middle_slope <= 0)
                & (short_slope > 0)
            )

            bearish_reversal_structure = (
                complete_slope_history
                & (long_slope > 0)
                & (middle_slope >= 0)
                & (short_slope < 0)
            )

            bullish_reversal_flag = (
                bullish_reversal_structure.astype(np.float64)
                .where(complete_slope_history)
            )
            bearish_reversal_flag = (
                bearish_reversal_structure.astype(np.float64)
                .where(complete_slope_history)
            )

            self._add_feature(
                df,
                "PotentialBullishTrendReversal",
                bullish_reversal_flag,
                valid_range=(0, 1),
            )

            self._add_feature(
                df,
                "PotentialBearishTrendReversal",
                bearish_reversal_flag,
                valid_range=(0, 1),
            )

            # ==========================================================
            # Strength of potential reversal
            # ==========================================================

            bullish_reversal_strength = (short_slope - long_slope).where(
                bullish_reversal_structure,
                0.0,
            ).where(complete_slope_history)

            bearish_reversal_strength = (long_slope - short_slope).where(
                bearish_reversal_structure,
                0.0,
            ).where(complete_slope_history)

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
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        # ----------------------------------------------------------
        # Prices must be positive for logarithms.
        # ----------------------------------------------------------

        safe_close = cache.safe_close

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

                quad[i] = quadratic_results["quadratic"]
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
                "QuadraticR2",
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

            endpoint_slope = pd.Series(
                2.0 * quad * (window - 1) + linear,
                index=df.index,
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

            acceleration = pd.Series(2.0 * quad, index=df.index)

            self._add_feature(
                df,
                "TrendAcceleration",
                acceleration,
                postfix=str(window),
            )

        return df
