from __future__ import annotations

from dataclasses import dataclass

from typing import Optional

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

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class StatisticalConfig:
    """
    Configuration for statistical feature generator.
    """

    enabled: bool = True
    copy: bool = True
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = False

    ###########################################################################
    # Rolling windows
    ###########################################################################

    statistical_windows: tuple[int, ...] = (5, 10, 20)

    def __post_init__(self) -> None:
        
        validate_common_config(self)
        
        for name in ("statistical_windows",):
            object.__setattr__(self, name, validate_windows(name, getattr(self, name)))

###############################################################################
# Cache
###############################################################################


@dataclass(slots=True)
class StatisticalCache:
    """
    Frequently reused series in StatisticalFeatures.
    """
    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################


class StatisticalFeatures(BaseFeatureGenerator):
    """
    Production-quality statistical feature generator.

    Generate advanced statistical price-action features.

    Feature families
    ----------------
    - Kaufman efficiency ratio
    - path efficiency / tortuosity
    - noise ratio
    - directional persistence
    - rolling autocorrelation
    - rolling skewness / kurtosis
    - return dispersion
    - absolute-return concentration
    - sign entropy
    - directional entropy
    - Hurst-style persistence proxy
    - trend-to-noise ratio
    - rolling return asymmetry
    - multi-horizon statistical agreement

    Notes
    -----
    All features are causal and use current + historical data only.

    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
        self,
        config: StatisticalConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, StatisticalConfig)
        
        metadata = FeatureMetadata(
            name="StatisticalFeatures",
            category="statistical",
            version="1.0.0",
            description="Statistical feature generator.",
            feature_prefix="Stat",
            tags=[
                "statistical",
            ],
            feature_names=[]
        )

        super().__init__(
            metadata=metadata, 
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

        if not self._config.enabled:
            return df

        data = df.copy() if self._config.copy else df

        # Reset metadata for this transformation.
        self._reset_feature_tracking()

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._statistical_features(data)

        self._finalize_feature_tracking()

        return data

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
        df: pd.DataFrame,
    ) -> StatisticalCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open_ = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return StatisticalCache(
            open=open_,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    ####################################################################
    # Statistical Feature Generators
    ####################################################################

    def _statistical_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        c = df[CLOSE].astype("float64")
        h = df[HIGH].astype("float64")
        l = df[LOW].astype("float64")  # noqa: E741

        safe_close = c.where(c > 0)

        log_close = pd.Series(np.log(safe_close))
        log_return = log_close.diff()

        simple_return = c.pct_change()

        abs_log_return = log_return.abs()

        windows = self._config.statistical_windows

        # ==========================================================
        # 1. Kaufman Efficiency Ratio
        #
        # ER = net movement / total path movement
        #
        # 1 -> highly directional
        # 0 -> highly noisy/choppy
        # ==========================================================

        efficiency_ratios: dict[int, pd.Series] = {}

        for window in windows:
            net_change = (log_close - log_close.shift(window)).abs()

            path_length = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).sum()

            efficiency_ratio = net_change / path_length.replace(0, np.nan)

            efficiency_ratios[window] = efficiency_ratio

            self._add_feature(
                df,
                "EfficiencyRatio",
                efficiency_ratio,
                postfix=str(window),
                normalized=True,
            )

        # ==========================================================
        # 2. Signed directional efficiency
        #
        # Positive -> efficient uptrend
        # Negative -> efficient downtrend
        # Near zero -> noisy / sideways
        # ==========================================================

        for window in windows:
            net_change = log_close - log_close.shift(window)

            path_length = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).sum()

            directional_efficiency = net_change / path_length.replace(0, np.nan)

            self._add_feature(
                df,
                "DirectionalEfficiency",
                directional_efficiency,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        # ==========================================================
        # 3. Noise ratio
        #
        # Complement of efficiency ratio.
        # ==========================================================

        for window in windows:
            noise_ratio = 1.0 - efficiency_ratios[window]

            self._add_feature(
                df,
                "NoiseRatio",
                noise_ratio,
                postfix=str(window),
                normalized=True,
            )

        # ==========================================================
        # 4. Path tortuosity
        #
        # total path / direct path
        #
        # 1 -> straight movement
        # large -> highly choppy path
        # ==========================================================

        for window in windows:
            direct_path = (log_close - log_close.shift(window)).abs()

            total_path = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).sum()

            tortuosity = total_path / direct_path.replace(0, np.nan)

            self._add_feature(
                df,
                "PathTortuosity",
                tortuosity,
                postfix=str(window),
                valid_range=(1.0, None),
            )

        # ==========================================================
        # 5. Trend-to-noise ratio
        #
        # mean return / return volatility
        # ==========================================================

        for window in windows:
            mean_ret = log_return.rolling(
                window=window,
                min_periods=window,
            ).mean()

            std_ret = log_return.rolling(
                window=window,
                min_periods=window,
            ).std(ddof=0)

            trend_to_noise = mean_ret / std_ret.replace(0, np.nan)

            self._add_feature(
                df,
                "TrendToNoise",
                trend_to_noise,
                postfix=str(window),
            )

        # ==========================================================
        # 6. Return autocorrelation
        #
        # Positive:
        # trend persistence
        #
        # Negative:
        # mean-reverting / alternating movement
        # ==========================================================

        for window in (10, 20):
            autocorr = log_return.rolling(
                window=window,
                min_periods=window,
            ).corr(log_return.shift(1))

            self._add_feature(
                df,
                "ReturnAutocorr1_",
                autocorr,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        # ==========================================================
        # 7. Absolute-return autocorrelation
        #
        # Useful as a volatility clustering proxy.
        # ==========================================================

        for window in (10, 20):
            abs_autocorr = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).corr(abs_log_return.shift(1))

            self._add_feature(
                df,
                "AbsReturnAutocorr1_",
                abs_autocorr,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        # ==========================================================
        # 8. Return skewness
        # ==========================================================

        for window in (10, 20):
            skew = log_return.rolling(
                window=window,
                min_periods=window,
            ).skew()

            self._add_feature(
                df,
                "ReturnSkew",
                skew,
                postfix=str(window),
            )

        # ==========================================================
        # 9. Return kurtosis
        # ==========================================================

        for window in (10, 20):
            kurtosis = log_return.rolling(
                window=window,
                min_periods=window,
            ).kurt()

            self._add_feature(
                df,
                "ReturnKurtosis",
                kurtosis,
                postfix=str(window),
            )

        # ==========================================================
        # 10. Upside vs downside volatility
        # ==========================================================

        positive_return = log_return.where(log_return > 0)

        negative_return = log_return.where(log_return < 0)

        for window in (10, 20):
            upside_vol = positive_return.rolling(
                window=window,
                min_periods=max(3, window // 3),
            ).std(ddof=0)

            downside_vol = (
                negative_return.rolling(
                    window=window,
                    min_periods=max(3, window // 3),
                )
                .std(ddof=0)
                .abs()
            )

            volatility_asymmetry = upside_vol - downside_vol

            self._add_feature(
                df,
                "UpsideVolatility",
                upside_vol,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            self._add_feature(
                df,
                "DownsideVolatility",
                downside_vol,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            self._add_feature(
                df,
                "VolatilityAsymmetry",
                volatility_asymmetry,
                postfix=str(window),
            )

        # ==========================================================
        # 11. Positive-return magnitude vs negative-return magnitude
        # ==========================================================

        for window in (5, 10, 20):
            avg_positive = (
                log_return.clip(lower=0)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            avg_negative = (
                (-log_return.clip(upper=0))
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

            return_asymmetry = avg_positive - avg_negative

            self._add_feature(
                df,
                "ReturnMagnitudeAsymmetry",
                return_asymmetry,
                postfix=str(window),
            )

        # ==========================================================
        # 12. Positive / negative return ratio
        # ==========================================================

        for window in (5, 10, 20):
            positive_sum = (
                log_return.clip(lower=0)
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .sum()
            )

            negative_sum = (
                (-log_return.clip(upper=0))
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .sum()
            )

            upside_downside_ratio = positive_sum / negative_sum.replace(0, np.nan)

            self._add_feature(
                df,
                "UpsideDownsideRatio",
                upside_downside_ratio,
                postfix=str(window),
                valid_range=(0.0, None),
            )

        # ==========================================================
        # 13. Sign entropy
        #
        # Binary entropy of positive vs negative return signs.
        #
        # 0 -> one direction dominates completely
        # 1 -> balanced / uncertain
        # ==========================================================

        return_positive = (log_return > 0).astype(float)

        for window in (5, 10, 20):
            p_up = return_positive.rolling(
                window=window,
                min_periods=window,
            ).mean()

            p_down = 1.0 - p_up

            entropy = (
                -(p_up * pd.Series(np.log2(p_up.where(p_up > 0))))
                - (p_down * pd.Series(np.log2(p_down.where(p_down > 0))))
            ).fillna(0.0)

            self._add_feature(
                df,
                "SignEntropy",
                entropy,
                postfix=str(window),
                normalized=True,
            )

        # ==========================================================
        # 14. Directional concentration
        #
        # Complement to entropy.
        # ==========================================================

        for window in (5, 10, 20):
            entropy_col = df["SignEntropy"].astype("float64")

            concentration = 1.0 - entropy_col

            self._add_feature(
                df,
                "DirectionalConcentration",
                concentration,
                postfix=str(window),
                normalized=True,
            )

        # ==========================================================
        # 15. Return concentration
        #
        # How much of total absolute movement occurs in the largest
        # single move.
        # ==========================================================

        for window in (5, 10, 20):
            rolling_max_abs = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).max()

            rolling_sum_abs = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).sum()

            concentration = rolling_max_abs / rolling_sum_abs.replace(0, np.nan)

            self._add_feature(
                df,
                "ReturnConcentration",
                concentration,
                postfix=str(window),
                normalized=True,
            )

        # ==========================================================
        # 16. Mean absolute return
        # ==========================================================

        for window in windows:
            mean_abs_return = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).mean()

            self._add_feature(
                df,
                "MeanAbsReturn",
                mean_abs_return,
                postfix=str(window),
                valid_range=(0.0, None),
            )

        # ==========================================================
        # 17. Return coefficient of variation
        #
        # Uses absolute returns to avoid instability near zero mean.
        # ==========================================================

        for window in (10, 20):
            abs_mean = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).mean()

            abs_std = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).std(ddof=0)

            cv = abs_std / abs_mean.replace(0, np.nan)

            self._add_feature(
                df,
                "AbsReturnCV",
                cv,
                postfix=str(window),
                valid_range=(0.0, None),
            )

        # ==========================================================
        # 18. Rolling max adverse / favorable one-bar move
        # ==========================================================

        for window in (5, 10, 20):
            best_return = simple_return.rolling(
                window=window,
                min_periods=window,
            ).max()

            worst_return = simple_return.rolling(
                window=window,
                min_periods=window,
            ).min()

            self._add_feature(
                df,
                "BestBarReturn",
                best_return,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "WorstBarReturn",
                worst_return,
                postfix=str(window),
            )

            asymmetry = best_return + worst_return

            self._add_feature(
                df,
                "ExtremeReturnAsymmetry",
                asymmetry,
                postfix=str(window),
            )

        # ==========================================================
        # 19. Persistence proxy
        #
        # Variance ratio style metric.
        #
        # >1 may indicate persistence/trending.
        # <1 may indicate mean reversion.
        # ==========================================================

        for window in (10, 20):
            one_bar_var = log_return.rolling(
                window=window,
                min_periods=window,
            ).var(ddof=0)

            multi_return = log_close - log_close.shift(2)

            two_bar_var = multi_return.rolling(
                window=window,
                min_periods=window,
            ).var(ddof=0)

            variance_ratio = two_bar_var / (2.0 * one_bar_var.replace(0, np.nan))

            self._add_feature(
                df,
                "VarianceRatio2_",
                variance_ratio,
                postfix=str(window),
                valid_range=(0.0, None),
            )

        # ==========================================================
        # 20. Hurst-style persistence proxy
        #
        # This is deliberately a lightweight feature, not a formal
        # long-sample Hurst estimator.
        #
        # H ≈ 0.5 * log2(VR(2))
        # shifted so random-walk-like behavior is near 0.5.
        # ==========================================================

        for window in (10, 20):
            vr = df["VarianceRatio2_"].astype("float64")

            hurst_proxy = 0.5 + 0.5 * (np.log(vr.where(vr > 0)) / np.log(2.0))

            self._add_feature(
                df,
                "HurstProxy",
                hurst_proxy,
                postfix=str(window),
            )

        # ==========================================================
        # 21. Close path smoothness
        #
        # Similar to efficiency ratio, but normalized by recent
        # high-low range rather than path length.
        # ==========================================================

        for window in windows:
            net_move = (c - c.shift(window)).abs()

            rolling_high = h.rolling(
                window=window,
                min_periods=window,
            ).max()

            rolling_low = l.rolling(
                window=window,
                min_periods=window,
            ).min()

            recent_range = rolling_high - rolling_low

            smoothness = net_move / recent_range.replace(0, np.nan)

            self._add_feature(
                df,
                "PathSmoothness",
                smoothness,
                postfix=str(window),
                valid_range=(0.0, 1.0),
            )

        # ==========================================================
        # 22. Directional persistence score
        #
        # Combines:
        # - efficiency
        # - sign concentration
        # - direction
        # ==========================================================

        for window in windows:
            direction = np.sign(log_close - log_close.shift(window))

            directional_concentration = df[
                "DirectionalConcentration"
            ].astype("float64")

            score = direction * efficiency_ratios[window] * directional_concentration

            self._add_feature(
                df,
                "DirectionalPersistenceScore",
                score,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        # ==========================================================
        # 23. Statistical state across horizons
        # ==========================================================

        er5 = efficiency_ratios[5]
        er10 = efficiency_ratios[10]
        er20 = efficiency_ratios[20]

        self._add_feature(
            df,
            "EfficiencyDiff_5_20",
            er5 - er20,
            valid_range=(-1.0, 1.0),
        )

        efficiency_matrix = pd.concat(
            [
                er5,
                er10,
                er20,
            ],
            axis=1,
        )

        efficiency_dispersion = efficiency_matrix.std(
            axis=1,
            ddof=0,
        )

        self._add_feature(
            df,
            "EfficiencyDispersion",
            efficiency_dispersion,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 24. Trend/noise agreement across horizons
        # ==========================================================

        trend_noise_5 = df["TrendToNoise5"].astype("float64")

        trend_noise_10 = df["TrendToNoise10"].astype("float64")

        trend_noise_20 = df["TrendToNoise20"].astype("float64")

        trend_noise_agreement = (
            (np.sign(trend_noise_5) == np.sign(trend_noise_10))
            & (np.sign(trend_noise_10) == np.sign(trend_noise_20))
            & (trend_noise_5 != 0)
        )

        self._add_feature(
            df,
            "TrendNoiseAgreement",
            trend_noise_agreement.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 25. Statistical bullish state
        #
        # Smooth trend + positive persistence + low noise.
        # ==========================================================

        directional_score5 = df["DirectionalPersistenceScore5"].astype("float64")

        noise5 = df["NoiseRatio5"].astype("float64")

        bullish_stat_state = (
            (directional_score5 > 0.25) & (noise5 < 0.60) & (trend_noise_5 > 0)
        )

        bearish_stat_state = (
            (directional_score5 < -0.25) & (noise5 < 0.60) & (trend_noise_5 < 0)
        )

        self._add_feature(
            df,
            "BullishStatisticalState",
            bullish_stat_state.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishStatisticalState",
            bearish_stat_state.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 26. Statistical reversal setup
        #
        # Long horizon remains weak, while short horizon becomes
        # directional and efficient upward.
        # ==========================================================

        directional_score20 = df["DirectionalPersistenceScore20"].astype("float64")

        bullish_transition = (
            (directional_score20 < 0) & (directional_score5 > 0) & (er5 > er20)
        )

        bearish_transition = (
            (directional_score20 > 0) & (directional_score5 < 0) & (er5 > er20)
        )

        self._add_feature(
            df,
            "StatisticalBullishTransition",
            bullish_transition.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "StatisticalBearishTransition",
            bearish_transition.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        return df