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
    SUPPORTED_FLOAT_DTYPES,
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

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
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "STAT"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    statistical_windows: tuple[int, ...] = (5, 10, 20)

    def __post_init__(self) -> None:
        
        validate_common_config(self)
        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")

        try:
            float_dtype = np.dtype(self.float_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError(
                "float_dtype must identify a NumPy floating dtype."
            ) from cause
        if float_dtype.name not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype.name)

        try:
            int_dtype = np.dtype(self.int_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError("int_dtype must identify a NumPy integer dtype.") from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        object.__setattr__(self, "int_dtype", int_dtype.name)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )
        
        windows = validate_windows(
            "statistical_windows",
            self.statistical_windows,
            minimum_count=1,
        )
        if any(window < 3 for window in windows):
            raise ValueError(
                "statistical_windows must contain values greater than or equal to 3."
            )
        object.__setattr__(self, "statistical_windows", windows)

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
            version="1.0.1",
            category="statistical",
            description="Statistical feature generator.",
            feature_prefix=self._config.feature_prefix,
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

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        external_cache = get_shared_feature_cache(data, context)

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._statistical_features(data, external_cache)

        return self.finalize_frame(data, source_columns)

    ####################################################################
    # Statistical Feature Generators
    ####################################################################

    def _statistical_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        c = cache.close
        h = cache.high
        l = cache.low  # noqa: E741

        log_close = np.log(cache.safe_close)
        log_return = cache.log_returns
        simple_return = cache.close_returns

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

        for window in windows:
            autocorr = log_return.rolling(
                window=window,
                min_periods=window,
            ).corr(log_return.shift(1))

            self._add_feature(
                df,
                "ReturnAutocorr1",
                autocorr,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        # ==========================================================
        # 7. Absolute-return autocorrelation
        #
        # Useful as a volatility clustering proxy.
        # ==========================================================

        for window in windows:
            abs_autocorr = abs_log_return.rolling(
                window=window,
                min_periods=window,
            ).corr(abs_log_return.shift(1))

            self._add_feature(
                df,
                "AbsReturnAutocorr1",
                abs_autocorr,
                postfix=str(window),
                valid_range=(-1.0, 1.0),
            )

        # ==========================================================
        # 8. Return skewness
        # ==========================================================

        for window in windows:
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

        for window in windows:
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

        for window in windows:
            # Both sign-conditioned estimates must fit in the same window.
            # Three observations per sign is impossible for windows below six.
            # Preserve the existing threshold for larger windows, capping it
            # at half the window for short horizons. For window=3, ddof=0
            # permits a singleton estimate (zero population dispersion).
            minimum_directional_observations = min(max(3, window // 3), window // 2)
            upside_vol = positive_return.rolling(
                window=window,
                min_periods=minimum_directional_observations,
            ).std(ddof=0)

            downside_vol = (
                negative_return.rolling(
                    window=window,
                    min_periods=minimum_directional_observations,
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

        for window in windows:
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

        for window in windows:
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
        # Normalized three-state entropy of positive, negative, and unchanged
        # returns. Treating unchanged observations as their own state avoids a
        # systematic downward bias, while preserving the unavailable first
        # return as missing.
        #
        # 0 -> one direction dominates completely
        # 1 -> balanced / uncertain
        # ==========================================================

        valid_return = log_return.notna()
        return_positive = (log_return > 0).astype(float).where(valid_return)
        return_negative = (log_return < 0).astype(float).where(valid_return)
        return_unchanged = (log_return == 0).astype(float).where(valid_return)

        for window in windows:
            p_up = return_positive.rolling(
                window=window,
                min_periods=window,
            ).mean()
            p_down = return_negative.rolling(
                window=window,
                min_periods=window,
            ).mean()
            p_unchanged = return_unchanged.rolling(
                window=window,
                min_periods=window,
            ).mean()

            probabilities = (p_up, p_down, p_unchanged)
            entropy_terms: list[pd.Series] = []
            for probability in probabilities:
                nonzero_probability = probability.where(probability > 0)
                entropy_terms.append(
                    (-nonzero_probability * np.log(nonzero_probability)).fillna(0.0)
                )
            entropy = sum(entropy_terms) / np.log(3.0)
            entropy = entropy.where(
                pd.concat(probabilities, axis=1).notna().all(axis=1)
            )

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

        for window in windows:
            entropy_col = self._get_feature(
                df,
                "SignEntropy",
                postfix=str(window),
            ).astype("float64")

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

        for window in windows:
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

        for window in windows:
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

        for window in windows:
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

        for window in windows:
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
                "VarianceRatio2",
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

        for window in windows:
            vr = self._get_feature(
                df,
                "VarianceRatio2",
                postfix=str(window),
            ).astype("float64")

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
                window=window + 1,
                min_periods=window + 1,
            ).max()

            rolling_low = l.rolling(
                window=window + 1,
                min_periods=window + 1,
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

            directional_concentration = self._get_feature(
                df,
                "DirectionalConcentration",
                postfix=str(window),
            ).astype("float64")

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

        short_window = windows[0]
        long_window = windows[-1]
        short_efficiency = efficiency_ratios[short_window]
        long_efficiency = efficiency_ratios[long_window]

        self._add_feature(
            df,
            f"EfficiencyDiff_{short_window}_{long_window}",
            short_efficiency - long_efficiency,
            valid_range=(-1.0, 1.0),
        )

        efficiency_matrix = pd.concat(
            [efficiency_ratios[window] for window in windows],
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

        trend_noise_by_window = {
            window: self._get_feature(
                df,
                "TrendToNoise",
                postfix=str(window),
            ).astype("float64")
            for window in windows
        }
        trend_noise_short = trend_noise_by_window[short_window]
        short_sign = np.sign(trend_noise_short)
        trend_noise_agreement = short_sign.ne(0)
        for window in windows[1:]:
            trend_noise_agreement &= np.sign(
                trend_noise_by_window[window]
            ).eq(short_sign)
        trend_noise_available = pd.concat(
            list(trend_noise_by_window.values()),
            axis=1,
        ).notna().all(axis=1)
        trend_noise_agreement = trend_noise_agreement.astype(float).where(
            trend_noise_available
        )

        self._add_feature(
            df,
            "TrendNoiseAgreement",
            trend_noise_agreement,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 25. Statistical bullish state
        #
        # Smooth trend + positive persistence + low noise.
        # ==========================================================

        directional_score_short = self._get_feature(
            df,
            "DirectionalPersistenceScore",
            postfix=str(short_window),
        ).astype("float64")
        noise_short = self._get_feature(
            df,
            "NoiseRatio",
            postfix=str(short_window),
        ).astype("float64")

        bullish_stat_state = (
            (directional_score_short > 0.25)
            & (noise_short < 0.60)
            & (trend_noise_short > 0)
        )

        bearish_stat_state = (
            (directional_score_short < -0.25)
            & (noise_short < 0.60)
            & (trend_noise_short < 0)
        )
        short_state_available = pd.concat(
            [directional_score_short, noise_short, trend_noise_short],
            axis=1,
        ).notna().all(axis=1)
        bullish_stat_state = bullish_stat_state.astype(float).where(
            short_state_available
        )
        bearish_stat_state = bearish_stat_state.astype(float).where(
            short_state_available
        )

        self._add_feature(
            df,
            "BullishStatisticalState",
            bullish_stat_state,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishStatisticalState",
            bearish_stat_state,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 26. Statistical reversal setup
        #
        # Long horizon remains weak, while short horizon becomes
        # directional and efficient upward.
        # ==========================================================

        directional_score_long = self._get_feature(
            df,
            "DirectionalPersistenceScore",
            postfix=str(long_window),
        ).astype("float64")

        bullish_transition = (
            (directional_score_long < 0)
            & (directional_score_short > 0)
            & (short_efficiency > long_efficiency)
        )

        bearish_transition = (
            (directional_score_long > 0)
            & (directional_score_short < 0)
            & (short_efficiency > long_efficiency)
        )
        transition_available = pd.concat(
            [
                directional_score_short,
                directional_score_long,
                short_efficiency,
                long_efficiency,
            ],
            axis=1,
        ).notna().all(axis=1)
        bullish_transition = bullish_transition.astype(float).where(
            transition_available
        )
        bearish_transition = bearish_transition.astype(float).where(
            transition_available
        )

        self._add_feature(
            df,
            "StatisticalBullishTransition",
            bullish_transition,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "StatisticalBearishTransition",
            bearish_transition,
            valid_range=(0, 1),
        )

        return df
