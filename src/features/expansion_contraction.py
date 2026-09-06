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
    validate_positive_float,
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class ExpansionContractionConfig:
    """
    Configuration for ExpansionContractionFeatures.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    strict_range_validation: bool = False
    feature_prefix: str = "EXP"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    expansion_windows: tuple[int, ...] = (5, 10, 20)

    ###########################################################################
    # Thresholds
    ###########################################################################

    deep_compression_ratio_threshold: float = 0.60
    squeeze_ratio_threshold: float = 0.70
    compression_ratio_threshold: float = 0.80

    expansion_persistence_ratio_threshold: float = 1.10
    directional_expansion_ratio_threshold: float = 1.25
    expansion_release_ratio_threshold: float = 1.50

    volatility_contraction_ratio_threshold: float = 0.70
    volatility_expansion_ratio_threshold: float = 1.30

    wick_body_fraction_threshold: float = 0.35
    strong_body_fraction_threshold: float = 0.65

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

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )

        object.__setattr__(
            self,
            "expansion_windows",
            validate_windows(
                "expansion_windows",
                self.expansion_windows,
                minimum_count=1 if self.feature_prefix != "EXP" else 2,
            ),
        )

        threshold_names = (
            "deep_compression_ratio_threshold",
            "squeeze_ratio_threshold",
            "compression_ratio_threshold",
            "expansion_persistence_ratio_threshold",
            "directional_expansion_ratio_threshold",
            "expansion_release_ratio_threshold",
            "volatility_contraction_ratio_threshold",
            "volatility_expansion_ratio_threshold",
            "wick_body_fraction_threshold",
            "strong_body_fraction_threshold",
        )
        for name in threshold_names:
            object.__setattr__(
                self,
                name,
                validate_positive_float(name, getattr(self, name)),
            )

        compression_thresholds = (
            self.deep_compression_ratio_threshold,
            self.squeeze_ratio_threshold,
            self.compression_ratio_threshold,
            1.0,
        )
        if compression_thresholds != tuple(sorted(set(compression_thresholds))):
            raise ValueError(
                "Compression thresholds must satisfy deep < squeeze < "
                "compression < 1."
            )

        expansion_thresholds = (
            1.0,
            self.expansion_persistence_ratio_threshold,
            self.directional_expansion_ratio_threshold,
            self.expansion_release_ratio_threshold,
        )
        if expansion_thresholds != tuple(sorted(set(expansion_thresholds))):
            raise ValueError(
                "Expansion thresholds must satisfy 1 < persistence < "
                "directional < release."
            )

        if not (
            self.volatility_contraction_ratio_threshold
            < 1.0
            < self.volatility_expansion_ratio_threshold
        ):
            raise ValueError(
                "Volatility thresholds must satisfy contraction < 1 < expansion."
            )

        if not (
            self.wick_body_fraction_threshold
            < self.strong_body_fraction_threshold
            < 1.0
        ):
            raise ValueError(
                "Body-fraction thresholds must satisfy 0 < wick < strong < 1."
            )

###############################################################################
# Feature Generator
###############################################################################


class ExpansionContractionFeatures(BaseFeatureGenerator):
    """
    Production-quality expansion-contraction feature generator.

    Generate expansion, contraction, compression, and
    volatility-transition price-action features.

    Feature families
    ----------------
    - range expansion / contraction
    - body expansion / contraction
    - shadow expansion
    - true-range expansion
    - rolling range compression
    - rolling volatility compression
    - compression duration
    - squeeze intensity
    - breakout from compression
    - directional range expansion
    - body-to-range expansion
    - volatility regime transitions
    - energy-release features
    - expansion persistence


    Notes
    -----
    All calculations use only current and historical data.
    No future information is used.

    """
    
    def __init__(
        self,
        config: ExpansionContractionConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, ExpansionContractionConfig)
        
        metadata = FeatureMetadata(
            name="ExpansionContractionFeatures",
            category="expansion-contraction",
            description="Expansion-Contraction feature generator.",
            feature_prefix=self._config.feature_prefix,
        )

        super().__init__(
            metadata=metadata, 
            configuration=self._config
        )

    ####################################################################
    # public API
    ####################################################################

    @staticmethod
    def _binary_state(
        condition: pd.Series,
        *required: pd.Series,
    ) -> pd.Series:
        """Return numeric 0/1 without converting unavailable inputs to zero."""
        valid = pd.Series(True, index=condition.index)
        for series in required:
            valid &= series.notna()
        return condition.astype(np.float64).where(valid)

    @staticmethod
    def _state_run_length(state: pd.Series) -> pd.Series:
        """Count consecutive true states while preserving warm-up missingness."""
        return utils.consecutive_true_count(state.eq(1.0)).astype(np.float64).where(
            state.notna()
        )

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

        data = self._expansion_features(data, external_cache)
        data = self.flush_feature_batch(data, continue_batch=True)

        data = self._expansion_contraction_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ####################################################################
    # Utility Functions
    ####################################################################

    ####################################################################
    # Expansion / Contraction Features Generator
    ####################################################################

    def _expansion_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:

        o = cache.open
        h = cache.high
        l = cache.low  # noqa: E741
        c = cache.close

        # ==========================================================
        # Basic components
        # ==========================================================

        body = c - o
        abs_body = body.abs()

        candle_range = h - l

        upper_shadow = h - pd.concat(
            [o, c],
            axis=1,
        ).max(axis=1)

        lower_shadow = (
            pd.concat(
                [o, c],
                axis=1,
            ).min(axis=1)
            - l
        )

        total_shadow = upper_shadow + lower_shadow

        safe_range = candle_range.replace(
            0,
            np.nan,
        )

        # ==========================================================
        # True Range
        # ==========================================================

        true_range = cache.true_range

        # ==========================================================
        # 1. One-bar range expansion / contraction
        # ==========================================================

        prev_range = candle_range.shift(1)

        range_ratio_1 = candle_range / prev_range.replace(0, np.nan)

        self._add_feature(
            df,
            "RangeRatio1",
            range_ratio_1,
            valid_range=(0.0, None),
        )

        range_expanded = self._binary_state(
            candle_range > prev_range, candle_range, prev_range
        )
        range_contracted = self._binary_state(
            candle_range < prev_range, candle_range, prev_range
        )

        self._add_feature(
            df,
            "RangeExpanded",
            range_expanded,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "RangeContracted",
            range_contracted,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 2. One-bar body expansion / contraction
        # ==========================================================

        prev_body = abs_body.shift(1)

        body_ratio_1 = abs_body / prev_body.replace(0, np.nan)

        self._add_feature(
            df,
            "BodyRatio1",
            body_ratio_1,
            valid_range=(0.0, None),
        )

        body_expanded = self._binary_state(abs_body > prev_body, abs_body, prev_body)
        body_contracted = self._binary_state(
            abs_body < prev_body, abs_body, prev_body
        )

        self._add_feature(
            df,
            "BodyExpanded",
            body_expanded,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BodyContracted",
            body_contracted,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 3. Shadow expansion
        # ==========================================================

        prev_shadow = total_shadow.shift(1)

        shadow_ratio_1 = total_shadow / prev_shadow.replace(0, np.nan)

        self._add_feature(
            df,
            "ShadowRatio1",
            shadow_ratio_1,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 4. True range expansion
        # ==========================================================

        prev_true_range = true_range.shift(1)

        true_range_ratio_1 = true_range / prev_true_range.replace(0, np.nan)

        self._add_feature(
            df,
            "TrueRangeRatio1",
            true_range_ratio_1,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 5. Relative range vs rolling average
        # ==========================================================

        windows = self._config.expansion_windows
        short_window = windows[0]
        long_window = windows[-1]
        window_pair = f"{short_window}_{long_window}"

        range_vs_mean: dict[int, pd.Series] = {}
        body_vs_mean: dict[int, pd.Series] = {}
        tr_vs_mean: dict[int, pd.Series] = {}

        for window in windows:
            mean_range = candle_range.rolling(
                window=window,
                min_periods=window,
            ).mean()

            mean_body = abs_body.rolling(
                window=window,
                min_periods=window,
            ).mean()

            mean_tr = true_range.rolling(
                window=window,
                min_periods=window,
            ).mean()

            rv = candle_range / mean_range.replace(0, np.nan)

            bv = abs_body / mean_body.replace(0, np.nan)

            tv = true_range / mean_tr.replace(0, np.nan)

            range_vs_mean[window] = rv
            body_vs_mean[window] = bv
            tr_vs_mean[window] = tv

            self._add_feature(
                df,
                "RangeVsMean",
                rv,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            self._add_feature(
                df,
                "BodyVsMean",
                bv,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            self._add_feature(
                df,
                "TrueRangeVsMean",
                tv,
                postfix=str(window),
                valid_range=(0.0, None),
            )

            # ==========================================================
            # 6. Range z-score and std and percentile
            # ==========================================================

            std_range = candle_range.rolling(
                window=window,
                min_periods=window,
            ).std(ddof=0)

            range_zscore = (candle_range - mean_range) / std_range.replace(0, np.nan)

            self._add_feature(
                df,
                "RangeZScore",
                range_zscore,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "RangeSTD",
                std_range,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "RangePercentile",
                utils.rolling_percentile(candle_range, window),
                postfix=str(window),
            )

            # ==========================================================
            # 7. Body z-score ans std and percentile
            # ==========================================================

            std_body = abs_body.rolling(
                window=window,
                min_periods=window,
            ).std(ddof=0)

            body_zscore = (abs_body - mean_body) / std_body.replace(0, np.nan)

            self._add_feature(
                df,
                "BodyZScore",
                body_zscore,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "BodySTD",
                std_body,
                postfix=str(window),
            )

            self._add_feature(
                df,
                "BodyPercentile",
                utils.rolling_percentile(abs_body, window),
                postfix=str(window),
            )

        # ==========================================================
        # 8. Rolling range compression
        #
        # Current short-term average range relative to long-term
        # average range.
        # ==========================================================

        mean_range_short = candle_range.rolling(
            short_window,
            min_periods=short_window,
        ).mean()

        mean_range_long = candle_range.rolling(
            long_window,
            min_periods=long_window,
        ).mean()

        range_compression = mean_range_short / mean_range_long.replace(0, np.nan)

        self._add_feature(
            df,
            f"RangeCompression{short_window}_{long_window}",
            range_compression,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 9. True-range compression
        # ==========================================================

        mean_tr_short = true_range.rolling(
            short_window,
            min_periods=short_window,
        ).mean()

        mean_tr_long = true_range.rolling(
            long_window,
            min_periods=long_window,
        ).mean()

        tr_compression = mean_tr_short / mean_tr_long.replace(0, np.nan)

        self._add_feature(
            df,
            f"TrueRangeCompression{short_window}_{long_window}",
            tr_compression,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 10. Return-volatility compression
        # ==========================================================

        log_return = cache.log_returns

        vol_short = log_return.rolling(
            short_window,
            min_periods=short_window,
        ).std(ddof=0)

        vol_long = log_return.rolling(
            long_window,
            min_periods=long_window,
        ).std(ddof=0)

        volatility_compression = vol_short / vol_long.replace(0, np.nan)

        self._add_feature(
            df,
            f"VolatilityCompression{short_window}_{long_window}",
            volatility_compression,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 11. Squeeze state
        #
        # Both compression ratios below the configured squeeze threshold mean
        # recent volatility has contracted materially relative to its baseline.
        # ==========================================================

        squeeze = self._binary_state(
            (range_compression < self._config.squeeze_ratio_threshold)
            & (volatility_compression < self._config.squeeze_ratio_threshold),
            range_compression,
            volatility_compression,
        )

        self._add_feature(
            df,
            f"Squeeze{window_pair}",
            squeeze,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 12. Squeeze intensity
        #
        # Higher means stronger compression.
        # ==========================================================

        squeeze_intensity = (
            1.0 - ((range_compression + volatility_compression) / 2.0)
        ).clip(lower=0)

        self._add_feature(
            df,
            f"SqueezeIntensity{window_pair}",
            squeeze_intensity,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # ==========================================================
        # 13. Compression duration
        # ==========================================================

        compression_state = self._binary_state(
            range_compression < self._config.compression_ratio_threshold,
            range_compression,
        )

        compression_duration = self._state_run_length(compression_state)

        self._add_feature(
            df,
            f"CompressionDuration{window_pair}",
            compression_duration,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 14. Deep compression
        # ==========================================================

        deep_compression = self._binary_state(
            range_compression < self._config.deep_compression_ratio_threshold,
            range_compression,
        )

        self._add_feature(
            df,
            f"DeepCompression{window_pair}",
            deep_compression,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 15. Expansion after compression
        #
        # Today's range is unusually large and yesterday was in
        # compression.
        # ==========================================================

        previous_compression_state = compression_state.shift(1)
        expansion_after_compression = self._binary_state(
            (range_vs_mean[long_window]
             > self._config.expansion_release_ratio_threshold)
            & (previous_compression_state == 1.0),
            range_vs_mean[long_window],
            previous_compression_state,
        )

        self._add_feature(
            df,
            f"ExpansionAfterCompression{window_pair}",
            expansion_after_compression,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 16. Energy-release score
        #
        # Larger when:
        # - previous compression is strong
        # - current candle expands strongly
        # ==========================================================

        prior_compression_strength = (1.0 - range_compression.shift(1)).clip(lower=0)

        current_expansion_strength = (range_vs_mean[long_window] - 1.0).clip(lower=0)

        energy_release = prior_compression_strength * current_expansion_strength

        self._add_feature(
            df,
            f"EnergyReleaseScore{window_pair}",
            energy_release,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 17. Directional expansion
        #
        # Distinguish bullish expansion from bearish expansion.
        # ==========================================================

        bullish = c > o
        bearish = c < o

        large_range = (
            range_vs_mean[long_window]
            > self._config.directional_expansion_ratio_threshold
        )

        bullish_expansion = self._binary_state(
            bullish & large_range, range_vs_mean[long_window]
        )

        bearish_expansion = self._binary_state(
            bearish & large_range, range_vs_mean[long_window]
        )

        self._add_feature(
            df,
            f"BullishRangeExpansion{long_window}",
            bullish_expansion,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            f"BearishRangeExpansion{long_window}",
            bearish_expansion,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 18. Directional expansion strength
        # ==========================================================

        signed_direction = np.sign(body)

        directional_expansion_strength = signed_direction * (range_vs_mean[long_window] - 1.0)

        self._add_feature(
            df,
            f"DirectionalExpansionStrength{long_window}",
            directional_expansion_strength,
        )

        # ==========================================================
        # 19. Large body + large range confirmation
        # ==========================================================

        body_range_confirmation = self._binary_state(
            (range_vs_mean[long_window]
             > self._config.directional_expansion_ratio_threshold)
            & (body_vs_mean[long_window]
               > self._config.directional_expansion_ratio_threshold),
            range_vs_mean[long_window],
            body_vs_mean[long_window],
        )

        self._add_feature(
            df,
            f"BodyRangeExpansionConfirmation{long_window}",
            body_range_confirmation,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 20. Body dominance during expansion
        #
        # Strong expansion driven by body rather than wicks.
        # ==========================================================

        body_fraction = abs_body / safe_range

        strong_body_expansion = self._binary_state(
            (range_vs_mean[long_window]
             > self._config.directional_expansion_ratio_threshold)
            & (body_fraction > self._config.strong_body_fraction_threshold),
            range_vs_mean[long_window],
            body_fraction,
        )

        self._add_feature(
            df,
            f"StrongBodyExpansion{long_window}",
            strong_body_expansion,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 21. Wick-driven expansion
        #
        # Large range but small body can indicate rejection or
        # indecision rather than directional continuation.
        # ==========================================================

        wick_driven_expansion = self._binary_state(
            (range_vs_mean[long_window]
             > self._config.directional_expansion_ratio_threshold)
            & (body_fraction < self._config.wick_body_fraction_threshold),
            range_vs_mean[long_window],
            body_fraction,
        )

        self._add_feature(
            df,
            f"WickDrivenExpansion{long_window}",
            wick_driven_expansion,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 22. Expansion persistence
        # ==========================================================

        expansion_state = self._binary_state(
            range_vs_mean[long_window]
            > self._config.expansion_persistence_ratio_threshold,
            range_vs_mean[long_window],
        )

        expansion_duration = self._state_run_length(expansion_state)

        self._add_feature(
            df,
            f"ExpansionDuration{long_window}",
            expansion_duration,
            dtype=self._config.float_dtype,
            valid_range=(0, None),
        )

        # ==========================================================
        # 23. Consecutive expansion score
        # ==========================================================

        expansion_fraction5 = (
            expansion_state.rolling(
                short_window,
                min_periods=1,
            )
            .mean()
        )

        self._add_feature(
            df,
            f"ExpansionFraction{short_window}",
            expansion_fraction5,
            normalized=True,
        )

        # ==========================================================
        # 24. Volatility regime change
        #
        # Positive:
        # short-term volatility > long-term volatility.
        #
        # Negative:
        # short-term volatility < long-term volatility.
        # ==========================================================

        volatility_regime_change = volatility_compression - 1.0

        self._add_feature(
            df,
            f"VolatilityRegimeChange{window_pair}",
            volatility_regime_change,
        )

        # ==========================================================
        # 25. Volatility expansion flag
        # ==========================================================

        volatility_expansion = self._binary_state(
            volatility_compression
            > self._config.volatility_expansion_ratio_threshold,
            volatility_compression,
        )

        self._add_feature(
            df,
            f"VolatilityExpansion{window_pair}",
            volatility_expansion,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 26. Volatility contraction flag
        # ==========================================================

        volatility_contraction = self._binary_state(
            volatility_compression
            < self._config.volatility_contraction_ratio_threshold,
            volatility_compression,
        )

        self._add_feature(
            df,
            f"VolatilityContraction{window_pair}",
            volatility_contraction,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(0, 1),
        )

        # ==========================================================
        # 27. Expansion acceleration
        #
        # Is range expansion itself increasing?
        # ==========================================================

        expansion_acceleration = range_vs_mean[short_window] - range_vs_mean[long_window]

        self._add_feature(
            df,
            f"ExpansionAcceleration{window_pair}",
            expansion_acceleration,
        )

        # ==========================================================
        # 28. Body expansion acceleration
        # ==========================================================

        body_expansion_acceleration = body_vs_mean[short_window] - body_vs_mean[long_window]

        self._add_feature(
            df,
            f"BodyExpansionAcceleration{window_pair}",
            body_expansion_acceleration,
        )

        # ==========================================================
        # 29. True-range expansion acceleration
        # ==========================================================

        tr_expansion_acceleration = tr_vs_mean[short_window] - tr_vs_mean[long_window]

        self._add_feature(
            df,
            f"TrueRangeExpansionAcceleration{window_pair}",
            tr_expansion_acceleration,
        )

        # ==========================================================
        # 30. Range efficiency
        #
        # How much of the candle's total movement became directional
        # body movement?
        # ==========================================================

        range_efficiency = abs_body / true_range.replace(0, np.nan)

        self._add_feature(
            df,
            "RangeEfficiency",
            range_efficiency,
            normalized=True,
        )

        # ==========================================================
        # 31. Expansion efficiency
        #
        # Large value means:
        # large range AND directional body dominance.
        # ==========================================================

        expansion_efficiency = range_vs_mean[long_window] * range_efficiency

        self._add_feature(
            df,
            f"ExpansionEfficiency{long_window}",
            expansion_efficiency,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 32. Signed expansion efficiency
        # ==========================================================

        signed_expansion_efficiency = np.sign(body) * expansion_efficiency

        self._add_feature(
            df,
            f"SignedExpansionEfficiency{long_window}",
            signed_expansion_efficiency,
        )

        # ==========================================================
        # 33. Compression breakout direction
        #
        # +1 bullish release
        # -1 bearish release
        #  0 no release
        # ==========================================================

        compression_breakout_direction = pd.Series(
            np.nan,
            index=df.index,
            dtype=np.float64,
        )

        compression_breakout_direction.loc[
            expansion_after_compression.notna()
        ] = 0.0

        compression_breakout_direction.loc[
            (expansion_after_compression == 1.0) & bullish
        ] = 1.0

        compression_breakout_direction.loc[
            (expansion_after_compression == 1.0) & bearish
        ] = -1.0

        self._add_feature(
            df,
            f"CompressionBreakoutDirection{window_pair}",
            compression_breakout_direction,
            dtype=self._config.float_dtype,
            normalized=True,
            valid_range=(-1, 1),
        )

        # ==========================================================
        # 34. Bullish energy release
        # ==========================================================

        bullish_energy_release = energy_release.where(
            bullish,
            0.0,
        ).where(energy_release.notna())

        bearish_energy_release = energy_release.where(
            bearish,
            0.0,
        ).where(energy_release.notna())

        self._add_feature(
            df,
            f"BullishEnergyRelease{window_pair}",
            bullish_energy_release,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            f"BearishEnergyRelease{window_pair}",
            bearish_energy_release,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 37. Range change rate
        # ==========================================================

        range_change = candle_range.pct_change().replace(
            [np.inf, -np.inf],
            np.nan,
        )

        self._add_feature(
            df,
            "RangeChangeRate",
            range_change,
        )

        # ==========================================================
        # 38. True-range change rate
        # ==========================================================

        tr_change = true_range.pct_change().replace(
            [np.inf, -np.inf],
            np.nan,
        )

        self._add_feature(
            df,
            "TrueRangeChangeRate",
            tr_change,
        )

        # ==========================================================
        # 39. Range entropy proxy
        #
        # High variability of recent ranges suggests unstable
        # volatility conditions.
        # ==========================================================

        range_cv = candle_range.rolling(
            long_window,
            min_periods=long_window,
        ).std(ddof=0) / candle_range.rolling(
            long_window,
            min_periods=long_window,
        ).mean().replace(0, np.nan)

        self._add_feature(
            df,
            f"RangeCoefficientVariation{long_window}",
            range_cv,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 40. Compression-to-expansion transition score
        #
        # Smooth continuous alternative to a binary breakout flag.
        # ==========================================================

        transition_score = (1.0 - range_compression.shift(1)).clip(
            lower=0
        ) * range_vs_mean[long_window]

        self._add_feature(
            df,
            f"CompressionExpansionTransition{window_pair}",
            transition_score,
            valid_range=(0.0, None),
        )

        return df

    def _expansion_contraction_intelligence(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate a composite signal score for the expansion-contraction regime.

        The score combines:
            - Directional expansion strength (signed magnitude)
            - Squeeze intensity (contraction setup)
            - Compression-to-expansion transition
            - Volatility regime change (short vs long term)

        Returns:
            pd.DataFrame: df with added 'SignalScore' column.
        """
        # Determine the window pair used for the long-term features
        windows = self._config.expansion_windows
        short_window = windows[0]
        long_window = windows[-1]
        pair_postfix = f"{short_window}_{long_window}"

        # Retrieve required features
        directional_expansion = self._get_feature(
            df, "DirectionalExpansionStrength", postfix=str(long_window)
        ).astype(np.float64)

        squeeze_intensity = self._get_feature(
            df, "SqueezeIntensity", postfix=pair_postfix
        ).astype(np.float64)

        compression_expansion_transition = self._get_feature(
            df, "CompressionExpansionTransition", postfix=pair_postfix
        ).astype(np.float64)

        volatility_regime_change = self._get_feature(
            df, "VolatilityRegimeChange", postfix=pair_postfix
        ).astype(np.float64)

        # Compute components
        # 1. Directional expansion (already signed)
        # 2. Squeeze setup: positive when squeezed, multiplied by sign of expansion direction
        expansion_direction = np.sign(directional_expansion)
        squeeze_setup = squeeze_intensity * expansion_direction

        # 3. Transition score: use sign of expansion to give direction
        # compression_expansion_transition is already non-negative; we can scale it by direction
        transition_directional = compression_expansion_transition * expansion_direction

        # 4. Volatility regime change (already signed, positive = short > long)

        # Weighted combination
        signal = (
            0.35 * directional_expansion
            + 0.25 * squeeze_setup
            + 0.25 * transition_directional
            + 0.15 * volatility_regime_change
        )

        # Compress to [-1, 1] and handle missing values
        signal = np.tanh(signal)
        signal = pd.Series(signal, index=df.index, dtype=np.float64)

        # Only keep where all components are available (optional)
        required = pd.concat(
            [
                directional_expansion,
                squeeze_intensity,
                compression_expansion_transition,
                volatility_regime_change,
            ],
            axis=1,
        )
        signal = signal.where(required.notna().all(axis=1))

        self._add_feature(
            df=df,
            name="SignalScore",
            values=signal,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        return df
