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
class ExpansionContractionConfig:
    """
    Configuration for ExpansionContractionFeatures.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = False

    ###########################################################################
    # Rolling windows
    ###########################################################################

    expansion_windows: tuple[int, ...] = (5, 10, 20)

    ###########################################################################
    # Thresholds
    ###########################################################################

    def __post_init__(self) -> None:
        validate_common_config(self)

        object.__setattr__(
            self,
            "expansion_windows",
            validate_windows("expansion_windows", getattr(self, "expansion_windows")),
        )

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class ExpansionContractionCache:
    """
    Frequently reused series in Expansion/Contraction features generator.
    """

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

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
            version="1.0.0",
            description="Expansion-Contraction feature generator.",
            feature_prefix="ExpCont",
            tags=[
                "expansion-contraction",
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

        data = self._expansion_features(data)

        self._finalize_feature_tracking()

        return data

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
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
    ) -> ExpansionContractionCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return ExpansionContractionCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    @staticmethod
    def _consecutive_count(condition: pd.Series) -> pd.Series:
        """
        Compute the length of the current consecutive run
        where `condition` is True.

        Example
        -------
        condition:
        F T T F T T T

        output:
        0 1 2 0 1 2 3
        """

        groups = (~condition).cumsum()
        return condition.groupby(groups).cumsum().astype(np.int16)

    @staticmethod
    def _boolean_streak(
        condition: pd.Series,
    ) -> pd.Series:
        """
        Vectorized consecutive-True counter.

        Example
        -------
        False, True, True, False, True

        ->
        0, 1, 2, 0, 1
        """

        condition = condition.fillna(False).astype(bool)

        groups = (~condition).cumsum()

        return condition.astype("int32").groupby(groups).cumsum()


    ####################################################################
    # Expansion / Contraction Features Generator
    ####################################################################

    def _expansion_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        o = df[OPEN].astype("float64")
        h = df[HIGH].astype("float64")
        l = df[LOW].astype("float64")  # noqa: E741
        c = df[CLOSE].astype("float64")

        prev_c = c.shift(1)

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

        true_range = pd.concat(
            [
                candle_range,
                (h - prev_c).abs(),
                (l - prev_c).abs(),
            ],
            axis=1,
        ).max(axis=1)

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

        self._add_feature(
            df,
            "RangeExpanded",
            (candle_range > prev_range).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "RangeContracted",
            (candle_range < prev_range).astype(np.int8),
            dtype="int8",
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

        self._add_feature(
            df,
            "BodyExpanded",
            (abs_body > prev_body).astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BodyContracted",
            (abs_body < prev_body).astype(np.int8),
            dtype="int8",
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
        # 6. Range z-score
        # ==========================================================

        for window in (10, 20):
            mean_range = candle_range.rolling(
                window=window,
                min_periods=window,
            ).mean()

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

        # ==========================================================
        # 7. Body z-score
        # ==========================================================

        for window in (10, 20):
            mean_body = abs_body.rolling(
                window=window,
                min_periods=window,
            ).mean()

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

        # ==========================================================
        # 8. Rolling range compression
        #
        # Current short-term average range relative to long-term
        # average range.
        # ==========================================================

        mean_range_5 = candle_range.rolling(
            5,
            min_periods=5,
        ).mean()

        mean_range_20 = candle_range.rolling(
            20,
            min_periods=20,
        ).mean()

        range_compression = mean_range_5 / mean_range_20.replace(0, np.nan)

        self._add_feature(
            df,
            "RangeCompression5_20",
            range_compression,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 9. True-range compression
        # ==========================================================

        mean_tr_5 = true_range.rolling(
            5,
            min_periods=5,
        ).mean()

        mean_tr_20 = true_range.rolling(
            20,
            min_periods=20,
        ).mean()

        tr_compression = mean_tr_5 / mean_tr_20.replace(0, np.nan)

        self._add_feature(
            df,
            "TrueRangeCompression5_20",
            tr_compression,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 10. Return-volatility compression
        # ==========================================================

        log_close = pd.Series(np.log(c.where(c > 0)))

        log_return = log_close.diff()

        vol5 = log_return.rolling(
            5,
            min_periods=5,
        ).std(ddof=0)

        vol20 = log_return.rolling(
            20,
            min_periods=20,
        ).std(ddof=0)

        volatility_compression = vol5 / vol20.replace(0, np.nan)

        self._add_feature(
            df,
            "VolatilityCompression5_20",
            volatility_compression,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 11. Squeeze state
        #
        # < 0.70 means recent range has contracted materially
        # relative to its 20-bar baseline.
        # ==========================================================

        squeeze = (range_compression < 0.70) & (volatility_compression < 0.70)

        self._add_feature(
            df,
            "Squeeze",
            squeeze.astype(np.int8),
            dtype="int8",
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
            "SqueezeIntensity",
            squeeze_intensity,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 13. Compression duration
        # ==========================================================

        compression_state = range_compression < 0.80

        compression_duration = self._boolean_streak(compression_state)

        self._add_feature(
            df,
            "CompressionDuration",
            compression_duration,
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 14. Deep compression
        # ==========================================================

        deep_compression = range_compression < 0.60

        self._add_feature(
            df,
            "DeepCompression",
            deep_compression.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 15. Expansion after compression
        #
        # Today's range is unusually large and yesterday was in
        # compression.
        # ==========================================================

        expansion_after_compression = (
            range_vs_mean[20] > 1.5
        ) & compression_state.shift(1).fillna(False)

        self._add_feature(
            df,
            "ExpansionAfterCompression",
            expansion_after_compression.astype(np.int8),
            dtype="int8",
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

        current_expansion_strength = (range_vs_mean[20] - 1.0).clip(lower=0)

        energy_release = prior_compression_strength * current_expansion_strength

        self._add_feature(
            df,
            "EnergyReleaseScore",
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

        large_range = range_vs_mean[20] > 1.25

        bullish_expansion = bullish & large_range

        bearish_expansion = bearish & large_range

        self._add_feature(
            df,
            "BullishRangeExpansion",
            bullish_expansion.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        self._add_feature(
            df,
            "BearishRangeExpansion",
            bearish_expansion.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 18. Directional expansion strength
        # ==========================================================

        signed_direction = np.sign(body)

        directional_expansion_strength = signed_direction * (range_vs_mean[20] - 1.0)

        self._add_feature(
            df,
            "DirectionalExpansionStrength",
            directional_expansion_strength,
        )

        # ==========================================================
        # 19. Large body + large range confirmation
        # ==========================================================

        body_range_confirmation = (range_vs_mean[20] > 1.25) & (body_vs_mean[20] > 1.25)

        self._add_feature(
            df,
            "BodyRangeExpansionConfirmation",
            body_range_confirmation.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 20. Body dominance during expansion
        #
        # Strong expansion driven by body rather than wicks.
        # ==========================================================

        body_fraction = abs_body / safe_range

        strong_body_expansion = (range_vs_mean[20] > 1.25) & (body_fraction > 0.65)

        self._add_feature(
            df,
            "StrongBodyExpansion",
            strong_body_expansion.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 21. Wick-driven expansion
        #
        # Large range but small body can indicate rejection or
        # indecision rather than directional continuation.
        # ==========================================================

        wick_driven_expansion = (range_vs_mean[20] > 1.25) & (body_fraction < 0.35)

        self._add_feature(
            df,
            "WickDrivenExpansion",
            wick_driven_expansion.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 22. Expansion persistence
        # ==========================================================

        expansion_state = range_vs_mean[20] > 1.10

        expansion_duration = self._boolean_streak(expansion_state)

        self._add_feature(
            df,
            "ExpansionDuration",
            expansion_duration,
            dtype="int16",
            valid_range=(0, None),
        )

        # ==========================================================
        # 23. Consecutive expansion score
        # ==========================================================

        expansion_fraction5 = (
            expansion_state.astype(float)
            .rolling(
                5,
                min_periods=1,
            )
            .mean()
        )

        self._add_feature(
            df,
            "ExpansionFraction5",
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
            "VolatilityRegimeChange",
            volatility_regime_change,
        )

        # ==========================================================
        # 25. Volatility expansion flag
        # ==========================================================

        volatility_expansion = volatility_compression > 1.30

        self._add_feature(
            df,
            "VolatilityExpansion",
            volatility_expansion.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 26. Volatility contraction flag
        # ==========================================================

        volatility_contraction = volatility_compression < 0.70

        self._add_feature(
            df,
            "VolatilityContraction",
            volatility_contraction.astype(np.int8),
            dtype="int8",
            valid_range=(0, 1),
        )

        # ==========================================================
        # 27. Expansion acceleration
        #
        # Is range expansion itself increasing?
        # ==========================================================

        expansion_acceleration = range_vs_mean[5] - range_vs_mean[20]

        self._add_feature(
            df,
            "ExpansionAcceleration",
            expansion_acceleration,
        )

        # ==========================================================
        # 28. Body expansion acceleration
        # ==========================================================

        body_expansion_acceleration = body_vs_mean[5] - body_vs_mean[20]

        self._add_feature(
            df,
            "BodyExpansionAcceleration",
            body_expansion_acceleration,
        )

        # ==========================================================
        # 29. True-range expansion acceleration
        # ==========================================================

        tr_expansion_acceleration = tr_vs_mean[5] - tr_vs_mean[20]

        self._add_feature(
            df,
            "TrueRangeExpansionAcceleration",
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

        expansion_efficiency = range_vs_mean[20] * range_efficiency

        self._add_feature(
            df,
            "ExpansionEfficiency",
            expansion_efficiency,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 32. Signed expansion efficiency
        # ==========================================================

        signed_expansion_efficiency = np.sign(body) * expansion_efficiency

        self._add_feature(
            df,
            "SignedExpansionEfficiency",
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
            0,
            index=df.index,
            dtype="int8",
        )

        compression_breakout_direction.loc[expansion_after_compression & bullish] = 1

        compression_breakout_direction.loc[expansion_after_compression & bearish] = -1

        self._add_feature(
            df,
            "CompressionBreakoutDirection",
            compression_breakout_direction,
            dtype="int8",
            valid_range=(-1, 1),
        )

        # ==========================================================
        # 34. Bullish energy release
        # ==========================================================

        bullish_energy_release = energy_release.where(
            bullish,
            0.0,
        )

        bearish_energy_release = energy_release.where(
            bearish,
            0.0,
        )

        self._add_feature(
            df,
            "BullishEnergyRelease",
            bullish_energy_release,
            valid_range=(0.0, None),
        )

        self._add_feature(
            df,
            "BearishEnergyRelease",
            bearish_energy_release,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 35. Range percentile
        #
        # Position of today's range relative to recent ranges.
        # ==========================================================

        for window in (10, 20):
            range_percentile = candle_range.rolling(
                window=window,
                min_periods=window,
            ).apply(
                lambda x: (np.sum(x < x[-1]) + 0.5 * np.sum(x == x[-1])) / len(x),
                raw=True,
            )

            self._add_feature(
                df,
                "RangePercentile",
                range_percentile,
                postfix=str(window),
                normalized=True,
            )

        # ==========================================================
        # 36. Body percentile
        # ==========================================================

        for window in (10, 20):
            body_percentile = abs_body.rolling(
                window=window,
                min_periods=window,
            ).apply(
                lambda x: (np.sum(x < x[-1]) + 0.5 * np.sum(x == x[-1])) / len(x),
                raw=True,
            )

            self._add_feature(
                df,
                "BodyPercentile",
                body_percentile,
                postfix=str(window),
                normalized=True,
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

        range_cv20 = candle_range.rolling(
            20,
            min_periods=20,
        ).std(ddof=0) / candle_range.rolling(
            20,
            min_periods=20,
        ).mean().replace(0, np.nan)

        self._add_feature(
            df,
            "RangeCoefficientVariation20",
            range_cv20,
            valid_range=(0.0, None),
        )

        # ==========================================================
        # 40. Compression-to-expansion transition score
        #
        # Smooth continuous alternative to a binary breakout flag.
        # ==========================================================

        transition_score = (1.0 - range_compression.shift(1)).clip(
            lower=0
        ) * range_vs_mean[20]

        self._add_feature(
            df,
            "CompressionExpansionTransition",
            transition_score,
            valid_range=(0.0, None),
        )

        return df
