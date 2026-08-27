"""
===============================================================================
Volume Features
===============================================================================

This module constructs volume-based features for machine learning models.

Design goals
------------
1. Fully vectorized implementation.
2. Production quality.
3. No data leakage.
4. Compatible with the FeaturePipeline.
5. Extensible through configuration-driven feature groups.

Iterations
----------
1. Infrastructure and shared-cache integration
2. Classical volume indicators
3. Relative-volume features
4. Liquidity features
5. Price-volume interaction
6. Volume-trend features
7. Money-flow intelligence
8. Volume intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta as ta
from pandas.api.types import is_numeric_dtype

from config.constants import VOLUME

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_negative_float,
    validate_non_blank,
    validate_positive_integer,
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-12

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class VolumeConfig:
    """
    Configuration of the volume feature engine.
    """
    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "VOL"

    volume_z_window: tuple[int, ...] = (5, 10, 20)
    relative_volume_windows: tuple[int, ...] = (5, 10, 20)
    volume_percentile_windows: tuple[int, ...] = (20,)
    volume_slope_windows: tuple[int, ...] = (5,)
    volume_momentum_windows: tuple[int, ...] = (5, 10)
    money_flow_windows: tuple[int, ...] = (10, 20)
    volume_ema_windows: tuple[int, ...] = (5,)
    
    spike_width: int = 20
    spike_threshold: float = 2.0

    price_volume_window: int = 20

    up_volume_window: int= 20

    normalize_relative_volume: int = 20
    normalize_trend_volume: int = 5

    liquidity_window: int = 20
    amihud_scale: float = 1e9

    ###############################################################################
    # Classical Indicator Parameters
    ###############################################################################

    mfi_length: int = 14
    cmf_length: int = 20

    def __post_init__(self) -> None:
        validate_common_config(self)
        for name in (
            "volume_z_window",
            "relative_volume_windows",
            "volume_percentile_windows",
            "volume_slope_windows",
            "volume_momentum_windows",
            "money_flow_windows",
            "volume_ema_windows",
        ):
            object.__setattr__(
                self,
                name,
                validate_windows(name, getattr(self, name)),
            )

        for name in (
            "spike_width",
            "price_volume_window",
            "up_volume_window",
            "normalize_relative_volume",
            "normalize_trend_volume",
            "mfi_length",
            "cmf_length",
        ):
            object.__setattr__(
                self,
                name,
                validate_positive_integer(name, getattr(self, name)),
            )

        object.__setattr__(
            self,
            "spike_threshold",
            validate_non_negative_float("spike_threshold", self.spike_threshold),
        )
        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )
        
        if (
            self.spike_width not in self.relative_volume_windows
            or self.spike_width not in self.volume_z_window
        ):
            raise ValueError(
                "spike_width must be included in relative_volume_windows and "
                "volume_z_window."
            )

        if (
            self.price_volume_window not in self.relative_volume_windows
        ):
            raise ValueError(
                "price_volume_window must be included in relative_volume_windows."
            )

        if (
            self.normalize_relative_volume not in self.relative_volume_windows
        ):
            raise ValueError(
                "normalize_relative_volume must be within the relative_volume_windows."
            )

        if (
            self.normalize_trend_volume not in self.volume_slope_windows
        ):
            raise ValueError(
                "normalize_trend_volume must be within the volume_slope_windows."
            )

        if max(self.relative_volume_windows) not in self.volume_percentile_windows:
            raise ValueError(
                "volume_percentile_windows must include the longest "
                "relative_volume_windows horizon."
            )

        if max(self.money_flow_windows) not in self.volume_z_window:
            raise ValueError(
                "volume_z_window must include the longest money_flow_windows "
                "horizon."
            )

###############################################################################
# Feature Generator
###############################################################################

class VolumeFeatures(BaseFeatureGenerator):
    """
    Production-quality volume feature generator.
    Implements classical, relative-volume, liquidity, price-volume,
    volume-trend, money-flow, and high-level volume intelligence features.
    """
    
    def __init__(
        self,
        config: VolumeConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, VolumeConfig)

        metadata = FeatureMetadata(
            name="VolumeFeatures",
            category="volume",
            description="Volume and money-flow feature generator.",
            feature_prefix=self._config.feature_prefix,
        )

        super().__init__(
            metadata=metadata,
            configuration=self._config,
        )

    ###########################################################################
    # Public API
    ###########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """
        Construct volume features.
        """

        if not self._config.enabled:
            return df

        self._validate(df)
        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)
        
        external_cache = get_shared_feature_cache(data, context)

        ###################################################################
        # Sequential feature groups
        ###################################################################

        data = self._classical_indicators(data, external_cache)

        data = self._relative_volume(data, external_cache)

        data = self._liquidity_features(data, external_cache)

        data = self._price_volume_features(data, external_cache)

        data = self._volume_trend_features(data, external_cache)

        data = self._money_flow_intelligence(data)

        data = self._volume_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(
        df: pd.DataFrame,
    ) -> None:
        if VOLUME not in df:
            raise ValueError(f"Missing required market column: {VOLUME!r}.")
        if not is_numeric_dtype(df[VOLUME].dtype):
            raise TypeError(f"Market column {VOLUME!r} must be numeric.")

        if (df[VOLUME].dropna() < 0).any():
            raise ValueError("Volume must contain only non-negative values.")

    ###############################################################################
    # Iteration 2
    # Classical Volume Indicators
    ###############################################################################

    def _classical_indicators(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate the classical volume and money-flow indicators.

        Indicators
        ----------
        MFI14
            14-period Money Flow Index.

        CMF20
            20-period Chaikin Money Flow.

        OBV
            On-Balance Volume.

        AD
            Accumulation/Distribution Line.

        Notes
        -----
        Standard indicator calculations are delegated to pandas-ta.

        All generated columns are inserted exclusively through
        BaseFeatureGenerator._add_feature(), ensuring consistent:

            - feature prefixing
            - dtype conversion
            - duplicate protection
            - infinity handling
            - range validation
            - feature metadata tracking
        """

        # =================================================================
        # 1. Money Flow Index
        # =================================================================

        if cache.volume is None:
            raise RuntimeError("Volume cache is empty.")

        mfi = ta.mfi(
            high=cache.high,
            low=cache.low,
            close=cache.close,
            volume=cache.volume,
            length=self._config.mfi_length,
        )

        if mfi is None:
            raise RuntimeError("pandas-ta failed to calculate Money Flow Index.")

        self._add_feature(
            df=df,
            name="MFI",
            values=mfi,
            postfix=str(self._config.mfi_length),
            normalized=False,
            valid_range=(0.0, 100.0),
        )

        # =================================================================
        # 2. Chaikin Money Flow
        # =================================================================

        cmf = ta.cmf(
            high=cache.high,
            low=cache.low,
            close=cache.close,
            volume=cache.volume,
            length=self._config.cmf_length,
        )

        if cmf is None:
            raise RuntimeError("pandas-ta failed to calculate Chaikin Money Flow.")

        self._add_feature(
            df=df,
            name="CMF",
            values=cmf,
            postfix=str(self._config.cmf_length),
            normalized=False,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 3. On-Balance Volume
        # =================================================================

        obv = ta.obv(
            close=cache.close,
            volume=cache.volume,
        )

        if obv is None:
            raise RuntimeError("pandas-ta failed to calculate On-Balance Volume.")

        self._add_feature(
            df=df,
            name="OBV",
            values=obv,
        )

        # =================================================================
        # 4. Accumulation / Distribution Line
        # =================================================================

        ad = ta.ad(
            high=cache.high,
            low=cache.low,
            close=cache.close,
            volume=cache.volume,
        )

        if ad is None:
            raise RuntimeError(
                "pandas-ta failed to calculate Accumulation/Distribution Line."
            )

        self._add_feature(
            df=df,
            name="AD",
            values=ad,
        )

        return df

    ###############################################################################
    # Iteration 3
    # Relative Volume Features
    ###############################################################################

    def _relative_volume(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate relative-volume and abnormal-volume features.

        The objective of this feature group is to measure current
        trading activity relative to the stock's own historical
        trading-volume distribution.

        Generated features
        ------------------
        RelativeVolume5, RelativeVolume10, RelativeVolume20
        RelativeVolumeMedian5, RelativeVolumeMedian10, RelativeVolumeMedian20
        VolumeZScore5, VolumeZScore10, VolumeZScore20
        LogVolumeZScore5, LogVolumeZScore10, LogVolumeZScore20
        VolumePercentile20
        VolumeChange1, VolumeChange5, VolumeChange10
        VolumeRatio5_20
        VolumeSurprise
        VolumeSpikeScore
        VolumeSpike
        LowVolume
        VolumeCompression
        VolumeExpansion

        Notes
        -----
        All features are causal and use only current and historical data.

        """

        volume = cache.volume

        if volume is None:
            raise RuntimeError("Volume cache is empty.")

        log_volume = pd.Series(np.log1p(volume))

        smas = {}

        ###############################################################
        # Relative Volume: Based on the SMA and Median
        ###############################################################

        for window in self._config.relative_volume_windows:

            sma = volume.rolling(
                window=window,
                min_periods=window,
            ).mean()

            smas[window] = sma

            median = volume.rolling(
                window=window,
                min_periods=window,
            ).median()

            self._add_feature(
                df=df,
                name="RelativeVolume",
                values=(volume / (sma + EPS)),
                postfix=str(window),
                valid_range=(0.0, None),
            )

            self._add_feature(
                df=df,
                name="RelativeVolumeMedian",
                values=(volume / (median + EPS)),
                postfix=str(window),
                valid_range=(0.0, None),
            )

        ###############################################################
        # Rolling Z-score
        ###############################################################

        for window in self._config.volume_z_window:

            self._add_feature(
                df=df,
                name="VolumeZScore",
                values=utils.rolling_zscore(volume, window),
                postfix=str(window)
            )

            self._add_feature(
                df=df,
                name="LogVolumeZScore",
                values=utils.rolling_zscore(log_volume, window),
                postfix=str(window)
            )

        ###############################################################
        # Rolling Percentile
        ###############################################################

        for window in self._config.volume_percentile_windows:

            self._add_feature(
                df=df,
                name="VolumePercentile",
                values=utils.rolling_percentile(volume, window),
                postfix=str(window),
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        # =================================================================
        # 7. One-bar Volume Change
        # =================================================================

        volume_change_1 = volume / (volume.shift(1) + EPS) - 1.0

        self._add_feature(
            df=df,
            name="VolumeChange",
            postfix="1",
            values=volume_change_1,
        )

        # =================================================================
        # 9. Short-vs-Long Activity Ratio
        #
        # > 1:
        #     recent volume is stronger than the medium-term baseline.
        #
        # < 1:
        #     recent participation is contracting.
        # =================================================================

        short_window = min(self._config.relative_volume_windows)
        long_window = max(self._config.relative_volume_windows)

        volume_short_long_ratio = smas[short_window] / (smas[long_window] + EPS)

        self._add_feature(
            df=df,
            name=f"VolumeRatio{short_window}_{long_window}",
            values=volume_short_long_ratio,
            valid_range=(0.0, None),
        )

        # =================================================================
        # 10. Volume Surprise
        #
        # Percentage deviation from expected 20-period volume.
        #
        #  0.0 -> normal
        # +1.0 -> twice average
        # -0.5 -> half average
        # =================================================================

        volume_surprise = (volume - smas[long_window]) / (smas[long_window] + EPS)

        self._add_feature(
            df=df,
            name="VolumeSurprise",
            values=volume_surprise,
        )

        # =================================================================
        # 11. Continuous Volume Spike Score
        #
        # Converts unusual activity to an approximately [0,1] score.
        #
        # Z <= 0 -> 0
        # Z around 2+ -> increasingly abnormal
        # =================================================================

        spike_window = self._config.spike_width
        volume_zscore_spike = self._get_feature(
            df,
            "VolumeZScore",
            str(spike_window),
        )
        relative_volume_spike = self._get_feature(
            df,
            "RelativeVolume",
            str(spike_window),
        )

        volume_spike_score = np.tanh(
            volume_zscore_spike.clip(lower=0.0) / 2.0
        )

        self._add_feature(
            df=df,
            name="VolumeSpikeScore",
            values=volume_spike_score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )
        
        ###############################################################
        # Abnormal Volume Detection
        #
        # Volume is considered a spike if:
        #   RelativeVolume20 > 2
        #   OR
        #   ZScore > 2
        ###############################################################

        spike_threshold = self._config.spike_threshold

        spike = (
                (relative_volume_spike > spike_threshold)
                 |
                 (volume_zscore_spike > spike_threshold)
        ).astype(np.float64).where(
            relative_volume_spike.notna() & volume_zscore_spike.notna()
        )

        self._add_feature(
            df=df,
            name="VolumeSpike",
            values=spike,
            dtype=self.float_dtype,
            valid_range=(0, 1),
        )

        # =================================================================
        # 13. Low-volume regime
        #
        # Bottom 20% of recent trading activity.
        # =================================================================

        volume_percentile_20 = self._get_feature(df, "VolumePercentile", str(long_window))

        low_volume = (volume_percentile_20 <= 0.20).astype(np.float64).where(
            volume_percentile_20.notna()
        )

        self._add_feature(
            df=df,
            name="LowVolume",
            values=low_volume,
            dtype=self.float_dtype,
            valid_range=(0, 1),
        )

        # =================================================================
        # 14. Volume Compression
        #
        # Measures whether current volume is substantially below the
        # medium-term baseline.
        #
        # Higher score -> stronger compression.
        # =================================================================

        volume_compression = 1.0 - np.minimum(
            self._get_feature(df, "RelativeVolume", str(long_window)),
            1.0,
        )

        self._add_feature(
            df=df,
            name="VolumeCompression",
            values=volume_compression,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 15. Volume Expansion
        #
        # Smooth continuous representation of activity above baseline.
        #
        # 0 -> average or below-average volume
        # approaching 1 -> increasingly strong expansion
        # =================================================================

        positive_surprise = volume_surprise.clip(lower=0.0)

        volume_expansion = np.tanh(positive_surprise)

        self._add_feature(
            df=df,
            name="VolumeExpansion",
            values=volume_expansion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 5
    # Price-Volume Interaction Features
    ###############################################################################

    def _price_volume_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate price-volume interaction features.

        This feature group describes whether trading activity confirms,
        contradicts, absorbs, or potentially exhausts current price movement.

        Generated features
        ------------------
        PriceVolumeCorrelation20
        SignedVolumeCorrelation20

        UpVolumeRatio20
        DownVolumeRatio20
        UpDownVolumeBalance20

        ReturnVolumeInteraction
        AbsoluteReturnVolumeInteraction

        BullishVolumeConfirmation
        BearishVolumeConfirmation
        VolumeConfirmationScore

        PriceVolumeEfficiency
        PriceImpactPerVolume

        CloseLocationValue
        VolumeWeightedCloseLocation

        AccumulationPressure
        DistributionPressure
        NetPressure

        HighVolumeSmallMove
        BullishAbsorption
        BearishAbsorption

        BullishExhaustion
        BearishExhaustion
        """

        volume = cache.volume
        returns = cache.close_returns

        high = cache.high
        low = cache.low
        close = cache.close

        window = self._config.price_volume_window

        # -----------------------------------------------------------------
        # Retrieve previously generated relative-volume features.
        # -----------------------------------------------------------------

        relative_volume_20 = self._get_feature(
            df,
            "RelativeVolume",
            postfix=str(window),
        ).astype("float64")

        volume_spike_score = self._get_feature(
            df,
            "VolumeSpikeScore",
        ).astype("float64")

        # =================================================================
        # Shared calculations
        # =================================================================

        candle_range = high - low

        abs_return = returns.abs()

        direction = pd.Series(np.sign(returns))

        signed_relative_volume = direction * relative_volume_20

        # =================================================================
        # 1. Price-volume correlation
        #
        # Correlation between returns and participation intensity.
        # =================================================================

        price_volume_corr = returns.rolling(
            window=window,
            min_periods=window,
        ).corr(relative_volume_20)

        self._add_feature(
            df=df,
            name="PriceVolumeCorrelation",
            values=price_volume_corr,
            postfix=str(window),
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 2. Signed-volume correlation
        #
        # Measures persistence between price direction and signed activity.
        # =================================================================

        signed_volume_corr = returns.rolling(
            window=window,
            min_periods=window,
        ).corr(signed_relative_volume)

        self._add_feature(
            df=df,
            name="SignedVolumeCorrelation",
            values=signed_volume_corr,
            postfix=str(window),
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 3-5. Up / Down volume distribution
        # =================================================================

        valid_return = returns.notna()

        up_volume = volume.where(returns > 0.0, 0.0).where(valid_return)

        down_volume = volume.where(returns < 0.0, 0.0).where(valid_return)

        distribution_window = self._config.up_volume_window

        total_volume = volume.where(valid_return).rolling(
            window=distribution_window,
            min_periods=distribution_window,
        ).sum()

        rolling_up_volume = up_volume.rolling(
            window=distribution_window,
            min_periods=distribution_window,
        ).sum()

        rolling_down_volume = down_volume.rolling(
            window=distribution_window,
            min_periods=distribution_window,
        ).sum()

        up_volume_ratio = rolling_up_volume / (total_volume + EPS)

        down_volume_ratio = rolling_down_volume / (total_volume + EPS)

        up_down_balance = up_volume_ratio - down_volume_ratio

        self._add_feature(
            df=df,
            name="UpVolumeRatio",
            values=up_volume_ratio,
            postfix=str(distribution_window),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="DownVolumeRatio",
            values=down_volume_ratio,
            postfix=str(distribution_window),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="UpDownVolumeBalance",
            values=up_down_balance,
            postfix=str(distribution_window),
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 6. Signed return × relative volume
        #
        # Positive:
        #     bullish price movement supported by participation.
        #
        # Negative:
        #     bearish price movement supported by participation.
        # =================================================================

        return_volume_interaction = returns * relative_volume_20

        self._add_feature(
            df=df,
            name="ReturnVolumeInteraction",
            values=return_volume_interaction,
        )

        # =================================================================
        # 7. Absolute return × relative volume
        #
        # Pure move intensity independent of direction.
        # =================================================================

        absolute_interaction = abs_return * relative_volume_20

        self._add_feature(
            df=df,
            name="AbsoluteReturnVolumeInteraction",
            values=absolute_interaction,
            valid_range=(0.0, None),
        )

        # =================================================================
        # 8. Bullish confirmation
        #
        # Continuous score rather than only binary classification.
        # =================================================================

        positive_return_strength = np.tanh(returns.clip(lower=0.0) * 20.0)

        bullish_confirmation = positive_return_strength * volume_spike_score

        self._add_feature(
            df=df,
            name="BullishVolumeConfirmation",
            values=bullish_confirmation,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 9. Bearish confirmation
        # =================================================================

        negative_return_strength = np.tanh((-returns.clip(upper=0.0)) * 20.0)

        bearish_confirmation = negative_return_strength * volume_spike_score

        self._add_feature(
            df=df,
            name="BearishVolumeConfirmation",
            values=bearish_confirmation,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 10. Net confirmation score
        #
        # Range:
        #     -1 -> strong bearish confirmation
        #      0 -> neutral
        #     +1 -> strong bullish confirmation
        # =================================================================

        confirmation_score = bullish_confirmation - bearish_confirmation

        self._add_feature(
            df=df,
            name="VolumeConfirmationScore",
            values=confirmation_score,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 11. Price-volume efficiency
        #
        # Large price movement with comparatively little participation
        # produces a high value.
        # =================================================================

        price_volume_efficiency = abs_return / (relative_volume_20 + EPS)

        self._add_feature(
            df=df,
            name="PriceVolumeEfficiency",
            values=price_volume_efficiency,
            valid_range=(0.0, None),
        )

        # =================================================================
        # 12. Price impact per raw volume
        #
        # Log volume is used to reduce extreme scale differences.
        # =================================================================

        log_volume = np.log1p(volume)

        price_impact = abs_return / (log_volume + EPS)

        self._add_feature(
            df=df,
            name="PriceImpactPerVolume",
            values=price_impact,
            valid_range=(0.0, None),
        )

        # =================================================================
        # 13. Close Location Value
        #
        # -1 = close at candle low
        # +1 = close at candle high
        # =================================================================

        close_location = (2.0 * close - high - low) / (candle_range + EPS)

        self._add_feature(
            df=df,
            name="CloseLocationValue",
            values=close_location,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 14. Volume-weighted close location
        #
        # Strong close near high + unusual volume -> accumulation evidence.
        # Strong close near low + unusual volume -> distribution evidence.
        # =================================================================

        weighted_close_location = close_location * np.tanh(relative_volume_20)

        self._add_feature(
            df=df,
            name="VolumeWeightedCloseLocation",
            values=weighted_close_location,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 15. Accumulation pressure
        # =================================================================

        accumulation_pressure = close_location.clip(lower=0.0) * volume_spike_score

        self._add_feature(
            df=df,
            name="AccumulationPressure",
            values=accumulation_pressure,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 16. Distribution pressure
        # =================================================================

        distribution_pressure = (-close_location.clip(upper=0.0)) * volume_spike_score

        self._add_feature(
            df=df,
            name="DistributionPressure",
            values=distribution_pressure,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 17. Net accumulation / distribution pressure
        # =================================================================

        net_pressure = accumulation_pressure - distribution_pressure

        self._add_feature(
            df=df,
            name="NetPressure",
            values=net_pressure,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 18. High-volume small price move
        #
        # A high-volume session with limited price displacement may
        # represent absorption.
        # =================================================================

        rolling_abs_return_median = abs_return.rolling(
            window=window,
            min_periods=window,
        ).median()

        small_move_score = 1.0 - (abs_return / (rolling_abs_return_median + EPS)).clip(
            lower=0.0,
            upper=1.0,
        )

        high_volume_small_move = small_move_score * volume_spike_score

        self._add_feature(
            df=df,
            name="HighVolumeSmallMove",
            values=high_volume_small_move,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 19. Bullish absorption
        #
        # High volume + small price movement + close in upper part
        # of the candle.
        # =================================================================

        bullish_absorption = high_volume_small_move * close_location.clip(lower=0.0)

        self._add_feature(
            df=df,
            name="BullishAbsorption",
            values=bullish_absorption,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 20. Bearish absorption
        # =================================================================

        bearish_absorption = high_volume_small_move * (-close_location.clip(upper=0.0))

        self._add_feature(
            df=df,
            name="BearishAbsorption",
            values=bearish_absorption,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 21. Bullish exhaustion
        #
        # Strong positive move + extreme volume + close away from high.
        #
        # Interpretation:
        #     Buyers were aggressive but could not maintain the candle
        #     near the session high.
        # =================================================================

        upper_rejection = (1.0 - (close - low) / (candle_range + EPS)).clip(
            lower=0.0,
            upper=1.0,
        )

        bullish_exhaustion = (
            positive_return_strength * volume_spike_score * upper_rejection
        )

        self._add_feature(
            df=df,
            name="BullishExhaustion",
            values=bullish_exhaustion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 22. Bearish exhaustion
        #
        # Strong negative move + extreme volume + close away from low.
        # =================================================================

        lower_rejection = ((close - low) / (candle_range + EPS)).clip(
            lower=0.0,
            upper=1.0,
        )

        bearish_exhaustion = (
            negative_return_strength * volume_spike_score * lower_rejection
        )

        self._add_feature(
            df=df,
            name="BearishExhaustion",
            values=bearish_exhaustion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 6
    # Volume Trend Features
    ###############################################################################

    def _volume_trend_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate volume-trend and participation-dynamics features.

        Generated features
        ------------------
        VolumeSlope5
        NormalizedVolumeSlope5
        VolumeAcceleration5

        VolumeEMARatio5
        VolumeEMARatio20
        VolumeEMAAlignment5_20

        ConsecutiveHigherVolume
        ConsecutiveLowerVolume

        VolumeTrendStrength5
        VolumeTrendConsistency5

        VolumeExpansionPersistence5
        VolumeCompressionPersistence5

        VolumeMomentum5
        VolumeMomentum10

        LogVolumeSlope5

        RelativeVolumeSlope5

        VolumeTrendZScore20

        VolumeTrendPercentile20
        """

        volume = cache.volume

        if volume is None:
            raise RuntimeError("Volume cache is empty.")

        trend_window = self._config.normalize_trend_volume
        short_ema_window = min(self._config.volume_ema_windows)
        long_window = self._config.normalize_relative_volume

        # =================================================================
        # Shared rolling quantities
        # =================================================================

        short_ema = volume.ewm(
            span=short_ema_window,
            adjust=False,
        ).mean()

        long_ema = volume.ewm(
            span=long_window,
            adjust=False,
        ).mean()

        long_sma = volume.rolling(
            window=long_window,
            min_periods=long_window,
        ).mean()

        long_std = volume.rolling(
            window=long_window,
            min_periods=long_window,
        ).std()

        # =================================================================
        # 1. Raw rolling volume slope
        # =================================================================

        volume_slope = utils.rolling_slope(
            volume,
            trend_window,
        )

        self._add_feature(
            df=df,
            name="VolumeSlope",
            values=volume_slope,
            postfix=str(trend_window),
        )

        # =================================================================
        # 2. Normalized volume slope
        #
        # Raw volume slope is not comparable between stocks.
        # Normalize by the recent EMA level.
        # =================================================================

        normalized_slope = volume_slope / (short_ema + EPS)

        self._add_feature(
            df=df,
            name="NormalizedVolumeSlope",
            values=normalized_slope,
            postfix=str(trend_window),
        )

        # =================================================================
        # 3. Volume acceleration
        #
        # First difference of normalized trend slope.
        # =================================================================

        volume_acceleration = normalized_slope.diff()

        self._add_feature(
            df=df,
            name="VolumeAcceleration",
            values=volume_acceleration,
            postfix=str(trend_window),
        )

        # =================================================================
        # 4. Current Volume / EMA(5)
        # =================================================================

        short_ema_ratio = volume / (short_ema + EPS)

        self._add_feature(
            df=df,
            name="VolumeEMA",
            postfix=f"{short_ema_window}_Ratio",
            values=short_ema_ratio,
            valid_range=(0.0, None),
        )

        # =================================================================
        # 5. Current Volume / EMA(20)
        # =================================================================

        long_ema_ratio = volume / (long_ema + EPS)

        self._add_feature(
            df=df,
            name="VolumeEMA",
            postfix=f"{long_window}_Ratio",
            values=long_ema_ratio,
            valid_range=(0.0, None),
        )

        # =================================================================
        # 6. EMA alignment
        #
        # > 0:
        #     short-term volume activity exceeds medium-term activity.
        #
        # < 0:
        #     participation is weakening.
        # =================================================================

        ema_alignment = short_ema / (long_ema + EPS) - 1.0

        self._add_feature(
            df=df,
            name="VolumeEMAAlignment",
            values=ema_alignment,
            postfix=f"{short_ema_window}_{long_window}",
        )

        # =================================================================
        # 7. Consecutive higher-volume sessions
        # =================================================================

        previous_volume = volume.shift(1)
        comparable_volume = volume.notna() & previous_volume.notna()
        higher_volume = (volume > previous_volume).astype(np.float64).where(
            comparable_volume
        )

        consecutive_higher = utils.consecutive_true_count(higher_volume)

        self._add_feature(
            df=df,
            name="ConsecutiveHigherVolume",
            values=consecutive_higher,
            dtype="int32",
            valid_range=(0, None),
        )

        # =================================================================
        # 8. Consecutive lower-volume sessions
        # =================================================================

        lower_volume = (volume < previous_volume).astype(np.float64).where(
            comparable_volume
        )

        consecutive_lower = utils.consecutive_true_count(lower_volume)

        self._add_feature(
            df=df,
            name="ConsecutiveLowerVolume",
            values=consecutive_lower,
            dtype="int32",
            valid_range=(0, None),
        )

        # =================================================================
        # 9. Volume Trend Strength
        #
        # Smooth bounded representation of normalized slope.
        #
        # Range approximately:
        #     [-1, 1]
        # =================================================================

        trend_strength = np.tanh(normalized_slope * 10.0)

        self._add_feature(
            df=df,
            name="VolumeTrendStrength",
            values=trend_strength,
            postfix=str(trend_window),
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 10. Volume Trend Consistency
        #
        # Fraction of bars in trailing window where volume increased.
        #
        # 1.0 -> consistently increasing
        # 0.0 -> consistently decreasing
        # =================================================================

        trend_consistency = (
            higher_volume.astype(np.float32)
            .rolling(
                window=trend_window,
                min_periods=trend_window,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name="VolumeTrendConsistency",
            values=trend_consistency,
            postfix=str(trend_window),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # Retrieve the configured long-window RelativeVolume from Iteration 3
        # =================================================================

        relative_volume_long = self._get_feature(
            df,
            "RelativeVolume",
            postfix=str(long_window),
        ).astype("float64")

        # =================================================================
        # 11. Expansion persistence
        #
        # Fraction of recent sessions with above-average volume.
        # =================================================================

        expansion_state = (relative_volume_long > 1.0).astype(np.float64).where(
            relative_volume_long.notna()
        )

        expansion_persistence = (
            expansion_state
            .rolling(
                window=trend_window,
                min_periods=trend_window,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name="VolumeExpansionPersistence",
            values=expansion_persistence,
            postfix=str(trend_window),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 12. Compression persistence
        #
        # Fraction of recent sessions with below-average volume.
        # =================================================================

        compression_state = (relative_volume_long < 1.0).astype(np.float64).where(
            relative_volume_long.notna()
        )

        compression_persistence = (
            compression_state
            .rolling(
                window=trend_window,
                min_periods=trend_window,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name="VolumeCompressionPersistence",
            postfix=str(trend_window),
            values=compression_persistence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 13-14. Configured volume momentum horizons
        # =================================================================

        for momentum_window in self._config.volume_momentum_windows:
            volume_momentum = (
                volume / (volume.shift(momentum_window) + EPS) - 1.0
            )
            self._add_feature(
                df=df,
                name="VolumeMomentum",
                postfix=str(momentum_window),
                values=volume_momentum,
            )

        # =================================================================
        # 15. Log-volume slope
        #
        # More robust than raw-volume slope under very large volume spikes.
        # =================================================================

        log_volume = pd.Series(np.log1p(volume))

        log_volume_slope = utils.rolling_slope(
            log_volume,
            trend_window,
        )

        self._add_feature(
            df=df,
            name="LogVolumeSlope",
            values=log_volume_slope,
            postfix=str(trend_window),
        )

        # =================================================================
        # 16. Relative Volume Slope
        #
        # Trend of normalized participation rather than raw volume.
        # =================================================================

        relative_volume_slope = utils.rolling_slope(
            relative_volume_long,
            trend_window,
        )

        self._add_feature(
            df=df,
            name="RelativeVolumeSlope",
            values=relative_volume_slope,
            postfix=str(trend_window),
        )

        # =================================================================
        # 17. Volume Trend Z-score
        #
        # Measures whether current volume is statistically above/below
        # its rolling baseline.
        # =================================================================

        volume_trend_zscore = (volume - long_sma) / (long_std + EPS)

        self._add_feature(
            df=df,
            name="VolumeTrendZScore",
            values=volume_trend_zscore,
            postfix=str(long_window),
        )

        # =================================================================
        # 18. Volume Trend Percentile
        #
        # Percentile of normalized slope over trailing 20 sessions.
        # =================================================================

        volume_trend_percentile = utils.rolling_percentile(
            normalized_slope,
            long_window,
        )

        self._add_feature(
            df=df,
            name="VolumeTrendPercentile",
            values=volume_trend_percentile,
            postfix=str(long_window),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 7
    # Money Flow Intelligence
    ###############################################################################

    def _money_flow_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate high-level money-flow intelligence features.

        This layer transforms the classical indicators produced in
        Iteration 2 into normalized, cross-stock comparable features.

        Generated features
        ------------------
        MFINormalized
        CMFNormalized

        OBVZScore20
        ADZScore20

        OBVSlope10
        ADSlope10

        NormalizedOBVSlope10_20
        NormalizedADSlope10_20

        MoneyFlowStrength
        MoneyFlowDirection
        MoneyFlowAgreement
        MoneyFlowPersistence
        MoneyFlowAcceleration

        BullishMoneyFlowStrength
        BearishMoneyFlowStrength

        MoneyFlowTrendConsistency10
        MoneyFlowConflict

        MoneyFlowQuality
        MoneyFlowComposite
        """

        # =================================================================
        # Retrieve classical indicators from Iteration 2
        # =================================================================

        mfi = self._get_feature(
            df,
            "MFI",
            postfix=str(self._config.mfi_length),
        ).astype("float64")

        cmf = self._get_feature(
            df,
            "CMF",
            postfix=str(self._config.cmf_length),
        ).astype("float64")

        obv = self._get_feature(
            df,
            "OBV",
        ).astype("float64")

        ad = self._get_feature(
            df,
            "AD",
        ).astype("float64")

        # =================================================================
        # Retrieve supporting features from previous iterations
        # =================================================================

        relative_volume_long = self._get_feature(
            df,
            "RelativeVolume",
            postfix=str(self._config.normalize_relative_volume),
        ).astype("float64")

        volume_trend_strength = self._get_feature(
            df,
            "VolumeTrendStrength",
            postfix=str(self._config.normalize_trend_volume),
        ).astype("float64")

        net_pressure = self._get_feature(
            df,
            "NetPressure",
        ).astype("float64")

        confirmation_score = self._get_feature(
            df,
            "VolumeConfirmationScore",
        ).astype("float64")

        # =================================================================
        # 1. Normalize MFI
        #
        # Convert [0,100] into [-1,1].
        #
        #  50 -> 0
        # 100 -> +1
        #   0 -> -1
        # =================================================================

        mfi_normalized = pd.Series((mfi - 50.0) / 50.0)

        self._add_feature(
            df=df,
            name="MFINormalized",
            values=mfi_normalized,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 2. Normalize CMF
        #
        # CMF is already theoretically bounded near [-1,1].
        # =================================================================

        cmf_normalized = cmf.clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df=df,
            name="CMFNormalized",
            values=cmf_normalized,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 3. OBV rolling z-score
        #
        # Raw OBV is path dependent and unsuitable for cross-stock
        # comparison. Z-scoring solves that problem.
        # =================================================================

        short_window = min(self._config.money_flow_windows)
        long_window = max(self._config.money_flow_windows)

        obv_zscore_20 = utils.rolling_zscore(
            obv,
            long_window,
        ).clip(-4.0, 4.0)

        self._add_feature(
            df=df,
            name="OBVZScore",
            values=obv_zscore_20,
            postfix=str(long_window),
        )

        # =================================================================
        # 4. AD rolling z-score
        # =================================================================

        ad_zscore_20 = utils.rolling_zscore(
            ad,
            long_window,
        ).clip(-4.0, 4.0)

        self._add_feature(
            df=df,
            name="ADZScore",
            values=ad_zscore_20,
            postfix=str(long_window),
        )

        # =================================================================
        # 5. OBV slope
        # =================================================================

        obv_slope_10 = utils.rolling_slope(
            obv,
            short_window,
        )

        self._add_feature(
            df=df,
            name="OBVSlope",
            values=obv_slope_10,
            postfix=str(short_window),
        )

        # =================================================================
        # 6. AD slope
        # =================================================================

        ad_slope_10 = utils.rolling_slope(
            ad,
            short_window,
        )

        self._add_feature(
            df=df,
            name="ADSlope",
            values=ad_slope_10,
            postfix=str(short_window),
        )

        # =================================================================
        # 7. Normalize OBV slope
        #
        # Normalize by mean absolute OBV change rather than OBV level,
        # because OBV level is arbitrary/path-dependent.
        # =================================================================

        obv_change_scale = (
            obv.diff()
            .abs()
            .rolling(
                window=long_window,
                min_periods=long_window,
            )
            .mean()
        )

        normalized_obv_slope = obv_slope_10 / (obv_change_scale + EPS)

        normalized_obv_slope = pd.Series(np.tanh(normalized_obv_slope))

        self._add_feature(
            df=df,
            name="NormalizedOBVSlope",
            values=normalized_obv_slope,
            postfix=f"{short_window}_{long_window}",
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 8. Normalize AD slope
        # =================================================================

        ad_change_scale = (
            ad.diff()
            .abs()
            .rolling(
                window=long_window,
                min_periods=long_window,
            )
            .mean()
        )

        normalized_ad_slope = ad_slope_10 / (ad_change_scale + EPS)

        normalized_ad_slope = pd.Series(np.tanh(normalized_ad_slope))

        self._add_feature(
            df=df,
            name="NormalizedADSlope",
            values=normalized_ad_slope,
            postfix=f"{short_window}_{long_window}",
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 9. Money Flow Strength
        #
        # Continuous signed score.
        #
        # Negative -> selling pressure
        # Positive -> buying pressure
        # =================================================================

        money_flow_components = pd.concat(
            [
                mfi_normalized,
                cmf_normalized,
                normalized_obv_slope,
                normalized_ad_slope,
                net_pressure,
            ],
            axis=1,
        )
        money_flow_strength = money_flow_components.mean(
            axis=1,
            skipna=True,
        ).clip(-1.0, 1.0)

        self._add_feature(
            df=df,
            name="MoneyFlowStrength",
            values=money_flow_strength,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 10. Money Flow Direction
        #
        # -1 bearish
        #  0 neutral
        # +1 bullish
        # =================================================================

        money_flow_direction = np.sign(money_flow_strength)

        self._add_feature(
            df=df,
            name="MoneyFlowDirection",
            values=money_flow_direction,
            dtype=self.float_dtype,
            valid_range=(-1, 1),
        )

        # =================================================================
        # 11. Money Flow Agreement
        #
        # Measures whether underlying components agree directionally.
        #
        # 1 -> full agreement
        # 0 -> conflict
        # =================================================================

        component_directions = pd.concat(
            [
                np.sign(mfi_normalized),
                np.sign(cmf_normalized),
                np.sign(normalized_obv_slope),
                np.sign(normalized_ad_slope),
                np.sign(net_pressure),
            ],
            axis=1,
        )
        money_flow_agreement = component_directions.mean(
            axis=1,
            skipna=True,
        ).abs()

        self._add_feature(
            df=df,
            name="MoneyFlowAgreement",
            values=money_flow_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 12. Money Flow Persistence
        #
        # Fraction of components improving versus their previous value.
        # =================================================================

        component_deltas = pd.concat(
            [
                mfi_normalized.diff(),
                cmf_normalized.diff(),
                normalized_obv_slope.diff(),
                normalized_ad_slope.diff(),
                net_pressure.diff(),
            ],
            axis=1,
        )
        improving_components = component_deltas.gt(0.0).astype(np.float64).where(
            component_deltas.notna()
        )
        money_flow_persistence = improving_components.mean(axis=1, skipna=True)

        self._add_feature(
            df=df,
            name="MoneyFlowPersistence",
            values=money_flow_persistence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 13. Money Flow Acceleration
        # =================================================================

        money_flow_acceleration = pd.Series(
            money_flow_strength,
            index=df.index,
        ).diff()

        self._add_feature(
            df=df,
            name="MoneyFlowAcceleration",
            values=money_flow_acceleration,
        )

        # =================================================================
        # 14. Bullish Money Flow Strength
        #
        # Dense [0,1] bullish evidence score.
        # =================================================================

        bullish_money_flow = (
            np.maximum(
                money_flow_strength,
                0.0,
            )
            * money_flow_agreement
        )

        self._add_feature(
            df=df,
            name="BullishMoneyFlowStrength",
            values=bullish_money_flow,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 15. Bearish Money Flow Strength
        # =================================================================

        bearish_money_flow = (
            np.maximum(
                -money_flow_strength,
                0.0,
            )
            * money_flow_agreement
        )

        self._add_feature(
            df=df,
            name="BearishMoneyFlowStrength",
            values=bearish_money_flow,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 16. Money Flow Trend Consistency
        #
        # Fraction of last 10 observations where money-flow strength
        # improved.
        # =================================================================

        money_flow_series = pd.Series(
            money_flow_strength,
            index=df.index,
        )

        money_flow_change = money_flow_series.diff()
        flow_increasing = money_flow_change.gt(0.0).astype(np.float64).where(
            money_flow_change.notna()
        )

        money_flow_consistency = (
            flow_increasing
            .rolling(
                window=short_window,
                min_periods=short_window,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name="MoneyFlowTrendConsistency",
            values=money_flow_consistency,
            postfix=str(short_window),
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 17. Money Flow Conflict
        #
        # Complement of agreement.
        # =================================================================

        money_flow_conflict = 1.0 - money_flow_agreement

        self._add_feature(
            df=df,
            name="MoneyFlowConflict",
            values=money_flow_conflict,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 18. Money Flow Quality
        #
        # Rewards:
        #     strong money flow
        #     agreement
        #     persistence
        #
        # Signed output:
        #     positive bullish
        #     negative bearish
        # =================================================================

        directional_persistence = 0.5 + 0.5 * money_flow_persistence

        money_flow_quality = (
            money_flow_strength * money_flow_agreement * directional_persistence
        )

        money_flow_quality = np.clip(
            money_flow_quality,
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MoneyFlowQuality",
            values=money_flow_quality,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 19. Final Money Flow Composite
        #
        # Combines money-flow information with participation and
        # price-volume confirmation.
        # =================================================================

        participation = np.tanh(np.log1p(relative_volume_long.clip(lower=0.0)))

        composite = (
            0.35 * money_flow_quality
            + 0.20 * confirmation_score
            + 0.15 * volume_trend_strength
            + 0.15 * net_pressure
            + 0.15 * (participation * np.sign(money_flow_strength))
        )

        money_flow_composite = np.tanh(composite)

        self._add_feature(
            df=df,
            name="MoneyFlowComposite",
            values=money_flow_composite,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 8
    # Volume Intelligence
    ###############################################################################

    def _volume_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate high-level volume intelligence features.

        This is the final abstraction layer of the volume feature engine.

        It combines information from:

            - relative volume
            - volume abnormality
            - price-volume confirmation
            - accumulation / distribution pressure
            - volume trend
            - money-flow quality
            - absorption
            - exhaustion

        Generated features
        ------------------
        VolumeActivityStrength
        VolumeDirectionalBias
        VolumeAgreement
        VolumePersistence
        VolumeExhaustionRisk
        VolumeQuality
        VolumeConfidence
        VolumeCompositeScore
        """

        # =================================================================
        # Retrieve relative-volume features
        # =================================================================

        long_window = max(self._config.relative_volume_windows)

        relative_volume = self._get_feature(
            df,
            "RelativeVolume",
            postfix=str(long_window),
        ).astype("float64")

        volume_percentile = self._get_feature(
            df,
            "VolumePercentile",
            postfix=str(long_window),
        ).astype("float64")

        volume_spike_score = self._get_feature(
            df,
            "VolumeSpikeScore",
        ).astype("float64")

        volume_expansion = self._get_feature(
            df,
            "VolumeExpansion",
        ).astype("float64")

        volume_compression = self._get_feature(
            df,
            "VolumeCompression",
        ).astype("float64")

        # =================================================================
        # Retrieve price-volume interaction features
        # =================================================================

        confirmation_score = self._get_feature(
            df,
            "VolumeConfirmationScore",
        ).astype("float64")

        net_pressure = self._get_feature(
            df,
            "NetPressure",
        ).astype("float64")

        bullish_absorption = self._get_feature(
            df,
            "BullishAbsorption",
        ).astype("float64")

        bearish_absorption = self._get_feature(
            df,
            "BearishAbsorption",
        ).astype("float64")

        bullish_exhaustion = self._get_feature(
            df,
            "BullishExhaustion",
        ).astype("float64")

        bearish_exhaustion = self._get_feature(
            df,
            "BearishExhaustion",
        ).astype("float64")

        # =================================================================
        # Retrieve trend features
        # =================================================================

        volume_trend_strength = self._get_feature(
            df,
            "VolumeTrendStrength",
            postfix=str(self._config.normalize_trend_volume),
        ).astype("float64")

        volume_trend_consistency = self._get_feature(
            df,
            "VolumeTrendConsistency",
            postfix=str(self._config.normalize_trend_volume),
        ).astype("float64")

        expansion_persistence = self._get_feature(
            df,
            "VolumeExpansionPersistence",
            postfix=str(self._config.normalize_trend_volume),
        ).astype("float64")

        # =================================================================
        # Retrieve money-flow intelligence
        # =================================================================

        money_flow_strength = self._get_feature(
            df,
            "MoneyFlowStrength",
        ).astype("float64")

        money_flow_agreement = self._get_feature(
            df,
            "MoneyFlowAgreement",
        ).astype("float64")

        money_flow_persistence = self._get_feature(
            df,
            "MoneyFlowPersistence",
        ).astype("float64")

        money_flow_quality = self._get_feature(
            df,
            "MoneyFlowQuality",
        ).astype("float64")

        money_flow_composite = self._get_feature(
            df,
            "MoneyFlowComposite",
        ).astype("float64")

        # =================================================================
        # 1. Volume Activity Strength
        #
        # Measures how unusual and strong current participation is,
        # independent of direction.
        #
        # Range:
        #     [0, 1]
        # =================================================================

        relative_volume_score = np.tanh(np.log1p(relative_volume.clip(lower=0.0)))

        activity_strength = (
            0.30 * relative_volume_score
            + 0.25 * volume_percentile
            + 0.25 * volume_spike_score
            + 0.20 * volume_expansion
        )

        activity_strength = np.clip(
            activity_strength,
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="VolumeActivityStrength",
            values=activity_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 2. Volume Directional Bias
        #
        # Signed directional interpretation of current volume behavior.
        #
        # -1 -> strongly bearish / distribution
        #  0 -> neutral
        # +1 -> strongly bullish / accumulation
        # =================================================================

        directional_bias = (
            0.30 * money_flow_strength
            + 0.25 * confirmation_score
            + 0.20 * net_pressure
            + 0.15 * volume_trend_strength
            + 0.10 * money_flow_composite
        )

        directional_bias = np.tanh(directional_bias)

        self._add_feature(
            df=df,
            name="VolumeDirectionalBias",
            values=directional_bias,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 3. Volume Agreement
        #
        # Measures agreement between:
        #
        #     money flow
        #     price-volume confirmation
        #     accumulation/distribution
        #     trend
        #
        # High value means independent volume signals point in
        # approximately the same direction.
        # =================================================================

        direction_matrix = pd.concat(
            [
                np.sign(money_flow_strength),
                np.sign(confirmation_score),
                np.sign(net_pressure),
                np.sign(volume_trend_strength),
                np.sign(money_flow_composite),
            ],
            axis=1,
        )
        volume_agreement = direction_matrix.mean(
            axis=1,
            skipna=True,
        ).abs()

        self._add_feature(
            df=df,
            name="VolumeAgreement",
            values=volume_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 4. Volume Persistence
        #
        # Combines persistence of:
        #
        #     participation expansion
        #     volume trend
        #     money flow
        #
        # Range:
        #     [0, 1]
        # =================================================================

        volume_persistence = (
            0.35 * expansion_persistence
            + 0.30 * volume_trend_consistency
            + 0.35 * money_flow_persistence
        )

        volume_persistence = np.clip(
            volume_persistence,
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="VolumePersistence",
            values=volume_persistence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 5. Volume Exhaustion Risk
        #
        # High when:
        #
        #     - bullish or bearish exhaustion is present,
        #     - activity is extreme,
        #     - expansion is not persistent,
        #     - compression may be starting.
        #
        # Range:
        #     [0, 1]
        # =================================================================

        direct_exhaustion = np.maximum(
            bullish_exhaustion,
            bearish_exhaustion,
        )

        exhaustion_risk = (
            0.50 * direct_exhaustion
            + 0.20 * volume_spike_score
            + 0.15 * volume_compression
            + 0.15 * (1.0 - expansion_persistence)
        )

        exhaustion_risk = np.clip(
            exhaustion_risk,
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="VolumeExhaustionRisk",
            values=exhaustion_risk,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 6. Volume Quality
        #
        # High-quality volume behavior should contain:
        #
        #     strong participation
        #     directional agreement
        #     persistent activity
        #     quality money flow
        #
        # while avoiding exhaustion.
        #
        # Range:
        #     [0, 1]
        # =================================================================

        money_flow_quality_unsigned = np.abs(money_flow_quality)

        volume_quality = (
            activity_strength
            * (0.30 + 0.70 * volume_agreement)
            * (0.40 + 0.60 * volume_persistence)
            * (0.50 + 0.50 * money_flow_quality_unsigned)
            * (1.0 - 0.60 * exhaustion_risk)
        )

        volume_quality = np.clip(
            volume_quality,
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="VolumeQuality",
            values=volume_quality,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 7. Volume Confidence
        #
        # Measures confidence that volume information is meaningful
        # rather than noise.
        #
        # Unlike DirectionalBias, this feature is not directional.
        # =================================================================

        volume_confidence = (
            0.25 * activity_strength
            + 0.25 * volume_agreement
            + 0.20 * volume_persistence
            + 0.20 * money_flow_agreement
            + 0.10 * (1.0 - exhaustion_risk)
        )

        volume_confidence = np.clip(
            volume_confidence,
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="VolumeConfidence",
            values=volume_confidence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 8. Final Volume Composite Score
        #
        # Signed final score:
        #
        #     -1 -> strong bearish/distribution structure
        #      0 -> neutral / ambiguous volume structure
        #     +1 -> strong bullish/accumulation structure
        #
        # Direction comes from VolumeDirectionalBias.
        # Magnitude depends on quality and confidence.
        # =================================================================

        volume_composite = directional_bias * (
            0.45 * volume_quality + 0.35 * volume_confidence + 0.20 * volume_persistence
        )

        # Absorption provides additional reversal information.
        absorption_bias = bullish_absorption - bearish_absorption

        volume_composite = 0.90 * volume_composite + 0.10 * absorption_bias

        volume_composite = np.clip(
            volume_composite,
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="VolumeCompositeScore",
            values=volume_composite,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 4
    # Liquidity Features
    ###############################################################################

    def _liquidity_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate stock-specific liquidity features.

        Generated Features
        ------------------
        AmihudIlliquidity20

        Notes
        -----
        The input schema has no shares-outstanding field, so this generator
        deliberately does not emit features labelled as turnover. Amihud
        illiquidity uses the validated traded-value series from the shared
        feature cache.
        """

        volume = cache.volume
        returns = cache.close_returns
        value = cache.value

        if volume is None:
            raise RuntimeError("Volume cache is empty.")

        if returns is None:
            raise RuntimeError("Return cache is empty.")

        window = self._config.liquidity_window

        ###########################################################################
        # 1. Traded value
        ###########################################################################


        traded_value = value

        traded_value = traded_value.where(traded_value > 0)

        ###########################################################################
        # 2. Daily Amihud Illiquidity
        #
        # Larger:
        #     more price movement for each unit of trading value
        #     -> less liquid
        ###########################################################################

        daily_amihud = returns.abs() / (traded_value + EPS)

        ###########################################################################
        # Scaling only improves numerical readability.
        #
        # It does not change cross-sectional ranking.
        ###########################################################################

        daily_amihud = daily_amihud * self._config.amihud_scale

        ###########################################################################
        # 3. Rolling Amihud
        ###########################################################################

        amihud = daily_amihud.rolling(
            window=window,
            min_periods=window,
        ).mean()

        self._add_feature(
            df=df,
            name="AmihudIlliquidity",
            postfix=str(window),
            values=amihud,
            valid_range=(0.0, None),
        )

        return df
