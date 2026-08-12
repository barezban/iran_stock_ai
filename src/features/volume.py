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
5. Extensible through future iterations.

Iterations
----------
1. Infrastructure
2. Classical Volume Indicators
3. Relative Volume Features
4. Volume Trend Features
5. Price-Volume Interaction
6. Money Flow Intelligence
7. Volume Intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta as ta

from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
    VOLUME,
)

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    resolve_feature_config,
    validate_common_config,
)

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
    float_dtype: str = ("float32",)
    int_dtype: str = ("int8",)
    strict_range_validation: bool = False

    volume_z_window: tuple[int, ...] = (5, 10, 20)
    relative_volume_windows: tuple[int, ...] = (5, 10, 20)
    volume_percentile_windows: tuple[int, ...] = (20,)
    volume_slope_windows: tuple[int, ...] = (5,)
    money_flow_windows: tuple[int, ...] = (10, 20)
    volume_ema_windows: tuple[int, ...] = (5,)
    
    spike_width: int = 20
    spike_threshold: int = 2.0

    price_volume_window: int = 20

    up_volume_window: int= 20

    normalize_relative_volume: int = 20
    normalize_trend_volume: int = 5

    ###############################################################################
    # Classical Indicator Parameters
    ###############################################################################

    mfi_length: int = 14
    cmf_length: int = 20

    def __post_init__(self) -> None:
        validate_common_config(self)
        
        if self.spike_width not in self.relative_volume_windows or self.spike_width not in self.volume_z_window:
            raise ValueError("spike_width_window must be within the relative_volume_windows and volume_z_window.")

        if (
            self.price_volume_window not in self.relative_volume_windows
        ):
            raise ValueError(
                "price_volume_correlation_window must be within the relative_volume_windows."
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
        

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class VolumeCache:
    """
    Frequently used columns.
    Avoids repeated dataframe indexing.
    """
    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series
    volume: pd.Series
    returns: pd.Series
    typical_price: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class VolumeFeatures(BaseFeatureGenerator):
    """
    Production-quality volume feature generator.
    This class implements seven sequential feature groups.
    Planned
    -------
        □ Classical indicators
        □ Relative volume
        □ Volume trend
        □ Price-volume interaction
        □ Money flow
        □ Volume intelligence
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
            feature_prefix= "Volume",
            tags=("volume", "liquidity", "money_flow"),
            feature_names = []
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

        data = df.copy() if self._config.copy else df

        # Reset metadata for this transformation.
        self._reset_feature_tracking()

        cache = self._build_cache(data)

        ###################################################################
        # Future iterations
        ###################################################################

        data = self._classical_indicators(data, cache)

        data = self._relative_volume(data, cache)

        data = self._price_volume_features(data, cache)

        data = self._volume_trend_features(data, cache)

        data = self._money_flow_intelligence(data, cache)

        data = self._volume_intelligence(data)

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
            VOLUME,
        )

        missing = [column for column in required if column not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    ###########################################################################
    # Cache
    ###########################################################################

    @staticmethod
    def _build_cache(
        df: pd.DataFrame,
    ) -> VolumeCache:
        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        volume = df[VOLUME]

        return VolumeCache(
            open=df[OPEN],
            high=high,
            low=low,
            close=close,
            volume=volume,
            returns=close.pct_change(),
            typical_price=(high + low + close) / 3.0,
        )

    ###########################################################################
    # Utilities
    ###########################################################################

    @staticmethod
    def rolling_zscore(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Rolling z-score using only current and historical observations.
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

    @staticmethod
    def rolling_slope(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Rolling least-squares slope.

        The method is scale preserving; later volume-trend features
        should normalize the resulting slope before exposing it as a
        cross-stock ML feature.
        """

        if window < 2:
            raise ValueError(
                "Rolling slope window must be >= 2."
            )

        x = np.arange(
            window,
            dtype=np.float64,
        )

        x_centered = (
            x - x.mean()
        )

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

    @staticmethod
    def rolling_percentile(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Percentile rank of the current observation in its trailing window.

        Result
        ------
        Values are approximately in [0, 1].
        """

        return (
            series
            .rolling(
                window=window,
                min_periods=window,
            )
            .rank(
                method="average",
                pct=True,
            )
        )

    @staticmethod
    def _fill_missing(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Replace infinities and optionally fill missing values.
        """

        df = df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        return df

    @staticmethod
    def _consecutive_true_count(
        condition: pd.Series,
    ) -> pd.Series:
        """
        Return current run length of consecutive True observations.

        Example
        -------
        False, True, True, False, True
            ->
        0, 1, 2, 0, 1
        """

        boolean = (
            condition
            .fillna(False)
            .astype(bool)
        )

        groups = (
            ~boolean
        ).cumsum()

        return (
            boolean
            .groupby(groups)
            .cumsum()
        )

    ###############################################################################
    # Iteration 2
    # Classical Volume Indicators
    ###############################################################################

    def _classical_indicators(
        self,
        df: pd.DataFrame,
        cache: VolumeCache,
    ) -> pd.DataFrame:
        """
        Generate the classical volume and money-flow indicators.

        Indicators
        ----------
        MFI_14
            14-period Money Flow Index.

        CMF_20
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
            postfix=str({self._config.mfi_length}),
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
        cache: VolumeCache,
    ) -> pd.DataFrame:
        """
        Generate relative-volume and abnormal-volume features.

        The objective of this feature group is to measure current
        trading activity relative to the stock's own historical
        trading-volume distribution.

        Generated features
        ------------------
        RelativeVolume_5
        RelativeVolume_20
        RelativeVolumeMedian_20
        VolumeZScore_20
        LogVolumeZScore_20
        VolumePercentile_20
        VolumeChange_1
        VolumeChange_5
        VolumeShortLongRatio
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

        volume = cache.volume.astype(np.float32)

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
                values=self.rolling_zscore(volume, window),
                postfix=str(window)
            )

            self._add_feature(
                df=df,
                name="LogVolumeZScore",
                values=self.rolling_zscore(log_volume, window),
                postfix=str(window)
            )

        ###############################################################
        # Rolling Percentile
        ###############################################################

        for window in self._config.volume_percentile_windows:

            self._add_feature(
                df=df,
                name="VolumePercentile",
                values=self.rolling_percentile(volume, window),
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
            name="VolumeShortLongRatio",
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

        volume_zscore_20 = self.get_feature(df, "VolumeZScore", str(long_window))
        relative_volume_20 = self.get_feature(df, "RelativeVolume", str(long_window))

        volume_spike_score = np.tanh(volume_zscore_20.clip(lower=0.0) / 2.0)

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
                (relative_volume_20 > spike_threshold)
                 |
                 (volume_zscore_20 > spike_threshold)
        )

        self._add_feature(
            df=df,
            name="VolumeSpike",
            values=spike,
            dtype="int8",
            valid_range=(0, 1),
        )

        # =================================================================
        # 13. Low-volume regime
        #
        # Bottom 20% of recent trading activity.
        # =================================================================

        volume_percentile_20 = self.get_feature(df, "VolumePercentile", str(long_window))

        low_volume = volume_percentile_20 <= 0.20

        self._add_feature(
            df=df,
            name="LowVolume",
            values=low_volume,
            dtype="int8",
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
            relative_volume_20,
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
    # Iteration 4
    # Price-Volume Interaction Features
    ###############################################################################

    def _price_volume_features(
        self,
        df: pd.DataFrame,
        cache: VolumeCache,
    ) -> pd.DataFrame:
        """
        Generate price-volume interaction features.

        This feature group describes whether trading activity confirms,
        contradicts, absorbs, or potentially exhausts current price movement.

        Generated features
        ------------------
        PriceVolumeCorrelation_20
        SignedVolumeCorrelation_20

        UpVolumeRatio_20
        DownVolumeRatio_20
        UpDownVolumeBalance_20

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

        volume = cache.volume.astype("float64")
        returns = cache.returns.astype("float64")

        high = cache.high
        low = cache.low
        close = cache.close

        window = self._config.price_volume_window

        # -----------------------------------------------------------------
        # Retrieve previously generated relative-volume features.
        # -----------------------------------------------------------------

        relative_volume_20 = self.get_feature(
            df,
            "RelativeVolume",
            postfix=str(window),
        ).astype("float64")

        volume_spike_score = self.get_feature(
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
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 3-5. Up / Down volume distribution
        # =================================================================

        up_volume = volume.where(
            returns > 0.0,
            0.0,
        )

        down_volume = volume.where(
            returns < 0.0,
            0.0,
        )

        total_volume = volume.rolling(
            window=window,
            min_periods=window,
        ).sum()

        rolling_up_volume = up_volume.rolling(
            window=window,
            min_periods=window,
        ).sum()

        rolling_down_volume = down_volume.rolling(
            window=window,
            min_periods=window,
        ).sum()

        up_volume_ratio = rolling_up_volume / (total_volume + EPS)

        down_volume_ratio = rolling_down_volume / (total_volume + EPS)

        up_down_balance = up_volume_ratio - down_volume_ratio

        self._add_feature(
            df=df,
            name="UpVolumeRatio",
            values=up_volume_ratio,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="DownVolumeRatio",
            values=down_volume_ratio,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        self._add_feature(
            df=df,
            name="UpDownVolumeBalance",
            values=up_down_balance,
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
            window=20,
            min_periods=20,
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
    # Iteration 5
    # Volume Trend Features
    ###############################################################################

    def _volume_trend_features(
        self,
        df: pd.DataFrame,
        cache: VolumeCache,
    ) -> pd.DataFrame:
        """
        Generate volume-trend and participation-dynamics features.

        Generated features
        ------------------
        VolumeSlope_5
        NormalizedVolumeSlope_5
        VolumeAcceleration_5

        VolumeEMA_5_Ratio
        VolumeEMA_20_Ratio
        VolumeEMAAlignment

        ConsecutiveHigherVolume
        ConsecutiveLowerVolume

        VolumeTrendStrength
        VolumeTrendConsistency_5

        VolumeExpansionPersistence_5
        VolumeCompressionPersistence_5

        VolumeMomentum_5
        VolumeMomentum_10

        LogVolumeSlope_5

        RelativeVolumeSlope_5

        VolumeTrendZScore_20

        VolumeTrendPercentile_20
        """

        volume = cache.volume.astype("float64")

        trend_window: int = 5

        # =================================================================
        # Shared rolling quantities
        # =================================================================

        ema5 = volume.ewm(
            span=5,
            adjust=False,
        ).mean()

        ema20 = volume.ewm(
            span=20,
            adjust=False,
        ).mean()

        sma20 = volume.rolling(
            window=20,
            min_periods=20,
        ).mean()

        std20 = volume.rolling(
            window=20,
            min_periods=20,
        ).std()

        # =================================================================
        # 1. Raw rolling volume slope
        # =================================================================

        volume_slope = self.rolling_slope(
            volume,
            trend_window,
        )

        self._add_feature(
            df=df,
            name="VolumeSlope",
            values=volume_slope,
        )

        # =================================================================
        # 2. Normalized volume slope
        #
        # Raw volume slope is not comparable between stocks.
        # Normalize by the recent EMA level.
        # =================================================================

        normalized_slope = volume_slope / (ema5 + EPS)

        self._add_feature(
            df=df,
            name="NormalizedVolumeSlope",
            values=normalized_slope,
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
        )

        # =================================================================
        # 4. Current Volume / EMA(5)
        # =================================================================

        volume_ema5_ratio = volume / (ema5 + EPS)

        self._add_feature(
            df=df,
            name="VolumeEMA",
            postfix="5_Ratio",
            values=volume_ema5_ratio,
            valid_range=(0.0, None),
        )

        # =================================================================
        # 5. Current Volume / EMA(20)
        # =================================================================

        volume_ema20_ratio = volume / (ema20 + EPS)

        self._add_feature(
            df=df,
            name="VolumeEMA",
            postfix="20_Ratio",
            values=volume_ema20_ratio,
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

        ema_alignment = ema5 / (ema20 + EPS) - 1.0

        self._add_feature(
            df=df,
            name="VolumeEMAAlignment",
            values=ema_alignment,
        )

        # =================================================================
        # 7. Consecutive higher-volume sessions
        # =================================================================

        higher_volume = volume > volume.shift(1)

        consecutive_higher = self._consecutive_true_count(higher_volume)

        self._add_feature(
            df=df,
            name="ConsecutiveHigherVolume",
            values=consecutive_higher,
            dtype=self.int_dtype,
            valid_range=(0, None),
        )

        # =================================================================
        # 8. Consecutive lower-volume sessions
        # =================================================================

        lower_volume = volume < volume.shift(1)

        consecutive_lower = self._consecutive_true_count(lower_volume)

        self._add_feature(
            df=df,
            name="ConsecutiveLowerVolume",
            values=consecutive_lower,
            dtype=self.int_dtype,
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
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # Retrieve RelativeVolume_20 from Iteration 3
        # =================================================================

        relative_volume_20 = self.get_feature(
            df,
            "RelativeVolume",
            postfix="20",
        ).astype("float64")

        # =================================================================
        # 11. Expansion persistence
        #
        # Fraction of recent sessions with above-average volume.
        # =================================================================

        expansion_state = relative_volume_20 > 1.0

        expansion_persistence = (
            expansion_state.astype(np.float32)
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
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        # =================================================================
        # 12. Compression persistence
        #
        # Fraction of recent sessions with below-average volume.
        # =================================================================

        compression_state = relative_volume_20 < 1.0

        compression_persistence = (
            compression_state.astype(np.float32)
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
        # 13. Volume Momentum 5
        #
        # Percentage change in volume over five bars.
        # =================================================================

        volume_momentum_5 = volume / (volume.shift(5) + EPS) - 1.0

        self._add_feature(
            df=df,
            name="VolumeMomentum",
            postfix="5",
            values=volume_momentum_5,
        )

        # =================================================================
        # 14. Volume Momentum 10
        # =================================================================

        volume_momentum_10 = volume / (volume.shift(10) + EPS) - 1.0

        self._add_feature(
            df=df,
            name="VolumeMomentum",
            postfix="10",
            values=volume_momentum_10,
        )

        # =================================================================
        # 15. Log-volume slope
        #
        # More robust than raw-volume slope under very large volume spikes.
        # =================================================================

        log_volume = pd.Series(np.log1p(volume))

        log_volume_slope = self.rolling_slope(
            log_volume,
            trend_window,
        )

        self._add_feature(
            df=df,
            name="LogVolumeSlope",
            values=log_volume_slope,
        )

        # =================================================================
        # 16. Relative Volume Slope
        #
        # Trend of normalized participation rather than raw volume.
        # =================================================================

        relative_volume_slope = self.rolling_slope(
            relative_volume_20,
            trend_window,
        )

        self._add_feature(
            df=df,
            name="RelativeVolumeSlope",
            values=relative_volume_slope,
        )

        # =================================================================
        # 17. Volume Trend Z-score
        #
        # Measures whether current volume is statistically above/below
        # its rolling baseline.
        # =================================================================

        volume_trend_zscore = (volume - sma20) / (std20 + EPS)

        self._add_feature(
            df=df,
            name="VolumeTrendZScore",
            values=volume_trend_zscore,
        )

        # =================================================================
        # 18. Volume Trend Percentile
        #
        # Percentile of normalized slope over trailing 20 sessions.
        # =================================================================

        volume_trend_percentile = self.rolling_percentile(
            normalized_slope,
            20,
        )

        self._add_feature(
            df=df,
            name="VolumeTrendPercentile",
            values=volume_trend_percentile,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 6
    # Money Flow Intelligence
    ###############################################################################

    def _money_flow_intelligence(
        self,
        df: pd.DataFrame,
        cache: VolumeCache,
    ) -> pd.DataFrame:
        """
        Generate high-level money-flow intelligence features.

        This layer transforms the classical indicators produced in
        Iteration 2 into normalized, cross-stock comparable features.

        Generated features
        ------------------
        MFINormalized
        CMFNormalized

        OBVZScore_20
        ADZScore_20

        OBVSlope_10
        ADSlope_10

        NormalizedOBVSlope_10
        NormalizedADSlope_10

        MoneyFlowStrength
        MoneyFlowDirection
        MoneyFlowAgreement
        MoneyFlowPersistence
        MoneyFlowAcceleration

        BullishMoneyFlowStrength
        BearishMoneyFlowStrength

        MoneyFlowTrendConsistency_10
        MoneyFlowConflict

        MoneyFlowQuality
        MoneyFlowComposite
        """

        # =================================================================
        # Retrieve classical indicators from Iteration 2
        # =================================================================

        mfi = self.get_feature(
            df,
            "MFI",
            postfix=str(self._config.mfi_length),
        ).astype("float64")

        cmf = self.get_feature(
            df,
            "CMF",
            postfix=str(self._config.cmf_length),
        ).astype("float64")

        obv = self.get_feature(
            df,
            "OBV",
        ).astype("float64")

        ad = self.get_feature(
            df,
            "AD",
        ).astype("float64")

        # =================================================================
        # Retrieve supporting features from previous iterations
        # =================================================================

        relative_volume_20 = self.get_feature(
            df,
            "RelativeVolume",
            postfix="20",
        ).astype("float64")

        volume_trend_strength = self.get_feature(
            df,
            "VolumeTrendStrength",
        ).astype("float64")

        net_pressure = self.get_feature(
            df,
            "NetPressure",
        ).astype("float64")

        confirmation_score = self.get_feature(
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

        obv_zscore_20 = self.rolling_zscore(
            obv,
            20,
        ).clip(-4.0, 4.0)

        self._add_feature(
            df=df,
            name="OBVZScore",
            values=obv_zscore_20,
        )

        # =================================================================
        # 4. AD rolling z-score
        # =================================================================

        ad_zscore_20 = self.rolling_zscore(
            ad,
            20,
        ).clip(-4.0, 4.0)

        self._add_feature(
            df=df,
            name="ADZScore",
            values=ad_zscore_20,
        )

        # =================================================================
        # 5. OBV slope
        # =================================================================

        obv_slope_10 = self.rolling_slope(
            obv,
            10,
        )

        self._add_feature(
            df=df,
            name="OBVSlope",
            values=obv_slope_10,
        )

        # =================================================================
        # 6. AD slope
        # =================================================================

        ad_slope_10 = self.rolling_slope(
            ad,
            10,
        )

        self._add_feature(
            df=df,
            name="ADSlope",
            values=ad_slope_10,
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
                window=20,
                min_periods=20,
            )
            .mean()
        )

        normalized_obv_slope = obv_slope_10 / (obv_change_scale + EPS)

        normalized_obv_slope = pd.Series(np.tanh(normalized_obv_slope))

        self._add_feature(
            df=df,
            name="NormalizedOBVSlope",
            values=normalized_obv_slope,
            valid_range=(-1.0, 1.0),
        )

        # =================================================================
        # 8. Normalize AD slope
        # =================================================================

        ad_change_scale = (
            ad.diff()
            .abs()
            .rolling(
                window=20,
                min_periods=20,
            )
            .mean()
        )

        normalized_ad_slope = ad_slope_10 / (ad_change_scale + EPS)

        normalized_ad_slope = pd.Series(np.tanh(normalized_ad_slope))

        self._add_feature(
            df=df,
            name="NormalizedADSlope",
            values=normalized_ad_slope,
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

        money_flow_components = np.column_stack(
            [
                mfi_normalized,
                cmf_normalized,
                normalized_obv_slope,
                normalized_ad_slope,
                net_pressure,
            ]
        )

        money_flow_strength = np.nanmean(
            money_flow_components,
            axis=1,
        )

        money_flow_strength = pd.Series(np.clip(
            money_flow_strength,
            -1.0,
            1.0,
        ))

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
            values=money_flow_direction.astype(np.int8),
            dtype=self.int_dtype,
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

        component_directions = np.column_stack(
            [
                np.sign(mfi_normalized),
                np.sign(cmf_normalized),
                np.sign(normalized_obv_slope),
                np.sign(normalized_ad_slope),
                np.sign(net_pressure),
            ]
        )

        money_flow_agreement = np.abs(
            np.nanmean(
                component_directions,
                axis=1,
            )
        )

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

        improving_components = np.column_stack(
            [
                (mfi_normalized.diff() > 0).astype(float),
                (cmf_normalized.diff() > 0).astype(float),
                (normalized_obv_slope.diff() > 0).astype(float),
                (normalized_ad_slope.diff() > 0).astype(float),
                (net_pressure.diff() > 0).astype(float),
            ]
        )

        money_flow_persistence = np.nanmean(
            improving_components,
            axis=1,
        )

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

        flow_increasing = money_flow_series.diff() > 0

        money_flow_consistency = (
            flow_increasing.astype(np.float32)
            .rolling(
                window=10,
                min_periods=10,
            )
            .mean()
        )

        self._add_feature(
            df=df,
            name="MoneyFlowTrendConsistency",
            values=money_flow_consistency,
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

        participation = np.tanh(np.log1p(relative_volume_20.clip(lower=0.0)))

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
    # Iteration 7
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

        relative_volume = self.get_feature(
            df,
            "RelativeVolume",
            postfix="20",
        ).astype("float64")

        volume_percentile = self.get_feature(
            df,
            "VolumePercentile",
            postfix="20",
        ).astype("float64")

        volume_spike_score = self.get_feature(
            df,
            "VolumeSpikeScore",
        ).astype("float64")

        volume_expansion = self.get_feature(
            df,
            "VolumeExpansion",
        ).astype("float64")

        volume_compression = self.get_feature(
            df,
            "VolumeCompression",
        ).astype("float64")

        # =================================================================
        # Retrieve price-volume interaction features
        # =================================================================

        confirmation_score = self.get_feature(
            df,
            "VolumeConfirmationScore",
        ).astype("float64")

        accumulation_pressure = self.get_feature(
            df,
            "AccumulationPressure",
        ).astype("float64")

        distribution_pressure = self.get_feature(
            df,
            "DistributionPressure",
        ).astype("float64")

        net_pressure = self.get_feature(
            df,
            "NetPressure",
        ).astype("float64")

        bullish_absorption = self.get_feature(
            df,
            "BullishAbsorption",
        ).astype("float64")

        bearish_absorption = self.get_feature(
            df,
            "BearishAbsorption",
        ).astype("float64")

        bullish_exhaustion = self.get_feature(
            df,
            "BullishExhaustion",
        ).astype("float64")

        bearish_exhaustion = self.get_feature(
            df,
            "BearishExhaustion",
        ).astype("float64")

        # =================================================================
        # Retrieve trend features
        # =================================================================

        volume_trend_strength = self.get_feature(
            df,
            "VolumeTrendStrength",
        ).astype("float64")

        volume_trend_consistency = self.get_feature(
            df,
            "VolumeTrendConsistency",
        ).astype("float64")

        expansion_persistence = self.get_feature(
            df,
            "VolumeExpansionPersistence",
        ).astype("float64")

        relative_volume_slope = self.get_feature(
            df,
            "RelativeVolumeSlope",
        ).astype("float64")

        # =================================================================
        # Retrieve money-flow intelligence
        # =================================================================

        money_flow_strength = self.get_feature(
            df,
            "MoneyFlowStrength",
        ).astype("float64")

        money_flow_agreement = self.get_feature(
            df,
            "MoneyFlowAgreement",
        ).astype("float64")

        money_flow_persistence = self.get_feature(
            df,
            "MoneyFlowPersistence",
        ).astype("float64")

        money_flow_quality = self.get_feature(
            df,
            "MoneyFlowQuality",
        ).astype("float64")

        money_flow_composite = self.get_feature(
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

        direction_matrix = np.column_stack(
            [
                np.sign(money_flow_strength),
                np.sign(confirmation_score),
                np.sign(net_pressure),
                np.sign(volume_trend_strength),
                np.sign(money_flow_composite),
            ]
        )

        volume_agreement = np.abs(
            np.nanmean(
                direction_matrix,
                axis=1,
            )
        )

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


