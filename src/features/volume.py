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

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from .configuration import resolve_feature_config, validate_common_config


###############################################################################
# Constants
###############################################################################

EPS = 1e-12

VOLUME_Z_WINDOW = 20

RELATIVE_VOLUME_WINDOWS = (5, 20)

VOLUME_SLOPE_WINDOW = 5

MONEY_FLOW_WINDOW = 20

###############################################################################
# Classical Indicator Parameters
###############################################################################

MFI_LENGTH = 14

CMF_LENGTH = 20


###############################################################################
# Configuration
###############################################################################


@dataclass(frozen=True, slots=True)
class VolumeConfig:
    """
    Configuration of the volume feature engine.
    """

    enabled: bool = True

    dtype: str = "float32"

    fillna: bool = False

    copy: bool = True

    def __post_init__(self) -> None:
        validate_common_config(self)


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

    Current implementation
    ----------------------
    ✔ Infrastructure

    Planned
    -------
    □ Classical indicators
    □ Relative volume
    □ Volume trend
    □ Price-volume interaction
    □ Money flow
    □ Volume intelligence
    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
        self,
        config: VolumeConfig | None = None,
    ) -> None:
        self.config = resolve_feature_config(config, VolumeConfig)
        super().__init__(
            FeatureMetadata(
                name="VolumeFeatures",
                category="volume",
                description="Volume and money-flow feature generator.",
                feature_prefix="Volume",
                tags=("volume", "liquidity", "money_flow"),
            ),
            configuration=self.config,
        )

        self._indicator_columns: list[str] = []

    ###########################################################################
    # Public API
    ###########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """
        Construct all volume features.

        Parameters
        ----------
        df : DataFrame

        Returns
        -------
        DataFrame
        """

        if not self.enabled:
            return self.disabled_frame(df)
        source_columns = tuple(df.columns)
        self._validate(df)

        data = df.copy() if self.config.copy else df

        cache = self._build_cache(data)

        ###################################################################
        # Future iterations
        ###################################################################

        data = self._classical_indicators(data, cache)
        data = self._relative_volume(data, cache)
        data = self._volume_trend(data, cache)
        data = self._price_volume_interaction(data, cache)
        data = self._money_flow_intelligence(data, cache)
        data = self._volume_intelligence(data)

        if self.config.fillna:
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
        Rolling z-score.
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
    def slope(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Rolling linear regression slope.

        Uses a least-squares fit over each rolling window.
        """

        x = np.arange(window, dtype=np.float64)
        x_mean = x.mean()
        x_centered = x - x_mean
        denom = np.sum(x_centered**2)

        def _slope(values: np.ndarray) -> float:
            y = np.asarray(values, dtype=np.float64)
            y_mean = y.mean()
            return np.sum((y - y_mean) * x_centered) / denom

        return (
            series.rolling(window, min_periods=window)
            .apply(_slope, raw=True)
            .astype(np.float32)
        )

    @staticmethod
    def rolling_percentile(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Percentile rank of the most recent value within the rolling window.
        """

        def _percentile(values: np.ndarray) -> float:
            last = values[-1]
            return np.mean(values <= last)

        return (
            series.rolling(window, min_periods=window)
            .apply(_percentile, raw=True)
            .astype(np.float32)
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
        Compute the classical volume indicators using pandas-ta.

        Generated Features
        ------------------
        MFI_14
        CMF_20
        OBV
        AD
        """

        ###############################################################
        # Money Flow Index
        ###############################################################

        self.add_feature(
            df=df,
            name="MFI_14",
            values=pd.Series(
                ta.mfi(
                    high=cache.high,
                    low=cache.low,
                    close=cache.close,
                    volume=cache.volume,
                    length=MFI_LENGTH,
                ).astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # Chaikin Money Flow
        ###############################################################

        self.add_feature(
            df=df,
            name="CMF_20",
            values=pd.Series(
                ta.cmf(
                    high=cache.high,
                    low=cache.low,
                    close=cache.close,
                    volume=cache.volume,
                    length=CMF_LENGTH,
                ).astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # On Balance Volume
        ###############################################################

        self.add_feature(
            df=df,
            name="OBV",
            values=pd.Series(
                ta.obv(close=cache.close, volume=cache.volume).astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # Accumulation / Distribution Line
        ###############################################################

        self.add_feature(
            df=df,
            name="AD",
            values=pd.Series(
                ta.ad(
                    high=cache.high,
                    low=cache.low,
                    close=cache.close,
                    volume=cache.volume,
                ).astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # Register indicator columns for later iterations
        ###############################################################

        self._indicator_columns = [
            "MFI_14",
            "CMF_20",
            "OBV",
            "AD",
        ]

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
        Construct relative volume features.

        Features
        --------
        RelativeVolume5
        RelativeVolume20
        VolumeZScore20
        VolumePercentile20
        VolumeSpike
        """

        volume = cache.volume.astype(np.float32)

        ###############################################################
        # Relative Volume
        ###############################################################

        sma5 = volume.rolling(
            5,
            min_periods=5,
        ).mean()

        sma20 = volume.rolling(
            20,
            min_periods=20,
        ).mean()

        self.add_feature(
            df=df,
            name="RelativeVolume5",
            values=pd.Series(
                (volume / (sma5 + EPS)).astype(np.float32), index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name="RelativeVolume20",
            values=pd.Series(
                (volume / (sma20 + EPS)).astype(np.float32), index=df.index
            ),
        )

        ###############################################################
        # Rolling Z-score
        ###############################################################

        self.add_feature(
            df=df,
            name="VolumeZScore20",
            values=pd.Series(
                self.rolling_zscore(volume, 20).astype(np.float32), index=df.index
            ),
        )

        ###############################################################
        # Rolling Percentile
        ###############################################################

        self.add_feature(
            df=df,
            name="VolumePercentile20",
            values=pd.Series(
                self.rolling_percentile(volume, 20).astype(np.float32), index=df.index
            ),
        )

        ###############################################################
        # Abnormal Volume Detection
        #
        # Volume is considered a spike if:
        #   RelativeVolume20 > 2
        #   OR
        #   ZScore > 2
        ###############################################################

        spike = (df["RelativeVolume20"] > 2.0) | (df["VolumeZScore20"] > 2.0)

        self.add_feature(
            df=df,
            name="VolumeSpike",
            values=pd.Series(spike.astype(np.int8), index=df.index),
        )

        return df

    ###############################################################################
    # Iteration 4
    # Price–Volume Interaction
    ###############################################################################

    def _price_volume_interaction(
        self,
        df: pd.DataFrame,
        cache: VolumeCache,
    ) -> pd.DataFrame:
        """
        Construct price-volume interaction features.

        Features
        --------
        PriceVolumeCorrelation20
        UpVolumeRatio20
        DownVolumeRatio20
        PriceVolumeEfficiency
        PriceConfirmedByVolume
        """

        close = cache.close
        volume = cache.volume.astype(np.float32)

        ###############################################################
        # Daily Return
        ###############################################################

        returns = close.pct_change()

        ###############################################################
        # 1. Rolling Price-Volume Correlation
        ###############################################################

        relative_volume = df["RelativeVolume20"]

        self.add_feature(
            df=df,
            name="PriceVolumeCorrelation20",
            values=pd.Series(
                returns.rolling(20, min_periods=20)
                .corr(relative_volume)
                .astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # 2. Up Volume Ratio
        ###############################################################

        up_volume = volume.where(
            returns > 0.0,
            0.0,
        )

        total_volume = volume.rolling(
            20,
            min_periods=20,
        ).sum()

        self.add_feature(
            df=df,
            name="UpVolumeRatio20",
            values=pd.Series(
                (
                    up_volume.rolling(20, min_periods=20).sum() / (total_volume + EPS)
                ).astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # 3. Down Volume Ratio
        ###############################################################

        down_volume = volume.where(
            returns < 0.0,
            0.0,
        )

        self.add_feature(
            df=df,
            name="DownVolumeRatio20",
            values=pd.Series(
                (
                    down_volume.rolling(20, min_periods=20).sum() / (total_volume + EPS)
                ).astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # 4. Price-Volume Efficiency
        ###############################################################

        self.add_feature(
            df=df,
            name="PriceVolumeEfficiency",
            values=pd.Series(
                (returns.abs() / (relative_volume + EPS)).astype(np.float32),
                index=df.index,
            ),
        )

        ###############################################################
        # 5. Price Confirmed by Volume
        #
        # Bullish confirmation:
        #     Positive return
        #     Relative volume > 1.2
        #
        # Bearish confirmation:
        #     Negative return
        #     Relative volume > 1.2
        ###############################################################

        confirmation = (returns.abs() > 0.0) & (relative_volume > 1.20)

        self.add_feature(
            df=df,
            name="PriceConfirmedByVolume",
            values=pd.Series(confirmation.astype(np.int8), index=df.index),
        )

        return df

    ###############################################################################
    # Iteration 5
    # Volume Trend Features
    ###############################################################################

    def _volume_trend(
        self,
        df: pd.DataFrame,
        cache: VolumeCache,
    ) -> pd.DataFrame:
        """
        Construct volume trend features.

        Features
        --------
        VolumeSlope5
        VolumeEMA5Ratio
        ConsecutiveHigherVolume
        VolumeAcceleration
        """

        volume = cache.volume.astype(np.float32)

        ##################################################################
        # 1. Volume Trend Slope
        ##################################################################

        slope = self.slope(
            volume,
            VOLUME_SLOPE_WINDOW,
        )

        self.add_feature(
            df=df,
            name="VolumeSlope5",
            values=pd.Series(slope.astype(np.float32), index=df.index),
        )

        ##################################################################
        # 2. Relative to EMA(5)
        ##################################################################

        ema5 = volume.ewm(
            span=5,
            adjust=False,
        ).mean()

        self.add_feature(
            df=df,
            name="VolumeEMA5Ratio",
            values=pd.Series(
                (volume / (ema5 + EPS)).astype(np.float32), index=df.index
            ),
        )

        ##################################################################
        # 3. Consecutive Higher Volume
        ##################################################################

        higher = volume.gt(volume.shift())

        group = higher.ne(higher.shift()).cumsum()

        consecutive = higher.groupby(group).cumsum().astype(np.int16)

        consecutive = consecutive.where(higher, 0)

        self.add_feature(
            df=df,
            name="ConsecutiveHigherVolume",
            values=pd.Series(consecutive.astype(np.int16), index=df.index),
        )

        ##################################################################
        # 4. Volume Acceleration
        ##################################################################

        self.add_feature(
            df=df,
            name="VolumeAcceleration",
            values=pd.Series(slope.diff().astype(np.float32), index=df.index),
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
        High-level money flow intelligence.

        Produces
        --------
        MoneyFlowStrength
        MoneyFlowAgreement
        MoneyFlowPersistence
        MoneyFlowQuality
        """

        ###############################################################
        # Normalize cumulative indicators
        ###############################################################

        obv_norm = self.rolling_zscore(df["OBV"], 20).clip(-3.0, 3.0) / 3.0

        ad_norm = self.rolling_zscore(df["AD"], 20).clip(-3.0, 3.0) / 3.0

        ###############################################################
        # Normalize oscillators
        ###############################################################

        mfi_norm = (df["MFI_14"] - 50.0) / 50.0

        cmf_norm = df["CMF_20"].clip(-1.0, 1.0)

        ###############################################################
        # 1. Money Flow Strength
        ###############################################################

        strength = np.column_stack(
            [
                mfi_norm,
                cmf_norm,
                obv_norm,
                ad_norm,
            ]
        )

        self.add_feature(
            df=df,
            name="MoneyFlowStrength",
            values=pd.Series(
                np.nanmean(strength, axis=1).astype(np.float32), index=df.index
            ),
        )

        ###############################################################
        # 2. Money Flow Agreement
        ###############################################################

        direction = np.column_stack(
            [
                np.sign(mfi_norm),
                np.sign(cmf_norm),
                np.sign(obv_norm),
                np.sign(ad_norm),
            ]
        )

        self.add_feature(
            df=df,
            name="MoneyFlowAgreement",
            values=pd.Series(
                np.abs(np.nanmean(direction, axis=1)).astype(np.float32), index=df.index
            ),
        )

        ###############################################################
        # 3. Money Flow Persistence
        ###############################################################

        improving = np.column_stack(
            [
                (mfi_norm.diff() > 0).astype(np.float32),
                (cmf_norm.diff() > 0).astype(np.float32),
                (obv_norm.diff() > 0).astype(np.float32),
                (ad_norm.diff() > 0).astype(np.float32),
            ]
        )

        self.add_feature(
            df=df,
            name="MoneyFlowPersistence",
            values=pd.Series(
                np.nanmean(improving, axis=1).astype(np.float32), index=df.index
            ),
        )

        ###############################################################
        # 4. Money Flow Quality
        ###############################################################

        quality = (
            df["MoneyFlowStrength"]
            * df["MoneyFlowAgreement"]
            * (0.5 + 0.5 * df["MoneyFlowPersistence"])
        )

        self.add_feature(
            df=df,
            name="MoneyFlowQuality",
            values=pd.Series(
                quality.clip(-1.0, 1.0).astype(np.float32), index=df.index
            ),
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
        Construct the final high-level volume features.

        Produces
        --------
        VolumeConfidence
        VolumeCompositeScore
        """

        ####################################################################
        # Normalize Relative Volume
        ####################################################################

        rv = np.tanh(np.log1p(df["RelativeVolume20"]))

        ####################################################################
        # Normalize Trend
        ####################################################################

        trend = np.tanh(df["VolumeSlope5"])

        ####################################################################
        # Normalize Price Confirmation
        ####################################################################

        confirmation = df["PriceConfirmedByVolume"].replace(-1, 1).astype(np.float32)

        ####################################################################
        # Normalize Money Flow Quality
        ####################################################################

        money_flow = (df["MoneyFlowQuality"] + 1.0) / 2.0

        ####################################################################
        # 1. Volume Confidence
        #
        # Measures how much the current trading activity supports
        # continuation of the current price movement.
        ####################################################################

        confidence = (
            0.30 * rv
            + 0.25 * money_flow
            + 0.25 * confirmation
            + 0.20 * (trend + 1.0) / 2.0
        )

        self.add_feature(
            df=df,
            name="VolumeConfidence",
            values=pd.Series(
                confidence.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        ####################################################################
        # 2. Final Composite Score
        ####################################################################

        composite = (
            0.35 * df["VolumeConfidence"]
            + 0.20 * df["MoneyFlowStrength"].clip(-1, 1).add(1).div(2)
            + 0.15 * df["MoneyFlowAgreement"]
            + 0.15 * df["MoneyFlowPersistence"]
            + 0.15 * df["PriceVolumeCorrelation20"].fillna(0).clip(-1, 1).add(1).div(2)
        )

        self.add_feature(
            df=df,
            name="VolumeCompositeScore",
            values=pd.Series(
                composite.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        return df
