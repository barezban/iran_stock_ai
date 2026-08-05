"""
===============================================================================
Ichimoku Features
===============================================================================

Machine-learning-oriented Ichimoku feature engineering.

This module computes the complete Ichimoku indicator using pandas-ta
and transforms it into causal, orthogonal ML features.

Design Principles
-----------------
1. Production quality
2. No look-ahead bias
3. Fully causal
4. Configuration-driven
5. Cached intermediate computations
6. pandas-ta backend

Iterations
----------
1. Infrastructure
2. Line Features
3. Cloud Features
4. Signal Features
5. Trend Features
6. Strength Features
7. Time Features
8. Ichimoku Intelligence
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from config.constants import (
    HIGH,
    LOW,
    CLOSE,
)

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_positive_integer,
)

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class IchimokuConfig:
    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Ichimoku Parameters
    ###########################################################################

    tenkan: int = 9
    kijun: int = 26
    senkou: int = 52

    ###########################################################################
    # Feature Groups
    ###########################################################################

    include_line: bool = True
    include_cloud: bool = True
    include_signal: bool = True
    include_trend: bool = True
    include_strength: bool = True
    include_time: bool = True

    def __post_init__(self) -> None:
        validate_common_config(self)
        for name in (
            "include_line",
            "include_cloud",
            "include_signal",
            "include_trend",
            "include_strength",
            "include_time",
        ):
            
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
            
        periods = tuple(
            validate_positive_integer(name, getattr(self, name))
            for name in ("tenkan", "kijun", "senkou")
        )
        
        if periods != tuple(sorted(set(periods))):
            raise ValueError("tenkan, kijun, and senkou must be strictly increasing.")

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class IchimokuCache:
    ###########################################################################
    # Causal Ichimoku Lines
    ###########################################################################

    tenkan: pd.Series
    kijun: pd.Series
    senkou_a: pd.Series
    senkou_b: pd.Series
    chikou: pd.Series

    ###########################################################################
    # Derived
    ###########################################################################

    cloud_top: pd.Series
    cloud_bottom: pd.Series
    cloud_thickness: pd.Series

    ###########################################################################
    # Normalized distances
    ###########################################################################

    tenkan_distance: pd.Series
    kijun_distance: pd.Series
    cloud_distance: pd.Series
    cloud_mid: pd.Series
    cloud_bias: pd.Series
    trend_alignment: pd.Series

###############################################################################
# Generator
###############################################################################

class IchimokuFeatures(BaseFeatureGenerator):
    def __init__(
        self,
        config: IchimokuConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, IchimokuConfig)
        
        feature_metadata = FeatureMetadata(
            name="IchimokuFeatures",
            category="ichimoku",
            description="Causal Ichimoku feature generator.",
            feature_prefix="Ichimoku",
            tags=("price", "trend", "ichimoku"),
        )

        super().__init__(
            metadata=feature_metadata,
            configuration=self._config,
        )

    ###############################################################################
    # Public API
    ###############################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """Generate all Ichimoku features."""

        if not self.enabled:
            return self.disabled_frame(df)
        
        source_columns = tuple(df.columns)
        
        self._validate(df)

        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        ###########################################################################
        # Feature Generation Iterations
        ###########################################################################

        if self._config.include_line:
            data = self._line_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_cloud:
            data = self._cloud_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_signal:
            data = self._signal_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_trend:
            data = self._trend_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_strength:
            data = self._strength_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        if self._config.include_time:
            data = self._time_features(data, cache)
            data = self.flush_feature_batch(data, continue_batch=True)

        data = self._ichimoku_intelligence(data, cache)

        if self._config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

    ###############################################################################
    # Validation
    ###############################################################################

    def _validate(
        self,
        df: pd.DataFrame,
    ) -> None:
        required = (
            HIGH,
            LOW,
            CLOSE,
        )

        for column in required:
            if column not in df.columns:
                raise KeyError(f"Missing required column '{column}'.")

    ###############################################################################
    # Cache Builder
    ###############################################################################

    def _build_cache(
        self,
        df: pd.DataFrame,
    ) -> IchimokuCache:
        high = df[HIGH].astype(np.float64)
        low = df[LOW].astype(np.float64)
        price = df[CLOSE].astype(np.float64)

        # Use the unprojected values available at each observation. Plotting
        # Senkou spans forward would place today's information on a future row;
        # shifting those plotted values back is both unnecessary and fragile.
        tenkan = (
            (
                high.rolling(self._config.tenkan, min_periods=self._config.tenkan).max()
                + low.rolling(self._config.tenkan, min_periods=self._config.tenkan).min()
            )
            .div(2.0)
            .astype(np.float32)
        )
        kijun = (
            (
                high.rolling(self._config.kijun, min_periods=self._config.kijun).max()
                + low.rolling(self._config.kijun, min_periods=self._config.kijun).min()
            )
            .div(2.0)
            .astype(np.float32)
        )
        senkou_a = ((tenkan + kijun) / 2.0).astype(np.float32)
        senkou_b = (
            (
                high.rolling(self._config.senkou, min_periods=self._config.senkou).max()
                + low.rolling(self._config.senkou, min_periods=self._config.senkou).min()
            )
            .div(2.0)
            .astype(np.float32)
        )

        # A plotted Chikou span uses today's close on a historical row. For a
        # causal feature, retain the historical close as the comparison level.
        chikou = price.shift(self._config.kijun).astype(np.float32)

        ###########################################################################
        # Derived
        ###########################################################################

        cloud_top = np.maximum(
            senkou_a,
            senkou_b,
        ).astype(np.float32)

        cloud_bottom = np.minimum(
            senkou_a,
            senkou_b,
        ).astype(np.float32)

        cloud_thickness = (cloud_top - cloud_bottom).astype(np.float32)

        price = price.astype(np.float32)

        tenkan_distance = (price - tenkan) / (price + 1e-12)

        kijun_distance = (price - kijun) / (price + 1e-12)

        cloud_distance = np.where(
            price > cloud_top,
            (price - cloud_top) / (price + 1e-12),
            np.where(
                price < cloud_bottom,
                (price - cloud_bottom) / (price + 1e-12),
                0.0,
            ),
        ).astype(np.float32)

        cloud_mid = ((cloud_top + cloud_bottom) / 2.0).astype(np.float32)

        cloud_bias = ((senkou_a - senkou_b) / (cloud_thickness.abs() + 1e-12)).astype(
            np.float32
        )

        trend_alignment = (np.sign(tenkan - kijun) * np.sign(cloud_bias)).astype(
            np.float32
        )

        return IchimokuCache(
            tenkan=tenkan,
            kijun=kijun,
            senkou_a=senkou_a,
            senkou_b=senkou_b,
            chikou=chikou,
            cloud_top=cloud_top,
            cloud_bottom=cloud_bottom,
            cloud_thickness=cloud_thickness,
            tenkan_distance=tenkan_distance,
            kijun_distance=kijun_distance,
            cloud_distance=cloud_distance,
            cloud_mid=cloud_mid,
            cloud_bias=cloud_bias,
            trend_alignment=trend_alignment,
        )

    ###############################################################################
    # Utilities
    ###############################################################################

    @staticmethod
    def _fill_missing(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        return df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    @staticmethod
    def _normalized_slope(
        series: pd.Series,
        window: int = 3,
    ) -> pd.Series:
        """
        Normalized slope.

        Computes the average change per bar over the specified window,
        normalized by the absolute level of the series.
        """

        slope = series.diff(window) / (window * (series.abs() + 1e-12))

        return slope.astype(np.float32)

    @staticmethod
    def _distance_to_interval(
        value: pd.Series,
        lower: pd.Series,
        upper: pd.Series,
    ) -> pd.Series:
        """
        Signed normalized distance to an interval.

        Returns

            >0   above interval

             0   inside interval

            <0   below interval
        """

        above = (value - upper) / (value + 1e-12)

        below = (value - lower) / (value + 1e-12)

        distance = np.where(
            value > upper,
            above,
            np.where(
                value < lower,
                below,
                0.0,
            ),
        )

        return pd.Series(
            distance,
            index=value.index,
            dtype=np.float32,
        )

    @staticmethod
    def _tanh_clip(
        series: pd.Series,
        scale: float = 1.0,
    ) -> pd.Series:
        """
        Smoothly compress values into [-1, 1].

        Larger scale -> flatter curve.
        """

        return np.tanh(series / scale).astype(np.float32)

    @staticmethod
    def _smooth_score(
        *series: pd.Series,
    ) -> pd.Series:
        """
        Average several continuous scores and clip into [-1, 1].
        """

        score = np.mean(
            np.vstack([s.values for s in series]),
            axis=0,
        )

        return pd.Series(
            np.clip(score, -1.0, 1.0),
            index=series[0].index,
            dtype=np.float32,
        )

        ###############################################################################

    # Iteration 2
    # Line Features
    ###############################################################################

    def _line_features(
        self,
        df: pd.DataFrame,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate Ichimoku line features.

        Produced Features
        -----------------
        TenkanDistance

        KijunDistance

        TenkanSlope

        KijunSlope

        TKSpread

        TKRatio
        """

        ###########################################################################
        # 1. Price ↔ Tenkan distance
        ###########################################################################

        self.add_feature(
            df=df,
            name="TenkanDistance",
            values=pd.Series(cache.tenkan_distance, index=df.index),
        )

        ###########################################################################
        # 2. Price ↔ Kijun distance
        ###########################################################################

        self.add_feature(
            df=df,
            name="KijunDistance",
            values=pd.Series(cache.kijun_distance, index=df.index),
        )

        ###########################################################################
        # 3. Tenkan slope
        ###########################################################################

        self.add_feature(
            df=df,
            name="TenkanSlope",
            values=pd.Series(self._normalized_slope(cache.tenkan), index=df.index),
        )

        ###########################################################################
        # 4. Kijun slope
        ###########################################################################

        self.add_feature(
            df=df,
            name="KijunSlope",
            values=pd.Series(self._normalized_slope(cache.kijun), index=df.index),
        )

        ###########################################################################
        # 5. TK Spread
        ###########################################################################

        tk_spread = (cache.tenkan - cache.kijun) / (df[CLOSE] + 1e-12)

        self.add_feature(
            df=df,
            name="TKSpread",
            values=pd.Series(tk_spread.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 6. TK Ratio
        ###########################################################################

        tk_ratio = (cache.tenkan / (cache.kijun + 1e-12)) - 1.0

        self.add_feature(
            df=df,
            name="TKRatio",
            values=pd.Series(tk_ratio.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "TenkanDistance",
                "KijunDistance",
                "TenkanSlope",
                "KijunSlope",
                "TKSpread",
                "TKRatio",
            ]
        )

        return df

    ###############################################################################
    # Iteration 3
    # Cloud Features
    ###############################################################################

    def _cloud_features(
        self,
        df: pd.DataFrame,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate cloud features.

        Produced Features
        -----------------
        CloudThickness

        CloudThicknessNormalized

        DistanceToCloud

        CloudPosition

        CloudSlope

        CloudBias
        """

        ###########################################################################
        # 1. Cloud Thickness
        ###########################################################################

        self.add_feature(
            df=df,
            name="CloudThickness",
            values=pd.Series(cache.cloud_thickness, index=df.index),
        )

        ###########################################################################
        # 2. Normalized Cloud Thickness
        ###########################################################################

        normalized_thickness = cache.cloud_thickness / (df[CLOSE] + 1e-12)

        self.add_feature(
            df=df,
            name="CloudThicknessNormalized",
            values=pd.Series(normalized_thickness.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 3. Distance to Cloud
        ###########################################################################

        self.add_feature(
            df=df,
            name="DistanceToCloud",
            values=pd.Series(
                self._distance_to_interval(
                    df[CLOSE], cache.cloud_bottom, cache.cloud_top
                ),
                index=df.index,
            ),
        )

        ###########################################################################
        # 4. Cloud Position
        ###########################################################################

        cloud_position = (df[CLOSE] - cache.cloud_mid) / (
            cache.cloud_thickness.abs() + 1e-12
        )

        self.add_feature(
            df=df,
            name="CloudPosition",
            values=pd.Series(cloud_position.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 5. Cloud Slope
        ###########################################################################

        self.add_feature(
            df=df,
            name="CloudSlope",
            values=pd.Series(self._normalized_slope(cache.cloud_mid), index=df.index),
        )

        ###########################################################################
        # 6. Cloud Bias
        ###########################################################################

        self.add_feature(
            df=df,
            name="CloudBias",
            values=pd.Series(cache.cloud_bias, index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "CloudThickness",
                "CloudThicknessNormalized",
                "DistanceToCloud",
                "CloudPosition",
                "CloudSlope",
                "CloudBias",
            ]
        )

        return df

    @staticmethod
    def _bars_since(condition: pd.Series) -> pd.Series:
        """
        Number of consecutive bars since `condition`
        was last True.

        Parameters
        ----------
        condition : pd.Series
            Boolean Series where True indicates an event.

        Returns
        -------
        pd.Series
            float32 Series containing:

            0 : current bar is an event

            1 : event occurred one bar ago

            2 : event occurred two bars ago

            ...

            NaN : no event has occurred yet
        """

        condition = condition.fillna(False).astype(bool)

        result: NDArray[np.float32] = np.full(
            len(condition),
            np.nan,
            dtype=np.float32,
        )

        last_event: int | None = None

        for i, event in enumerate(condition):
            if event:
                last_event = i
                result[i] = 0.0

            elif last_event is not None:
                result[i] = float(i - last_event)

        return pd.Series(
            result,
            index=condition.index,
            dtype=np.float32,
        )

    @staticmethod
    def _consecutive_true(condition: pd.Series) -> pd.Series:
        """Return the causal length of the current consecutive true run."""
        normalized = condition.fillna(False).astype(bool)
        groups = (~normalized).cumsum()
        return normalized.groupby(groups).cumsum().astype(np.float32)

    @staticmethod
    def _cross(
        x: pd.Series,
        y: pd.Series,
    ) -> pd.Series:
        """
        Detect crossover of x above or below y.

        Returns True on either bullish or bearish cross.
        """

        previous = x.shift(1) - y.shift(1)

        current = x - y

        return previous * current < 0

    @staticmethod
    def _weighted_average(
        values: list[pd.Series],
        weights: list[float],
    ) -> pd.Series:
        """
        Weighted average of several feature series.

        Output is clipped into [-1, 1].
        """

        weight_array = np.asarray(
            weights,
            dtype=np.float32,
        )

        total: NDArray[np.float32] = np.zeros(
            len(values[0]),
            dtype=np.float32,
        )

        for value, weight in zip(values, weight_array):
            total += value.to_numpy(dtype=np.float32) * weight

        total /= weight_array.sum()

        return pd.Series(
            np.clip(total, -1.0, 1.0),
            index=values[0].index,
            dtype=np.float32,
        )

    ###############################################################################
    # Iteration 4
    # Signal Features
    ###############################################################################

    def _signal_features(
        self,
        df: pd.DataFrame,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate Ichimoku signal features.

        Produced Features
        -----------------
        TKCrossStrength

        PriceCloudStrength

        KumoBreakoutStrength

        FutureCloudBias

        ChikouStrength

        SignalAgreement
        """

        ###########################################################################
        # 1. TK Cross Strength
        ###########################################################################

        tk_cross = (cache.tenkan - cache.kijun) / (df[CLOSE] + 1e-12)

        tk_cross_strength = pd.Series(
            self._tanh_clip(tk_cross, scale=0.01), index=df.index
        )
        self.add_feature(
            df=df,
            name="TKCrossStrength",
            values=tk_cross_strength,
        )

        ###########################################################################
        # 2. Price vs Cloud
        ###########################################################################

        price_cloud = cache.cloud_distance / (
            cache.cloud_thickness.abs() / (df[CLOSE] + 1e-12) + 1e-12
        )

        price_cloud_strength = pd.Series(
            self._tanh_clip(price_cloud, scale=1.0), index=df.index
        )
        self.add_feature(
            df=df,
            name="PriceCloudStrength",
            values=price_cloud_strength,
        )

        ###########################################################################
        # 3. Kumo Breakout Strength
        ###########################################################################

        breakout = cache.tenkan_distance * np.sign(cache.cloud_bias)

        self.add_feature(
            df=df,
            name="KumoBreakoutStrength",
            values=pd.Series(self._tanh_clip(breakout, scale=0.05), index=df.index),
        )

        ###########################################################################
        # 4. Future Cloud Bias
        ###########################################################################

        future_cloud_bias = pd.Series(
            self._tanh_clip(cache.cloud_bias, scale=0.5), index=df.index
        )
        self.add_feature(
            df=df,
            name="FutureCloudBias",
            values=future_cloud_bias,
        )

        ###########################################################################
        # 5. Chikou Strength
        ###########################################################################

        chikou_strength = (df[CLOSE] - cache.chikou) / (df[CLOSE] + 1e-12)

        self.add_feature(
            df=df,
            name="ChikouStrength",
            values=pd.Series(
                self._tanh_clip(chikou_strength, scale=0.05), index=df.index
            ),
        )

        ###########################################################################
        # 6. Signal Agreement
        ###########################################################################

        agreement = (tk_cross_strength + price_cloud_strength + future_cloud_bias) / 3.0

        self.add_feature(
            df=df,
            name="SignalAgreement",
            values=pd.Series(agreement.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "TKCrossStrength",
                "PriceCloudStrength",
                "KumoBreakoutStrength",
                "FutureCloudBias",
                "ChikouStrength",
                "SignalAgreement",
            ]
        )

        return df

    ###############################################################################
    # Iteration 5
    # Trend Features
    ###############################################################################

    def _trend_features(
        self,
        df: pd.DataFrame,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate Ichimoku trend features.

        Produced Features
        -----------------
        TrendAlignment

        BullTrendScore

        BearTrendScore

        TrendConsistency

        TrendAcceleration
        """

        ###########################################################################
        # 1. Trend Alignment
        ###########################################################################

        trend_alignment = pd.Series(
            cache.trend_alignment.astype(np.float32), index=df.index
        )
        self.add_feature(
            df=df,
            name="TrendAlignment",
            values=trend_alignment,
        )

        ###########################################################################
        # 2. Bull Trend Score
        ###########################################################################

        bull_score = self._smooth_score(
            df["TKCrossStrength"],
            df["PriceCloudStrength"],
            df["FutureCloudBias"],
        )

        bull_score = bull_score.clip(lower=0.0).astype(np.float32)

        self.add_feature(
            df=df,
            name="BullTrendScore",
            values=pd.Series(bull_score, index=df.index),
        )

        ###########################################################################
        # 3. Bear Trend Score
        ###########################################################################

        bear_score = self._smooth_score(
            -df["TKCrossStrength"],
            -df["PriceCloudStrength"],
            -df["FutureCloudBias"],
        )

        bear_score = bear_score.clip(lower=0.0).astype(np.float32)

        self.add_feature(
            df=df,
            name="BearTrendScore",
            values=pd.Series(bear_score, index=df.index),
        )

        ###########################################################################
        # 4. Trend Consistency
        ###########################################################################

        consistency = np.abs(df["SignalAgreement"]) * np.abs(trend_alignment)

        self.add_feature(
            df=df,
            name="TrendConsistency",
            values=pd.Series(consistency.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 5. Trend Acceleration
        ###########################################################################

        acceleration = df["TenkanSlope"] - df["KijunSlope"]

        self.add_feature(
            df=df,
            name="TrendAcceleration",
            values=pd.Series(acceleration.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "TrendAlignment",
                "BullTrendScore",
                "BearTrendScore",
                "TrendConsistency",
                "TrendAcceleration",
            ]
        )

        return df

    @staticmethod
    def _confidence(
        score: pd.Series,
    ) -> pd.Series:
        """
        Convert any directional score into confidence.

        Returns
        -------
        Values in [0,1]
        """

        return np.abs(score).clip(0.0, 1.0).astype(np.float32)

    ###############################################################################
    # Iteration 6
    # Strength Features
    ###############################################################################

    def _strength_features(
        self,
        df: pd.DataFrame,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate Ichimoku strength features.

        Produced Features
        -----------------
        SupportStrength

        ResistanceStrength

        TrendConfidence

        CloudConfidence

        BreakoutConfidence
        """

        ###########################################################################
        # 1. Support Strength
        #
        # Strong support exists when
        #
        # - price is above cloud
        # - Tenkan above Kijun
        #
        ###########################################################################

        support = self._confidence(df["PriceCloudStrength"]) * self._confidence(
            df["TKCrossStrength"]
        )

        self.add_feature(
            df=df,
            name="SupportStrength",
            values=pd.Series(support.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 2. Resistance Strength
        #
        # Symmetric bearish support.
        ###########################################################################

        resistance = self._confidence(-df["PriceCloudStrength"]) * self._confidence(
            -df["TKCrossStrength"]
        )

        self.add_feature(
            df=df,
            name="ResistanceStrength",
            values=pd.Series(resistance.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 3. Trend Confidence
        #
        # Independent agreement of
        #
        # TK
        # Cloud
        # Future Cloud
        #
        ###########################################################################

        trend_confidence = (
            self._confidence(df["SignalAgreement"]) * df["TrendConsistency"]
        )

        self.add_feature(
            df=df,
            name="TrendConfidence",
            values=pd.Series(trend_confidence.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 4. Cloud Confidence
        #
        # Thick cloud
        # Strong cloud bias
        #
        ###########################################################################

        cloud_confidence = self._confidence(df["CloudBias"]) * self._confidence(
            df["CloudThicknessNormalized"]
        )

        self.add_feature(
            df=df,
            name="CloudConfidence",
            values=pd.Series(cloud_confidence.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 5. Breakout Confidence
        #
        # Reliable breakout requires
        #
        # breakout signal
        # +
        # trend confidence
        #
        ###########################################################################

        breakout = self._confidence(df["KumoBreakoutStrength"]) * trend_confidence

        self.add_feature(
            df=df,
            name="BreakoutConfidence",
            values=pd.Series(breakout.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "SupportStrength",
                "ResistanceStrength",
                "TrendConfidence",
                "CloudConfidence",
                "BreakoutConfidence",
            ]
        )

        return df

    ###############################################################################
    # Iteration 7:
    # Time Features
    ###############################################################################

    def _time_features(
        self,
        df: pd.DataFrame,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate temporal Ichimoku features.

        Produced Features
        -----------------
        BarsSinceTKCross

        BarsInsideCloud

        BarsAboveCloud

        BarsBelowCloud

        BarsSinceKumoBreakout
        """

        ###########################################################################
        # Events
        ###########################################################################

        tk_cross = self._cross(
            cache.tenkan,
            cache.kijun,
        )

        ###########################################################################

        inside_cloud = (df[CLOSE] >= cache.cloud_bottom) & (
            df[CLOSE] <= cache.cloud_top
        )

        ###########################################################################

        above_cloud = df[CLOSE] > cache.cloud_top

        ###########################################################################

        below_cloud = df[CLOSE] < cache.cloud_bottom

        ###########################################################################
        # Kumo breakout
        ###########################################################################

        previous_inside = inside_cloud.shift(1, fill_value=False).astype(bool)

        kumo_breakout = previous_inside & (above_cloud | below_cloud)

        ###########################################################################
        # 1. Bars Since TK Cross
        ###########################################################################

        self.add_feature(
            df=df,
            name="BarsSinceTKCross",
            values=pd.Series(self._bars_since(tk_cross), index=df.index),
        )

        ###########################################################################
        # 2. Bars Inside Cloud
        ###########################################################################

        self.add_feature(
            df=df,
            name="BarsInsideCloud",
            values=pd.Series(
                self._consecutive_true(inside_cloud).astype(np.float32), index=df.index
            ),
        )

        ###########################################################################
        # 3. Bars Above Cloud
        ###########################################################################

        self.add_feature(
            df=df,
            name="BarsAboveCloud",
            values=pd.Series(
                self._consecutive_true(above_cloud).astype(np.float32), index=df.index
            ),
        )

        ###########################################################################
        # 4. Bars Below Cloud
        ###########################################################################

        self.add_feature(
            df=df,
            name="BarsBelowCloud",
            values=pd.Series(
                self._consecutive_true(below_cloud).astype(np.float32), index=df.index
            ),
        )

        ###########################################################################
        # 5. Bars Since Kumo Breakout
        ###########################################################################

        self.add_feature(
            df=df,
            name="BarsSinceKumoBreakout",
            values=pd.Series(self._bars_since(kumo_breakout), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "BarsSinceTKCross",
                "BarsInsideCloud",
                "BarsAboveCloud",
                "BarsBelowCloud",
                "BarsSinceKumoBreakout",
            ]
        )

        return df

    ###############################################################################
    # Iteration 8:
    # Ichimoku Intelligence
    ###############################################################################

    def _ichimoku_intelligence(
        self,
        df: pd.DataFrame,
        cache: IchimokuCache,
    ) -> pd.DataFrame:
        """
        Generate high-level Ichimoku intelligence features.

        Produced Features
        -----------------
        IchimokuCompositeStrength

        BullProbability

        BearProbability

        TrendMaturity

        SignalQuality
        """

        ###########################################################################
        # 1. Ichimoku Composite Strength
        ###########################################################################

        composite = self._weighted_average(
            values=[
                df["BullTrendScore"],
                df["TrendConfidence"],
                df["CloudConfidence"],
                df["SignalAgreement"],
                df["FutureCloudBias"],
            ],
            weights=[
                3.0,
                2.0,
                2.0,
                2.0,
                1.0,
            ],
        )

        self.add_feature(
            df=df,
            name="IchimokuCompositeStrength",
            values=pd.Series(composite, index=df.index),
        )

        ###########################################################################
        # 2. Bull Probability
        ###########################################################################

        bull_probability = (
            0.40 * df["BullTrendScore"]
            + 0.25 * df["TrendConfidence"]
            + 0.20 * df["CloudConfidence"]
            + 0.15 * ((df["SignalAgreement"] + 1.0) / 2.0)
        )

        self.add_feature(
            df=df,
            name="BullProbability",
            values=pd.Series(
                bull_probability.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        ###########################################################################
        # 3. Bear Probability
        ###########################################################################

        bear_probability = (
            0.40 * df["BearTrendScore"]
            + 0.25 * df["TrendConfidence"]
            + 0.20 * df["CloudConfidence"]
            + 0.15 * ((1.0 - df["SignalAgreement"]) / 2.0)
        )

        self.add_feature(
            df=df,
            name="BearProbability",
            values=pd.Series(
                bear_probability.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        ###########################################################################
        # 4. Trend Maturity
        ###########################################################################

        maturity = np.tanh(df["BarsAboveCloud"].fillna(0.0) / 26.0) - np.tanh(
            df["BarsBelowCloud"].fillna(0.0) / 26.0
        )

        self.add_feature(
            df=df,
            name="TrendMaturity",
            values=pd.Series(maturity.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # 5. Signal Quality
        ###########################################################################

        signal_quality = (
            df["TrendConfidence"]
            * df["CloudConfidence"]
            * (1.0 - np.tanh(df["BarsSinceTKCross"].fillna(100.0) / 52.0))
        )

        self.add_feature(
            df=df,
            name="SignalQuality",
            values=pd.Series(signal_quality.astype(np.float32), index=df.index),
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend(
            [
                "IchimokuCompositeStrength",
                "BullProbability",
                "BearProbability",
                "TrendMaturity",
                "SignalQuality",
            ]
        )

        return df
