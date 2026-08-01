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
import pandas_ta as ta

from config.constants import (
    HIGH,
    LOW,
    CLOSE,
)

from .base import FeatureGenerator

###############################################################################
# Configuration
###############################################################################

@dataclass(slots=True)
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

class IchimokuFeatures(FeatureGenerator):
    def __init__(
        self,
        config: IchimokuConfig | None = None,
    ) -> None:
        super().__init__()

        self.config = config or IchimokuConfig()

        self._feature_columns: list[str] = []

    ###############################################################################
    # Public API
    ###############################################################################

    def transform(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        self._validate(df)

        data = df.copy() if self.config.copy else df

        cache = self._build_cache(data)

        ###########################################################################
        # Future Iterations
        ###########################################################################

        if self.config.include_line:
            data = self._line_features(data, cache)

        if self.config.include_cloud:
            data = self._cloud_features(data, cache)

        if self.config.include_signal:
            data = self._signal_features(data, cache)

        if self.config.include_trend:
            data = self._trend_features(data, cache)

        if self.config.include_strength:
            data = self._strength_features(data, cache)

        if self.config.include_time:
            data = self._time_features(data, cache)

        data = self._ichimoku_intelligence(data, cache)

        if self.config.fillna:
            data = self._fill_missing(data)

        return data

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
        ###########################################################################
        # pandas-ta
        ###########################################################################

        ichimoku = ta.ichimoku(
            high=df[HIGH],
            low=df[LOW],
            close=df[CLOSE],
            tenkan=self.config.tenkan,
            kijun=self.config.kijun,
            senkou=self.config.senkou,
        )

        spans = ichimoku[0]

        shift = self.config.kijun

        ###########################################################################
        # Undo forward projection
        ###########################################################################

        senkou_a = spans.iloc[:, 2].shift(-shift).astype(np.float32)

        senkou_b = spans.iloc[:, 3].shift(-shift).astype(np.float32)

        ###########################################################################
        # Undo backward projection
        ###########################################################################

        chikou = spans.iloc[:, 4].shift(shift).astype(np.float32)

        ###########################################################################
        # Standard lines
        ###########################################################################

        tenkan = spans.iloc[:, 0].astype(np.float32)

        kijun = spans.iloc[:, 1].astype(np.float32)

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

        price = df[CLOSE].astype(np.float32)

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

        trend_alignment = (
                np.sign(tenkan - kijun)
                *
                np.sign(cloud_bias)
        ).astype(np.int8)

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

            df["TenkanDistance"] = cache.tenkan_distance

            ###########################################################################
            # 2. Price ↔ Kijun distance
            ###########################################################################

            df["KijunDistance"] = cache.kijun_distance

            ###########################################################################
            # 3. Tenkan slope
            ###########################################################################

            df["TenkanSlope"] = self._normalized_slope(cache.tenkan)

            ###########################################################################
            # 4. Kijun slope
            ###########################################################################

            df["KijunSlope"] = self._normalized_slope(cache.kijun)

            ###########################################################################
            # 5. TK Spread
            ###########################################################################

            tk_spread = (cache.tenkan - cache.kijun) / (df[CLOSE] + 1e-12)

            df["TKSpread"] = tk_spread.astype(np.float32)

            ###########################################################################
            # 6. TK Ratio
            ###########################################################################

            tk_ratio = (cache.tenkan / (cache.kijun + 1e-12)) - 1.0

            df["TKRatio"] = tk_ratio.astype(np.float32)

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

            df["CloudThickness"] = cache.cloud_thickness

            ###########################################################################
            # 2. Normalized Cloud Thickness
            ###########################################################################

            normalized_thickness = cache.cloud_thickness / (df[CLOSE] + 1e-12)

            df["CloudThicknessNormalized"] = normalized_thickness.astype(np.float32)

            ###########################################################################
            # 3. Distance to Cloud
            ###########################################################################

            df["DistanceToCloud"] = self._distance_to_interval(
                df[CLOSE],
                cache.cloud_bottom,
                cache.cloud_top,
            )

            ###########################################################################
            # 4. Cloud Position
            ###########################################################################

            cloud_position = (df[CLOSE] - cache.cloud_mid) / (
                cache.cloud_thickness.abs() + 1e-12
            )

            df["CloudPosition"] = cloud_position.astype(np.float32)

            ###########################################################################
            # 5. Cloud Slope
            ###########################################################################

            df["CloudSlope"] = self._normalized_slope(cache.cloud_mid)

            ###########################################################################
            # 6. Cloud Bias
            ###########################################################################

            df["CloudBias"] = cache.cloud_bias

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
    def _bars_since(
            condition: pd.Series
    ) -> pd.Series:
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

        condition = (
            condition
            .fillna(False)
            .astype(bool)
        )

        result = np.full(
            len(condition),
            np.nan,
            dtype=np.float32,
        )

        last_event = None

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
    def _cross(
        x: pd.Series,
        y: pd.Series,
    ) -> pd.Series:
        """
        Detect crossover of x above or below y.

        Returns True on either bullish or bearish cross.
        """

        previous = (x.shift(1) - y.shift(1))

        current = (x - y)

        return (
            previous * current < 0
        )

    @staticmethod
    def _weighted_average(
            values: list[pd.Series],
            weights: list[float],
    ) -> pd.Series:
        """
        Weighted average of several feature series.

        Output is clipped into [-1, 1].
        """

        weights = np.asarray(
            weights,
            dtype=np.float32,
        )

        total = np.zeros(
            len(values[0]),
            dtype=np.float32,
        )

        for value, weight in zip(values, weights):
            total += (
                    value.to_numpy(dtype=np.float32)
                    * weight
            )

        total /= weights.sum()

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

        tk_cross = (

            cache.tenkan
            -
            cache.kijun

        ) / (

            df[CLOSE]
            + 1e-12

        )

        df["TKCrossStrength"] = (
            self._tanh_clip(
                tk_cross,
                scale=0.01,
            )
        )

        ###########################################################################
        # 2. Price vs Cloud
        ###########################################################################

        price_cloud = (

            cache.cloud_distance

            /

            (
                cache.cloud_thickness.abs()
                /
                (
                    df[CLOSE]
                    + 1e-12
                )
                + 1e-12
            )

        )

        df["PriceCloudStrength"] = (
            self._tanh_clip(
                price_cloud,
                scale=1.0,
            )
        )

        ###########################################################################
        # 3. Kumo Breakout Strength
        ###########################################################################

        breakout = (

            cache.tenkan_distance

            *

            np.sign(
                cache.cloud_bias
            )

        )

        df["KumoBreakoutStrength"] = (
            self._tanh_clip(
                breakout,
                scale=0.05,
            )
        )

        ###########################################################################
        # 4. Future Cloud Bias
        ###########################################################################

        df["FutureCloudBias"] = (
            self._tanh_clip(
                cache.cloud_bias,
                scale=0.5,
            )
        )

        ###########################################################################
        # 5. Chikou Strength
        ###########################################################################

        chikou_strength = (

            (
                cache.chikou
                -
                df[CLOSE]
            )

            /

            (
                df[CLOSE]
                + 1e-12
            )

        )

        df["ChikouStrength"] = (
            self._tanh_clip(
                chikou_strength,
                scale=0.05,
            )
        )

        ###########################################################################
        # 6. Signal Agreement
        ###########################################################################

        agreement = (

            df["TKCrossStrength"]

            +

            df["PriceCloudStrength"]

            +

            df["FutureCloudBias"]

        ) / 3.0

        df["SignalAgreement"] = (
            agreement.astype(np.float32)
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend([
            "TKCrossStrength",
            "PriceCloudStrength",
            "KumoBreakoutStrength",
            "FutureCloudBias",
            "ChikouStrength",
            "SignalAgreement",
        ])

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

        df["TrendAlignment"] = cache.trend_alignment.astype(np.float32)

        ###########################################################################
        # 2. Bull Trend Score
        ###########################################################################

        bull_score = self._smooth_score(
            df["TKCrossStrength"],
            df["PriceCloudStrength"],
            df["FutureCloudBias"],
        )

        bull_score = (
            bull_score.clip(lower=0.0)
            .astype(np.float32)
        )

        df["BullTrendScore"] = bull_score

        ###########################################################################
        # 3. Bear Trend Score
        ###########################################################################

        bear_score = self._smooth_score(
            -df["TKCrossStrength"],
            -df["PriceCloudStrength"],
            -df["FutureCloudBias"],
        )

        bear_score = (
            bear_score.clip(lower=0.0)
            .astype(np.float32)
        )

        df["BearTrendScore"] = bear_score

        ###########################################################################
        # 4. Trend Consistency
        ###########################################################################

        consistency = (

            np.abs(df["SignalAgreement"])

            *

            (
                np.abs(df["TrendAlignment"])
            )

        )

        df["TrendConsistency"] = (
            consistency.astype(np.float32)
        )

        ###########################################################################
        # 5. Trend Acceleration
        ###########################################################################

        acceleration = (

            df["TenkanSlope"]

            -

            df["KijunSlope"]

        )

        df["TrendAcceleration"] = (
            acceleration.astype(np.float32)
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend([
            "TrendAlignment",
            "BullTrendScore",
            "BearTrendScore",
            "TrendConsistency",
            "TrendAcceleration",
        ])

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

        support = (

            self._confidence(
                df["PriceCloudStrength"]
            )

            *

            self._confidence(
                df["TKCrossStrength"]
            )

        )

        df["SupportStrength"] = (
            support.astype(np.float32)
        )

        ###########################################################################
        # 2. Resistance Strength
        #
        # Symmetric bearish support.
        ###########################################################################

        resistance = (

            self._confidence(
                -df["PriceCloudStrength"]
            )

            *

            self._confidence(
                -df["TKCrossStrength"]
            )

        )

        df["ResistanceStrength"] = (
            resistance.astype(np.float32)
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

            self._confidence(
                df["SignalAgreement"]
            )

            *

            df["TrendConsistency"]

        )

        df["TrendConfidence"] = (
            trend_confidence.astype(np.float32)
        )

        ###########################################################################
        # 4. Cloud Confidence
        #
        # Thick cloud
        # Strong cloud bias
        #
        ###########################################################################

        cloud_confidence = (

            self._confidence(
                df["CloudBias"]
            )

            *

            self._confidence(
                df["CloudThicknessNormalized"]
            )

        )

        df["CloudConfidence"] = (
            cloud_confidence.astype(np.float32)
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

        breakout = (

            self._confidence(
                df["KumoBreakoutStrength"]
            )

            *

            trend_confidence

        )

        df["BreakoutConfidence"] = (
            breakout.astype(np.float32)
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend([
            "SupportStrength",
            "ResistanceStrength",
            "TrendConfidence",
            "CloudConfidence",
            "BreakoutConfidence",
        ])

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

        inside_cloud = (
            (df[CLOSE] >= cache.cloud_bottom)
            &
            (df[CLOSE] <= cache.cloud_top)
        )

        ###########################################################################

        above_cloud = (
            df[CLOSE] > cache.cloud_top
        )

        ###########################################################################

        below_cloud = (
            df[CLOSE] < cache.cloud_bottom
        )

        ###########################################################################
        # Kumo breakout
        ###########################################################################

        previous_inside = inside_cloud.shift(1).fillna(False)

        kumo_breakout = (
            previous_inside
            &
            (
                above_cloud
                |
                below_cloud
            )
        )

        ###########################################################################
        # 1. Bars Since TK Cross
        ###########################################################################

        df["BarsSinceTKCross"] = (
            self._bars_since(
                tk_cross
            )
        )

        ###########################################################################
        # 2. Bars Inside Cloud
        ###########################################################################

        df["BarsInsideCloud"] = (
            self._consecutive_true(
                inside_cloud
            ).astype(np.float32)
        )

        ###########################################################################
        # 3. Bars Above Cloud
        ###########################################################################

        df["BarsAboveCloud"] = (
            self._consecutive_true(
                above_cloud
            ).astype(np.float32)
        )

        ###########################################################################
        # 4. Bars Below Cloud
        ###########################################################################

        df["BarsBelowCloud"] = (
            self._consecutive_true(
                below_cloud
            ).astype(np.float32)
        )

        ###########################################################################
        # 5. Bars Since Kumo Breakout
        ###########################################################################

        df["BarsSinceKumoBreakout"] = (
            self._bars_since(
                kumo_breakout
            )
        )

        ###########################################################################
        # Register features
        ###########################################################################

        self._feature_columns.extend([
            "BarsSinceTKCross",
            "BarsInsideCloud",
            "BarsAboveCloud",
            "BarsBelowCloud",
            "BarsSinceKumoBreakout",
        ])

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

    df["IchimokuCompositeStrength"] = (
        composite
    )

    ###########################################################################
    # 2. Bull Probability
    ###########################################################################

    bull_probability = (

        0.40 * df["BullTrendScore"]

        +

        0.25 * df["TrendConfidence"]

        +

        0.20 * df["CloudConfidence"]

        +

        0.15 * (
            (cache.signal_consensus + 3.0)
            / 6.0
        )

    )

    df["BullProbability"] = (
        bull_probability
        .clip(0.0, 1.0)
        .astype(np.float32)
    )

    ###########################################################################
    # 3. Bear Probability
    ###########################################################################

    bear_probability = (

        0.40 * df["BearTrendScore"]

        +

        0.25 * df["TrendConfidence"]

        +

        0.20 * df["CloudConfidence"]

        +

        0.15 * (
            (3.0 - cache.signal_consensus)
            / 6.0
        )

    )

    df["BearProbability"] = (
        bear_probability
        .clip(0.0, 1.0)
        .astype(np.float32)
    )

    ###########################################################################
    # 4. Trend Maturity
    ###########################################################################

    maturity = (

        np.tanh(

            df["BarsAboveCloud"].fillna(0.0)

            /

            26.0

        )

        -

        np.tanh(

            df["BarsBelowCloud"].fillna(0.0)

            /

            26.0

        )

    )

    df["TrendMaturity"] = (
        maturity.astype(np.float32)
    )

    ###########################################################################
    # 5. Signal Quality
    ###########################################################################

    signal_quality = (

        df["TrendConfidence"]

        *

        df["CloudConfidence"]

        *

        (
            1.0
            -
            np.tanh(
                df["BarsSinceTKCross"]
                .fillna(100.0)
                / 52.0
            )
        )

    )

    df["SignalQuality"] = (
        signal_quality.astype(np.float32)
    )

    ###########################################################################
    # Register features
    ###########################################################################

    self._feature_columns.extend([

        "IchimokuCompositeStrength",

        "BullProbability",

        "BearProbability",

        "TrendMaturity",

        "SignalQuality",

    ])

    return df